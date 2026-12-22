// SPDX-License-Identifier: GPL-3.0-or-later
//! [`Renderer`]: encodes a schedule into a command encoder.

use std::collections::HashMap;

use mikage_motion::{Error, ErrorKind, FramePlan, MeshGrid, Model, Result};

use crate::atlas::Uploader;
use crate::buffers::{Data, Slot};
use crate::compat;
use crate::pipelines::{Key, Pipelines};
use crate::schedule::{pass_rect, Draw, Kind, Schedule};
use crate::wgpu;

/// How many [`Renderer::render`] calls may be recorded between two queue
/// submissions. Each call has its own buffers, and a call beyond this count
/// would overwrite the data of one that has not run yet.
pub const FRAMES_PER_SUBMIT: usize = 8;

/// Stencil attachments kept, one per target size.
const STENCILS: usize = 4;

/// What the target holds before the model is drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Load {
    #[default]
    Transparent,
    /// The plan's clear colour, premultiplied.
    PlanClear,
}

/// What the last [`Renderer::render`] recorded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    pub passes: u32,
    /// Draw calls; neighbouring meshes with the same state share one.
    pub draw_calls: u32,
    /// Mesh draws, including mask members and filter steps.
    pub meshes: u32,
    /// Rectangles copied from the target for draws which read it.
    pub copies: u32,
}

/// The index buffer of one grid, shared by all meshes which use it.
struct Grid {
    indices: wgpu::Buffer,
    count: u32,
}

struct Attachment {
    size: (u32, u32),
    view: wgpu::TextureView,
    texture: wgpu::Texture,
}

/// Draws frame plans into textures of one format.
///
/// Target values are premultiplied alpha. Use a format without the sRGB
/// conversion: blending follows the original, which works on stored values.
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    pipelines: Pipelines,
    atlases: Uploader,
    grids: HashMap<(u32, u32), Grid>,
    slots: Vec<Slot>,
    next_slot: usize,
    /// The most recently used last.
    stencils: Vec<Attachment>,
    below: Option<(Attachment, wgpu::BindGroup)>,
    schedule: Schedule,
    data: Data,
    groups: Vec<wgpu::BindGroup>,
    batches: Vec<Batch>,
    stats: FrameStats,
}

/// One draw call.
#[derive(Clone, Copy)]
struct Batch {
    draw: Draw,
    key: Key,
    atlas: u32,
    grid: (u32, u32),
    first: u32,
    count: u32,
    /// One past the schedule's draws it covers.
    end: usize,
}

fn argument(message: &'static str) -> Error {
    Error::new(ErrorKind::Argument, message)
}

fn grid_indices(grid: MeshGrid) -> Vec<u8> {
    let columns = grid.x + 1;
    let mut bytes = Vec::with_capacity(grid.x as usize * grid.y as usize * 12);
    for y in 0..grid.y {
        for x in 0..grid.x {
            let top = y * columns + x;
            let bottom = top + columns;
            // The diagonal joins top right and bottom left.
            for i in [top, top + 1, bottom, top + 1, bottom + 1, bottom] {
                bytes.extend_from_slice(&(i as u16).to_le_bytes());
            }
        }
    }
    bytes
}

impl Renderer {
    /// Fails if the device cannot read storage buffers in vertex shaders.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Result<Self> {
        if device.limits().max_storage_buffers_per_shader_stage < 4 {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "the device lacks vertex storage buffers",
            ));
        }
        let pipelines = Pipelines::new(device.clone(), format);
        let atlases = Uploader::new(
            device.clone(),
            queue.clone(),
            pipelines.atlas_layout.clone(),
        );
        let slots = (0..FRAMES_PER_SUBMIT)
            .map(|_| Slot::new(&device, &pipelines.data_layout))
            .collect();
        Ok(Self {
            device,
            queue,
            format,
            pipelines,
            atlases,
            grids: HashMap::new(),
            slots,
            next_slot: 0,
            stencils: Vec::new(),
            below: None,
            schedule: Schedule::default(),
            data: Data::default(),
            groups: Vec::new(),
            batches: Vec::new(),
            stats: FrameStats::default(),
        })
    }

    /// Creates the common pipelines now instead of in the first frames.
    pub fn prewarm(&mut self) {
        self.pipelines.prewarm();
    }

    /// Uploads a model's atlases now instead of in its first frame.
    pub fn upload(&self, model: &Model) -> Result<()> {
        self.atlases.upload(model)
    }

    /// A handle which uploads and frees atlases from other threads.
    pub fn uploader(&self) -> Uploader {
        self.atlases.clone()
    }

    /// Frees the atlases of `model`.
    pub fn evict(&mut self, model: &Model) {
        self.atlases.evict(model);
    }

    /// Frees every atlas which belongs to none of `models`.
    pub fn retain(&mut self, models: &[&Model]) {
        self.atlases.retain(models);
    }

    pub fn stats(&self) -> FrameStats {
        self.stats
    }

    fn check_target(&self, plan: &FramePlan, target: &wgpu::Texture) -> Result<()> {
        if target.width() != plan.width || target.height() != plan.height {
            return Err(argument("the target's size differs from the plan's"));
        }
        if target.format() != self.format {
            return Err(argument("the target's format differs from the renderer's"));
        }
        if !target
            .usage()
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            return Err(argument("the target is not a render attachment"));
        }
        if self.schedule.reads() && !target.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            return Err(argument("the target cannot be copied from"));
        }
        Ok(())
    }

    fn texture(
        &self,
        size: (u32, u32),
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Attachment {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("emote"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        Attachment {
            size,
            view: texture.create_view(&Default::default()),
            texture,
        }
    }

    fn attachments(&mut self, size: (u32, u32)) {
        // Several characters may take turns with targets of their own sizes.
        let stencil = match self.stencils.iter().position(|s| s.size == size) {
            Some(i) => self.stencils.remove(i),
            None => {
                if self.stencils.len() == STENCILS {
                    self.stencils.remove(0);
                }
                let usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
                self.texture(size, compat::STENCIL_FORMAT, usage)
            }
        };
        self.stencils.push(stencil);
        // The copy is read by pixel, so a larger one serves as well.
        let old = self.below.as_ref().map_or((0, 0), |b| b.0.size);
        if self.schedule.reads() && (old.0 < size.0 || old.1 < size.1) {
            let size = (old.0.max(size.0), old.1.max(size.1));
            let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let copy = self.texture(size, self.format, usage);
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("emote below"),
                layout: &self.pipelines.below_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&copy.view),
                }],
            });
            self.below = Some((copy, group));
        }
    }

    fn grid(&mut self, grid: MeshGrid) {
        if self.grids.contains_key(&(grid.x, grid.y)) {
            return;
        }
        let bytes = grid_indices(grid);
        let indices = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("emote grid"),
            size: (bytes.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Six u16 per cell is a multiple of four bytes.
        self.queue.write_buffer(&indices, 0, &bytes);
        let count = grid.x * grid.y * 6;
        self.grids.insert((grid.x, grid.y), Grid { indices, count });
    }

    /// Packs the records and groups the draws into draw calls.
    fn prepare(&mut self, plan: &FramePlan) -> Result<()> {
        self.data.begin(plan);
        self.batches.clear();
        let schedule = std::mem::take(&mut self.schedule);
        let mut start = 0;
        for pass in schedule.passes() {
            let first_of_pass = self.batches.len();
            for (i, draw) in schedule.draws[start..pass.end].iter().enumerate() {
                let key = Key::of(draw);
                self.pipelines.ensure(key);
                let mut batch = Batch {
                    draw: *draw,
                    key,
                    atlas: 0,
                    grid: (0, 0),
                    first: self.data.record_count(),
                    count: 1,
                    end: start + i + 1,
                };
                if draw.kind != Kind::ClearBit {
                    let mesh = &plan.meshes[draw.mesh as usize];
                    batch.atlas = mesh.atlas;
                    batch.grid = (mesh.grid.x, mesh.grid.y);
                    self.grid(mesh.grid);
                    self.data.record(plan, mesh, draw);
                }
                // Instances are drawn in order, so blending is unchanged.
                let plain = matches!(draw.kind, Kind::Mask | Kind::Color(_));
                let previous = self.batches[first_of_pass..].last_mut();
                match previous {
                    Some(p)
                        if plain
                            && p.key == key
                            && p.draw.reference == draw.reference
                            && p.atlas == batch.atlas
                            && p.grid == batch.grid =>
                    {
                        p.count += 1;
                        p.end = batch.end;
                    }
                    _ => self.batches.push(batch),
                }
            }
            start = pass.end;
        }
        self.schedule = schedule;
        self.groups.clear();
        for atlas in &plan.atlases {
            self.atlases.upload_texture(atlas)?;
            let group = self.atlases.group(atlas);
            self.groups
                .push(group.ok_or_else(|| argument("an atlas was freed while drawing"))?);
        }
        Ok(())
    }

    /// Records the frame into `encoder`. Only encodes; nothing is submitted
    /// or waited for. The target needs `RENDER_ATTACHMENT`, and `COPY_SRC`
    /// for plans with blends or filters which read the picture, and must have
    /// the plan's size. See [`FRAMES_PER_SUBMIT`].
    pub fn render(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &FramePlan,
        target: &wgpu::Texture,
        load: Load,
    ) -> Result<()> {
        let max = self.device.limits().max_texture_dimension_2d;
        if plan.width == 0 || plan.height == 0 || plan.width > max || plan.height > max {
            return Err(argument("unusable E-mote canvas size"));
        }
        self.schedule.build_frame(plan)?;
        self.check_target(plan, target)?;
        self.prepare(plan)?;
        self.attachments((plan.width, plan.height));
        let slot = self.next_slot;
        self.next_slot = (slot + 1) % self.slots.len();
        let data = self.slots[slot].write(
            &self.device,
            &self.queue,
            &self.pipelines.data_layout,
            &self.data,
        );
        let view = target.create_view(&Default::default());
        let Some(stencil) = self.stencils.last() else {
            return Err(argument("missing stencil attachment"));
        };
        let clear = match load {
            Load::Transparent => wgpu::Color::TRANSPARENT,
            Load::PlanClear => {
                let [r, g, b, a] = plan.clear.map(|c| f64::from(c) / 255.0);
                wgpu::Color {
                    r: r * a,
                    g: g * a,
                    b: b * a,
                    a,
                }
            }
        };

        let passes = self.schedule.passes();
        let mut stats = FrameStats {
            passes: passes.len() as u32,
            ..FrameStats::default()
        };
        let mut next = 0;
        for (number, pass) in passes.iter().enumerate() {
            if let Some((copy, _)) = &self.below {
                for r in &pass.copies {
                    let at = |texture| wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: r.left,
                            y: r.top,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    };
                    let size = wgpu::Extent3d {
                        width: r.right - r.left,
                        height: r.bottom - r.top,
                        depth_or_array_layers: 1,
                    };
                    encoder.copy_texture_to_texture(at(target), at(&copy.texture), size);
                    stats.copies += 1;
                }
            }
            let first = number == 0;
            let last = number + 1 == passes.len();
            // A single pass never stores the stencil, which tile based GPUs
            // then keep in tile memory.
            let stencil_ops = wgpu::Operations {
                load: if first {
                    wgpu::LoadOp::Clear(0)
                } else {
                    wgpu::LoadOp::Load
                },
                store: if last {
                    wgpu::StoreOp::Discard
                } else {
                    wgpu::StoreOp::Store
                },
            };
            let color = if first {
                wgpu::LoadOp::Clear(clear)
            } else {
                wgpu::LoadOp::Load
            };
            let mut encoded = compat::begin_pass(encoder, &view, color, &stencil.view, stencil_ops);
            let mut key = None;
            let mut atlas = None;
            let mut grid = None;
            let mut bound = false;
            let mut scissored = false;
            while let Some(batch) = self.batches.get(next).filter(|b| b.end <= pass.end) {
                next += 1;
                if key != Some(batch.key) {
                    let Some(pipeline) = self.pipelines.get(batch.key) else {
                        continue;
                    };
                    encoded.set_pipeline(pipeline);
                    key = Some(batch.key);
                }
                encoded.set_stencil_reference(u32::from(batch.draw.reference));
                stats.draw_calls += 1;
                if batch.draw.kind == Kind::ClearBit {
                    // Its pipeline layout has no bind groups.
                    bound = false;
                    atlas = None;
                    if scissored {
                        encoded.set_scissor_rect(0, 0, plan.width, plan.height);
                        scissored = false;
                    }
                    encoded.draw(0..3, 0..1);
                    continue;
                }
                stats.meshes += batch.count;
                if !bound {
                    encoded.set_bind_group(0, data, &[]);
                    bound = true;
                }
                if atlas != Some(batch.atlas) {
                    encoded.set_bind_group(1, &self.groups[batch.atlas as usize], &[]);
                    atlas = Some(batch.atlas);
                }
                if matches!(batch.draw.kind, Kind::Buffered | Kind::Spatial(_)) {
                    if let Some((_, group)) = &self.below {
                        encoded.set_bind_group(2, group, &[]);
                    }
                }
                if let Kind::Spatial(index) = batch.draw.kind {
                    let mesh = &plan.meshes[batch.draw.mesh as usize];
                    let r = pass_rect(plan, mesh, index);
                    encoded.set_scissor_rect(r.left, r.top, r.right - r.left, r.bottom - r.top);
                    scissored = true;
                } else if scissored {
                    encoded.set_scissor_rect(0, 0, plan.width, plan.height);
                    scissored = false;
                }
                let Some(indices) = self.grids.get(&batch.grid) else {
                    continue;
                };
                if grid != Some(batch.grid) {
                    let slice = indices.indices.slice(..);
                    encoded.set_index_buffer(slice, wgpu::IndexFormat::Uint16);
                    grid = Some(batch.grid);
                }
                encoded.draw_indexed(0..indices.count, 0, batch.first..batch.first + batch.count);
            }
        }
        self.stats = stats;
        Ok(())
    }

    /// Draws a plan over transparency and reads it back as premultiplied
    /// RGBA8, row by row. For tests and tools: it submits and waits.
    pub fn render_image(&mut self, plan: &FramePlan) -> Result<Vec<u8>> {
        use wgpu::TextureFormat as F;
        let swapped = match self.format {
            F::Rgba8Unorm | F::Rgba8UnormSrgb => false,
            F::Bgra8Unorm | F::Bgra8UnormSrgb => true,
            _ => return Err(argument("readback needs an 8-bit RGBA format")),
        };
        let max = self.device.limits().max_texture_dimension_2d;
        if plan.width == 0 || plan.height == 0 || plan.width > max || plan.height > max {
            return Err(argument("unusable E-mote canvas size"));
        }
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let target = self.texture((plan.width, plan.height), self.format, usage);
        let row = (plan.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("emote readback"),
            size: u64::from(row) * u64::from(plan.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.render(&mut encoder, plan, &target.texture, Load::Transparent)?;
        encoder.copy_texture_to_buffer(
            target.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(plan.height),
                },
            },
            target.texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        let failed = || Error::new(ErrorKind::Unsupported, "E-mote readback failed");
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result.is_ok());
        });
        if !compat::wait(&self.device) || receiver.recv() != Ok(true) {
            return Err(failed());
        }
        let mapped = compat::mapped(slice).ok_or_else(failed)?;
        let length = plan.width as usize * 4;
        let mut out = Vec::with_capacity(length * plan.height as usize);
        for line in mapped.chunks_exact(row as usize) {
            out.extend_from_slice(&line[..length]);
        }
        if swapped {
            for p in out.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "renderer_tests.rs"]
mod tests;
