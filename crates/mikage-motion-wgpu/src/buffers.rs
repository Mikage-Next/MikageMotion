// SPDX-License-Identifier: GPL-3.0-or-later
//! The per frame data of the shader, packed on the CPU into reused buffers.

use mikage_motion::{blur_kernel, FramePlan, Mesh};

use crate::schedule::{pass_rect, Draw, Kind};
use crate::wgpu;

const NO_PATCH: u32 = u32::MAX;
const HAS_CORNERS: u32 = 1;
const VERTICAL: u32 = 2;
const MOSAIC_CORNER: u32 = 4;
const CORNER_HIGH_X: u32 = 8;
const CORNER_HIGH_Y: u32 = 16;

/// Byte sizes of the shader's structures.
pub(crate) const RECORD: usize = 12 * 16;
pub(crate) const DEFORMER: usize = 48 + 16 * 8;
pub(crate) const GLOBALS: usize = 3 * 16;

fn floats(out: &mut Vec<u8>, values: &[f32]) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn words(out: &mut Vec<u8>, values: &[u32]) {
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// The frame's bytes, one vector per buffer.
#[derive(Default)]
pub(crate) struct Data {
    pub globals: Vec<u8>,
    pub records: Vec<u8>,
    pub deformers: Vec<u8>,
    pub patches: Vec<u8>,
    pub chains: Vec<u8>,
}

impl Data {
    /// Packs the globals and deformers and empties the rest.
    pub fn begin(&mut self, plan: &FramePlan) {
        for list in [
            &mut self.globals,
            &mut self.records,
            &mut self.deformers,
            &mut self.patches,
            &mut self.chains,
        ] {
            list.clear();
        }
        let v = plan.viewport;
        floats(
            &mut self.globals,
            &[plan.width as f32, plan.height as f32, 0.0, 0.0],
        );
        floats(&mut self.globals, &[v.a, v.b, v.c, v.d].map(|x| x as f32));
        floats(&mut self.globals, &[v.tx as f32, v.ty as f32, 0.0, 0.0]);
        for d in &plan.deformers {
            let rest = d.rest;
            let bounds = d.bounds;
            let determinant = rest.a * rest.d - rest.b * rest.c;
            let inverse = [
                rest.d / determinant / bounds.width,
                -rest.c / determinant / bounds.width,
                -rest.b / determinant / bounds.height,
                rest.a / determinant / bounds.height,
            ];
            floats(&mut self.deformers, &inverse.map(|x| x as f32));
            // Relative control points keep single precision errors in
            // proportion to the patch's size, not its position.
            let base = d.points[0];
            floats(
                &mut self.deformers,
                &[
                    rest.tx,
                    rest.ty,
                    bounds.origin_x / bounds.width,
                    bounds.origin_y / bounds.height,
                    base[0],
                    base[1],
                    0.0,
                    0.0,
                ]
                .map(|x| x as f32),
            );
            for p in &d.points {
                floats(
                    &mut self.deformers,
                    &[(p[0] - base[0]) as f32, (p[1] - base[1]) as f32],
                );
            }
        }
    }

    /// The number of records so far.
    pub fn record_count(&self) -> u32 {
        (self.records.len() / RECORD) as u32
    }

    /// Appends the record of one mesh draw.
    pub fn record(&mut self, plan: &FramePlan, mesh: &Mesh, draw: &Draw) {
        let atlas = &plan.atlases[mesh.atlas as usize];
        let (width, height) = (f64::from(atlas.width), f64::from(atlas.height));
        let t = mesh.transform;
        let b = mesh.bounds;
        let out = &mut self.records;
        floats(out, &[t.a, t.b, t.c, t.d].map(|x| x as f32));
        floats(
            out,
            &[t.tx, t.ty, mesh.offset[0], mesh.offset[1]].map(|x| x as f32),
        );
        floats(
            out,
            &[b.width, b.height, b.origin_x, b.origin_y].map(|x| x as f32),
        );
        floats(
            out,
            &[
                f64::from(mesh.left) / width,
                f64::from(mesh.top) / height,
                f64::from(mesh.width) / width,
                f64::from(mesh.height) / height,
            ]
            .map(|x| x as f32),
        );
        let g = mesh.gain;
        floats(
            out,
            &[g[0], g[1], g[2], g[3] * mesh.opacity].map(|x| x as f32),
        );

        let mut flags = 0;
        let mut spatial = [0.0f32; 3];
        let mut rect = [0; 4];
        let mut offsets = [0.0f32; 4];
        let mut weights = [0.0f32; 4];
        if let Kind::Spatial(index) = draw.kind {
            let pass = &mesh.spatial_passes[index as usize];
            let r = pass_rect(plan, mesh, index);
            rect = [r.left, r.top, r.right, r.bottom];
            spatial = [pass.mosaic_cell, pass.mosaic_phase[0], pass.mosaic_phase[1]];
            if pass.vertical {
                flags |= VERTICAL;
            }
            if let Some([x, y]) = pass.mosaic_corner {
                flags |= MOSAIC_CORNER;
                flags |= if x { CORNER_HIGH_X } else { 0 };
                flags |= if y { CORNER_HIGH_Y } else { 0 };
            }
            if let Some(kernel) = blur_kernel(pass.blur_kernel) {
                offsets[..3].copy_from_slice(&kernel.offsets);
                weights = kernel.weights;
            }
        }
        floats(
            out,
            &[mesh.grayscale as f32, spatial[0], spatial[1], spatial[2]],
        );
        if mesh.corner_colors.is_some() {
            flags |= HAS_CORNERS;
        }
        words(out, &mesh.corner_colors.unwrap_or_default());
        let patch = match &mesh.patch {
            Some(patch) => {
                let index = (self.patches.len() / (16 * 8)) as u32;
                for p in patch.iter() {
                    floats(&mut self.patches, &[p[0] as f32, p[1] as f32]);
                }
                index
            }
            None => NO_PATCH,
        };
        words(out, &[mesh.grid.x, mesh.grid.y, patch, flags]);
        let start = (self.chains.len() / 4) as u32;
        words(&mut self.chains, &mesh.chain);
        words(out, &[start, mesh.chain.len() as u32, mesh.blend_mode, 0]);
        words(out, &rect);
        floats(out, &offsets);
        floats(out, &weights);
    }
}

struct Buffer {
    buffer: wgpu::Buffer,
    size: u64,
}

/// The buffers of one `render` call.
pub(crate) struct Slot {
    buffers: [Buffer; 5],
    group: wgpu::BindGroup,
}

const LABELS: [&str; 5] = [
    "emote globals",
    "emote draws",
    "emote deformers",
    "emote patches",
    "emote chains",
];

fn buffer(device: &wgpu::Device, index: usize, size: u64) -> Buffer {
    let usage = if index == 0 {
        wgpu::BufferUsages::UNIFORM
    } else {
        wgpu::BufferUsages::STORAGE
    };
    Buffer {
        buffer: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(LABELS[index]),
            size,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        size,
    }
}

fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[Buffer; 5],
) -> wgpu::BindGroup {
    let entries: [wgpu::BindGroupEntry; 5] = std::array::from_fn(|i| wgpu::BindGroupEntry {
        binding: i as u32,
        resource: buffers[i].buffer.as_entire_binding(),
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("emote"),
        layout,
        entries: &entries,
    })
}

/// Room for at least one element of every array.
const MINIMUM: [u64; 5] = [
    GLOBALS as u64,
    64 * RECORD as u64,
    16 * DEFORMER as u64,
    16 * 128,
    1024,
];

impl Slot {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let buffers = std::array::from_fn(|i| buffer(device, i, MINIMUM[i]));
        let group = bind(device, layout, &buffers);
        Self { buffers, group }
    }

    /// Writes a frame, growing buffers when it does not fit.
    pub fn write(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        data: &Data,
    ) -> &wgpu::BindGroup {
        let lists = [
            &data.globals,
            &data.records,
            &data.deformers,
            &data.patches,
            &data.chains,
        ];
        let mut grown = false;
        for (i, (slot, list)) in self.buffers.iter_mut().zip(lists).enumerate() {
            if list.len() as u64 > slot.size {
                *slot = buffer(device, i, (list.len() as u64).next_power_of_two());
                grown = true;
            }
            if !list.is_empty() {
                queue.write_buffer(&slot.buffer, 0, list);
            }
        }
        if grown {
            self.group = bind(device, layout, &self.buffers);
        }
        &self.group
    }
}
