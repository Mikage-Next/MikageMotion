// SPDX-License-Identifier: GPL-3.0-or-later
//! Atlas textures on the GPU, shared between the renderer and uploaders.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use mikage_motion::{decode_bc3, Error, ErrorKind, Model, Result, Texture};

use crate::wgpu;

struct Entry {
    /// Keeps the address, which is the key, from being used again.
    source: Weak<Texture>,
    group: wgpu::BindGroup,
}

struct Shared {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    entries: Mutex<HashMap<usize, Entry>>,
}

/// Uploads atlases ahead of time, from any thread.
#[derive(Clone)]
pub struct Uploader(Arc<Shared>);

fn key(texture: &Arc<Texture>) -> usize {
    Arc::as_ptr(texture) as usize
}

fn textures(model: &Model) -> impl Iterator<Item = &Arc<Texture>> {
    let archives: Vec<&Model> = if model.archives.is_empty() {
        vec![model]
    } else {
        model.archives.iter().map(|a| &**a).collect()
    };
    archives
        .into_iter()
        .flat_map(|a| a.sources.values().map(|s| &s.texture))
}

impl Uploader {
    pub(crate) fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        layout: wgpu::BindGroupLayout,
    ) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("emote"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self(Arc::new(Shared {
            device,
            queue,
            layout,
            sampler,
            entries: Mutex::default(),
        }))
    }

    fn entries(&self) -> MutexGuard<'_, HashMap<usize, Entry>> {
        self.0
            .entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Uploads every atlas of `model` which is not there yet.
    pub fn upload(&self, model: &Model) -> Result<()> {
        textures(model).try_for_each(|texture| self.upload_texture(texture))
    }

    pub(crate) fn upload_texture(&self, texture: &Arc<Texture>) -> Result<()> {
        if self.entries().contains_key(&key(texture)) {
            return Ok(());
        }
        // Decoding and copying happen without the lock.
        let group = self.create(texture)?;
        let mut entries = self.entries();
        entries.retain(|_, e| e.source.strong_count() != 0);
        entries.entry(key(texture)).or_insert(Entry {
            source: Arc::downgrade(texture),
            group,
        });
        Ok(())
    }

    fn create(&self, source: &Texture) -> Result<wgpu::BindGroup> {
        let shared = &*self.0;
        let (width, height) = if source.bc3.is_empty() {
            source.stored_size()
        } else {
            (source.width, source.height)
        };
        let max = shared.device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > max || height > max {
            return Err(Error::new(
                ErrorKind::Limit,
                "atlas does not fit in a texture of this device",
            ));
        }
        let mismatch = || Error::new(ErrorKind::Argument, "atlas data has the wrong length");
        let blocks = !source.bc3.is_empty()
            && width % 4 == 0
            && height % 4 == 0
            && shared
                .device
                .features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let decoded;
        let (format, data, row, rows) = if blocks {
            let (columns, rows) = (width / 4, height / 4);
            if source.bc3.len() as u64 != u64::from(columns) * u64::from(rows) * 16 {
                return Err(mismatch());
            }
            let format = wgpu::TextureFormat::Bc3RgbaUnorm;
            (format, &source.bc3[..], columns * 16, rows)
        } else {
            let data = if source.bc3.is_empty() {
                &source.rgba[..]
            } else {
                decoded = decode_bc3(width, height, &source.bc3)?;
                &decoded[..]
            };
            if data.len() as u64 != u64::from(width) * u64::from(height) * 4 {
                return Err(mismatch());
            }
            (wgpu::TextureFormat::Rgba8Unorm, data, width * 4, height)
        };
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = shared.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("emote atlas"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        shared.queue.write_texture(
            texture.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(rows),
            },
            size,
        );
        let view = texture.create_view(&Default::default());
        Ok(shared.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("emote atlas"),
            layout: &shared.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&shared.sampler),
                },
            ],
        }))
    }

    pub(crate) fn group(&self, texture: &Arc<Texture>) -> Option<wgpu::BindGroup> {
        self.entries().get(&key(texture)).map(|e| e.group.clone())
    }

    /// Frees the atlases of `model`.
    pub fn evict(&self, model: &Model) {
        let mut entries = self.entries();
        for texture in textures(model) {
            entries.remove(&key(texture));
        }
    }

    /// Frees every atlas which belongs to none of `models`.
    pub fn retain(&self, models: &[&Model]) {
        let live: Vec<usize> = models.iter().flat_map(|m| textures(m)).map(key).collect();
        self.entries().retain(|k, _| live.contains(k));
    }

    /// The number of atlases held.
    pub fn len(&self) -> usize {
        self.entries().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
