// SPDX-License-Identifier: GPL-3.0-or-later
//! The shader, bind group layouts and lazily created pipelines.

use std::collections::HashMap;

use crate::compat::{self, PipelineParts};
use crate::schedule::{Draw, Kind};
use crate::wgpu;

pub(crate) const SHADER: &str = include_str!("shader.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Shader {
    Color(u8),
    Mask,
    Clear,
    Buffered,
    Spatial,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    shader: Shader,
    read_mask: u8,
    write_mask: u8,
}

impl Key {
    pub fn of(draw: &Draw) -> Key {
        Key {
            shader: match draw.kind {
                Kind::ClearBit => Shader::Clear,
                Kind::Mask => Shader::Mask,
                Kind::Color(mode) => Shader::Color(mode),
                Kind::Buffered => Shader::Buffered,
                Kind::Spatial(_) => Shader::Spatial,
            },
            read_mask: draw.read_mask,
            write_mask: draw.bit,
        }
    }
}

/// The fixed-function blend of modes 0 to 4 into a premultiplied target.
fn blend(mode: u8) -> wgpu::BlendState {
    use wgpu::{BlendFactor as F, BlendOperation as O};
    let component = |src_factor, dst_factor, operation| wgpu::BlendComponent {
        src_factor,
        dst_factor,
        operation,
    };
    let keep = component(F::Zero, F::One, O::Add);
    let color = match mode {
        1 => component(F::SrcAlpha, F::One, O::Add),
        2 => component(F::SrcAlpha, F::One, O::ReverseSubtract),
        3 => component(F::Dst, F::OneMinusSrcAlpha, O::Add),
        4 => component(F::OneMinusDst, F::One, O::Add),
        _ => {
            return wgpu::BlendState {
                color: component(F::SrcAlpha, F::OneMinusSrcAlpha, O::Add),
                alpha: component(F::One, F::OneMinusSrcAlpha, O::Add),
            }
        }
    };
    wgpu::BlendState { color, alpha: keep }
}

pub(crate) struct Pipelines {
    device: wgpu::Device,
    format: wgpu::TextureFormat,
    module: wgpu::ShaderModule,
    pub data_layout: wgpu::BindGroupLayout,
    pub atlas_layout: wgpu::BindGroupLayout,
    pub below_layout: wgpu::BindGroupLayout,
    draw: wgpu::PipelineLayout,
    read: wgpu::PipelineLayout,
    clear: wgpu::PipelineLayout,
    cache: HashMap<Key, wgpu::RenderPipeline>,
}

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl Pipelines {
    pub fn new(device: wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("emote"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("emote"),
                entries,
            })
        };
        let data_layout = layout(&[
            buffer(0, wgpu::BufferBindingType::Uniform),
            buffer(1, storage),
            buffer(2, storage),
            buffer(3, storage),
            buffer(4, storage),
        ]);
        let atlas_layout = layout(&[
            texture_entry(0, true),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ]);
        let below_layout = layout(&[texture_entry(0, false)]);
        let draw = compat::pipeline_layout(&device, &[&data_layout, &atlas_layout]);
        let read = compat::pipeline_layout(&device, &[&data_layout, &atlas_layout, &below_layout]);
        let clear = compat::pipeline_layout(&device, &[]);
        Self {
            device,
            format,
            module,
            data_layout,
            atlas_layout,
            below_layout,
            draw,
            read,
            clear,
            cache: HashMap::new(),
        }
    }

    fn create(&self, key: Key) -> wgpu::RenderPipeline {
        use wgpu::{CompareFunction as C, StencilOperation as S};
        let replace = Some(wgpu::BlendState::REPLACE);
        let all = wgpu::ColorWrites::ALL;
        let none = wgpu::ColorWrites::empty();
        let (layout, vertex, fragment, blend, write) = match key.shader {
            Shader::Color(mode) => {
                let fragment = if mode >= 3 {
                    "fs_premultiplied"
                } else {
                    "fs_straight"
                };
                (&self.draw, "vs_mesh", fragment, Some(blend(mode)), all)
            }
            Shader::Mask => (&self.draw, "vs_mesh", "fs_mask", None, none),
            Shader::Clear => (&self.clear, "vs_clear", "fs_clear", None, none),
            Shader::Buffered => (&self.read, "vs_mesh", "fs_buffered", replace, all),
            Shader::Spatial => (&self.read, "vs_mesh", "fs_spatial", replace, all),
        };
        let (compare, pass_op) = match key.shader {
            Shader::Mask => (C::Equal, S::Replace),
            Shader::Clear => (C::Always, S::Zero),
            _ => (C::Equal, S::Keep),
        };
        let face = wgpu::StencilFaceState {
            compare,
            fail_op: S::Keep,
            depth_fail_op: S::Keep,
            pass_op,
        };
        compat::render_pipeline(
            &self.device,
            PipelineParts {
                layout,
                module: &self.module,
                vertex,
                fragment,
                target: wgpu::ColorTargetState {
                    format: self.format,
                    blend,
                    write_mask: write,
                },
                stencil: wgpu::StencilState {
                    front: face,
                    back: face,
                    read_mask: u32::from(key.read_mask),
                    write_mask: u32::from(key.write_mask),
                },
            },
        )
    }

    pub fn ensure(&mut self, key: Key) {
        if !self.cache.contains_key(&key) {
            let pipeline = self.create(key);
            self.cache.insert(key, pipeline);
        }
    }

    /// A pipeline made by [`Pipelines::ensure`].
    pub fn get(&self, key: Key) -> Option<&wgpu::RenderPipeline> {
        self.cache.get(&key)
    }

    /// Creates the pipelines of frames with up to four masks at once, and the
    /// readers without clips or with one.
    pub fn prewarm(&mut self) {
        let bits = [0u8, 1, 2, 4, 8];
        let readers = [Shader::Buffered, Shader::Spatial];
        for read_mask in bits {
            for shader in (0..=4).map(Shader::Color).chain(readers) {
                self.ensure(Key {
                    shader,
                    read_mask,
                    write_mask: 0,
                });
            }
        }
        for write_mask in &bits[1..] {
            for shader in [Shader::Mask, Shader::Clear] {
                self.ensure(Key {
                    shader,
                    read_mask: 0,
                    write_mask: *write_mask,
                });
            }
        }
    }
}
