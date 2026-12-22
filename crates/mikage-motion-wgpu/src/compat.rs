// SPDX-License-Identifier: GPL-3.0-or-later
//! The calls which differ between the supported wgpu versions.

use crate::wgpu;

pub(crate) fn pipeline_layout(
    device: &wgpu::Device,
    groups: &[&wgpu::BindGroupLayout],
) -> wgpu::PipelineLayout {
    #[cfg(feature = "wgpu-30")]
    let groups: Vec<_> = groups.iter().map(|&g| Some(g)).collect();
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("emote"),
        #[cfg(feature = "wgpu-25")]
        bind_group_layouts: groups,
        #[cfg(feature = "wgpu-25")]
        push_constant_ranges: &[],
        #[cfg(feature = "wgpu-30")]
        bind_group_layouts: &groups,
        #[cfg(feature = "wgpu-30")]
        immediate_size: 0,
    })
}

pub(crate) struct PipelineParts<'a> {
    pub layout: &'a wgpu::PipelineLayout,
    pub module: &'a wgpu::ShaderModule,
    pub vertex: &'a str,
    pub fragment: &'a str,
    pub target: wgpu::ColorTargetState,
    pub stencil: wgpu::StencilState,
}

pub(crate) const STENCIL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Stencil8;

pub(crate) fn render_pipeline(
    device: &wgpu::Device,
    parts: PipelineParts<'_>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(parts.fragment),
        layout: Some(parts.layout),
        vertex: wgpu::VertexState {
            module: parts.module,
            entry_point: Some(parts.vertex),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: parts.module,
            entry_point: Some(parts.fragment),
            targets: &[Some(parts.target)],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: STENCIL_FORMAT,
            #[cfg(feature = "wgpu-25")]
            depth_write_enabled: false,
            #[cfg(feature = "wgpu-25")]
            depth_compare: wgpu::CompareFunction::Always,
            #[cfg(feature = "wgpu-30")]
            depth_write_enabled: None,
            #[cfg(feature = "wgpu-30")]
            depth_compare: None,
            stencil: parts.stencil,
            bias: Default::default(),
        }),
        multisample: Default::default(),
        #[cfg(feature = "wgpu-25")]
        multiview: None,
        #[cfg(feature = "wgpu-30")]
        multiview_mask: None,
        cache: None,
    })
}

pub(crate) fn begin_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    color: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    stencil: &wgpu::TextureView,
    stencil_ops: wgpu::Operations<u32>,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("emote"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            #[cfg(feature = "wgpu-30")]
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: stencil,
            depth_ops: None,
            stencil_ops: Some(stencil_ops),
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        #[cfg(feature = "wgpu-30")]
        multiview_mask: None,
    })
}

/// Blocks until the submitted work is done.
pub(crate) fn wait(device: &wgpu::Device) -> bool {
    #[cfg(feature = "wgpu-25")]
    let kind = wgpu::PollType::Wait;
    #[cfg(feature = "wgpu-30")]
    let kind = wgpu::PollType::wait_indefinitely();
    device.poll(kind).is_ok()
}

/// A copy of the bytes of a mapped slice.
pub(crate) fn mapped(slice: wgpu::BufferSlice<'_>) -> Option<Vec<u8>> {
    #[cfg(feature = "wgpu-25")]
    let view = Some(slice.get_mapped_range());
    #[cfg(feature = "wgpu-30")]
    let view = slice.get_mapped_range().ok();
    view.map(|v| v.to_vec())
}
