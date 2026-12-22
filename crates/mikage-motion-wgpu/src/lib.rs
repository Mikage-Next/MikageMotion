// SPDX-License-Identifier: GPL-3.0-or-later
//! Draws [`mikage_motion::FramePlan`]s with wgpu.
//!
//! The CPU writes one small record per draw; the vertex shader bends every
//! sprite. Masks live in the stencil buffer of the same render pass, so a
//! frame is a single pass unless it uses a blend or filter which reads the
//! picture below. Output is premultiplied alpha.
//!
//! Exactly one of the features `wgpu-25` (default) and `wgpu-30` selects the
//! wgpu version, re-exported as [`wgpu`].

#[cfg(all(feature = "wgpu-25", feature = "wgpu-30"))]
compile_error!("select only one of the features `wgpu-25` and `wgpu-30`");
#[cfg(not(any(feature = "wgpu-25", feature = "wgpu-30")))]
compile_error!("select one of the features `wgpu-25` and `wgpu-30`");

#[cfg(feature = "wgpu-25")]
pub use wgpu25 as wgpu;
#[cfg(all(feature = "wgpu-30", not(feature = "wgpu-25")))]
pub use wgpu30 as wgpu;

mod atlas;
mod buffers;
mod compat;
mod pipelines;
mod renderer;
mod schedule;

pub use atlas::Uploader;
pub use renderer::{FrameStats, Load, Renderer, FRAMES_PER_SUBMIT};
