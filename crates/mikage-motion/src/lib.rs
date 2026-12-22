// SPDX-License-Identifier: GPL-3.0-or-later
//! E-mote model runtime.
//!
//! A [`Model`] is a decoded PSB file. A [`Player`] owns the playback state of
//! one character: timelines, variables, physics, wind and blinking. After each
//! [`Player::progress`], [`Player::frame_plan`] returns the meshes, masks and
//! draw order of the current frame.
//!
//! CPU and GPU work are kept apart. This crate only decides poses: a frame plan
//! holds matrices and Bezier control points, and the vertex shader of a
//! renderer bends the sprites. Players and plans can move between threads.
//!
//! The evaluation follows Serica (GPL-3.0-or-later), see NOTICE.md.

mod blend;
mod blink;
mod controls;
mod document;
mod error;
mod graph_control;
mod key;
mod mdf;
mod mesh_combinator;
mod metadata;
mod model;
mod physics;
mod plan;
mod player;
mod pose;
mod scene;
mod spatial;
mod state;
mod stereovision;
mod texture;
mod timeline;
mod transition;
mod value;
mod wind;

pub use document::{parse_document, Document, Limits, ParseOptions};
pub use error::{Error, ErrorKind, Result};
pub use key::{find_header_key, find_key, is_encrypted};
pub use model::{
    ArchiveRole, Atlas, AtlasStorage, Icon, Model, Screen, Texture, Timeline, VariableKey,
    VariableKeyContent, VariableTrack,
};
pub use plan::{
    corner_color, Affine, Bounds, Clip, Deformer, FramePlan, GpuVertex, Mesh, MeshGrid, Op, Patch,
    SpatialPass,
};
pub use player::{PlayFlags, Player};
pub use pose::Pose;
pub use spatial::{blur_kernel, BlurKernel, BLUR_MODE, MOSAIC_MODE};
pub use stereovision::StereoSettings;
pub use texture::{decode_bc3, decode_texture};
pub use value::Value;
