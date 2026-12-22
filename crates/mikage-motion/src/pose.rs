// SPDX-License-Identifier: GPL-3.0-or-later
use std::collections::BTreeMap;

/// Everything that decides how a model looks in one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub variables: BTreeMap<String, f32>,
    pub x: f32,
    pub y: f32,
    pub scale: f32,
    pub mesh_ratio: f32,
    /// Radians.
    pub rot: f32,
    pub grayscale: f32,
    /// RGBA, 128 is neutral for RGB and 255 is opaque.
    pub color: [f32; 4],
    pub smoothing: bool,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            variables: BTreeMap::new(),
            x: 0.0,
            y: 0.0,
            scale: 1.0,
            mesh_ratio: 1.0,
            rot: 0.0,
            grayscale: 0.0,
            color: [128.0, 128.0, 128.0, 255.0],
            smoothing: false,
        }
    }
}
