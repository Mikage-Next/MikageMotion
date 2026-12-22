// SPDX-License-Identifier: GPL-3.0-or-later
//! A layer's matrix, position and opacity, combined with its parent's.

use super::sample::component;
use crate::error::Result;
use crate::plan::Affine;
use crate::value::Value;

#[derive(Clone, Copy)]
pub(super) struct Channels {
    angle: f64,
    scale_x: f64,
    scale_y: f64,
    slant_x: f64,
    slant_y: f64,
    flip_x: bool,
    flip_y: bool,
}

#[derive(Clone, Copy)]
pub(super) struct LayerPose {
    pub position: [f64; 3],
    pub angle: f64,
    pub scale_x: f64,
    pub scale_y: f64,
    pub slant_x: f64,
    pub slant_y: f64,
    pub flip_x: bool,
    pub flip_y: bool,
    pub opacity: u32,
}

#[derive(Clone, Copy)]
struct Matrix {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}

const IDENTITY: Matrix = Matrix {
    a: 1.0,
    b: 0.0,
    c: 0.0,
    d: 1.0,
};

fn layer_matrix(p: &Channels, layer: &Value) -> Result<Matrix> {
    let mut m = IDENTITY;
    if p.angle == 0.0
        && p.scale_x == 1.0
        && p.scale_y == 1.0
        && p.slant_x == 0.0
        && p.slant_y == 0.0
        && !p.flip_x
        && !p.flip_y
    {
        return Ok(m);
    }
    let order = layer.find("transformOrder");
    for (i, usual) in [0.0, 3.0, 2.0, 1.0].into_iter().enumerate() {
        let op = match order {
            Some(order) => component(Some(order), i, 0.0)?,
            None => usual,
        };
        let old = m;
        if op == 0.0 {
            if p.flip_x {
                m.a = -m.a;
                m.c = -m.c;
            }
            if p.flip_y {
                m.b = -m.b;
                m.d = -m.d;
            }
        } else if op == 1.0 && p.angle != 0.0 {
            let radians = p.angle * 0.017453292519943295;
            let (co, si) = (radians.cos(), radians.sin());
            m = Matrix {
                a: co * old.a - si * old.b,
                b: si * old.a + co * old.b,
                c: co * old.c - si * old.d,
                d: si * old.c + co * old.d,
            };
        } else if op == 2.0 {
            m = Matrix {
                a: old.a * p.scale_x,
                b: old.b * p.scale_y,
                c: old.c * p.scale_x,
                d: old.d * p.scale_y,
            };
        } else if op == 3.0 && (p.slant_x != 0.0 || p.slant_y != 0.0) {
            m = Matrix {
                a: old.a + p.slant_x * old.b,
                b: old.b + p.slant_y * old.a,
                c: old.c + p.slant_x * old.d,
                d: old.d + p.slant_y * old.c,
            };
        }
    }
    Ok(m)
}

#[derive(Clone, Copy)]
pub(super) struct Transform {
    pub affine: Affine,
    pub z: f64,
    pub opacity: f64,
    /// The layer's plane is XZ: its vertical axis is depth.
    pub xz: bool,
    pub xz_ancestry: bool,
    /// Index of the parent patch that synchronizes children.
    pub sync: Option<u32>,
    channels: Channels,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            affine: Affine {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                tx: 0.0,
                ty: 0.0,
            },
            z: 0.0,
            opacity: 1.0,
            xz: false,
            xz_ancestry: false,
            sync: None,
            channels: Channels {
                angle: 0.0,
                scale_x: 1.0,
                scale_y: 1.0,
                slant_x: 0.0,
                slant_y: 0.0,
                flip_x: false,
                flip_y: false,
            },
        }
    }
}

impl Transform {
    /// The child transform under `self`, following the `inheritMask` bits.
    pub fn child(
        &self,
        layer: &Value,
        inheritance: u32,
        xz: bool,
        local: &LayerPose,
    ) -> Result<Transform> {
        let [horizontal, vertical, depth] = local.position;
        let pos = self
            .affine
            .point(horizontal, if self.xz { depth } else { vertical });
        let own = Channels {
            angle: local.angle,
            scale_x: local.scale_x,
            scale_y: local.scale_y,
            slant_x: local.slant_x,
            slant_y: local.slant_y,
            flip_x: local.flip_x,
            flip_y: local.flip_y,
        };
        let mut combined = own;
        let p = &self.channels;
        if inheritance & 4 != 0 {
            combined.flip_x ^= p.flip_x;
        }
        if inheritance & 8 != 0 {
            combined.flip_y ^= p.flip_y;
        }
        if inheritance & 16 != 0 {
            combined.angle += p.angle;
        }
        if inheritance & 32 != 0 {
            combined.scale_x *= p.scale_x;
        }
        if inheritance & 64 != 0 {
            combined.scale_y *= p.scale_y;
        }
        if inheritance & 128 != 0 {
            combined.slant_x += p.slant_x;
        }
        if inheritance & 256 != 0 {
            combined.slant_y += p.slant_y;
        }
        let inherit_matrix = inheritance & 0x1fc == 0x1fc;
        let mut m = layer_matrix(if inherit_matrix { &own } else { &combined }, layer)?;
        let parent = &self.affine;
        if inherit_matrix {
            m = Matrix {
                a: parent.a * m.a + parent.c * m.b,
                b: parent.b * m.a + parent.d * m.b,
                c: parent.a * m.c + parent.c * m.d,
                d: parent.b * m.c + parent.d * m.d,
            };
        }
        let mut alpha = local.opacity;
        if inheritance & 0x400 != 0 {
            alpha = alpha.wrapping_mul((self.opacity * 255.0).round() as u32) / 255;
        }
        Ok(Transform {
            affine: Affine {
                a: m.a,
                b: m.b,
                c: m.c,
                d: m.d,
                tx: pos[0],
                ty: if self.xz {
                    parent.ty + vertical
                } else {
                    pos[1]
                },
            },
            z: if self.xz {
                self.z + (parent.b * horizontal + parent.d * depth)
            } else {
                self.z + depth
            },
            opacity: f64::from(alpha) / 255.0,
            xz,
            xz_ancestry: xz || self.xz_ancestry,
            sync: None,
            channels: combined,
        })
    }
}
