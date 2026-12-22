// SPDX-License-Identifier: GPL-3.0-or-later
use std::sync::Arc;

use crate::error::Result;
use crate::model::{Model, Texture};
use crate::pose::Pose;

pub const MAX_MESH_DIVISIONS: u32 = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuVertex {
    pub x: f64,
    pub y: f64,
    /// Atlas slice coordinates, 0 to 1 inside the mesh's rectangle.
    pub u: f64,
    pub v: f64,
}

/// Number of cells per axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshGrid {
    pub x: u32,
    pub y: u32,
}

impl MeshGrid {
    pub fn point_count(self) -> usize {
        (self.x as usize + 1) * (self.y as usize + 1)
    }
}

/// The colour of grid point (`x`, `y`) of a mesh with corner colours.
pub fn corner_color(corners: &[u32; 4], grid: MeshGrid, x: u32, y: u32) -> [u8; 4] {
    let weight = |i: u32, n: u32| 256u32.wrapping_mul(i) / n.max(1);
    let wy = weight(y, grid.y);
    let left = interpolate_color(corners[0], corners[2], wy);
    let right = interpolate_color(corners[1], corners[3], wy);
    interpolate_color(left, right, weight(x, grid.x)).to_be_bytes()
}

/// Two channels per word with an 8-bit weight, as the native colour grid.
pub(crate) fn interpolate_color(first: u32, last: u32, weight: u32) -> u32 {
    let lanes = |a: u32, b: u32| {
        let a = 256u32.wrapping_sub(weight).wrapping_mul(a & 0xff00ff);
        (a.wrapping_add(weight.wrapping_mul(b & 0xff00ff)) >> 8) & 0xff00ff
    };
    lanes(first, last) | (lanes(first >> 8, last >> 8) << 8)
}

/// One mosaic or blur step that reads back what is already drawn.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpatialPass {
    /// Top-left capture rectangle, with exclusive right and bottom.
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
    pub mosaic_cell: f32,
    pub mosaic_phase: [f32; 2],
    /// A zero parameter collapses the pass to one captured texel. The axes
    /// follow GL texture coordinates (left to right and bottom to top).
    pub mosaic_corner: Option<[bool; 2]>,
    pub blur_kernel: u32,
    pub vertical: bool,
}

/// `x' = a*x + c*y + tx`, `y' = b*x + d*y + ty`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Affine {
    #[inline]
    pub(crate) fn point(&self, u: f64, v: f64) -> [f64; 2] {
        [
            self.tx + self.a * u + self.c * v,
            self.ty + self.b * u + self.d * v,
        ]
    }
}

/// Local rectangle of a sprite: `local = uv * size - origin`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub width: f64,
    pub height: f64,
    pub origin_x: f64,
    pub origin_y: f64,
}

/// 4x4 Bezier control points, row by row.
pub type Patch = [[f64; 2]; 16];

#[inline]
fn bernstein(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t]
}

#[inline]
fn evaluate_patch(patch: &Patch, u: f64, v: f64) -> [f64; 2] {
    let (horizontal, vertical) = (bernstein(u), bernstein(v));
    let mut point = [0.0; 2];
    for (row, &wv) in patch.chunks_exact(4).zip(&vertical) {
        for (control, &wh) in row.iter().zip(&horizontal) {
            let weight = wv * wh;
            point[0] += weight * control[0];
            point[1] += weight * control[1];
        }
    }
    point
}

/// A bent parent layer. It moves a model space point by looking up the
/// point's position in the parent's resting rectangle and evaluating
/// `points` there.
#[derive(Clone, Debug, PartialEq)]
pub struct Deformer {
    pub rest: Affine,
    pub bounds: Bounds,
    /// Control points in model space.
    pub points: Patch,
}

impl Deformer {
    /// Determinant of the resting transform. Zero cannot be inverted.
    pub(crate) fn determinant(&self) -> f64 {
        self.rest.a * self.rest.d - self.rest.b * self.rest.c
    }

    /// Moves a model space point. The determinant must not be zero.
    #[inline]
    pub(crate) fn warp(&self, world: [f64; 2], determinant: f64) -> [f64; 2] {
        let rest = &self.rest;
        let (dx, dy) = (world[0] - rest.tx, world[1] - rest.ty);
        let x = (rest.d * dx - rest.c * dy) / determinant;
        let y = (rest.a * dy - rest.b * dx) / determinant;
        let u = (x + self.bounds.origin_x) / self.bounds.width;
        let v = (y + self.bounds.origin_y) / self.bounds.height;
        evaluate_patch(&self.points, u, v)
    }
}

/// One sprite. Its vertices are not stored: a vertex shader (or
/// [`FramePlan::tessellate`]) computes them from the grid position.
///
/// For grid position `uv`: bend by `patch` if present, map through `bounds`
/// and `transform`, apply every deformer in `chain` in order, add `offset`,
/// then map through [`FramePlan::viewport`].
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    /// Index into [`FramePlan::atlases`].
    pub atlas: u32,
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
    pub grid: MeshGrid,
    pub transform: Affine,
    pub bounds: Bounds,
    /// Control points in uv space.
    pub patch: Option<Box<Patch>>,
    /// Indices into [`FramePlan::deformers`], nearest parent first.
    pub chain: Vec<u32>,
    pub offset: [f64; 2],
    pub blend_mode: u32,
    pub gain: [f64; 4],
    pub grayscale: f64,
    pub opacity: f64,
    /// A pixel is drawn only where every clip lets it through.
    pub clips: Vec<Clip>,
    pub spatial_passes: Vec<SpatialPass>,
    /// Packed RGBA (R in the top byte) for top left, top right, bottom left
    /// and bottom right. Replaces a uniform colour, see [`corner_color`].
    pub corner_colors: Option<[u32; 4]>,
}

impl Mesh {
    fn invisible(&self) -> bool {
        self.opacity * self.gain[3] <= 0.0
    }
}

/// Limits a mesh to the area a mask covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clip {
    pub mask: u32,
    /// Draw where the mask does not cover instead.
    pub outside: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    ClearMask { mask: u32 },
    DrawMask { mask: u32, mesh: u32 },
    EndMask { mask: u32 },
    DrawColor { mesh: u32 },
}

/// The draw list of one frame.
///
/// It owns or shares everything it refers to, so it can be built on one thread
/// and drawn on another while the player already works on the next frame.
#[derive(Clone, Debug)]
pub struct FramePlan {
    pub model: Arc<Model>,
    pub width: u32,
    pub height: u32,
    pub mask_count: u32,
    pub smoothing: bool,
    pub clear: [u8; 4],
    /// Model space to canvas pixels.
    pub viewport: Affine,
    pub deformers: Vec<Deformer>,
    pub atlases: Vec<Arc<Texture>>,
    pub meshes: Vec<Mesh>,
    pub ops: Vec<Op>,
}

impl FramePlan {
    /// The draw list of `pose` without a player, for hosts which decide the
    /// canvas later than the pose (see [`Player::display_pose`]).
    ///
    /// [`Player::display_pose`]: crate::Player::display_pose
    pub fn build(model: &Arc<Model>, pose: &Pose, width: u32, height: u32) -> Result<Self> {
        crate::scene::prepare_frame(model, pose, width, height)
    }

    /// The meshes drawn in colour, in order.
    pub fn colored(&self) -> impl Iterator<Item = &Mesh> {
        self.ops.iter().filter_map(|op| match *op {
            Op::DrawColor { mesh } => self.meshes.get(mesh as usize),
            _ => None,
        })
    }

    /// Whether nothing can show: every mesh is transparent or clipped by a
    /// mask nothing is drawn into.
    pub fn is_blank(&self) -> bool {
        let mut filled = vec![false; self.mask_count as usize];
        for op in &self.ops {
            if let Op::DrawMask { mask, .. } = *op {
                filled[mask as usize] = true;
            }
        }
        self.colored().all(|mesh| {
            mesh.invisible()
                || mesh
                    .clips
                    .iter()
                    .any(|c| !c.outside && !filled[c.mask as usize])
        })
    }

    /// The canvas pixels the picture covers (left, top, right, bottom), a
    /// little generous: only a few points of each mesh are evaluated. `None`
    /// when nothing is drawn.
    pub fn content_bounds(&self) -> Option<[f64; 4]> {
        const STEPS: u32 = 4;
        let far = f64::INFINITY;
        let mut all = [far, far, -far, -far];
        let mut grow = |b: [f64; 4]| {
            all = [
                all[0].min(b[0]),
                all[1].min(b[1]),
                all[2].max(b[2]),
                all[3].max(b[3]),
            ];
        };
        for mesh in self.colored().filter(|m| !m.invisible()) {
            let coarse = MeshGrid {
                x: mesh.grid.x.min(STEPS),
                y: mesh.grid.y.min(STEPS),
            };
            let mut b = [far, far, -far, -far];
            for v in self.points(mesh, coarse) {
                b = [b[0].min(v.x), b[1].min(v.y), b[2].max(v.x), b[3].max(v.y)];
            }
            // Between two points a curve can bulge out a bit further.
            let (x, y) = ((b[2] - b[0]) / 16.0 + 1.0, (b[3] - b[1]) / 16.0 + 1.0);
            grow([b[0] - x, b[1] - y, b[2] + x, b[3] + y]);
            for p in &mesh.spatial_passes {
                grow([p.left, p.top, p.right, p.bottom].map(f64::from));
            }
        }
        (all[0] <= all[2] && all[1] <= all[3] && all.iter().all(|v| v.is_finite())).then_some(all)
    }

    /// Keeps the `width` by `height` rectangle of the canvas at (`left`,
    /// `top`), so that a renderer needs a target of that size only. Filters
    /// keep their place on the whole canvas as long as the rectangle holds
    /// [`FramePlan::content_bounds`].
    pub fn crop(&mut self, left: u32, top: u32, width: u32, height: u32) {
        self.viewport.tx -= f64::from(left);
        self.viewport.ty -= f64::from(top);
        self.width = width;
        self.height = height;
        for p in self.meshes.iter_mut().flat_map(|m| &mut m.spatial_passes) {
            p.left = p.left.saturating_sub(left).min(width);
            p.right = p.right.saturating_sub(left).min(width);
            p.top = p.top.saturating_sub(top).min(height);
            p.bottom = p.bottom.saturating_sub(top).min(height);
        }
    }

    /// Multiplies the colour of every mesh, not its alpha, before it blends.
    pub fn tint(&mut self, factor: f64) {
        for mesh in &mut self.meshes {
            mesh.gain[..3].iter_mut().for_each(|g| *g *= factor);
        }
    }

    /// The vertices of one of this plan's meshes in canvas pixels, row by row
    /// with `grid.x + 1` points per row. Each cell joins top right and bottom
    /// left.
    pub fn tessellate(&self, mesh: &Mesh) -> Vec<GpuVertex> {
        self.points(mesh, mesh.grid)
    }

    fn points(&self, mesh: &Mesh, grid: MeshGrid) -> Vec<GpuVertex> {
        let chain: Vec<(&Deformer, f64)> = mesh
            .chain
            .iter()
            .filter_map(|&i| self.deformers.get(i as usize))
            .map(|d| (d, d.determinant()))
            .collect();
        let mut vertices = Vec::with_capacity(grid.point_count());
        let bounds = &mesh.bounds;
        for j in 0..=grid.y {
            let v = f64::from(j) / f64::from(grid.y);
            for i in 0..=grid.x {
                let u = f64::from(i) / f64::from(grid.x);
                let uv = match &mesh.patch {
                    Some(patch) => evaluate_patch(patch, u, v),
                    None => [u, v],
                };
                let mut point = mesh.transform.point(
                    uv[0] * bounds.width - bounds.origin_x,
                    uv[1] * bounds.height - bounds.origin_y,
                );
                for &(deformer, determinant) in &chain {
                    point = deformer.warp(point, determinant);
                }
                let [x, y] = self
                    .viewport
                    .point(point[0] + mesh.offset[0], point[1] + mesh.offset[1]);
                vertices.push(GpuVertex { x, y, u, v });
            }
        }
        vertices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corner_colours_interpolate_in_eight_bits() {
        let grid = MeshGrid { x: 2, y: 2 };
        let corners = [0x0000_00ff, 0xff00_00ff, 0x00ff_00ff, 0xffff_00ff];
        assert_eq!(corner_color(&corners, grid, 0, 0), [0, 0, 0, 255]);
        assert_eq!(corner_color(&corners, grid, 2, 2), [255, 255, 0, 255]);
        assert_eq!(corner_color(&corners, grid, 1, 1), [127, 127, 0, 255]);
    }

    #[test]
    fn flat_patch_deformer_is_the_identity() {
        let third = |i: usize| [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0][i] * 10.0;
        let deformer = Deformer {
            rest: Affine {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                tx: 0.0,
                ty: 0.0,
            },
            bounds: Bounds {
                width: 10.0,
                height: 10.0,
                origin_x: 0.0,
                origin_y: 0.0,
            },
            points: std::array::from_fn(|i| [third(i % 4), third(i / 4)]),
        };
        let moved = deformer.warp([2.5, 7.5], deformer.determinant());
        assert!((moved[0] - 2.5).abs() < 1e-12 && (moved[1] - 7.5).abs() < 1e-12);
    }
}
