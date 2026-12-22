// SPDX-License-Identifier: GPL-3.0-or-later
//! Bezier patches of layers: parent chains, child synchronization and grids.

use super::curve::bezier_weights;
use super::sample::number;
use super::transform::{LayerPose, Transform};
use crate::error::{Error, Result};
use crate::plan::{Bounds, Deformer, MeshGrid, Patch, MAX_MESH_DIVISIONS};
use crate::value::Value;

/// One step of a vertex chain: a bent parent, or a rigid boundary.
pub(super) struct Link {
    /// `None` for a boundary that bends nothing.
    pub bend: Option<Deformer>,
    pub parent: Option<u32>,
    pub mesh_division: u32,
    pub rigid_to_parent: bool,
}

/// Links of the current frame. A link only refers to earlier ones.
#[derive(Default)]
pub(super) struct Links(pub Vec<Link>);

impl Links {
    pub fn push(&mut self, link: Link) -> u32 {
        self.0.push(link);
        (self.0.len() - 1) as u32
    }

    pub fn warp(&self, index: u32, point: [f64; 2]) -> Result<[f64; 2]> {
        let Some(bend) = &self.0[index as usize].bend else {
            return Ok(point);
        };
        let determinant = bend.determinant();
        if determinant == 0.0 {
            return Err(Error::unsupported("singular E-mote parent mesh transform"));
        }
        Ok(bend.warp(point, determinant))
    }

    pub fn warp_anchor(&self, mut point: [f64; 2], mut link: Option<u32>) -> Result<[f64; 2]> {
        while let Some(i) = link {
            point = self.warp(i, point)?;
            link = self.0[i as usize].parent;
        }
        Ok(point)
    }

    pub fn nearest_bend(&self, mut link: Option<u32>) -> Option<&Link> {
        while let Some(i) = link {
            let found = &self.0[i as usize];
            if found.bend.is_some() {
                return Some(found);
            }
            link = found.parent;
        }
        None
    }
}

/// A layer's mesh state, visible to its descendants while they are walked.
pub(super) struct LayerMesh<'p> {
    pub direct_parent: Option<&'p LayerMesh<'p>>,
    pub inherited: Option<u32>,
    pub link: Option<u32>,
    /// Control points in uv space, before parents are combined.
    pub normalized: Option<Patch>,
    pub combine: bool,
    pub rigid_to_parent: bool,
}

impl LayerMesh<'_> {
    pub fn child_chain(&self) -> Option<u32> {
        self.link.or(self.inherited)
    }
}

/// Adds the meshes of direct parents to `patch`. A combined parent leaves the
/// vertex chain. A parent's own `meshCombine` decides whether the scan goes on.
pub(super) fn combine_parent_meshes(
    layer: &mut LayerMesh,
    links: &Links,
    patch: &mut Patch,
) -> Result<()> {
    const IDENTITY: [f32; 4] = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    let mut next = layer.direct_parent;
    while let Some(parent) = next {
        if let Some(normalized) = &parent.normalized {
            if layer.inherited == parent.link {
                layer.inherited = layer.inherited.and_then(|i| links.0[i as usize].parent);
            }
            for (i, (point, raw)) in patch.iter_mut().zip(normalized).enumerate() {
                point[0] = f64::from((raw[0] as f32 + point[0] as f32) - IDENTITY[i % 4]);
                point[1] = f64::from((raw[1] as f32 + point[1] as f32) - IDENTITY[i / 4]);
                if !point[0].is_finite() || !point[1].is_finite() {
                    return Err(Error::invalid("E-mote combined parent mesh is not finite"));
                }
            }
        }
        if !parent.combine {
            break;
        }
        next = parent.direct_parent;
    }
    Ok(())
}

pub(super) fn mesh_division(layer: &Value) -> Result<u32> {
    let value = number(layer.find("meshDivision"), 8.0)?;
    Ok(value.clamp(0.0, f64::from(u32::MAX)) as u32)
}

/// Cells per axis. A sprite under a bent parent takes its share of the
/// parent's divisions, by the size of their rectangles.
pub(super) fn sprite_grid(
    width: u32,
    height: u32,
    nominal: u32,
    ratio: f32,
    owner: Option<&Link>,
) -> Result<MeshGrid> {
    let owner = owner.and_then(|link| Some((link.mesh_division, link.bend.as_ref()?.bounds)));
    let density = owner.map_or(nominal, |(division, _)| division) as f32 * ratio;
    let mut total = if density >= 4294967296.0 {
        u32::MAX
    } else if 0.0 < density {
        density as u32
    } else {
        0
    };
    // 32-bit wrapping arithmetic, as the reference does.
    let extent = width.wrapping_add(height);
    let zero = || Error::invalid("E-mote mesh extent is zero");
    if let Some((_, bounds)) = owner {
        let parent_extent = (bounds.width as u32).wrapping_add(bounds.height as u32);
        total = extent
            .wrapping_mul(total)
            .checked_div(parent_extent)
            .ok_or_else(zero)?;
    }
    let x = width
        .wrapping_mul(total)
        .checked_div(extent)
        .ok_or_else(zero)?;
    let y = total.wrapping_sub(x);
    let axis = |raw: u32| raw.clamp(1, MAX_MESH_DIVISIONS - 1) + 1;
    Ok(MeshGrid {
        x: axis(x),
        y: axis(y),
    })
}

/// A parent patch that moves its children's positions.
#[derive(Clone, Copy)]
pub(super) struct MeshSync {
    pub patch: Patch,
    pub bounds: Bounds,
    pub mask: u32,
}

fn sample_sync_patch(patch: &Patch, u: f32, v: f32) -> [f32; 2] {
    let (horizontal, vertical) = (bezier_weights(u), bezier_weights(v));
    let mut columns = [[0.0f32; 2]; 4];
    for (col, sum) in columns.iter_mut().enumerate() {
        for (row, weight) in vertical.iter().enumerate() {
            let control = patch[row * 4 + col];
            sum[0] += (control[0] as f32 * horizontal[col]) * weight;
            sum[1] += (control[1] as f32 * horizontal[col]) * weight;
        }
    }
    let total = |i: usize| (columns[0][i] + columns[1][i]) + (columns[2][i] + columns[3][i]);
    [total(0), total(1)]
}

impl MeshSync {
    /// Bends a child's local pose by the parent's patch. The result stays in
    /// parent-local coordinates.
    pub fn apply(&self, parent: &Transform, inheritance: u32, child: &mut LayerPose) -> Result<()> {
        let width = self.bounds.width as f32;
        let height = self.bounds.height as f32;
        let ox = self.bounds.origin_x as f32;
        let oy = self.bounds.origin_y as f32;
        let axis = if parent.xz { 2 } else { 1 };
        let u = (child.position[0] as f32 + ox) / width;
        let v = (child.position[axis] as f32 + oy) / height;
        let [x, y] = sample_sync_patch(&self.patch, u, v);
        child.position[0] = f64::from(x * width - ox);
        child.position[axis] = f64::from(y * height - oy);

        let rotate = self.mask & 2 != 0 && inheritance & (1 << 4) != 0;
        let scale_axes = if self.mask & 4 != 0 {
            inheritance & 0x60
        } else {
            0
        };
        if rotate || scale_axes != 0 {
            const STEP: f32 = 0.0001;
            let left = sample_sync_patch(&self.patch, u - STEP, v);
            let right = sample_sync_patch(&self.patch, u + STEP, v);
            let below = sample_sync_patch(&self.patch, u, v - STEP);
            let above = sample_sync_patch(&self.patch, u, v + STEP);
            let (dx, dy) = (right[0] - left[0], right[1] - left[1]);
            if rotate {
                let tangent = dy.atan2(dx) + (below[0] - above[0]).atan2(above[1] - below[1]);
                let degrees = f64::from((tangent * 0.5) * 360.0) / std::f64::consts::TAU;
                child.angle = f64::from((child.angle + degrees) as f32);
            }
            if scale_axes != 0 {
                let area = |s: [f32; 2]| (dx * (s[1] - left[1]) - dy * (s[0] - left[0])).abs();
                let scale = (area(below) + area(above)).sqrt() / (2.0 * STEP);
                if scale_axes & (1 << 5) != 0 {
                    child.scale_x = f64::from(child.scale_x as f32 * scale);
                }
                if scale_axes & (1 << 6) != 0 {
                    child.scale_y = f64::from(child.scale_y as f32 * scale);
                }
            }
        }
        let results = [
            child.position[0],
            child.position[axis],
            child.angle,
            child.scale_x,
            child.scale_y,
        ];
        if results.iter().any(|v| !v.is_finite()) {
            return Err(Error::unsupported(
                "non-finite E-mote XZ mesh synchronization",
            ));
        }
        Ok(())
    }
}
