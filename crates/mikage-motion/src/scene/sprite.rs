// SPDX-License-Identifier: GPL-3.0-or-later
//! One layer's mesh: its patch, its deformer and its draw.

use super::mesh::{combine_parent_meshes, mesh_division, sprite_grid, LayerMesh, Link, MeshSync};
use super::sample::{bits_field, component, find_icon, number, Keys};
use super::transform::Transform;
use super::{Draw, Scene, Sprite};
use crate::blend::{make_blend_style, modulate_frame_color};
use crate::error::{Error, Result};
use crate::mesh_combinator::combined_patch;
use crate::model::Model;
use crate::plan::{Bounds, Deformer, MeshGrid, Patch};
use crate::spatial::spatial_mode;
use crate::value::Value;

impl<'m> Scene<'m, '_> {
    /// Builds a layer's mesh for its descendants, and its draw if it shows.
    pub(super) fn sprite(
        &mut self,
        sprite: Sprite<'m, '_>,
        t: &mut Transform,
        mesh_layer: &mut LayerMesh,
        mesh_type: f64,
    ) -> Result<()> {
        let Sprite {
            archive,
            layer,
            keys,
            tint,
            src,
            icon,
            shape_only,
        } = sprite;
        let pose = self.pose;
        let flags = bits_field(layer, "meshSyncChildMask", 0);
        let child_sync = mesh_type == 1.0 && flags & 1 != 0;
        let xy_sync = !t.xz && mesh_type == 1.0 && flags & 8 != 0;
        if self.points.is_some() && !xy_sync && !child_sync {
            return Ok(());
        }
        if t.xz_ancestry && mesh_type != 0.0 && mesh_type != 1.0 {
            return Err(Error::unsupported("unsupported E-mote XZ mesh chain mode"));
        }
        let owns_mesh =
            mesh_type == 1.0 && layer.find("meshCombinator").is_some_and(|c| !c.is_null());
        // A combinator replaces the frame-authored patch, also when it is
        // neutral and leaves the layer without one.
        let patch = if owns_mesh {
            combined_patch(archive, layer, &pose.variables)?
                .map(|p| std::array::from_fn(|i| [f64::from(p[2 * i]), f64::from(p[2 * i + 1])]))
        } else {
            self.frame_patch(archive, keys)?
        };
        let has_patch = patch.is_some();
        let mut patch: Patch = patch.unwrap_or_default();
        let mut bounds = Bounds {
            width: 0.0,
            height: 0.0,
            origin_x: 0.0,
            origin_y: 0.0,
        };
        let mut slice = None;
        if src != "blank" {
            let (atlas, icon) = find_icon(self.model, archive, src, icon)?
                .ok_or_else(|| Error::invalid("missing E-mote atlas icon"))?;
            let texture = &atlas.texture;
            if icon.width == 0
                || icon.height == 0
                || icon.width > texture.width
                || icon.height > texture.height
                || icon.left > texture.width - icon.width
                || icon.top > texture.height - icon.height
            {
                return Err(Error::invalid("E-mote icon outside atlas"));
            }
            bounds = Bounds {
                width: f64::from(icon.width),
                height: f64::from(icon.height),
                origin_x: icon.origin_x,
                origin_y: icon.origin_y,
            };
            slice = Some((atlas, icon));
        } else if has_patch {
            bounds = blank_bounds(icon)?;
        }
        bounds.origin_x += number(keys.a.get(1, "ox"), 0.0)?;
        bounds.origin_y += number(keys.a.get(1, "oy"), 0.0)?;
        if has_patch && child_sync {
            self.syncs.push(MeshSync {
                patch,
                bounds,
                mask: flags,
            });
            t.sync = Some((self.syncs.len() - 1) as u32);
        }
        // The points of this layer stay available to a direct descendant's
        // combination. The drawable patch is built separately.
        if has_patch && xy_sync && t.opacity > 0.0 {
            mesh_layer.normalized = Some(patch);
            if mesh_layer.combine {
                combine_parent_meshes(mesh_layer, &self.links, &mut patch)?;
            }
            let points = patch.map(|[u, v]| {
                t.affine.point(
                    u * bounds.width - bounds.origin_x,
                    v * bounds.height - bounds.origin_y,
                )
            });
            mesh_layer.link = Some(self.links.push(Link {
                bend: Some(Deformer {
                    rest: t.affine,
                    bounds,
                    points,
                }),
                parent: mesh_layer.inherited,
                mesh_division: mesh_division(layer)?,
                rigid_to_parent: mesh_layer.rigid_to_parent,
            }));
        }

        let Some((atlas, slice)) = slice else {
            return Ok(());
        };
        if self.points.is_some() || (t.opacity <= 0.0 && !shape_only) {
            return Ok(());
        }
        let bent = mesh_type == 1.0 && has_patch;
        let (rigid_tail, rigid_offset) = self.rigid_part(mesh_layer, t)?;
        let mode = number(keys.a.get(1 << 17, "bm"), 16.0)?;
        if !(0.0..=65535.0).contains(&mode) || mode != mode.trunc() {
            return Err(Error::invalid("invalid E-mote blend mode"));
        }
        let mode = mode as u32;
        let (color, mut corner_colors) = keys.color(&mut self.curves, &archive.easing, mode)?;
        let mut blend = make_blend_style(mode, color, &tint, t.opacity)?;
        if let Some(corners) = &mut corner_colors {
            *corners = corners.map(|c| modulate_frame_color(c, &tint));
            let rgb = if mode & 16 != 0 { 2.0 } else { 1.0 };
            blend.gain = [rgb, rgb, rgb, 1.0];
        }
        let blend_parameter = if spatial_mode(blend.mode) {
            number(keys.a.get(1 << 30, "bp"), 0.0)? as f32
        } else {
            0.0
        };
        blend.grayscale = f64::from((pose.grayscale.clamp(0.0, 1.0) * 255.0) as u32) / 255.0;
        let grid_owner = self.links.nearest_bend(mesh_layer.inherited);
        let mut grid = MeshGrid { x: 1, y: 1 };
        if bent || grid_owner.is_some() {
            grid = sprite_grid(
                slice.width,
                slice.height,
                mesh_division(layer)?,
                pose.mesh_ratio,
                if mesh_type != 0.0 { None } else { grid_owner },
            )?;
        }
        if self.draws.len() >= 4096 {
            return Err(Error::limit("E-mote drawable layer budget exceeded"));
        }
        self.draws.push(Draw {
            atlas,
            icon: slice,
            transform: *t,
            bounds,
            priority: self.draws.len(),
            patch: bent.then(|| Box::new(patch)),
            grid,
            // Masks inside masks don't add up for a mere shape.
            clips: if shape_only {
                Vec::new()
            } else {
                self.clips.clone()
            },
            shape_only,
            parent: mesh_layer.inherited,
            rigid_tail,
            rigid_offset,
            blend,
            corner_colors,
            blend_parameter,
        });
        Ok(())
    }

    /// Where a draw's vertex chain stops bending it, and the translation that
    /// the rest of the chain gives its anchor.
    fn rigid_part(&self, layer: &LayerMesh, t: &Transform) -> Result<(Option<u32>, [f64; 2])> {
        let Some(parent) = layer.inherited else {
            return Ok((None, [0.0; 2]));
        };
        let link = |i: u32| &self.links.0[i as usize];
        let mut boundary = Some(parent);
        if !layer.rigid_to_parent {
            while boundary.is_some_and(|i| !link(i).rigid_to_parent) {
                boundary = boundary.and_then(|i| link(i).parent);
            }
            boundary = boundary.and_then(|i| link(i).parent);
        }
        if boundary.is_none() {
            return Ok((None, [0.0; 2]));
        }
        let mut anchor = [t.affine.tx, t.affine.ty];
        let mut next = Some(parent);
        while next != boundary {
            let Some(i) = next else { break };
            anchor = self.links.warp(i, anchor)?;
            next = link(i).parent;
        }
        let target = self.links.warp_anchor(anchor, boundary)?;
        Ok((boundary, [target[0] - anchor[0], target[1] - anchor[1]]))
    }

    /// The patch authored in the layer's key frames.
    fn frame_patch(&mut self, archive: &Model, keys: &Keys) -> Result<Option<Patch>> {
        let first = bezier(keys.a_content)?;
        let next = if keys.held() {
            first
        } else {
            bezier(keys.b_content)?
        };
        if first.is_none() && next.is_none() {
            return Ok(None);
        }
        let easing = match keys.a_content.find("mesh") {
            Some(mesh) if !keys.held() => mesh.find("cc"),
            _ => None,
        };
        let weight = self
            .curves
            .weight(&archive.easing, easing, keys.fraction as f32)?;
        let mix = |a: f64, b: f64| {
            let left = a as f32;
            f64::from(if weight.abs() < f32::EPSILON {
                left
            } else {
                left * (1.0 - weight) + b as f32 * weight
            })
        };
        let mut patch = Patch::default();
        for (i, point) in patch.iter_mut().enumerate() {
            for (axis, flat) in [(i % 4) as f64 / 3.0, (i / 4) as f64 / 3.0]
                .into_iter()
                .enumerate()
            {
                let a = component(first, 2 * i + axis, flat)?;
                let b = component(next, 2 * i + axis, flat)?;
                point[axis] = mix(a, b);
            }
        }
        Ok(Some(patch))
    }
}

fn bezier(content: &Value) -> Result<Option<&Value>> {
    let Some(mesh) = content.find("mesh").filter(|m| !m.is_null()) else {
        return Ok(None);
    };
    let Some(points) = mesh.find("bp").filter(|b| !b.is_null()) else {
        return Ok(None);
    };
    if points.as_array().is_none_or(|a| a.len() != 32) {
        return Err(Error::unsupported(
            "E-mote Bezier patch requires 16 control points",
        ));
    }
    Ok(Some(points))
}

/// A blank icon gives its local rectangle as `width:height:originX:originY`.
fn blank_bounds(descriptor: &str) -> Result<Bounds> {
    let mut values = [0i32; 4];
    let mut fields = descriptor.split(':');
    for value in &mut values {
        let field = fields
            .next()
            .filter(|f| !f.is_empty())
            .ok_or_else(|| Error::invalid("invalid E-mote blank icon dimensions"))?;
        *value = field
            .parse()
            .ok()
            .filter(|_| !field.starts_with('+'))
            .ok_or_else(|| Error::invalid("invalid E-mote blank icon coordinate"))?;
    }
    if fields.next().is_some() {
        return Err(Error::invalid("invalid E-mote blank icon dimensions"));
    }
    let [width, height, origin_x, origin_y] = values.map(f64::from);
    if width <= 0.0 || height <= 0.0 {
        return Err(Error::invalid("E-mote blank mesh has empty bounds"));
    }
    Ok(Bounds {
        width,
        height,
        origin_x,
        origin_y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_descriptor_is_four_integers() {
        let bounds = blank_bounds("32:16:-4:8").unwrap();
        assert_eq!(
            (
                bounds.width,
                bounds.height,
                bounds.origin_x,
                bounds.origin_y
            ),
            (32.0, 16.0, -4.0, 8.0)
        );
        for bad in ["32:16:4", "32:16:4:8:", "0:16:0:0", "+32:16:0:0", "32::0:0"] {
            assert!(blank_bounds(bad).is_err(), "{bad}");
        }
    }
}
