// SPDX-License-Identifier: GPL-3.0-or-later
//! Turns the walked scene into a frame plan.

use std::sync::Arc;

use super::mesh::Links;
use super::sample::bool_field;
use super::{Draw, Scene};
use crate::error::{Error, Result};
use crate::model::{Atlas, Model};
use crate::plan::{Affine, Bounds, Deformer, FramePlan, Mesh, Op};
use crate::pose::Pose;
use crate::spatial::{prepare_spatial_passes, spatial_mode, MAX_SPATIAL_PASSES};

fn canvas_transform(model: &Model, pose: &Pose, width: u32, height: u32) -> Result<Affine> {
    // Products in binary32.
    let a = f64::from(pose.scale * pose.rot.cos());
    let b = f64::from(pose.scale * pose.rot.sin());
    let mirror = bool_field(model.metadata.find("mirror"))?;
    Ok(Affine {
        a: if mirror { -a } else { a },
        b: if mirror { -b } else { b },
        c: -b,
        d: a,
        tx: f64::from(width) * 0.5 + f64::from(pose.x) - model.screen.origin_x,
        ty: f64::from(height) * 0.5 + f64::from(pose.y) - model.screen.origin_y,
    })
}

/// Mask passes, each after the masks its members are clipped by.
struct Masks<'a, 'm> {
    draws: &'a [Draw<'m>],
    members: &'a [Vec<usize>],
    state: Vec<u8>,
    ops: Vec<Op>,
}

impl Masks<'_, '_> {
    fn prepare(&mut self, id: usize) -> Result<()> {
        match self.state[id] {
            1 => return Err(Error::invalid("cyclic E-mote stencil dependency")),
            2 => return Ok(()),
            _ => self.state[id] = 1,
        }
        let mask = id as u32;
        self.ops.push(Op::ClearMask { mask });
        let (draws, members) = (self.draws, self.members);
        for &index in &members[id] {
            for &nested in &draws[index].clips {
                self.prepare(nested.mask as usize)?;
            }
            self.ops.push(Op::DrawMask {
                mask,
                mesh: index as u32,
            });
        }
        self.ops.push(Op::EndMask { mask });
        self.state[id] = 2;
        Ok(())
    }
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn affine_finite(a: &Affine) -> bool {
    all_finite(&[a.a, a.b, a.c, a.d, a.tx, a.ty])
}

fn bounds_finite(b: &Bounds) -> bool {
    all_finite(&[b.width, b.height, b.origin_x, b.origin_y])
}

/// The plan's deformers, filled with the ones meshes use.
struct Chains {
    /// Plan index of each link, or `u32::MAX`, and whether its values are finite.
    used: Vec<(u32, bool)>,
    deformers: Vec<Deformer>,
}

impl Chains {
    /// The chain of one draw and whether everything in it is finite.
    fn chain(&mut self, links: &mut Links, draw: &Draw) -> Result<(Vec<u32>, bool)> {
        let mut chain = Vec::new();
        let mut finite = true;
        let mut next = draw.parent;
        while next != draw.rigid_tail {
            let Some(i) = next else { break };
            let link = &mut links.0[i as usize];
            next = link.parent;
            let (slot, ok) = &mut self.used[i as usize];
            if *slot == u32::MAX {
                let Some(bend) = link.bend.take() else {
                    continue;
                };
                let determinant = bend.determinant();
                if determinant == 0.0 {
                    return Err(Error::unsupported("singular E-mote parent mesh transform"));
                }
                *ok = determinant.is_finite()
                    && affine_finite(&bend.rest)
                    && bounds_finite(&bend.bounds)
                    && all_finite(bend.points.as_flattened());
                *slot = self.deformers.len() as u32;
                self.deformers.push(bend);
            }
            finite &= *ok;
            chain.push(*slot);
        }
        Ok((chain, finite))
    }
}

/// Builds the draw list of `pose` on a `width` by `height` canvas.
pub(crate) fn prepare_frame(
    model: &Arc<Model>,
    pose: &Pose,
    width: u32,
    height: u32,
) -> Result<FramePlan> {
    if width == 0 || height == 0 || width > 8192 || height > 8192 {
        return Err(Error::invalid("invalid E-mote GPU model or canvas"));
    }
    let primary = model.primary_archive();
    let numbers = [
        pose.x,
        pose.y,
        pose.scale,
        pose.rot,
        pose.mesh_ratio,
        pose.grayscale,
    ];
    if !all_finite(&[primary.screen.origin_x, primary.screen.origin_y])
        || !numbers.iter().chain(&pose.color).all(|v| v.is_finite())
        || !pose.variables.values().all(|v| v.is_finite())
    {
        return Err(Error::invalid("non-finite E-mote GPU pose"));
    }

    let mut scene = Scene::new(model, pose, None);
    scene.build()?;
    let Scene {
        mut draws,
        masks,
        mut links,
        ..
    } = scene;

    for d in &draws {
        if !all_finite(&[d.transform.z, d.transform.opacity, d.blend.grayscale])
            || !all_finite(&d.blend.gain)
        {
            return Err(Error::invalid("non-finite E-mote GPU material"));
        }
    }

    // Referenced atlases are numbered in archive and then source order.
    let mut sheets: Vec<(*const Atlas, u32)> = draws
        .iter()
        .map(|d| (d.atlas as *const Atlas, u32::MAX))
        .collect();
    sheets.sort_unstable_by_key(|s| s.0);
    sheets.dedup_by_key(|s| s.0);
    let mut atlases = Vec::with_capacity(sheets.len());
    let archives = if model.archives.is_empty() {
        std::slice::from_ref(model)
    } else {
        &model.archives[..]
    };
    for atlas in archives.iter().flat_map(|a| a.sources.values()) {
        let Ok(found) = sheets.binary_search_by_key(&(atlas as *const Atlas), |s| s.0) else {
            continue;
        };
        if sheets[found].1 == u32::MAX {
            check_storage(atlas)?;
            sheets[found].1 = atlases.len() as u32;
            atlases.push(Arc::clone(&atlas.texture));
        }
    }
    if atlases.len() != sheets.len() {
        return Err(Error::invalid(
            "E-mote GPU mesh references an unowned atlas",
        ));
    }

    let viewport = canvas_transform(primary, pose, width, height)?;
    let viewport_finite = affine_finite(&viewport);
    let mut plan = FramePlan {
        model: Arc::clone(model),
        width,
        height,
        mask_count: masks.len() as u32,
        smoothing: pose.smoothing,
        clear: primary.clear_color,
        viewport,
        deformers: Vec::new(),
        atlases,
        meshes: Vec::with_capacity(draws.len()),
        ops: Vec::new(),
    };
    let mut chains = Chains {
        used: vec![(u32::MAX, true); links.0.len()],
        deformers: Vec::new(),
    };
    let non_finite = || Error::invalid("non-finite E-mote GPU vertex");
    let mut pass_count = 0;
    for d in &mut draws {
        let sheet = sheets
            .binary_search_by_key(&(d.atlas as *const Atlas), |s| s.0)
            .map_err(|_| Error::invalid("E-mote GPU mesh references an unowned atlas"))?;
        let (chain, chain_finite) = chains.chain(&mut links, d)?;
        // Vertices are not computed here, so their inputs are checked.
        let finite = viewport_finite
            && chain_finite
            && affine_finite(&d.transform.affine)
            && bounds_finite(&d.bounds)
            && all_finite(&d.rigid_offset)
            && d.patch
                .as_ref()
                .is_none_or(|p| all_finite(p.as_flattened()));
        if !finite {
            return Err(non_finite());
        }
        plan.meshes.push(Mesh {
            atlas: sheets[sheet].1,
            left: d.icon.left,
            top: d.icon.top,
            width: d.icon.width,
            height: d.icon.height,
            grid: d.grid,
            transform: d.transform.affine,
            bounds: d.bounds,
            patch: d.patch.take(),
            chain,
            offset: d.rigid_offset,
            blend_mode: d.blend.mode,
            gain: d.blend.gain,
            grayscale: d.blend.grayscale,
            opacity: if d.shape_only {
                1.0
            } else {
                d.transform.opacity
            },
            clips: d.clips.clone(),
            spatial_passes: Vec::new(),
            corner_colors: d.corner_colors,
        });
        if spatial_mode(d.blend.mode) {
            // Chains refer to the deformers collected so far.
            plan.deformers = std::mem::take(&mut chains.deformers);
            let mesh = &plan.meshes[plan.meshes.len() - 1];
            let vertices = plan.tessellate(mesh);
            chains.deformers = std::mem::take(&mut plan.deformers);
            let far = f32::INFINITY;
            let mut bounds = [far, far, -far, -far];
            for v in vertices {
                if !v.x.is_finite() || !v.y.is_finite() {
                    return Err(non_finite());
                }
                let (x, y) = (v.x as f32, v.y as f32);
                // Comparison order of `std::min` and `std::max`.
                if x < bounds[0] {
                    bounds[0] = x;
                }
                if y < bounds[1] {
                    bounds[1] = y;
                }
                if bounds[2] < x {
                    bounds[2] = x;
                }
                if bounds[3] < y {
                    bounds[3] = y;
                }
            }
            let passes =
                prepare_spatial_passes(d.blend.mode, d.blend_parameter, bounds, width, height)?;
            pass_count += passes.len();
            if pass_count > MAX_SPATIAL_PASSES {
                return Err(Error::limit("E-mote frame exceeds its spatial pass budget"));
            }
            let last = plan.meshes.len() - 1;
            plan.meshes[last].spatial_passes = passes;
        }
    }
    plan.deformers = chains.deformers;

    let mut walk = Masks {
        draws: &draws,
        members: &masks,
        state: vec![0; masks.len()],
        ops: Vec::new(),
    };
    for d in &draws {
        for clip in &d.clips {
            walk.prepare(clip.mask as usize)?;
        }
    }
    let mut ops = walk.ops;

    // Priorities are unique, so an unstable sort keeps one order.
    let mut order: Vec<u32> = (0..draws.len() as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        let (a, b) = (&draws[a as usize], &draws[b as usize]);
        if a.transform.z == b.transform.z {
            a.priority.cmp(&b.priority)
        } else {
            a.transform.z.total_cmp(&b.transform.z)
        }
    });
    let shown = order.into_iter().filter(|&i| !draws[i as usize].shape_only);
    ops.extend(shown.map(|mesh| Op::DrawColor { mesh }));
    plan.ops = ops;
    Ok(plan)
}

fn check_storage(atlas: &Atlas) -> Result<()> {
    let t = &atlas.texture;
    let valid = if t.bc3.is_empty() {
        let (w, h) = t.stored_size();
        let (w, h) = (u64::from(w), u64::from(h));
        w.checked_mul(h).and_then(|p| p.checked_mul(4)) == Some(t.rgba.len() as u64)
    } else {
        let (w, h) = (u64::from(t.width), u64::from(t.height));
        t.rgba.is_empty()
            && t.kind == "DXT5"
            && w.div_ceil(4)
                .checked_mul(h.div_ceil(4))
                .and_then(|p| p.checked_mul(16))
                == Some(t.bc3.len() as u64)
    };
    if valid {
        Ok(())
    } else {
        Err(Error::invalid("PSB model: invalid atlas storage"))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::error::ErrorKind;
    use crate::model::{Icon, Texture};
    use crate::value::Value;

    fn object<const N: usize>(items: [(&str, Value); N]) -> Value {
        Value::Object(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }
    fn text(s: &str) -> Value {
        Value::String(s.to_owned())
    }
    fn layer(content: Value, extra: Vec<(&str, Value)>) -> Value {
        let key = object([("time", Value::Int(0)), ("content", content)]);
        let mut map = BTreeMap::from([("frameList".to_owned(), Value::Array(vec![key]))]);
        map.extend(extra.into_iter().map(|(k, v)| (k.to_owned(), v)));
        Value::Object(map)
    }

    /// A sprite under a blank parent whose patch shifts everything by 2 in x.
    fn model(parent_scale: f64) -> Arc<Model> {
        let bend: Vec<Value> = (0..32)
            .map(|i| {
                let (col, row) = ((i / 2) % 4, i / 8);
                let flat = if i % 2 == 0 { col } else { row };
                Value::Real(f64::from(flat) / 3.0 + if i % 2 == 0 { 0.2 } else { 0.0 })
            })
            .collect();
        // Bit 25 lets the parent's mesh bend the vertices, not only move them.
        let sprite = layer(
            object([("src", text("s")), ("icon", text("i"))]),
            vec![("inheritMask", Value::Int(0x0200_07fc))],
        );
        let parent = layer(
            object([
                ("src", text("blank")),
                ("icon", text("10:10:5:5")),
                ("zx", Value::Real(parent_scale)),
                ("mesh", object([("bp", Value::Array(bend))])),
            ]),
            vec![
                ("meshTransform", Value::Int(1)),
                ("meshSyncChildMask", Value::Int(8)),
                ("children", Value::Array(vec![sprite])),
            ],
        );
        let motion = object([("layer", Value::Array(vec![parent]))]);
        let texture = Texture {
            width: 4,
            height: 4,
            rgba: vec![0; 64],
            ..Texture::default()
        };
        let icon = Icon {
            width: 4,
            height: 4,
            ..Icon::default()
        };
        let atlas = Atlas {
            texture: Arc::new(texture),
            icons: BTreeMap::from([("i".to_owned(), icon)]),
        };
        Arc::new(Model {
            base_chara: "c".to_owned(),
            base_motion: "m".to_owned(),
            object: object([("c", object([("motion", object([("m", motion)]))]))]),
            sources: BTreeMap::from([("s".to_owned(), atlas)]),
            ..Model::default()
        })
    }

    #[test]
    fn sprite_follows_its_bent_parent() {
        let plan = prepare_frame(&model(1.0), &Pose::default(), 100, 100).unwrap();
        assert_eq!((plan.meshes.len(), plan.deformers.len()), (1, 1));
        assert_eq!(plan.meshes[0].chain, [0]);
        assert_eq!(plan.ops, [Op::DrawColor { mesh: 0 }]);
        let first = plan.tessellate(&plan.meshes[0])[0];
        // Frame patches are rounded to binary32.
        assert!((first.x - 52.0).abs() < 1e-5 && (first.y - 50.0).abs() < 1e-5);
    }

    #[test]
    fn singular_deformer_and_bad_canvas_are_rejected() {
        let error = prepare_frame(&model(0.0), &Pose::default(), 100, 100).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let error = prepare_frame(&model(1.0), &Pose::default(), 0, 100).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Invalid);
    }

    /// Two sprites under a stencil of `kind` that names a layer of `opacity`.
    fn masked(kind: i64, opacity: i64) -> FramePlan {
        let sprite = |label: &str, opacity: i64| {
            let content = [
                ("src", text("s")),
                ("icon", text("i")),
                ("opa", Value::Int(opacity)),
            ];
            layer(object(content), vec![("label", text(label))])
        };
        let stencil = layer(
            object([("src", text("blank"))]),
            vec![
                ("type", Value::Int(12)),
                ("stencilType", Value::Int(kind)),
                (
                    "stencilCompositeMaskLayerList",
                    Value::Array(vec![text("frame")]),
                ),
                (
                    "children",
                    Value::Array(vec![sprite("a", 255), sprite("b", 255)]),
                ),
            ],
        );
        let layers = vec![sprite("frame", opacity), stencil, sprite("other", 0)];
        let motion = object([("layer", Value::Array(layers))]);
        let mut model = Model::clone(&model(1.0));
        model.object = object([("c", object([("motion", object([("m", motion)]))]))]);
        prepare_frame(&Arc::new(model), &Pose::default(), 100, 100).unwrap()
    }

    #[test]
    fn a_transparent_mask_layer_still_clips() {
        for (kind, outside) in [(5, false), (6, true)] {
            let plan = masked(kind, 0);
            // The frame is a mask but not in the picture; "other" is neither.
            assert_eq!(plan.meshes.len(), 3);
            assert_eq!(plan.colored().count(), 2);
            assert!(plan.ops.contains(&Op::DrawMask { mask: 0, mesh: 0 }));
            assert_eq!(plan.meshes[0].opacity, 1.0);
            let clip = crate::plan::Clip { mask: 0, outside };
            assert!(plan.colored().all(|m| m.clips == [clip]));
            assert!(!plan.is_blank());
        }
        // An opaque one is drawn as well.
        assert_eq!(masked(5, 255).colored().count(), 3);
    }

    #[test]
    fn clips_by_an_empty_mask_leave_the_plan_blank() {
        let mut plan = prepare_frame(&model(1.0), &Pose::default(), 100, 100).unwrap();
        assert!(!plan.is_blank());
        plan.mask_count = 1;
        plan.meshes[0].clips.push(crate::plan::Clip {
            mask: 0,
            outside: false,
        });
        assert!(plan.is_blank());
        plan.ops.insert(0, Op::DrawMask { mask: 0, mesh: 0 });
        assert!(!plan.is_blank());
    }
}
