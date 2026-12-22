// SPDX-License-Identifier: GPL-3.0-or-later
//! Walks the motion tree of a pose and builds the draw list.

mod curve;
mod frame;
mod mesh;
mod query;
mod sample;
mod sprite;
mod transform;

pub(crate) use query::{
    compile_point_paths, motion_variable_ranges, point_shapes, point_shapes_for, MotionFrameState,
    PointPath, PointShapes,
};

use crate::blend::BlendStyle;
use crate::error::{Error, Result};
use crate::model::{Atlas, Icon, Model};
use crate::plan::{Bounds, Clip, MeshGrid, Patch};
use crate::pose::Pose;
use crate::value::Value;

use curve::Curves;
pub(crate) use frame::prepare_frame;
use mesh::{LayerMesh, Link, Links, MeshSync};
use sample::{
    bits_field, bool_field, find_motion, number, parameter_frame, select_frame, string_field,
    upper_bound_time, Keys,
};
use transform::{LayerPose, Transform};

const NEUTRAL_TINT: [f32; 4] = [128.0, 128.0, 128.0, 255.0];

/// Limits a walk that only collects points.
#[derive(Clone, Copy)]
struct Walk<'a> {
    /// Sorted labels to report, or all of them.
    labels: Option<&'a [String]>,
    path: Option<&'a PointPath>,
}

struct Points<'a> {
    walk: Walk<'a>,
    shapes: PointShapes,
}

struct Draw<'m> {
    atlas: &'m Atlas,
    icon: &'m Icon,
    transform: Transform,
    bounds: Bounds,
    priority: usize,
    /// Set if the sprite itself is bent.
    patch: Option<Box<Patch>>,
    grid: MeshGrid,
    clips: Vec<Clip>,
    /// A fully transparent mask layer: only its shape counts.
    shape_only: bool,
    parent: Option<u32>,
    rigid_tail: Option<u32>,
    rigid_offset: [f64; 2],
    blend: BlendStyle,
    corner_colors: Option<[u32; 4]>,
    blend_parameter: f32,
}

/// What the layers of one motion share.
struct Scope<'m> {
    /// Label and draw range of each layer, for stencil references, and
    /// whether the draw is the layer's own.
    layers: Vec<(&'m str, (usize, usize), bool)>,
    /// The labels stencils of this motion name, sorted, once asked for.
    mask_labels: Option<Vec<&'m str>>,
    references: Vec<(usize, &'m [Value])>,
    tint: [f32; 4],
    reorder: bool,
    ranges: Vec<(usize, usize)>,
}

impl<'m> Scope<'m> {
    /// Whether a stencil of `motion` names the layer `label`.
    fn is_mask(&mut self, motion: &'m Value, label: &str) -> bool {
        let labels = self.mask_labels.get_or_insert_with(|| {
            let mut labels = Vec::new();
            collect_mask_labels(motion.find("layer"), 0, &mut labels);
            labels.sort_unstable();
            labels
        });
        labels.binary_search(&label).is_ok()
    }
}

fn collect_mask_labels<'m>(layers: Option<&'m Value>, depth: u32, out: &mut Vec<&'m str>) {
    // Deeper trees are refused by the walk itself.
    if depth > 96 {
        return;
    }
    for layer in layers.and_then(Value::as_array).into_iter().flatten() {
        let list = layer.find("stencilCompositeMaskLayerList");
        let names = list.and_then(Value::as_array).into_iter().flatten();
        out.extend(names.filter_map(Value::as_str));
        collect_mask_labels(layer.find("children"), depth + 1, out);
    }
}

struct Scene<'m, 'p> {
    model: &'m Model,
    pose: &'p Pose,
    points: Option<Points<'p>>,
    draws: Vec<Draw<'m>>,
    masks: Vec<Vec<usize>>,
    clips: Vec<Clip>,
    links: Links,
    syncs: Vec<MeshSync>,
    curves: Curves,
    visits: u32,
    mask_members: usize,
}

/// A layer being walked, with the motion it belongs to.
#[derive(Clone, Copy)]
struct Context<'m, 'p> {
    archive: &'m Model,
    motion: &'m Value,
    frame: f64,
    parent: Option<&'p LayerMesh<'p>>,
}

impl<'m, 'p> Scene<'m, 'p> {
    fn new(model: &'m Model, pose: &'p Pose, points: Option<Points<'p>>) -> Self {
        Self {
            model,
            pose,
            points,
            draws: Vec::new(),
            masks: Vec::new(),
            clips: Vec::new(),
            links: Links::default(),
            syncs: Vec::new(),
            curves: Curves::default(),
            visits: 0,
            mask_members: 0,
        }
    }

    fn build(&mut self) -> Result<()> {
        let primary = self.model.primary_archive();
        let tint = self.pose.color;
        self.motion(
            None,
            &primary.base_chara,
            &primary.base_motion,
            Transform::default(),
            0.0,
            0,
            None,
            tint,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn motion(
        &mut self,
        owner: Option<&'m Model>,
        chara: &str,
        name: &str,
        t: Transform,
        frame: f64,
        depth: u32,
        parent: Option<&LayerMesh>,
        tint: [f32; 4],
    ) -> Result<()> {
        let Some((archive, motion)) = find_motion(self.model, owner, chara, name) else {
            return Err(Error::invalid(format!(
                "unresolved E-mote child motion: {chara}/{name}"
            )));
        };
        let layers = motion
            .find("layer")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::invalid("missing E-mote motion layers"))?;
        let frame = parameter_frame(motion, motion, self.pose, frame)?;
        let mut scope = Scope {
            layers: Vec::new(),
            mask_labels: None,
            references: Vec::new(),
            tint,
            reorder: false,
            ranges: Vec::new(),
        };
        let first = self.draws.len();
        let mut priority = None;
        if self.points.is_none() {
            if let Some(keys) = motion.find("priority").and_then(Value::as_array) {
                let next = upper_bound_time(keys, frame)?;
                if next != 0 {
                    priority = keys[next - 1].find("content").and_then(Value::as_array);
                }
            }
        }
        if let Some(order) = priority {
            if order.len() > 65536 {
                return Err(Error::limit("E-mote priority list exceeds layer budget"));
            }
            let authored = order
                .iter()
                .enumerate()
                .all(|(i, v)| matches!(v, &Value::Int(n) if n == (order.len() - 1 - i) as i64));
            scope.reorder = !authored;
        }
        let context = Context {
            archive,
            motion,
            frame,
            parent,
        };
        for layer in layers {
            self.layer(layer, context, t, depth, &mut scope)?;
        }
        if let (true, Some(order)) = (scope.reorder, priority) {
            self.reorder(order, &scope.ranges, first)?;
        }
        if !scope.references.is_empty() {
            self.resolve_stencils(&mut scope)?;
        }
        Ok(())
    }

    /// Applies a motion's priority list, which names layers back to front.
    fn reorder(&mut self, order: &[Value], ranges: &[(usize, usize)], first: usize) -> Result<()> {
        if ranges.len() != order.len() {
            return Err(Error::invalid(
                "E-mote priority count differs from layer count",
            ));
        }
        let mut used = vec![false; ranges.len()];
        let mut rank = first;
        for entry in order.iter().rev() {
            let n = match *entry {
                Value::Int(n) => usize::try_from(n).ok(),
                _ => None,
            };
            let n = n
                .filter(|&n| used.get(n) == Some(&false))
                .ok_or_else(|| Error::invalid("invalid E-mote priority layer index"))?;
            used[n] = true;
            let (lo, hi) = ranges[n];
            for draw in &mut self.draws[lo..hi] {
                draw.priority = rank.wrapping_add(draw.priority.wrapping_sub(lo));
            }
            rank += hi - lo;
        }
        Ok(())
    }

    fn resolve_stencils(&mut self, scope: &mut Scope<'m>) -> Result<()> {
        scope.layers.sort_by_key(|&(label, ..)| label);
        for &(mask, labels) in &scope.references {
            let members = &mut self.masks[mask];
            let draws = &self.draws;
            for label in labels {
                let label = label.as_str().unwrap_or("");
                let start = scope.layers.partition_point(|&(l, ..)| l < label);
                for &(l, (lo, hi), own) in &scope.layers[start..] {
                    if l != label {
                        break;
                    }
                    if hi - lo > 65536 - self.mask_members {
                        return Err(Error::limit("E-mote stencil reference budget exceeded"));
                    }
                    self.mask_members += hi - lo;
                    members.extend((lo..hi).filter(|&i| own || !draws[i].shape_only));
                }
            }
            members.sort_unstable();
            members.dedup();
        }
        Ok(())
    }

    fn children(
        &mut self,
        layer: &'m Value,
        context: Context<'m, '_>,
        t: Transform,
        depth: u32,
        scope: &mut Scope<'m>,
    ) -> Result<()> {
        if let Some(children) = layer.find("children").and_then(Value::as_array) {
            for child in children {
                self.layer(child, context, t, depth + 1, scope)?;
            }
        }
        Ok(())
    }

    fn layer(
        &mut self,
        layer: &'m Value,
        context: Context<'m, '_>,
        t: Transform,
        depth: u32,
        scope: &mut Scope<'m>,
    ) -> Result<()> {
        self.visits += 1;
        if depth > 96 || self.visits > 65536 {
            return Err(Error::limit("E-mote motion expansion limit"));
        }
        if let Some(path) = self.points.as_ref().and_then(|p| p.walk.path) {
            if !path.layers.contains(&layer.id()) {
                return Ok(());
            }
        }
        let collecting_points = self.points.is_some();
        let Context {
            archive,
            motion,
            frame,
            parent,
        } = context;
        let layer_index = scope.ranges.len();
        if scope.reorder {
            scope.ranges.push((self.draws.len(), self.draws.len()));
        }
        let pair = select_frame(layer, motion, self.pose, frame, None)?;
        let (Some(a), Some(b)) = (pair.a, pair.b) else {
            return self.children(layer, context, t, depth, scope);
        };
        let coordinate = number(layer.find("coordinate"), 0.0)?;
        if coordinate != 0.0 && coordinate != 1.0 {
            return Err(Error::unsupported(
                "unsupported E-mote layer coordinate mode",
            ));
        }
        let xz = coordinate == 1.0;
        let ancestor = t;
        let inheritance = bits_field(layer, "inheritMask", 0x7fc);
        let keys = Keys::new(a, b, pair.fraction);
        let curves = &mut self.curves;
        let table = &archive.easing;
        let mut local = LayerPose {
            position: keys.position(curves, table, xz)?,
            angle: keys.angle(curves, table)?,
            scale_x: keys.scalar(curves, table, 0x60, "zx", 1.0, 1 << 13, "zcc")?,
            scale_y: keys.scalar(curves, table, 0x60, "zy", 1.0, 1 << 13, "zcc")?,
            slant_x: keys.scalar(curves, table, 0x180, "sx", 0.0, 1 << 14, "scc")?,
            slant_y: keys.scalar(curves, table, 0x180, "sy", 0.0, 1 << 14, "scc")?,
            flip_x: bool_field(keys.a.get(0xc, "fx"))?,
            flip_y: bool_field(keys.a.get(0xc, "fy"))?,
            opacity: keys.opacity()?,
        };
        if let Some(sync) = t.sync {
            self.syncs[sync as usize].apply(&t, inheritance, &mut local)?;
        }
        let mut t = t.child(layer, inheritance, xz, &local)?;
        let kind = number(layer.find("type"), 0.0)?;
        let mesh_type = number(layer.find("meshTransform"), 0.0)?;
        let need_sprite = !collecting_points || mesh_type == 1.0;
        let src = string_field(a, "src");
        let icon = string_field(a, "icon");
        let begin_draw = self.draws.len();
        let inherited = parent.and_then(LayerMesh::child_chain);
        let mut mesh_layer = LayerMesh {
            direct_parent: parent,
            inherited,
            link: None,
            normalized: None,
            combine: bool_field(layer.find("meshCombine"))?,
            rigid_to_parent: inherited.is_some() && inheritance & 0x0200_0000 == 0,
        };
        if let Some(points) = &mut self.points {
            if query::is_point_layer(layer)? {
                let label = string_field(layer, "label");
                let wanted = match points.walk.labels {
                    Some(labels) => query::wanted(labels, label),
                    None => !label.is_empty(),
                };
                if wanted {
                    let at = [t.affine.tx, t.affine.ty];
                    let at = self.links.warp_anchor(at, mesh_layer.inherited)?;
                    if !points.shapes.contains_key(label) {
                        points
                            .shapes
                            .insert(label.to_owned(), [at[0] as f32, at[1] as f32]);
                    }
                }
            }
        }
        let stencil = !collecting_points && kind == 12.0 && t.opacity > 0.0;
        if stencil {
            let refs = layer.find("stencilCompositeMaskLayerList");
            let unsupported = || Error::unsupported("unsupported E-mote stencil operation");
            // Bit 2 selects a list of mask layers. The low bits keep what is
            // inside (1) or outside (2) of them; Serica only has the first.
            let outside = match number(layer.find("stencilType"), 0.0)? {
                5.0 => false,
                6.0 => true,
                _ => return Err(unsupported()),
            };
            if src != "blank" {
                return Err(unsupported());
            }
            let refs = refs.and_then(Value::as_array).ok_or_else(unsupported)?;
            if self.masks.len() >= 128 {
                return Err(Error::limit("E-mote stencil count exceeded"));
            }
            self.clips.push(Clip {
                mask: self.masks.len() as u32,
                outside,
            });
            scope.references.push((self.masks.len(), refs));
            self.masks.push(Vec::new());
        }
        // A mask works by its shape, even when its layer is fully transparent.
        let shape_only = !collecting_points
            && kind == 0.0
            && t.opacity <= 0.0
            && !src.is_empty()
            && src != "blank"
            && scope.is_mask(motion, string_field(layer, "label"));
        let shown = t.opacity > 0.0 || shape_only || collecting_points;
        if need_sprite && (kind == 0.0 || kind == 12.0) && shown {
            let sprite = Sprite {
                archive,
                layer,
                keys: &keys,
                tint: scope.tint,
                src,
                icon,
                shape_only,
            };
            self.sprite(sprite, &mut t, &mut mesh_layer, mesh_type)?;
        }
        if mesh_layer.link.is_none() && mesh_layer.rigid_to_parent {
            mesh_layer.link = Some(self.links.push(Link {
                bend: None,
                parent: mesh_layer.inherited,
                mesh_division: 0,
                rigid_to_parent: true,
            }));
        }
        // The direct parent still owns stencil scope, visibility and the
        // vertex chain. Bit 22 only hides its frame transform from descendants.
        let child_transform = if inheritance & 0x0040_0000 != 0 {
            ancestor
        } else {
            t
        };
        if kind == 3.0 {
            let time = match a.find("motion") {
                Some(child) => number(child.find("timeOffset"), 0.0)?,
                None => 0.0,
            };
            let tint = if inheritance & 0x200 != 0 {
                scope.tint
            } else {
                NEUTRAL_TINT
            };
            self.motion(
                Some(archive),
                src,
                icon,
                child_transform,
                time,
                depth + 1,
                Some(&mesh_layer),
                tint,
            )?;
        } else if ![0.0, 1.0, 2.0, 5.0, 12.0].contains(&kind) {
            return Err(Error::unsupported("unsupported E-mote layer type"));
        }

        // A stencil names a layer's own pixels. A submotion contributes all of
        // its drawables, but the host layer's separately attached children are
        // not part of that source.
        if !collecting_points {
            let range = (begin_draw, self.draws.len());
            scope
                .layers
                .push((string_field(layer, "label"), range, kind == 0.0));
        }
        if scope.reorder {
            scope.ranges[layer_index].1 = self.draws.len();
        }
        let context = Context {
            parent: Some(&mesh_layer),
            ..context
        };
        self.children(layer, context, child_transform, depth, scope)?;
        if stencil {
            self.clips.pop();
        }
        Ok(())
    }
}

/// What one visible layer needs to become a mesh.
struct Sprite<'m, 'a> {
    archive: &'m Model,
    layer: &'m Value,
    keys: &'a Keys<'m>,
    tint: [f32; 4],
    src: &'m str,
    icon: &'m str,
    shape_only: bool,
}

fn walk_points(model: &Model, pose: &Pose, walk: Walk) -> Result<PointShapes> {
    let points = Points {
        walk,
        shapes: PointShapes::new(),
    };
    let mut scene = Scene::new(model, pose, Some(points));
    scene.build()?;
    Ok(scene.points.map(|p| p.shapes).unwrap_or_default())
}
