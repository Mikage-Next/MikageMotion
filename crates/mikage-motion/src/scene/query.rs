// SPDX-License-Identifier: GPL-3.0-or-later
//! Questions about a pose without drawing it: variable ranges, whether a
//! frame changed, and attachment points.

use std::collections::{BTreeMap, HashSet};

use super::sample::{
    bool_field, find_motion, number, parameter_frame, select_frame, string_field, Sample,
};
use super::Walk;
use crate::error::{Error, Result};
use crate::mesh_combinator::mesh_samples_changed;
use crate::model::Model;
use crate::pose::Pose;
use crate::value::Value;

pub(crate) type VariableRanges = BTreeMap<String, [f32; 2]>;
pub(crate) type PointShapes = BTreeMap<String, [f32; 2]>;

enum Visit<'m> {
    Motion(&'m Value),
    Layer(&'m Value, Sample<'m>, f32),
}

/// Walks every layer of the pose, including hidden ones.
struct PoseWalk<'m, 'p, F> {
    model: &'m Model,
    pose: &'p Pose,
    visited: u32,
    visit: F,
}

impl<'m, F: FnMut(Visit<'m>) -> Result<()>> PoseWalk<'m, '_, F> {
    fn motion(
        &mut self,
        found: Option<(&'m Model, &'m Value)>,
        time: f64,
        depth: u32,
    ) -> Result<()> {
        let Some((archive, definition)) = found else {
            return Ok(());
        };
        (self.visit)(Visit::Motion(definition))?;
        let frame = parameter_frame(definition, definition, self.pose, time)?;
        if let Some(layers) = definition.find("layer").and_then(Value::as_array) {
            for node in layers {
                self.layer(archive, definition, node, frame, depth)?;
            }
        }
        Ok(())
    }

    fn layer(
        &mut self,
        archive: &'m Model,
        definition: &'m Value,
        node: &'m Value,
        frame: f64,
        level: u32,
    ) -> Result<()> {
        self.visited += 1;
        if level > 96 || self.visited > 65536 {
            return Err(Error::limit("E-mote motion expansion limit"));
        }
        let mut fraction = 0.0;
        let sample = select_frame(node, definition, self.pose, frame, Some(&mut fraction))?;
        (self.visit)(Visit::Layer(node, sample, fraction))?;
        if let Some(a) = sample.a {
            if number(node.find("type"), 0.0)? == 3.0 {
                let child = a.find("motion");
                let time = match child {
                    Some(child) => number(child.find("timeOffset"), 0.0)?,
                    None => 0.0,
                };
                let found = find_motion(
                    self.model,
                    Some(archive),
                    string_field(a, "src"),
                    string_field(a, "icon"),
                );
                self.motion(found, time, level + 1)?;
            }
        }
        if let Some(children) = node.find("children").and_then(Value::as_array) {
            for nested in children {
                self.layer(archive, definition, nested, frame, level + 1)?;
            }
        }
        Ok(())
    }
}

fn visit_pose_layers<'m>(
    model: &'m Model,
    pose: &Pose,
    visit: impl FnMut(Visit<'m>) -> Result<()>,
) -> Result<()> {
    let primary = model.primary_archive();
    let found = find_motion(model, None, &primary.base_chara, &primary.base_motion);
    PoseWalk {
        model,
        pose,
        visited: 0,
        visit,
    }
    .motion(found, 0.0, 0)
}

/// The range of every variable that the pose's motions and meshes read.
pub(crate) fn motion_variable_ranges(model: &Model, pose: &Pose) -> Result<VariableRanges> {
    let mut ranges = VariableRanges::new();
    let mut add = |record: &Value, key: &str| -> Result<()> {
        let Some(name) = record.find(key).and_then(Value::as_str) else {
            return Ok(());
        };
        let begin = number(record.find("rangeBegin"), 0.0)? as f32;
        let end = number(record.find("rangeEnd"), 0.0)? as f32;
        let name = name.split('\0').next().unwrap_or("");
        let bounds = match ranges.get_mut(name) {
            Some(bounds) => bounds,
            None => ranges
                .entry(name.to_owned())
                .or_insert([f32::MAX, -f32::MAX]),
        };
        let low = if end < begin { end } else { begin };
        let high = if begin < end { end } else { begin };
        if low < bounds[0] {
            bounds[0] = low;
        }
        if bounds[1] < high {
            bounds[1] = high;
        }
        Ok(())
    };
    visit_pose_layers(model, pose, |item| {
        match item {
            Visit::Motion(motion) => {
                if let Some(list) = motion.find("parameter").and_then(Value::as_array) {
                    for parameter in list {
                        add(parameter, "id")?;
                    }
                }
            }
            Visit::Layer(layer, ..) => {
                let Some(mesh) = layer.find("meshCombinator") else {
                    return Ok(());
                };
                if number(layer.find("meshTransform"), 0.0)? == 0.0 {
                    return Ok(());
                }
                if let Some(list) = mesh.find("combinatorList").and_then(Value::as_array) {
                    for binding in list.iter().filter_map(|op| op.find("variable")) {
                        add(binding, "key")?;
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(ranges)
}

#[derive(Clone, Copy)]
struct LayerSample {
    layer: usize,
    first: Option<usize>,
    next: Option<usize>,
    fraction: f32,
}

/// Tells whether a pose changes the picture. Stored across evaluations so that
/// small shifts are measured against the last applied fraction. All
/// evaluations must use the same model.
#[derive(Clone, Default)]
pub(crate) struct MotionFrameState {
    samples: Vec<LayerSample>,
    next_samples: Vec<LayerSample>,
    ground_correction: bool,
    modified: bool,
}

impl MotionFrameState {
    pub(crate) fn evaluate(
        &mut self,
        model: &Model,
        pose: &Pose,
        previous: Option<&Pose>,
        force: bool,
    ) -> Result<()> {
        let same_variables = previous.is_some_and(|p| p.variables == pose.variables);
        let force = force
            || previous.is_none_or(|p| {
                p.x != pose.x
                    || p.y != pose.y
                    || p.scale != pose.scale
                    || p.rot != pose.rot
                    || p.mesh_ratio != pose.mesh_ratio
                    || p.grayscale != pose.grayscale
                    || p.color != pose.color
            });
        if same_variables && !force {
            self.modified = self.ground_correction;
            return Ok(());
        }
        let Self {
            samples,
            next_samples,
            ..
        } = self;
        next_samples.clear();
        let mut modified = false;
        let mut ground = false;
        visit_pose_layers(model, pose, |item| {
            let Visit::Layer(layer, sample, mut fraction) = item else {
                return Ok(());
            };
            let old = samples
                .get(next_samples.len())
                .filter(|s| s.layer == layer.id());
            let corrected = sample.a.is_some() && bool_field(layer.find("groundCorrection"))?;
            ground = ground || corrected;
            let mesh_changed = match previous {
                Some(previous)
                    if !same_variables && number(layer.find("meshTransform"), 0.0)? == 1.0 =>
                {
                    mesh_samples_changed(layer, &previous.variables, &pose.variables)?
                }
                _ => false,
            };
            let first = sample.a.map(Value::id);
            let next = sample.b.map(Value::id);
            let selection_changed = old.is_none_or(|o| o.first != first || o.next != next);
            let rebuild = force || corrected || mesh_changed || selection_changed;
            let fraction_changed =
                old.is_some_and(|o| (o.fraction - fraction).abs() >= f32::EPSILON);
            modified = modified
                || mesh_changed
                || (sample.a.is_some() && (rebuild || fraction_changed))
                || (sample.a.is_none() && old.is_some_and(|o| o.first.is_some()));
            // A near-zero fraction is updated even when the frame is reused.
            // An interpolated one keeps the last applied value.
            if let Some(old) = old {
                if fraction >= f32::EPSILON && !rebuild && !fraction_changed {
                    fraction = old.fraction;
                }
            }
            next_samples.push(LayerSample {
                layer: layer.id(),
                first,
                next,
                fraction,
            });
            Ok(())
        })?;
        self.ground_correction = ground;
        self.modified = modified || self.next_samples.len() < self.samples.len();
        std::mem::swap(&mut self.samples, &mut self.next_samples);
        Ok(())
    }

    pub(crate) fn modified(&self) -> bool {
        self.modified
    }
}

/// The layers that can lead to a set of point labels. Compile once per model
/// and label set, so that the walk can skip other branches.
#[derive(Clone, Default)]
pub(crate) struct PointPath {
    pub(super) layers: HashSet<usize>,
}

struct PathCompiler<'m, 'l> {
    model: &'m Model,
    labels: &'l [String],
    path: PointPath,
    ancestors: Vec<usize>,
    active: HashSet<usize>,
    /// Bounds shared motions that expand exponentially.
    budget: u32,
}

/// True for a layer that reports an attachment point.
pub(super) fn is_point_layer(layer: &Value) -> Result<bool> {
    let kind = number(layer.find("type"), 0.0)?;
    Ok((kind == 1.0 || kind == 5.0) && number(layer.find("shape"), 0.0)? == 0.0)
}

pub(super) fn wanted(labels: &[String], label: &str) -> bool {
    !label.is_empty() && labels.binary_search_by(|l| l.as_str().cmp(label)).is_ok()
}

impl<'m> PathCompiler<'m, '_> {
    fn motion(&mut self, found: Option<(&'m Model, &'m Value)>, depth: u32) -> Result<bool> {
        let Some((archive, motion)) = found else {
            return Ok(false);
        };
        if depth > 96 || !self.active.insert(motion.id()) {
            return Ok(false);
        }
        let mut relevant = false;
        if let Some(layers) = motion.find("layer").and_then(Value::as_array) {
            for layer in layers {
                relevant |= self.layer(layer, archive, depth + 1)?;
            }
        }
        self.active.remove(&motion.id());
        Ok(relevant)
    }

    fn layer(&mut self, layer: &'m Value, archive: &'m Model, depth: u32) -> Result<bool> {
        if depth > 96 {
            return Ok(false);
        }
        self.budget = self
            .budget
            .checked_sub(1)
            .ok_or_else(|| Error::limit("E-mote point path expansion limit"))?;
        self.ancestors.push(layer.id());
        let mut relevant =
            is_point_layer(layer)? && wanted(self.labels, string_field(layer, "label"));
        if let Some(children) = layer.find("children").and_then(Value::as_array) {
            for child in children {
                relevant |= self.layer(child, archive, depth + 1)?;
            }
        }
        if number(layer.find("type"), 0.0)? == 3.0 {
            if let Some(frames) = layer.find("frameList").and_then(Value::as_array) {
                for key in frames {
                    let Some(content @ Value::Object(_)) = key.find("content") else {
                        continue;
                    };
                    let found = find_motion(
                        self.model,
                        Some(archive),
                        string_field(content, "src"),
                        string_field(content, "icon"),
                    );
                    relevant |= self.motion(found, depth + 1)?;
                }
            }
        }
        if relevant {
            self.path.layers.extend(self.ancestors.iter().copied());
        }
        self.ancestors.pop();
        Ok(relevant)
    }
}

/// `labels` must be sorted.
pub(crate) fn compile_point_paths(model: &Model, labels: &[String]) -> Result<PointPath> {
    let mut compiler = PathCompiler {
        model,
        labels,
        path: PointPath::default(),
        ancestors: Vec::new(),
        active: HashSet::new(),
        budget: 1 << 20,
    };
    let primary = model.primary_archive();
    let found = find_motion(model, None, &primary.base_chara, &primary.base_motion);
    compiler.motion(found, 0)?;
    Ok(compiler.path)
}

fn walk_points(model: &Model, pose: &Pose, walk: Walk) -> Result<PointShapes> {
    let mut shapes = super::walk_points(model, pose, walk)?;
    if bool_field(model.primary_archive().metadata.find("mirror"))? {
        for point in shapes.values_mut() {
            point[0] = -point[0];
        }
    }
    Ok(shapes)
}

/// Attachment translations of the layers on `path`, without viewport or
/// player offset and scale.
pub(crate) fn point_shapes(model: &Model, pose: &Pose, path: &PointPath) -> Result<PointShapes> {
    walk_points(
        model,
        pose,
        Walk {
            labels: None,
            path: Some(path),
        },
    )
}

/// Like [`point_shapes`] for the sorted, unique `labels`, without a path.
pub(crate) fn point_shapes_for(
    model: &Model,
    pose: &Pose,
    labels: &[String],
) -> Result<PointShapes> {
    walk_points(
        model,
        pose,
        Walk {
            labels: Some(labels),
            path: None,
        },
    )
}
