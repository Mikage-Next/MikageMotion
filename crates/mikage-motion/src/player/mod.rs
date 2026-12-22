// SPDX-License-Identifier: GPL-3.0-or-later
//! The playback state of one character: variables, controls, pose and frame plan.

mod playing;
mod state;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::blink::BlinkControls;
use crate::controls::{MouthControls, OrbitControls, SelectorControls};
use crate::error::{Error, Result};
use crate::graph_control::GraphControl;
use crate::metadata::PlayerMetadata;
use crate::model::Model;
use crate::physics::{Physics, PhysicsInput};
use crate::plan::{Affine, FramePlan};
use crate::pose::Pose;
use crate::scene::{
    compile_point_paths, point_shapes, point_shapes_for, prepare_frame, MotionFrameState,
    PointPath, PointShapes,
};
use crate::stereovision::{StereoSettings, Stereovision};
use crate::timeline::Record;
use crate::transition::{Channels, Transition};
use crate::value::Value;
use crate::wind::Rotation;

pub use playing::PlayFlags;
use playing::Playing;

const MAX_NAME: usize = 4096;
const MAX_VARIABLES: usize = 4096;
/// Longest controller substep, in frames.
const SUBSTEP: f32 = 1.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Physics,
    Eye,
    Brow,
    Transition,
    Mouth,
    MouthTalk,
    Selector,
    Immediate,
}

/// What is read from the model once and never changes.
struct Setup {
    /// Normalized label to index in the primary archive's timelines.
    timelines: BTreeMap<String, usize>,
    /// Records of each track of each timeline.
    records: Vec<Vec<Arc<[Record]>>>,
    instant: BTreeSet<String>,
    routes: BTreeMap<String, Route>,
    metadata: PlayerMetadata,
}

/// Everything that playback changes.
#[derive(Clone)]
struct Animation {
    user_transitions: BTreeSet<String>,
    variables: Channels,
    /// Logical values as of the last evaluation.
    buffer: BTreeMap<String, f32>,
    graphs: BTreeMap<String, GraphControl>,
    selectors: SelectorControls,
    mouths: MouthControls,
    orbits: OrbitControls,
    active: Vec<Playing>,
    physics: Physics,
    /// Values shown instead of the logical ones, mainly physics results.
    displayed: BTreeMap<String, f32>,
    eyes: BlinkControls,
    differences: BTreeMap<(String, String), Transition>,
    coord: Transition,
    scale: Transition,
    color: Transition,
    grayscale: Transition,
    rot: Rotation,
    outer_rot: Rotation,
    mesh_ratio: f32,
    hair_scale: f32,
    bust_scale: f32,
    parts_scale: f32,
    hidden: bool,
    smoothing: bool,
    queuing: bool,
    original_scale: bool,
    /// A setter ran since the last evaluation.
    dirty: bool,
}

/// The last evaluated frame.
#[derive(Clone, Default)]
struct Evaluated {
    pose: Pose,
    second_eye: Option<Pose>,
    motion: MotionFrameState,
    hidden: bool,
    visibility_changed: bool,
}

/// Physics attachment points of the last pose they were asked for.
#[derive(Default)]
struct PointCache {
    pose: Option<Pose>,
    shapes: PointShapes,
    labels: Option<(Vec<String>, Option<PointPath>)>,
}

#[derive(Default)]
struct PlanCache {
    pose: Pose,
    plan: Option<Arc<FramePlan>>,
    empty: Option<Arc<FramePlan>>,
}

/// One character: timelines, variables, physics, wind and blinking.
pub struct Player {
    model: Arc<Model>,
    setup: Arc<Setup>,
    anim: Animation,
    frame: Evaluated,
    stereo: Stereovision,
    points: PointCache,
    plans: PlanCache,
    /// The previous pose, kept to build the next one without allocating.
    spare: Pose,
}

fn finite(value: f32) -> Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::argument("E-mote requires finite playback inputs"))
    }
}

fn checked_name(name: &str) -> Result<&str> {
    if name.len() > MAX_NAME {
        return Err(Error::limit("PSB name exceeds text limit"));
    }
    Ok(name)
}

/// Fullwidth forms U+FF01..U+FF5E match their ASCII counterparts.
fn timeline_key(name: &str) -> Cow<'_, str> {
    let wide = |c: char| ('\u{ff01}'..='\u{ff5e}').contains(&c);
    if !name.contains(wide) {
        return Cow::Borrowed(name);
    }
    let narrow = |c: char| match char::from_u32((c as u32).wrapping_sub(0xfee0)) {
        Some(ascii) if wide(c) => ascii,
        _ => c,
    };
    Cow::Owned(name.chars().map(narrow).collect())
}

fn set_channel(
    channel: &mut Transition,
    value: f32,
    duration: f32,
    easing: f32,
    append: bool,
) -> Result<()> {
    channel.set([value, 0.0, 0.0, 0.0], duration, easing, append)
}

fn scalar_channel(value: f32) -> Transition {
    Transition::channel(1, [value, 0.0, 0.0, 0.0])
}

/// Copies `source`, reusing the keys of `target` when they are the same.
fn copy_map(target: &mut BTreeMap<String, f32>, source: &BTreeMap<String, f32>) {
    if target.len() == source.len() && target.keys().eq(source.keys()) {
        for (to, from) in target.values_mut().zip(source.values()) {
            *to = *from;
        }
    } else {
        target.clone_from(source);
    }
}

fn copy_pose(target: &mut Pose, source: &Pose) {
    copy_map(&mut target.variables, &source.variables);
    let variables = std::mem::take(&mut target.variables);
    *target = Pose {
        variables,
        x: source.x,
        y: source.y,
        scale: source.scale,
        mesh_ratio: source.mesh_ratio,
        rot: source.rot,
        grayscale: source.grayscale,
        color: source.color,
        smoothing: source.smoothing,
    };
}

fn enabled_flag(row: &Value) -> Result<bool> {
    match row.find("enabled") {
        None | Some(Value::Null) => Ok(false),
        Some(&Value::Bool(b)) => Ok(b),
        Some(&Value::Int(n)) => Ok(n != 0),
        Some(_) => Err(Error::invalid("invalid E-mote control flag")),
    }
}

fn register_controls(
    metadata: &Value,
    group: &str,
    route: Route,
    routes: &mut BTreeMap<String, Route>,
) -> Result<()> {
    let list = match metadata.find(group) {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Array(list)) => list,
        Some(_) => return Err(Error::invalid("invalid E-mote control list")),
    };
    let mut claim = |label: Option<&Value>, route: Route| match label.and_then(Value::as_str) {
        Some(name) if !name.is_empty() && name.len() <= MAX_NAME && !name.contains('\0') => {
            routes.entry(name.to_owned()).or_insert(route);
            Ok(())
        }
        _ => Err(Error::invalid("invalid E-mote control variable name")),
    };
    for row in list {
        if row.as_object().is_none() {
            return Err(Error::invalid("invalid E-mote control entry"));
        }
        if !enabled_flag(row)? {
            continue;
        }
        if route == Route::Physics {
            for key in ["var_lr", "var_ud", "var_lrm"] {
                let field = row.find(key);
                if field.and_then(Value::as_str).is_some_and(|s| !s.is_empty()) {
                    claim(field, route)?;
                }
            }
            continue;
        }
        claim(row.find("label"), route)?;
        if group == "mouthControl" {
            match row.find("talkLabel") {
                None | Some(Value::Null) => {}
                Some(Value::String(s)) if s.is_empty() => {}
                talk => claim(talk, Route::MouthTalk)?,
            }
        }
    }
    Ok(())
}

fn variable_routes(
    metadata: &Value,
    instant: &mut BTreeSet<String>,
) -> Result<BTreeMap<String, Route>> {
    let mut routes = BTreeMap::new();
    for group in ["bustControl", "hairControl", "partsControl"] {
        register_controls(metadata, group, Route::Physics, &mut routes)?;
    }
    for (group, route) in [
        ("eyeControl", Route::Eye),
        ("eyebrowControl", Route::Brow),
        ("mouthControl", Route::Mouth),
        ("transitionControl", Route::Transition),
        ("selectorControl", Route::Selector),
    ] {
        register_controls(metadata, group, route, &mut routes)?;
    }
    if metadata.find("immediateControl").is_some() {
        register_controls(metadata, "immediateControl", Route::Immediate, &mut routes)?;
    } else {
        for label in ["face_cheek", "face_tears", "face_eye_hi"] {
            if !routes.contains_key(label) {
                routes.insert(label.to_owned(), Route::Immediate);
                instant.insert(label.to_owned());
            }
        }
    }
    Ok(routes)
}

fn list<'a>(owner: &'a Value, key: &str) -> &'a [Value] {
    owner
        .find(key)
        .and_then(Value::as_array)
        .unwrap_or_default()
}

impl Animation {
    fn new(model: &Model, setup: &Setup) -> Result<Self> {
        let primary = model.primary_archive();
        let meta = &primary.metadata;
        let mut variables = Channels::new();
        let declared = list(meta, "variableList")
            .iter()
            .filter_map(|item| item.find("label").and_then(Value::as_str));
        let tracks = primary.timelines.iter().flat_map(|t| &t.variables);
        for name in declared.chain(tracks.map(|v| v.label.as_str())) {
            if !variables.contains_key(name) {
                variables.insert(name.to_owned(), scalar_channel(0.0));
            }
        }
        let mut transitions = BTreeSet::new();
        for (name, &route) in &setup.routes {
            if route == Route::Transition {
                transitions.insert(name.clone());
            }
            if route != Route::Immediate && route != Route::Physics {
                variables
                    .entry(name.clone())
                    .or_insert_with(|| scalar_channel(0.0));
            }
        }
        let mut graphs = BTreeMap::new();
        for (group, kind) in [("eyeControl", Route::Eye), ("eyebrowControl", Route::Brow)] {
            for row in list(meta, group) {
                if !enabled_flag(row)? {
                    continue;
                }
                let name = crate::state::field(row, "label")?
                    .as_str()
                    .unwrap_or_default();
                let missing = || Error::invalid("unknown E-mote expression variable");
                if *setup.routes.get(name).ok_or_else(missing)? != kind || graphs.contains_key(name)
                {
                    continue;
                }
                let control = GraphControl::new(row)?;
                let receiver = variables.get_mut(name).ok_or_else(missing)?;
                set_channel(receiver, control.initial(), 0.0, 0.0, false)?;
                graphs.insert(name.to_owned(), control);
            }
        }
        let mouths = MouthControls::new(meta.find("mouthControl"))?;
        let mut selectors = SelectorControls::default();
        selectors.initialize(meta.find("selectorControl"), &transitions, &mut variables)?;
        let orbits = OrbitControls::new(meta.find("orbitControl"))?;
        Ok(Self {
            user_transitions: BTreeSet::new(),
            variables,
            buffer: BTreeMap::new(),
            graphs,
            selectors,
            mouths,
            orbits,
            active: Vec::new(),
            physics: Physics::new(meta)?,
            displayed: BTreeMap::new(),
            eyes: BlinkControls::new(meta)?,
            differences: BTreeMap::new(),
            coord: Transition::channel(2, [0.0; 4]),
            scale: scalar_channel(1.0),
            color: Transition::channel(4, [128.0, 128.0, 128.0, 255.0]),
            grayscale: scalar_channel(0.0),
            rot: Rotation::default(),
            outer_rot: Rotation::default(),
            mesh_ratio: 1.0,
            hair_scale: 1.0,
            bust_scale: 1.0,
            parts_scale: 1.0,
            hidden: false,
            smoothing: true,
            queuing: false,
            original_scale: false,
            dirty: false,
        })
    }

    fn refresh_buffer(&mut self) {
        for (name, receiver) in &self.variables {
            match self.buffer.get_mut(name) {
                Some(slot) => *slot = receiver.value(),
                None => {
                    self.buffer.insert(name.clone(), receiver.value());
                }
            }
        }
        self.eyes.apply(&mut self.buffer);
        self.mouths.publish(&mut self.buffer);
    }

    fn grayscale(&self) -> f32 {
        (self.grayscale.value().clamp(0.0, 1.0) * 255.0).floor() / 255.0
    }

    fn publish_physics(&mut self) -> Result<()> {
        for (name, &value) in self.physics.variables() {
            // Physics channels can be absent from the model's variable list.
            if !self.variables.contains_key(name) {
                self.variables.insert(name.clone(), scalar_channel(0.0));
            }
            if let Some(receiver) = self.variables.get_mut(name) {
                set_channel(receiver, value, 0.0, 0.0, false)?;
            }
            match self.buffer.get_mut(name) {
                Some(slot) => *slot = value,
                None => {
                    self.buffer.insert(name.clone(), value);
                }
            }
        }
        Ok(())
    }
}

impl Player {
    pub fn new(model: Arc<Model>) -> Result<Self> {
        let primary = model.primary_archive();
        let metadata = PlayerMetadata::new(primary)?;
        let mut instant = BTreeSet::new();
        let routes = variable_routes(&primary.metadata, &mut instant)?;
        let names = list(&primary.metadata, "instantVariableList").iter();
        instant.extend(names.filter_map(Value::as_str).map(str::to_owned));
        let mut timelines = BTreeMap::new();
        for (index, timeline) in primary.timelines.iter().enumerate() {
            let key = timeline_key(&timeline.label).into_owned();
            if timelines.insert(key, index).is_some() {
                return Err(Error::unsupported(
                    "ambiguous normalized PSB timeline label",
                ));
            }
        }
        let setup = Setup {
            timelines,
            records: playing::records(primary),
            instant,
            routes,
            metadata,
        };
        let mut anim = Animation::new(&model, &setup)?;
        anim.refresh_buffer();
        let mut pose = Pose::default();
        write_pose(&model, &setup, &anim, &mut pose)?;
        let stereo = Stereovision::new(&model, &pose)?;
        let mut motion = MotionFrameState::default();
        motion.evaluate(&model, &pose, None, true)?;
        Ok(Self {
            setup: Arc::new(setup),
            anim,
            frame: Evaluated {
                pose,
                motion,
                ..Evaluated::default()
            },
            stereo,
            points: PointCache::default(),
            plans: PlanCache::default(),
            spare: Pose::default(),
            model,
        })
    }

    /// An independent copy that continues from the same state.
    pub fn try_clone(&self) -> Result<Self> {
        let mut stereo = self.stereo.clone();
        stereo.assign(stereo.settings());
        let mut motion = MotionFrameState::default();
        motion.evaluate(&self.model, &self.frame.pose, None, true)?;
        Ok(Self {
            model: Arc::clone(&self.model),
            setup: Arc::clone(&self.setup),
            anim: self.anim.clone(),
            frame: Evaluated {
                pose: self.frame.pose.clone(),
                second_eye: self.frame.second_eye.clone(),
                motion,
                hidden: self.frame.hidden,
                visibility_changed: self.frame.visibility_changed,
            },
            stereo,
            points: PointCache::default(),
            plans: PlanCache::default(),
            spare: Pose::default(),
        })
    }

    /// Starts over with a fresh state of the same model.
    pub fn init_core(&mut self) -> Result<()> {
        let fresh = Player::new(Arc::clone(&self.model))?;
        self.adopt(fresh);
        Ok(())
    }

    /// Takes a staged player's state, keeping this one's stereo bindings.
    fn adopt(&mut self, staged: Player) {
        self.anim = staged.anim;
        self.frame = staged.frame;
        self.stereo.assign(staged.stereo.settings());
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    // Evaluation.

    /// Advances playback by `frames` (60 per second) and evaluates the pose.
    pub fn progress(&mut self, frames: f32) -> Result<()> {
        if finite(frames)? < 0.0 {
            return Err(Error::argument("negative E-mote time step"));
        }
        if frames > 4096.0 * SUBSTEP {
            return Err(Error::limit("E-mote playback step budget exceeded"));
        }
        if !self.anim.orbits.empty() {
            let mut orbits = std::mem::take(&mut self.anim.orbits);
            let queuing = self.anim.queuing;
            let result = orbits.advance(frames, &mut |name, value, duration| {
                self.write_variable(name, value, duration, 0.0, queuing)
                    .map(drop)
            });
            self.anim.orbits = orbits;
            result?;
        }
        self.progress_timelines(frames)?;
        for channel in self.anim.differences.values_mut() {
            channel.tick(frames)?;
        }
        let process = frames > 0.0 || self.anim.dirty;
        let anim = &mut self.anim;
        let mut remaining = frames;
        while remaining > 0.0 || anim.dirty {
            let step = if SUBSTEP < remaining {
                SUBSTEP
            } else {
                remaining
            };
            anim.dirty = false;
            anim.eyes.advance(step)?;
            for (name, graph) in &mut anim.graphs {
                if !graph.running() {
                    continue;
                }
                if let Some(receiver) = anim.variables.get_mut(name) {
                    let mut sample = receiver.value();
                    graph.process(&mut sample, step)?;
                    set_channel(receiver, sample, 0.0, 0.0, false)?;
                }
            }
            anim.mouths.process(step)?;
            anim.selectors.process(step, &mut anim.variables)?;
            for channel in anim.variables.values_mut() {
                channel.tick(step)?;
            }
            anim.coord.tick(step)?;
            anim.color.tick(step)?;
            anim.scale.tick(step)?;
            anim.rot.advance(step)?;
            anim.grayscale.tick(step)?;
            anim.outer_rot.advance(step)?;
            remaining -= step;
        }
        if process {
            anim.refresh_buffer();
        }
        let mut pose = std::mem::take(&mut self.spare);
        write_pose(&self.model, &self.setup, &self.anim, &mut pose)?;
        self.buffer_frame(pose, false)?;
        if frames == 0.0 {
            self.anim.displayed.clear();
            return Ok(());
        }
        self.advance_physics(frames)
    }

    fn buffer_frame(&mut self, mut pose: Pose, rebuild: bool) -> Result<()> {
        let second = self.stereo.try_apply(&mut pose)?;
        let frame = &mut self.frame;
        let previous = (!rebuild).then_some(&frame.pose);
        let force = frame.visibility_changed || self.anim.hidden != frame.hidden;
        frame.motion.evaluate(&self.model, &pose, previous, force)?;
        self.spare = std::mem::replace(&mut frame.pose, pose);
        frame.second_eye = second;
        frame.hidden = self.anim.hidden;
        frame.visibility_changed = false;
        Ok(())
    }

    fn advance_physics(&mut self, frames: f32) -> Result<()> {
        let pose = &self.frame.pose;
        let cache = &mut self.points;
        let anim = &mut self.anim;
        let mut fresh = None;
        let empty = PointShapes::new();
        let mut cached = false;
        if !anim.physics.is_empty() {
            let (labels, path) = cache.labels.get_or_insert_with(|| {
                let labels = anim.physics.point_labels();
                let path = compile_point_paths(&self.model, &labels).ok();
                (labels, path)
            });
            if cache.pose.as_ref() == Some(pose) {
                cached = true;
            } else {
                fresh = Some(match path {
                    Some(path) => point_shapes(&self.model, pose, path)?,
                    None => point_shapes_for(&self.model, pose, labels)?,
                });
            }
        }
        let points = match &fresh {
            Some(points) => points,
            None if cached => &cache.shapes,
            None => &empty,
        };
        anim.physics.advance(
            frames,
            points,
            &PhysicsInput {
                player_x: pose.x,
                player_y: pose.y,
                hair_scale: anim.hair_scale,
                bust_scale: anim.bust_scale,
                player_scale: pose.scale,
                parts_scale: anim.parts_scale,
                rotation: pose.rot,
                outer_rotation: anim.outer_rot.get(),
            },
        )?;
        if let Some(points) = fresh {
            cache.shapes = points;
            match &mut cache.pose {
                Some(last) => copy_pose(last, pose),
                None => cache.pose = Some(pose.clone()),
            }
        }
        // With two eyes, keep logical values so that a restored pose is split
        // into the eyes only once.
        let logical = if self.frame.second_eye.is_some() && !anim.physics.variables().is_empty() {
            let mut logical = Pose::default();
            write_pose(&self.model, &self.setup, anim, &mut logical)?;
            Some(logical)
        } else {
            None
        };
        let reflected = &logical.as_ref().unwrap_or(&self.frame.pose).variables;
        let outputs = anim.physics.variables();
        let shown = |name: &str| reflected.get(name).copied().unwrap_or(0.0);
        if anim.displayed.len() == outputs.len() && anim.displayed.keys().eq(outputs.keys()) {
            for (name, value) in &mut anim.displayed {
                *value = shown(name);
            }
        } else {
            let samples = outputs.keys().map(|n| (n.clone(), shown(n)));
            anim.displayed = samples.collect();
        }
        anim.publish_physics()
    }

    // Poses and frames.

    /// The logical pose with the displayed overrides.
    fn write_logical_pose(&self, out: &mut Pose) -> Result<()> {
        write_pose(&self.model, &self.setup, &self.anim, out)?;
        for (name, &value) in &self.anim.displayed {
            match out.variables.get_mut(name) {
                Some(slot) => *slot = value,
                None => {
                    out.variables.insert(name.clone(), value);
                }
            }
        }
        Ok(())
    }

    fn write_display_pose(&self, out: &mut Pose) -> Result<()> {
        match &self.frame.second_eye {
            Some(second) => {
                let second_selected = self.stereo.settings().screen != 0;
                let selected = if second_selected {
                    second
                } else {
                    &self.frame.pose
                };
                copy_pose(out, selected);
                Ok(())
            }
            None => self.write_logical_pose(out),
        }
    }

    /// The pose that a frame drawn now shows.
    pub fn display_pose(&self) -> Result<Pose> {
        let mut pose = Pose::default();
        self.write_display_pose(&mut pose)?;
        Ok(pose)
    }

    /// The draw list for a canvas of this size. The same plan is returned as
    /// long as the pose and size stay the same. A hidden player gives an empty
    /// plan that clears to transparent.
    pub fn frame_plan(&mut self, width: u32, height: u32) -> Result<Arc<FramePlan>> {
        if width == 0 || height == 0 || width > 8192 || height > 8192 {
            return Err(Error::argument("invalid PSB framebuffer dimensions"));
        }
        let sized = |p: &&Arc<FramePlan>| p.width == width && p.height == height;
        if self.anim.hidden {
            if let Some(plan) = self.plans.empty.as_ref().filter(sized) {
                return Ok(Arc::clone(plan));
            }
            let plan = Arc::new(empty_plan(&self.model, width, height));
            self.plans.empty = Some(Arc::clone(&plan));
            return Ok(plan);
        }
        let mut pose = std::mem::take(&mut self.spare);
        self.write_display_pose(&mut pose)?;
        if let Some(plan) = self.plans.plan.as_ref().filter(sized) {
            if self.plans.pose == pose {
                let plan = Arc::clone(plan);
                self.spare = pose;
                return Ok(plan);
            }
        }
        let plan = Arc::new(prepare_frame(&self.model, &pose, width, height)?);
        self.spare = std::mem::replace(&mut self.plans.pose, pose);
        self.plans.plan = Some(Arc::clone(&plan));
        Ok(plan)
    }

    /// Whether the last evaluation changed the picture.
    pub fn is_modified(&self) -> bool {
        self.frame.motion.modified()
    }

    pub fn is_animating(&self) -> bool {
        let anim = &self.anim;
        if anim.rot.animating()
            || anim.outer_rot.animating()
            || anim.coord.animating()
            || anim.scale.animating()
        {
            return true;
        }
        let timelines = &self.model.primary_archive().timelines;
        for play in &anim.active {
            let looping = timelines.get(play.timeline).is_some_and(playing::loops);
            if !looping || play.weight.animating() {
                return true;
            }
        }
        let held = |name: &str| {
            anim.active.iter().any(|play| {
                timelines.get(play.timeline).is_some_and(|t| {
                    t.variables
                        .iter()
                        .any(|track| !track.frames.is_empty() && track.label == name)
                })
            })
        };
        if anim.mouths.animating(&held) {
            return true;
        }
        anim.variables.iter().any(|(name, control)| {
            let running = control.animating()
                || anim.graphs.get(name).is_some_and(GraphControl::running)
                || (!anim.selectors.empty() && anim.selectors.animating(name));
            running && !held(name)
        })
    }

    // Variables.

    fn route_for(&self, name: &str) -> Route {
        match self.setup.routes.get(name) {
            Some(&route) => route,
            None if self.anim.user_transitions.contains(name) => Route::Transition,
            None => Route::Immediate,
        }
    }

    /// Sends a command to whatever controls `name`. True if the variable's
    /// channel exists and its displayed override is out of date.
    fn write_variable(
        &mut self,
        name: &str,
        value: f32,
        duration: f32,
        easing: f32,
        append: bool,
    ) -> Result<bool> {
        checked_name(name)?;
        let route = self.route_for(name);
        let anim = &mut self.anim;
        anim.dirty = true;
        let command = |value: f32, duration: f32| {
            Transition::eased_command([value, 0.0, 0.0, 0.0], duration, easing)
        };
        let missing = || Error::invalid("missing E-mote variable controller");
        match route {
            Route::Eye | Route::Brow => {
                let exponent = command(finite(value)?, finite(duration)?)?.exponent;
                let receiver = anim.variables.get_mut(name).ok_or_else(missing)?;
                let graph = anim.graphs.get_mut(name).ok_or_else(missing)?;
                let mut sample = receiver.value();
                graph.command(&mut sample, value, duration, exponent, append)?;
                set_channel(receiver, sample, 0.0, 0.0, false)?;
                return Ok(true);
            }
            Route::Selector if !anim.selectors.empty() => {
                let exponent = command(finite(value)?, finite(duration)?)?.exponent;
                anim.selectors.command(
                    name,
                    value,
                    duration,
                    exponent,
                    append,
                    &mut anim.variables,
                )?;
                return Ok(anim.variables.contains_key(name));
            }
            Route::Transition if !anim.selectors.empty() && anim.selectors.owns(name) => {
                return Ok(false);
            }
            Route::Mouth | Route::MouthTalk => {
                finite(duration)?;
                let duration = if route == Route::Mouth { 0.0 } else { duration };
                let command = command(finite(value)?, duration)?;
                anim.mouths.command(name, command, append)?;
                return Ok(anim.variables.contains_key(name));
            }
            _ => {}
        }
        let immediate = matches!(route, Route::Immediate | Route::Physics);
        if immediate {
            finite(value)?;
            finite(duration)?;
            finite(easing)?;
            if route == Route::Physics {
                return Ok(false);
            }
        }
        if !anim.variables.contains_key(name) {
            if anim.variables.len() >= MAX_VARIABLES {
                return Err(Error::limit("PSB variable budget exceeded"));
            }
            anim.variables.insert(name.to_owned(), scalar_channel(0.0));
        }
        let receiver = anim.variables.get_mut(name).ok_or_else(missing)?;
        if immediate {
            // Zero duration drops the running and the queued commands.
            set_channel(receiver, value, 0.0, 0.0, false)?;
            match anim.buffer.get_mut(name) {
                Some(slot) => *slot = value,
                None => {
                    anim.buffer.insert(name.to_owned(), value);
                }
            }
        } else {
            set_channel(receiver, value, duration, easing, append)?;
        }
        Ok(true)
    }

    /// Moves a variable to `value` over `duration` frames.
    pub fn set_variable(
        &mut self,
        name: &str,
        value: f32,
        duration: f32,
        easing: f32,
    ) -> Result<()> {
        if self.write_variable(name, value, duration, easing, self.anim.queuing)? {
            self.anim.displayed.remove(name);
        }
        Ok(())
    }

    /// The value as of the last evaluation.
    pub fn variable(&self, name: &str) -> f32 {
        let value = self.anim.buffer.get(name);
        *value
            .or_else(|| self.frame.pose.variables.get(name))
            .unwrap_or(&0.0)
    }

    /// Sets an offset that `module` adds on top of a variable.
    pub fn set_variable_diff(
        &mut self,
        module: &str,
        name: &str,
        value: f32,
        duration: f32,
        easing: f32,
    ) -> Result<()> {
        let key = (
            checked_name(module)?.to_owned(),
            checked_name(name)?.to_owned(),
        );
        let command = Transition::eased_command([value, 0.0, 0.0, 0.0], duration, easing)?;
        let differences = &mut self.anim.differences;
        if !differences.contains_key(&key) && differences.len() >= MAX_VARIABLES {
            return Err(Error::limit("PSB difference budget exceeded"));
        }
        differences
            .entry(key)
            .or_insert_with(|| scalar_channel(0.0))
            .set_command(command, self.anim.queuing)
    }

    pub fn variable_diff(&self, module: &str, name: &str) -> f32 {
        let key = (module.to_owned(), name.to_owned());
        let channel = self.anim.differences.get(&key);
        channel.map_or(0.0, Transition::value)
    }

    /// Gives a variable unknown to the model an eased channel.
    pub fn add_user_variable(&mut self, name: &str) -> Result<()> {
        let name = checked_name(name)?;
        let anim = &mut self.anim;
        if self.setup.routes.contains_key(name)
            || self.setup.instant.contains(name)
            || anim.user_transitions.contains(name)
        {
            return Ok(());
        }
        if !anim.variables.contains_key(name) && anim.variables.len() >= MAX_VARIABLES {
            return Err(Error::limit("PSB variable budget exceeded"));
        }
        anim.user_transitions.insert(name.to_owned());
        anim.variables.insert(name.to_owned(), scalar_channel(0.0));
        anim.dirty = true;
        Ok(())
    }

    // Model metadata.

    pub fn variable_count(&self) -> u32 {
        self.setup.metadata.variable_count()
    }
    pub fn variable_label(&self, index: u32) -> Option<&str> {
        self.setup.metadata.variable_label(index)
    }
    pub fn variable_frame_count(&self, index: u32) -> u32 {
        self.setup.metadata.variable_frame_count(index)
    }
    pub fn variable_frame_label(&self, index: u32, frame: u32) -> Option<&str> {
        self.setup.metadata.variable_frame_label(index, frame)
    }
    pub fn variable_frame_value(&self, index: u32, frame: u32) -> f32 {
        self.setup.metadata.variable_frame_value(index, frame)
    }
    pub fn main_timeline_labels(&self) -> &[String] {
        self.setup.metadata.main_timelines()
    }
    pub fn diff_timeline_labels(&self) -> &[String] {
        self.setup.metadata.diff_timelines()
    }
    /// `0xRRGGBB00`.
    pub fn suitable_clear_color(&self) -> u32 {
        self.setup.metadata.clear_color()
    }
    pub fn has_chara_profile(&self) -> bool {
        self.setup.metadata.has_profile()
    }
    pub fn chara_height(&self) -> f32 {
        self.setup.metadata.height()
    }
    pub fn chara_profile_count(&self) -> u32 {
        self.setup.metadata.profile_count()
    }
    pub fn chara_profile_label(&self, index: u32) -> Option<&str> {
        self.setup.metadata.profile_label(index)
    }
    pub fn chara_profile(&self, name: &str) -> f32 {
        self.setup.metadata.profile(name, self.anim.original_scale)
    }

    // Visibility and transform.

    pub fn show(&mut self) {
        self.frame.visibility_changed |= self.anim.hidden;
        self.anim.hidden = false;
    }
    pub fn hide(&mut self) {
        self.frame.visibility_changed |= !self.anim.hidden;
        self.anim.hidden = true;
    }
    pub fn is_hidden(&self) -> bool {
        self.anim.hidden
    }

    pub fn coord(&self) -> (f32, f32) {
        let current = &self.anim.coord.state().current;
        (current[0], current[1])
    }
    pub fn set_coord(&mut self, x: f32, y: f32, duration: f32, easing: f32) -> Result<()> {
        let value = [x, y, 0.0, 0.0];
        self.anim
            .coord
            .set(value, duration, easing, self.anim.queuing)?;
        self.anim.dirty = true;
        Ok(())
    }
    pub fn scale(&self) -> f32 {
        self.anim.scale.value()
    }
    pub fn set_scale(&mut self, scale: f32, duration: f32, easing: f32) -> Result<()> {
        let append = self.anim.queuing;
        set_channel(&mut self.anim.scale, scale, duration, easing, append)?;
        self.anim.dirty = true;
        Ok(())
    }
    /// Radians.
    pub fn rot(&self) -> f32 {
        self.anim.rot.get()
    }
    pub fn set_rot(&mut self, radians: f32, duration: f32, easing: f32) -> Result<()> {
        let append = self.anim.queuing;
        self.anim
            .rot
            .set(finite(radians)?, duration, easing, append)?;
        self.anim.dirty = true;
        Ok(())
    }
    pub fn outer_rot(&self) -> f32 {
        self.anim.outer_rot.get()
    }
    pub fn set_outer_rot(&mut self, radians: f32, duration: f32, easing: f32) -> Result<()> {
        let append = self.anim.queuing;
        self.anim
            .outer_rot
            .set(finite(radians)?, duration, easing, append)?;
        self.anim.dirty = true;
        Ok(())
    }
    pub fn grayscale(&self) -> f32 {
        self.anim.grayscale()
    }
    pub fn set_grayscale(&mut self, value: f32, duration: f32, easing: f32) -> Result<()> {
        let append = self.anim.queuing;
        let value = finite(value)?;
        set_channel(&mut self.anim.grayscale, value, duration, easing, append)?;
        self.anim.dirty = true;
        Ok(())
    }
    /// `0xRRGGBBAA`; 128 is neutral for RGB and 255 is opaque.
    pub fn color(&self) -> u32 {
        let current = self.anim.color.state().current;
        current
            .iter()
            .fold(0, |packed, v| (packed << 8) | v.clamp(0.0, 255.0) as u32)
    }
    pub fn set_color(&mut self, rgba: u32, duration: f32, easing: f32) -> Result<()> {
        let value = rgba.to_be_bytes().map(f32::from);
        let append = self.anim.queuing;
        self.anim.color.set(value, duration, easing, append)?;
        self.anim.dirty = true;
        Ok(())
    }

    /// Named scalar query: `x`, `y`, `scale`, `rot`, `r`, `g`, `b`, `a` and
    /// their aliases. Other names give 0.
    pub fn state_value(&self, name: &str) -> f32 {
        let byte = |shift: u32| ((self.color() >> shift) & 255) as f32;
        match name {
            "x" | "coordX" => self.coord().0,
            "y" | "coordY" => self.coord().1,
            "scale" => self.scale(),
            "rot" => self.rot(),
            "colorR" | "r" => byte(24),
            "colorG" | "g" => byte(16),
            "b" => byte(8),
            "a" => byte(0),
            _ => 0.0,
        }
    }

    // Options.

    pub fn mesh_division_ratio(&self) -> f32 {
        self.anim.mesh_ratio
    }
    pub fn set_mesh_division_ratio(&mut self, ratio: f32) -> Result<()> {
        if finite(ratio)? < 0.0 {
            return Err(Error::argument("negative E-mote mesh division ratio"));
        }
        self.anim.mesh_ratio = ratio;
        Ok(())
    }
    pub fn hair_scale(&self) -> f32 {
        self.anim.hair_scale
    }
    pub fn set_hair_scale(&mut self, scale: f32) -> Result<()> {
        self.anim.hair_scale = finite(scale)?;
        Ok(())
    }
    pub fn bust_scale(&self) -> f32 {
        self.anim.bust_scale
    }
    pub fn set_bust_scale(&mut self, scale: f32) -> Result<()> {
        self.anim.bust_scale = finite(scale)?;
        Ok(())
    }
    pub fn parts_scale(&self) -> f32 {
        self.anim.parts_scale
    }
    pub fn set_parts_scale(&mut self, scale: f32) -> Result<()> {
        self.anim.parts_scale = finite(scale)?;
        Ok(())
    }
    pub fn smoothing(&self) -> bool {
        self.anim.smoothing
    }
    /// Only recorded: atlases are always sampled with the linear filter.
    pub fn set_smoothing(&mut self, smoothing: bool) {
        self.anim.smoothing = smoothing;
    }
    pub fn queuing(&self) -> bool {
        self.anim.queuing
    }
    /// Makes timed commands wait for the running ones.
    pub fn set_queuing(&mut self, queuing: bool) {
        self.anim.queuing = queuing;
    }
    pub fn blink_enabled(&self) -> bool {
        self.anim.eyes.enabled()
    }
    pub fn set_blink_enabled(&mut self, enabled: bool) {
        self.anim.eyes.set_enabled(enabled);
    }
    pub fn is_original_scale(&self) -> bool {
        self.anim.original_scale
    }
    /// Divides the scale by the model's authored scale.
    pub fn set_original_scale(&mut self, original: bool) {
        self.anim.original_scale = original;
    }

    // Wind and forces.

    pub fn start_wind(
        &mut self,
        start: f32,
        goal: f32,
        speed: f32,
        low: f32,
        high: f32,
    ) -> Result<()> {
        self.anim.physics.start_wind(start, goal, speed, low, high)
    }
    pub fn stop_wind(&mut self) {
        self.anim.physics.stop_wind();
    }
    /// `group` is a physics group; unknown names are ignored.
    pub fn set_outer_force(
        &mut self,
        group: &str,
        x: f32,
        y: f32,
        duration: f32,
        easing: f32,
    ) -> Result<()> {
        let group = checked_name(group)?;
        let append = self.anim.queuing;
        self.anim
            .physics
            .set_outer_force(group, x, y, duration, easing, append)?;
        self.anim.dirty = true;
        Ok(())
    }
    pub fn outer_force(&self, group: &str) -> (f32, f32) {
        let [x, y] = self.anim.physics.outer_force(group);
        (x, y)
    }

    // Stereovision.

    pub fn stereovision(&self) -> StereoSettings {
        self.stereo.settings()
    }
    pub fn set_stereovision_enabled(&mut self, enabled: bool) {
        self.stereo.set_enabled(enabled);
    }
    pub fn set_stereovision_volume(&mut self, volume: f32) -> Result<()> {
        self.stereo.set_volume(finite(volume)?);
        Ok(())
    }
    pub fn set_stereovision_parallax(&mut self, parallax: f32) -> Result<()> {
        self.stereo.set_parallax(finite(parallax)?);
        Ok(())
    }
    /// 0 draws the first eye, anything else the second.
    pub fn set_stereovision_screen(&mut self, screen: u32) {
        self.stereo.set_screen(screen);
    }
}

fn empty_plan(model: &Arc<Model>, width: u32, height: u32) -> FramePlan {
    FramePlan {
        model: Arc::clone(model),
        width,
        height,
        mask_count: 0,
        smoothing: false,
        clear: [0; 4],
        viewport: Affine {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        },
        deformers: Vec::new(),
        atlases: Vec::new(),
        meshes: Vec::new(),
        ops: Vec::new(),
    }
}

/// The pose of the current controller values.
fn write_pose(model: &Model, setup: &Setup, anim: &Animation, pose: &mut Pose) -> Result<()> {
    copy_map(&mut pose.variables, &anim.buffer);
    let variables = &mut pose.variables;
    let mut add = |name: &str, amount: f32| match variables.get_mut(name) {
        Some(value) => *value += amount,
        None => {
            variables.insert(name.to_owned(), 0.0 + amount);
        }
    };
    for play in &anim.active {
        let weight = play.weight.value();
        for (name, offset) in &play.offsets {
            add(name, offset.value() * weight);
        }
    }
    for ((_, name), channel) in &anim.differences {
        add(name, channel.value());
    }
    setup.metadata.reflect_clamps(pose)?;
    pose.rot = anim.rot.get();
    pose.grayscale = anim.grayscale();
    let coord = &anim.coord.state().current;
    pose.x = coord[0];
    pose.y = coord[1];
    pose.scale = anim.scale.value();
    if anim.original_scale {
        let base = model.primary_archive().scale as f32;
        if base == 0.0 {
            return Err(Error::invalid("zero PSB original scale"));
        }
        pose.scale = finite(pose.scale / base)?;
    }
    pose.color = anim.color.state().current;
    pose.mesh_ratio = anim.mesh_ratio;
    // Atlases are always sampled linearly; the smoothing flag only applies to
    // textures created later.
    pose.smoothing = true;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Timeline, VariableKey, VariableKeyContent, VariableTrack};

    fn player() -> Player {
        let key = |time: f64, value: Option<f64>| VariableKey {
            time,
            kind: if value.is_some() { 2 } else { 0 },
            content: value.map(|value| VariableKeyContent { value, easing: 0.0 }),
        };
        let model = Model {
            timelines: vec![Timeline {
                label: "wave".into(),
                diff: 0,
                last_time: 20.0,
                loop_begin: -1.0,
                loop_end: -1.0,
                variables: vec![VariableTrack {
                    label: "arm".into(),
                    frames: vec![key(0.0, Some(0.0)), key(10.0, Some(8.0)), key(20.0, None)],
                }],
            }],
            ..Model::default()
        };
        Player::new(Arc::new(model)).unwrap()
    }

    #[test]
    fn player_and_plan_move_between_threads() {
        fn send<T: Send>() {}
        fn shared<T: Send + Sync>() {}
        send::<Player>();
        shared::<FramePlan>();
    }

    #[test]
    fn plays_a_timeline_under_its_fullwidth_name() {
        let mut p = player();
        p.play_timeline("\u{ff57}ave", PlayFlags::default())
            .unwrap();
        assert!(p.is_timeline_playing("wave"));
        // A variable without a control takes each key at once.
        for _ in 0..9 {
            p.progress(1.0).unwrap();
        }
        assert_eq!(p.variable("arm"), 0.0);
        p.progress(1.0).unwrap();
        assert_eq!(p.variable("arm"), 8.0);
        for _ in 0..10 {
            p.progress(1.0).unwrap();
        }
        assert!(!p.is_timeline_playing("wave"));
    }

    #[test]
    fn state_round_trips_and_bad_bytes_change_nothing() {
        let mut p = player();
        p.play_timeline("wave", PlayFlags::default()).unwrap();
        p.progress(3.0).unwrap();
        let saved = p.save_state().unwrap();
        let mut other = player();
        other.load_state(&saved).unwrap();
        assert_eq!(other.save_state().unwrap(), saved);
        assert!(other.load_state(&saved[..saved.len() - 1]).is_err());
        assert_eq!(other.save_state().unwrap(), saved);
        p.progress(4.0).unwrap();
        other.progress(4.0).unwrap();
        assert_eq!(other.variable("arm"), p.variable("arm"));
    }

    #[test]
    fn hidden_player_gives_an_empty_plan() {
        let mut p = player();
        p.hide();
        let plan = p.frame_plan(8, 8).unwrap();
        assert!(plan.ops.is_empty() && plan.clear == [0; 4]);
        assert!(p.frame_plan(0, 8).is_err());
    }
}
