// SPDX-License-Identifier: GPL-3.0-or-later
//! Bust springs and two-segment pendulums for hair and parts.

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::TAU;

use crate::error::{Error, Result};
use crate::state;
use crate::transition::Transition;
use crate::value::Value;
use crate::wind::{require, Wind};

type Point = [f32; 2];
type Vec3 = [f32; 3];
type Knots = [Vec3; 2];

const MAX_STEP: f32 = 1.1;
const MAX_CONTROLS: usize = 1024;
const MAX_STEPS: f32 = 4096.0;
const GROUP_NAMES: [&str; 3] = ["bust", "hair", "parts"];

/// Placement of the player for one physics step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhysicsInput {
    pub(crate) player_x: f32,
    pub(crate) player_y: f32,
    pub(crate) hair_scale: f32,
    pub(crate) bust_scale: f32,
    pub(crate) player_scale: f32,
    pub(crate) parts_scale: f32,
    pub(crate) rotation: f32,
    pub(crate) outer_rotation: f32,
}

fn finite(v: f32) -> Result<f32> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::invalid("non-finite E-mote physics value"))
    }
}

fn field<'a>(item: &'a Value, key: &str) -> Result<&'a Value> {
    item.find(key)
        .ok_or_else(|| Error::invalid("missing E-mote physics parameter"))
}

fn number(v: &Value) -> Result<f32> {
    match *v {
        Value::Int(i) => Ok(i as f32),
        Value::Real(r) => finite(r as f32),
        _ => Err(Error::invalid("E-mote physics value must be numeric")),
    }
}

fn scalar(item: &Value, key: &str) -> Result<f32> {
    number(field(item, key)?)
}

fn name(record: &Value, key: &str) -> Result<String> {
    field(record, key)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| Error::invalid("E-mote physics binding must be a name"))
}

fn vector(item: &Value) -> Result<Vec3> {
    Ok([scalar(item, "x")?, scalar(item, "y")?, scalar(item, "z")?])
}

fn enabled(record: &Value) -> Result<bool> {
    Ok(match record.find("enabled") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(v) => number(v)? != 0.0,
    })
}

fn pair<T>(item: &Value, key: &str, read: impl Fn(&Value) -> Result<T>) -> Result<[T; 2]> {
    match field(item, key)?.as_array() {
        Some([a, b]) => Ok([read(a)?, read(b)?]),
        _ => Err(Error::invalid(
            "E-mote pendulum parameter requires two segments",
        )),
    }
}

/// Soft limit applied to every published displacement.
fn collect(v: f32) -> Result<f32> {
    /// 0x1.41b2f8p-5
    const K: f32 = f32::from_bits(0x3d20_d97c);
    Ok(((finite(v)? * 1.15) * K).atan() / K)
}

#[derive(Clone, Copy, Debug)]
struct Bust {
    gravity: f32,
    spring: f32,
    friction: f32,
    sx: f32,
    sy: f32,
    offset: f32,
    position: Vec3,
    velocity: Vec3,
}

impl Bust {
    fn read(item: &Value, param: &Value) -> Result<Self> {
        Ok(Self {
            gravity: scalar(item, "gravity")?,
            spring: scalar(item, "spring")?,
            friction: scalar(item, "friction")?,
            sx: scalar(item, "scale_x")?,
            sy: scalar(item, "scale_y")?,
            offset: scalar(param, "ofs")?,
            position: vector(field(param, "p")?)?,
            velocity: vector(field(param, "pv")?)?,
        })
    }

    fn integrate(&mut self, origin: Vec3, dt: f32, scale: f32, ground: Point) -> Result<Vec3> {
        for (i, &target) in origin.iter().enumerate() {
            self.velocity[i] += (target - self.position[i]) * (self.spring * dt);
            if let Some(&g) = ground.get(i) {
                self.velocity[i] += g * (self.gravity * dt);
            }
            self.velocity[i] -= self.velocity[i] * (self.friction * dt);
            self.position[i] = finite(self.position[i] + self.velocity[i] * dt)?;
        }
        Ok([
            collect((self.position[0] - origin[0]) * scale * self.sx)?,
            collect(((self.position[1] - origin[1]) * scale - self.offset) * self.sy)?,
            0.0,
        ])
    }
}

#[derive(Clone, Copy, Debug)]
struct Pendulum {
    gravity: f32,
    fx: f32,
    fy: f32,
    elasticity: f32,
    bounce: f32,
    vertical_segment: usize,
    length: Point,
    sx: Point,
    sy: Point,
    bend_speed: f32,
    bend_volume: f32,
    offset: f32,
    phase: f32,
    amplitude: f32,
    rest: Knots,
    position: Knots,
    velocity: Knots,
}

impl Pendulum {
    fn read(item: &Value, param: &Value) -> Result<Self> {
        let ud = scalar(item, "ud_eft")?;
        if ud != 0.0 && ud != 1.0 {
            return Err(Error::invalid("invalid E-mote vertical segment"));
        }
        let length = pair(item, "length", number)?;
        if length[0] < 0.0 || length[1] < 0.0 {
            return Err(Error::invalid("negative E-mote pendulum length"));
        }
        Ok(Self {
            gravity: scalar(item, "gravity")?,
            fx: scalar(item, "friction_x")?,
            fy: scalar(item, "friction_y")?,
            elasticity: scalar(item, "b_rate")?,
            bounce: scalar(item, "v_bound")?,
            vertical_segment: ud as usize,
            length,
            sx: pair(item, "scale_x", number)?,
            sy: pair(item, "scale_y", number)?,
            bend_speed: scalar(item, "bend_spd")?,
            bend_volume: scalar(item, "bend_vol")?,
            offset: scalar(param, "ofs")?,
            phase: scalar(param, "bendR")?,
            amplitude: scalar(param, "bendS")?,
            rest: pair(param, "bp", vector)?,
            position: pair(param, "p", vector)?,
            velocity: pair(param, "pv", vector)?,
        })
    }

    fn integrate(
        &mut self,
        origin: Vec3,
        dt: f32,
        scale: f32,
        ground: Point,
        wind: &Wind,
    ) -> Result<Vec3> {
        let mut previous = origin;
        let mut rest_point = origin;
        let mut horizontal = [0.0f32; 2];
        let mut vertical = 0.0f32;
        for (i, horizontal) in horizontal.iter_mut().enumerate() {
            let length = self.length[i];
            let p = &mut self.position[i];
            let v = &mut self.velocity[i];
            // The unrotated rest chain points down (+Y).
            rest_point[1] += length;
            self.rest[i] = rest_point;
            let delta = [previous[0] - p[0], previous[1] - p[1], previous[2] - p[2]];
            let squared = finite(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])?;
            if squared > length * length {
                let distance = squared.sqrt();
                if distance > 0.015625 {
                    let inverse_length = 1.0 / distance;
                    let normal = delta.map(|component| component * inverse_length);
                    let over = distance - length;
                    if i == 0 {
                        let impulse = over * self.elasticity * dt;
                        for c in 0..3 {
                            v[c] += normal[c] * impulse;
                        }
                    } else {
                        for c in 0..3 {
                            p[c] += normal[c] * over;
                        }
                        let dot = normal[0] * v[0] + normal[1] * v[1] + normal[2] * v[2];
                        let impulse = dot * (-self.bounce) * dt;
                        for c in 0..3 {
                            v[c] += normal[c] * impulse;
                        }
                    }
                }
            }
            v[0] += ground[0] * (self.gravity * dt);
            v[1] += ground[1] * (self.gravity * dt);
            // Wind is sampled at the knot before it moves, and is a velocity
            // impulse that does not depend on dt.
            if wind.active() {
                v[0] += wind.at(p[0]);
            }
            v[0] -= (v[0] * self.fx) * dt;
            v[1] -= (v[1] * self.fy) * dt;
            for c in 0..3 {
                p[c] = finite(p[c] + v[c] * dt)?;
            }
            *horizontal = collect((p[0] - self.rest[i][0]) * self.sx[i] * scale)?;
            if i == self.vertical_segment {
                vertical = collect((self.offset - (self.rest[i][1] - p[1])) * self.sy[i] * scale)?;
            }
            previous = *p;
        }
        let change = dt * 0.03125;
        self.amplitude = if vertical.abs() > 28.0 {
            let raised = self.amplitude + change;
            if 1.0 < raised {
                1.0
            } else {
                raised
            }
        } else {
            let lowered = self.amplitude - change;
            if lowered < 0.0 {
                0.0
            } else {
                lowered
            }
        };
        self.phase = (self.phase + (self.amplitude * self.bend_speed) * dt) % TAU;
        let flutter = self.phase.sin() * self.amplitude * self.bend_volume;
        // The tip drives `var_lr`, the middle knot `var_lrm`.
        Ok([
            finite(horizontal[1] + flutter)?,
            finite(horizontal[0] - flutter)?,
            vertical,
        ])
    }
}

#[derive(Clone, Copy, Debug)]
#[allow(clippy::large_enum_variant)] // Stored flat: nearly every control is a pendulum.
enum Solver {
    Bust(Bust),
    Pendulum(Pendulum),
}

#[derive(Clone, Copy, Debug)]
struct Control {
    solver: Solver,
    origin: Vec3,
    anchor: Point,
    previous_target: Point,
    first: bool,
}

impl Control {
    fn sample(
        &mut self,
        target: Point,
        frames: f32,
        scale: f32,
        ground: Point,
        wind: &Wind,
    ) -> Result<Vec3> {
        if self.first {
            self.first = false;
            self.anchor = [self.origin[0] - target[0], self.origin[1] - target[1]];
        } else {
            self.origin[0] = finite(self.anchor[0] + target[0])?;
            self.origin[1] = finite(self.anchor[1] + target[1])?;
        }
        match &mut self.solver {
            Solver::Bust(bust) => bust.integrate(self.origin, frames, scale, ground),
            Solver::Pendulum(pend) => pend.integrate(self.origin, frames, scale, ground, wind),
        }
    }

    fn advance(
        &mut self,
        target: Point,
        frames: f32,
        scale: f32,
        ground: Point,
        wind: &Wind,
    ) -> Result<Vec3> {
        let mut result;
        if self.first {
            result = self.sample(target, 0.0, scale, ground, wind)?;
        } else {
            let mut elapsed = 0.0f32;
            loop {
                let left = frames - elapsed;
                let step = if MAX_STEP < left { MAX_STEP } else { left };
                elapsed += step;
                let rate = elapsed / frames;
                let from = self.previous_target;
                let between = [
                    from[0] * (1.0 - rate) + target[0] * rate,
                    from[1] * (1.0 - rate) + target[1] * rate,
                ];
                result = self.sample(between, step, scale, ground, wind)?;
                if elapsed >= frames - f32::EPSILON {
                    break;
                }
            }
        }
        self.previous_target = target;
        if result.iter().all(|v| v.abs() <= 0.01) {
            result = [0.0; 3];
        }
        Ok(result)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Group {
    Bust,
    Hair,
    Parts,
}

impl Group {
    fn outputs(self) -> usize {
        if self == Group::Bust {
            2
        } else {
            3
        }
    }
}

#[derive(Clone, Debug)]
struct Binding {
    group: Group,
    point: String,
    /// Output variables; the third is unused for a bust.
    names: [String; 3],
}

impl Binding {
    fn outputs(&self) -> &[String] {
        &self.names[..self.group.outputs()]
    }
}

fn force_channel() -> Transition {
    Transition::channel(2, [0.0; 4])
}

#[derive(Clone, Debug)]
pub(crate) struct Physics {
    base_scale: f32,
    wind: Wind,
    forces: [Option<Transition>; 3],
    offsets: [Point; 3],
    bindings: Vec<Binding>,
    controls: Vec<Control>,
    loaded: Vec<Control>,
    output: BTreeMap<String, f32>,
}

impl Physics {
    pub(crate) fn new(metadata: &Value) -> Result<Self> {
        let mut physics = Self {
            base_scale: 1.0,
            wind: Wind::default(),
            forces: [None, None, None],
            offsets: [[0.0; 2]; 3],
            bindings: Vec::new(),
            controls: Vec::new(),
            loaded: Vec::new(),
            output: BTreeMap::new(),
        };
        physics.add(metadata, "bustControl", Group::Bust)?;
        physics.add(metadata, "hairControl", Group::Hair)?;
        physics.add(metadata, "partsControl", Group::Parts)?;
        physics.loaded = physics.controls.clone();
        if let Some(scale) = metadata.find("scale") {
            let factor = number(scale)?;
            if !physics.is_empty() && factor == 0.0 {
                return Err(Error::invalid("zero E-mote model physics scale"));
            }
            physics.base_scale = factor;
        }
        Ok(physics)
    }

    fn add(&mut self, metadata: &Value, key: &str, group: Group) -> Result<()> {
        let list = match metadata.find(key) {
            None | Some(Value::Null) => return Ok(()),
            Some(v) => v.as_array().filter(|list| list.len() <= MAX_CONTROLS),
        };
        let list = list.ok_or_else(|| Error::invalid("invalid E-mote physics control list"))?;
        for record in list {
            if !enabled(record)? {
                continue;
            }
            if self.controls.len() == MAX_CONTROLS {
                return Err(Error::limit("E-mote physics control budget exceeded"));
            }
            let param = field(record, "param")?;
            let mut binding = Binding {
                group,
                point: name(record, "baseLayer")?,
                names: [
                    name(record, "var_lr")?,
                    name(record, "var_ud")?,
                    String::new(),
                ],
            };
            let origin = vector(field(param, "op")?)?;
            let solver = if group == Group::Bust {
                Solver::Bust(Bust::read(record, param)?)
            } else {
                binding.names = [
                    name(record, "var_lr")?,
                    name(record, "var_lrm")?,
                    name(record, "var_ud")?,
                ];
                Solver::Pendulum(Pendulum::read(record, param)?)
            };
            self.bindings.push(binding);
            self.controls.push(Control {
                solver,
                origin,
                anchor: [0.0; 2],
                previous_target: [0.0; 2],
                first: true,
            });
        }
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.controls.is_empty()
    }

    /// Latest outputs, by variable name.
    pub(crate) fn variables(&self) -> &BTreeMap<String, f32> {
        &self.output
    }

    /// Unique point labels used by the controls.
    pub(crate) fn point_labels(&self) -> Vec<String> {
        let labels: BTreeSet<&String> = self.bindings.iter().map(|b| &b.point).collect();
        labels.into_iter().cloned().collect()
    }

    /// Restores the loaded controllers; step and skip use this.
    pub(crate) fn reset(&mut self) {
        let zero = self
            .bindings
            .iter()
            .flat_map(|b| b.outputs().iter().map(|n| (n.clone(), 0.0)))
            .collect();
        for force in self.forces.iter_mut().flatten() {
            force.skip();
        }
        self.offsets = [[0.0; 2]; 3];
        self.controls.clone_from(&self.loaded);
        self.output = zero;
    }

    pub(crate) fn start_wind(
        &mut self,
        start: f32,
        goal: f32,
        speed: f32,
        low: f32,
        high: f32,
    ) -> Result<()> {
        self.wind
            .start(start, goal, speed, low, high, self.base_scale)
    }

    pub(crate) fn stop_wind(&mut self) {
        self.wind.stop();
    }

    /// Takes over wind and outer forces. Knots, accumulated force offsets and
    /// the control graph stay with this model.
    pub(crate) fn assign_controls(&mut self, source: &Physics) -> Result<()> {
        self.wind
            .assign_configuration(&source.wind, self.base_scale)?;
        for (force, from) in self.forces.iter_mut().zip(&source.forces) {
            if from.is_some() {
                force.clone_from(from);
            } else if force.is_some() {
                *force = Some(force_channel());
            }
        }
        Ok(())
    }

    /// Unknown group names are ignored.
    pub(crate) fn set_outer_force(
        &mut self,
        group: &str,
        x: f32,
        y: f32,
        duration: f32,
        easing: f32,
        append: bool,
    ) -> Result<()> {
        let Some(index) = GROUP_NAMES.iter().position(|&n| n == group) else {
            return Ok(());
        };
        finite(easing)?;
        let value = [finite(x)?, finite(y)?, 0.0, 0.0];
        let command = Transition::eased_command(value, finite(duration)?, easing)?;
        self.forces[index]
            .get_or_insert_with(force_channel)
            .set_command(command, append)
    }

    pub(crate) fn outer_force(&self, group: &str) -> Point {
        GROUP_NAMES
            .iter()
            .position(|&n| n == group)
            .and_then(|i| self.forces[i].as_ref())
            .map_or([0.0; 2], |receiver| {
                let current = &receiver.state().current;
                [current[0], current[1]]
            })
    }

    /// Steps the solvers. Nothing changes if it fails.
    pub(crate) fn advance(
        &mut self,
        frames: f32,
        points: &BTreeMap<String, [f32; 2]>,
        input: &PhysicsInput,
    ) -> Result<()> {
        let &PhysicsInput {
            player_x,
            player_y,
            hair_scale,
            bust_scale,
            player_scale,
            parts_scale,
            rotation,
            outer_rotation,
        } = input;
        if finite(frames)? < 0.0 || frames > MAX_STEPS * MAX_STEP {
            return Err(Error::limit("E-mote physics step budget exceeded"));
        }
        if frames == 0.0 {
            self.output.clear();
            return Ok(());
        }
        for v in [player_x, player_y, hair_scale, bust_scale, parts_scale] {
            finite(v)?;
        }
        let angle = finite(finite(rotation)? + finite(outer_rotation)?)?;
        let ground = [angle.sin(), angle.cos()];
        let (sn, cs) = (rotation.sin(), rotation.cos());
        let rotate_point = outer_rotation.abs() > f32::EPSILON;
        let outer_sin = if rotate_point {
            outer_rotation.sin()
        } else {
            0.0
        };
        let outer_cos = if rotate_point {
            outer_rotation.cos()
        } else {
            1.0
        };
        // The force velocity advances once for the whole delta; the substeps
        // below interpolate between the old and new accumulated targets.
        let mut forces = self.forces.clone();
        let mut offsets = self.offsets;
        for (force, offset) in forces.iter_mut().zip(&mut offsets) {
            let Some(force) = force else { continue };
            force.tick(frames)?;
            let velocity = force.state().current;
            for axis in 0..2 {
                offset[axis] = finite(offset[axis] + velocity[axis] * frames)?;
            }
        }
        let mut wind = self.wind.clone();
        wind.advance(frames)?;
        let mut controls = self.controls.clone();
        let mut output = BTreeMap::new();
        if controls
            .first()
            .is_some_and(|c| c.first || frames > f32::EPSILON)
        {
            let inverse_scale = finite(1.0 / (self.base_scale * finite(player_scale)?))?;
            for (control, binding) in controls.iter_mut().zip(&self.bindings) {
                let mut target = offsets[binding.group as usize];
                if let Some(point) = points.get(&binding.point) {
                    let x = point[0] * (player_scale * cs) - point[1] * (player_scale * sn);
                    let y = point[0] * (player_scale * sn) + point[1] * (player_scale * cs);
                    let mut world_x = x + player_x;
                    let mut world_y = y + player_y;
                    if rotate_point {
                        let dx = world_x - player_x;
                        let dy = world_y - player_y;
                        world_x = player_x + (outer_cos * dx - outer_sin * dy);
                        world_y = player_y + (outer_sin * dx + outer_cos * dy);
                    }
                    target[0] = finite(world_x * inverse_scale + target[0])?;
                    target[1] = finite(world_y * inverse_scale + target[1])?;
                }
                let scale = match binding.group {
                    Group::Bust => bust_scale,
                    Group::Hair => hair_scale,
                    Group::Parts => parts_scale,
                };
                let values = control.advance(target, frames, scale, ground, &wind)?;
                for (name, value) in binding.outputs().iter().zip(values) {
                    output.insert(name.clone(), value);
                }
            }
        }
        self.forces = forces;
        self.offsets = offsets;
        self.wind = wind;
        self.controls = controls;
        self.output = output;
        Ok(())
    }

    pub(crate) fn state(&self) -> Result<Value> {
        let mut forces = Vec::with_capacity(3);
        for (force, offset) in self.forces.iter().zip(&self.offsets) {
            let mut row = BTreeMap::new();
            row.insert("offset".into(), state::pack(offset)?);
            if let Some(force) = force {
                row.insert("channel".into(), state::transition_state(force)?);
            }
            forces.push(Value::Object(row));
        }
        let mut controls = Vec::with_capacity(self.controls.len());
        for (c, binding) in self.controls.iter().zip(&self.bindings) {
            let mut row: BTreeMap<String, Value> = BTreeMap::new();
            let group = f64::from(binding.group as u32);
            row.insert("group".into(), state::number(group)?);
            row.insert("point".into(), state::text(binding.point.clone()));
            let first = if c.first { 1.0 } else { 0.0 };
            row.insert("first".into(), state::number(first)?);
            row.insert("origin".into(), state::pack(&c.origin)?);
            row.insert("anchor".into(), state::pack(&c.anchor)?);
            row.insert("previous".into(), state::pack(&c.previous_target)?);
            match &c.solver {
                Solver::Bust(b) => {
                    row.insert("position".into(), state::pack(&b.position)?);
                    row.insert("velocity".into(), state::pack(&b.velocity)?);
                }
                Solver::Pendulum(p) => {
                    row.insert("position".into(), knot_vectors(&p.position)?);
                    row.insert("velocity".into(), knot_vectors(&p.velocity)?);
                    row.insert("rest".into(), knot_vectors(&p.rest)?);
                    row.insert("flutter".into(), state::pack(&[p.phase, p.amplitude])?);
                }
            }
            controls.push(Value::Object(row));
        }
        let mut output = BTreeMap::new();
        for (name, &value) in &self.output {
            output.insert(name.clone(), state::number(f64::from(value))?);
        }
        let mut root = BTreeMap::new();
        root.insert("wind".into(), self.wind.state()?);
        root.insert("controls".into(), Value::Array(controls));
        root.insert("forces".into(), Value::Array(forces));
        root.insert("output".into(), Value::Object(output));
        Ok(Value::Object(root))
    }

    pub(crate) fn restore(&mut self, root: &Value) -> Result<()> {
        let mut next = self.clone();
        next.wind
            .restore(state::field(root, "wind")?, next.base_scale)?;
        let forces = array(state::field(root, "forces")?, next.forces.len())?;
        for ((force, offset), row) in next.forces.iter_mut().zip(&mut next.offsets).zip(forces) {
            *offset = state::unpack::<2>(state::field(row, "offset")?)?;
            *force = None;
            if let Some(channel) = row.find("channel") {
                let restored = state::transition_from_state(channel)?;
                require(restored.state().dimension == 2)?;
                *force = Some(restored);
            } else {
                require(offset[0] == 0.0 && offset[1] == 0.0)?;
            }
        }
        let rows = array(state::field(root, "controls")?, next.controls.len())?;
        next.controls.clone_from(&next.loaded);
        let mut allowed = BTreeSet::new();
        for ((c, binding), row) in next.controls.iter_mut().zip(&next.bindings).zip(rows) {
            let point = state::field(row, "point")?;
            require(
                state::integer(state::field(row, "group")?, 2)? == binding.group as u32
                    && point.as_str() == Some(binding.point.as_str()),
            )?;
            allowed.extend(binding.outputs().iter().map(String::as_str));
            c.first = state::integer(state::field(row, "first")?, 1)? != 0;
            c.origin = state::unpack::<3>(state::field(row, "origin")?)?;
            c.anchor = state::unpack::<2>(state::field(row, "anchor")?)?;
            c.previous_target = state::unpack::<2>(state::field(row, "previous")?)?;
            match &mut c.solver {
                Solver::Bust(b) => {
                    b.position = state::unpack::<3>(state::field(row, "position")?)?;
                    b.velocity = state::unpack::<3>(state::field(row, "velocity")?)?;
                }
                Solver::Pendulum(p) => {
                    p.position = read_knots(state::field(row, "position")?)?;
                    p.velocity = read_knots(state::field(row, "velocity")?)?;
                    p.rest = read_knots(state::field(row, "rest")?)?;
                    [p.phase, p.amplitude] = state::unpack::<2>(state::field(row, "flutter")?)?;
                }
            }
        }
        let output = state::field(root, "output")?.as_object();
        require(output.is_some_and(|o| o.len() <= allowed.len()))?;
        let mut restored = BTreeMap::new();
        for (name, value) in output.into_iter().flatten() {
            require(allowed.contains(name.as_str()))?;
            restored.insert(name.clone(), state::finite(value)?);
        }
        next.output = restored;
        *self = next;
        Ok(())
    }
}

fn array(v: &Value, length: usize) -> Result<&[Value]> {
    let items = v.as_array().filter(|a| a.len() == length);
    require(items.is_some())?;
    Ok(items.unwrap_or_default())
}

fn knot_vectors(knots: &Knots) -> Result<Value> {
    Ok(Value::Array(vec![
        state::pack(&knots[0])?,
        state::pack(&knots[1])?,
    ]))
}

fn read_knots(v: &Value) -> Result<Knots> {
    let rows = array(v, 2)?;
    Ok([state::unpack::<3>(&rows[0])?, state::unpack::<3>(&rows[1])?])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object<const N: usize>(items: [(&str, Value); N]) -> Value {
        Value::Object(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }

    fn bust_metadata() -> Value {
        let zero = || object(["x", "y", "z"].map(|k| (k, Value::Int(0))));
        let param = object([
            ("op", zero()),
            ("p", zero()),
            ("pv", zero()),
            ("ofs", Value::Int(0)),
        ]);
        let record = object([
            ("enabled", Value::Bool(true)),
            ("baseLayer", Value::String("chest".into())),
            ("var_lr", Value::String("lr".into())),
            ("var_ud", Value::String("ud".into())),
            ("param", param),
            ("gravity", Value::Int(0)),
            ("spring", Value::Real(0.1)),
            ("friction", Value::Real(0.1)),
            ("scale_x", Value::Int(1)),
            ("scale_y", Value::Int(1)),
        ]);
        object([("bustControl", Value::Array(vec![record]))])
    }

    fn input() -> PhysicsInput {
        PhysicsInput {
            player_x: 0.0,
            player_y: 0.0,
            hair_scale: 1.0,
            bust_scale: 1.0,
            player_scale: 1.0,
            parts_scale: 1.0,
            rotation: 0.0,
            outer_rotation: 0.0,
        }
    }

    #[test]
    fn moving_the_anchor_swings_the_bust_and_reset_clears_it() {
        let mut physics = Physics::new(&bust_metadata()).unwrap();
        let mut points = BTreeMap::from([("chest".to_owned(), [0.0, 0.0])]);
        physics.advance(1.0, &points, &input()).unwrap();
        assert_eq!(physics.variables()["lr"], 0.0);
        points.insert("chest".to_owned(), [20.0, 0.0]);
        physics.advance(1.0, &points, &input()).unwrap();
        assert!(physics.variables()["lr"] < 0.0);
        let saved = physics.state().unwrap();
        physics.reset();
        assert_eq!(physics.variables()["lr"], 0.0);
        physics.restore(&saved).unwrap();
        assert_eq!(physics.state().unwrap(), saved);
    }

    #[test]
    fn a_zero_step_publishes_nothing_and_a_negative_one_fails() {
        let mut physics = Physics::new(&bust_metadata()).unwrap();
        physics.advance(1.0, &BTreeMap::new(), &input()).unwrap();
        physics.advance(0.0, &BTreeMap::new(), &input()).unwrap();
        assert!(physics.variables().is_empty());
        assert!(physics.advance(-1.0, &BTreeMap::new(), &input()).is_err());
    }
}
