// SPDX-License-Identifier: GPL-3.0-or-later
//! Automatic blinking, applied on top of the authored eye value.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::state;
use crate::value::Value;

type Random = [u32; 4];

const SEED: Random = [123_456_789, 362_436_069, 521_288_629, 0];

fn next_word(words: &mut Random) -> u32 {
    let t = words[0] ^ (words[0] << 11);
    let next = words[3] ^ (words[3] >> 19) ^ t ^ (t >> 8);
    *words = [words[1], words[2], words[3], next];
    next
}

/// Seeded from whole seconds. Each player keeps its own copy, so cloning or
/// restoring one cannot advance a sibling's generator.
fn initial_random_state() -> Random {
    static SEEDS: Mutex<Option<Random>> = Mutex::new(None);
    let mut guard = SEEDS.lock().unwrap_or_else(|e| e.into_inner());
    let seeds = guard.get_or_insert_with(|| {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let mut seeds = SEED;
        seeds[3] = now.map_or(0, |d| d.as_secs() as u32);
        seeds
    });
    let mut out = SEED;
    out[3] = next_word(seeds);
    out
}

fn numeric(item: &Value, name: &str) -> Result<f32> {
    let n = match item.find(name) {
        Some(Value::Int(n)) => *n as f64 as f32,
        Some(Value::Real(n)) => *n as f32,
        _ => return Err(Error::invalid("missing or nonnumeric E-mote eye parameter")),
    };
    if n.is_finite() {
        Ok(n)
    } else {
        Err(Error::invalid("nonfinite E-mote eye parameter"))
    }
}

fn boolean(object: &Value, key: &str) -> Result<bool> {
    match object.find(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(Value::Int(n)) => Ok(*n != 0),
        Some(_) => Err(Error::invalid("invalid E-mote eye flag")),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Phase {
    #[default]
    Interval,
    Closing,
    Hold,
    Opening,
}

#[derive(Clone, Debug)]
struct Eye {
    label: String,
    begin: f32,
    end: f32,
    minimum: f32,
    maximum: f32,
    duration: f32,
    position: f32,
    timer: f32,
    active: bool,
    phase: Phase,
}

impl Eye {
    fn next_interval(&mut self, random: &mut Random) {
        let fraction = (next_word(random) & 0x7f_ffff) as f32 * f32::EPSILON;
        self.timer = self.minimum + (self.maximum - self.minimum) * fraction;
    }

    fn advance(&mut self, dt: f32, random: &mut Random) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        // A phase boundary dispatches again with the original dt, including
        // the first closing and opening steps.
        for _ in 0..128 {
            match self.phase {
                Phase::Interval => {
                    self.timer -= dt;
                    if self.timer > 0.0 {
                        return Ok(());
                    }
                    self.phase = Phase::Closing;
                }
                Phase::Closing => {
                    self.position += ((dt * 2.5) / self.duration) * (self.end - self.begin);
                    if self.position < self.end {
                        return Ok(());
                    }
                    self.position = self.end;
                    self.timer = self.duration / 5.0;
                    self.phase = Phase::Hold;
                }
                Phase::Hold => {
                    self.timer -= dt;
                    if self.timer > 0.0 {
                        return Ok(());
                    }
                    self.phase = Phase::Opening;
                    self.next_interval(random);
                }
                Phase::Opening => {
                    self.position -= ((dt * 2.5) / self.duration) * (self.end - self.begin);
                    if self.position > self.begin {
                        return Ok(());
                    }
                    self.position = self.begin;
                    self.phase = Phase::Interval;
                }
            }
        }
        Err(Error::limit(
            "eye-control phase advance exceeds bounded work",
        ))
    }

    fn sample(&self, authored: f32) -> f32 {
        if authored < self.begin || authored > self.end {
            return authored;
        }
        authored + (self.end - authored) * (self.position - self.begin) / (self.end - self.begin)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BlinkControls {
    eyes: Vec<Eye>,
    random: Random,
}

impl Default for BlinkControls {
    fn default() -> Self {
        Self {
            eyes: Vec::new(),
            random: SEED,
        }
    }
}

impl BlinkControls {
    pub(crate) fn new(metadata: &Value) -> Result<Self> {
        let mut out = Self::default();
        let Some(list) = metadata.find("eyeControl").filter(|l| !l.is_null()) else {
            return Ok(out);
        };
        let list = list
            .as_array()
            .filter(|l| l.len() <= 128)
            .ok_or_else(|| Error::invalid("invalid eye-control list"))?;
        for record in list {
            if !boolean(record, "enabled")? {
                continue;
            }
            let label = record.find("label").and_then(Value::as_str);
            let label = label
                .filter(|l| !l.is_empty())
                .ok_or_else(|| Error::invalid("invalid eye-control variable name"))?;
            let mut eye = Eye {
                label: label.to_owned(),
                begin: numeric(record, "beginFrame")?,
                end: numeric(record, "endFrame")?,
                minimum: numeric(record, "blinkIntervalMin")?,
                maximum: numeric(record, "blinkIntervalMax")?,
                duration: numeric(record, "blinkFrameCount")?,
                position: 0.0,
                timer: 0.0,
                active: false,
                phase: Phase::Interval,
            };
            // All fields are finite here.
            if eye.end <= eye.begin
                || eye.duration <= 0.0
                || eye.minimum < 0.0
                || eye.maximum < eye.minimum
                || eye.maximum <= 0.0
                || !(eye.end - eye.begin).is_finite()
                || eye.begin.trunc() != eye.begin
                || eye.end.trunc() != eye.end
            {
                return Err(Error::unsupported("unsupported eye-control interval"));
            }
            eye.position = eye.begin;
            eye.active = boolean(record, "blinkEnabled")?;
            if out.eyes.is_empty() {
                out.random = initial_random_state();
            }
            eye.next_interval(&mut out.random);
            out.eyes.push(eye);
        }
        Ok(out)
    }

    pub(crate) fn enabled(&self) -> bool {
        self.eyes.iter().any(|e| e.active)
    }

    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        for eye in &mut self.eyes {
            if eye.active == enabled {
                continue;
            }
            eye.active = enabled;
            if !enabled {
                eye.phase = Phase::Interval;
                eye.position = eye.begin;
                eye.next_interval(&mut self.random);
            }
        }
    }

    pub(crate) fn share_random_state(&mut self, source: &Self) {
        self.random = source.random;
    }

    pub(crate) fn advance(&mut self, frames: f32) -> Result<()> {
        if !frames.is_finite() || frames < 0.0 {
            return Err(Error::invalid("invalid eye-control advance"));
        }
        if frames == 0.0 || self.eyes.is_empty() {
            return Ok(());
        }
        let can_spin = |e: &Eye| e.active && frames >= e.minimum && frames >= e.duration / 2.5;
        if !self.eyes.iter().any(can_spin) {
            for eye in &mut self.eyes {
                eye.advance(frames, &mut self.random)?;
            }
            return Ok(());
        }
        // Only this case can hit the work limit: apply all or nothing.
        let mut staged = self.clone();
        for eye in &mut staged.eyes {
            eye.advance(frames, &mut staged.random)?;
        }
        *self = staged;
        Ok(())
    }

    /// The value to show for `name`. The last eye with that name wins.
    pub(crate) fn value(&self, name: &str, authored: f32) -> f32 {
        let eye = self.eyes.iter().rev().find(|e| e.label == name);
        eye.map_or(authored, |e| e.sample(authored))
    }

    pub(crate) fn apply(&self, variables: &mut BTreeMap<String, f32>) {
        if self.eyes.is_empty() {
            return;
        }
        for (name, value) in variables.iter_mut() {
            *value = self.value(name, *value);
        }
        for eye in self.eyes.iter().rev() {
            if !variables.contains_key(&eye.label) {
                variables.insert(eye.label.clone(), eye.sample(eye.begin));
            }
        }
    }

    pub(crate) fn state(&self) -> Result<Value> {
        let random = self.random.iter().map(|&w| state::number(w.into()));
        let rows = self.eyes.iter().map(|eye| {
            Ok(state::record([
                ("label", state::text(&*eye.label)),
                ("active", state::number(eye.active.into())?),
                ("phase", state::number((eye.phase as u32).into())?),
                ("position", state::number(eye.position.into())?),
                ("timer", state::number(eye.timer.into())?),
                (
                    "model",
                    state::pack(&[eye.begin, eye.end, eye.minimum, eye.maximum, eye.duration])?,
                ),
            ]))
        });
        Ok(state::record([
            ("random", Value::Array(random.collect::<Result<_>>()?)),
            ("eyes", Value::Array(rows.collect::<Result<_>>()?)),
        ]))
    }

    pub(crate) fn restore(&mut self, snapshot: &Value) -> Result<()> {
        let random = state::field(snapshot, "random")?;
        let rows = state::field(snapshot, "eyes")?;
        let (Some(random), Some(rows)) = (random.as_array(), rows.as_array()) else {
            return Err(Error::argument(
                "blink state has a different controller layout",
            ));
        };
        if random.len() != self.random.len() || rows.len() != self.eyes.len() {
            return Err(Error::argument(
                "blink state has a different controller layout",
            ));
        }
        let mut copy = self.clone();
        for (word, saved) in copy.random.iter_mut().zip(random) {
            *word = state::integer(saved, u32::MAX)?;
        }
        if copy.random == [0; 4] {
            return Err(Error::argument("invalid all-zero blink random state"));
        }
        for (eye, row) in copy.eyes.iter_mut().zip(rows) {
            if state::field(row, "label")?.as_str() != Some(&eye.label) {
                return Err(Error::argument(
                    "blink state label does not match its model",
                ));
            }
            let expected = [eye.begin, eye.end, eye.minimum, eye.maximum, eye.duration];
            let layout = state::field(row, "model")?.as_array();
            let layout = layout
                .filter(|l| l.len() == expected.len())
                .ok_or_else(|| Error::argument("invalid blink model layout"))?;
            for (saved, expected) in layout.iter().zip(expected) {
                if state::finite(saved)? != expected {
                    return Err(Error::argument(
                        "blink state belongs to another model configuration",
                    ));
                }
            }
            eye.active = state::flag(state::field(row, "active")?)?;
            eye.phase = match state::integer(state::field(row, "phase")?, 3)? {
                0 => Phase::Interval,
                1 => Phase::Closing,
                2 => Phase::Hold,
                _ => Phase::Opening,
            };
            eye.position = state::finite(state::field(row, "position")?)?;
            eye.timer = state::finite(state::field(row, "timer")?)?;
            if eye.position < eye.begin
                || eye.position > eye.end
                || (eye.phase == Phase::Interval && eye.position != eye.begin)
                || (eye.phase == Phase::Hold && eye.position != eye.end)
                || (!eye.active && eye.phase != Phase::Interval)
            {
                return Err(Error::argument(
                    "invalid blink envelope state for this model",
                ));
            }
        }
        *self = copy;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_holds_and_opens() {
        let eye = state::record([
            ("enabled", Value::Bool(true)),
            ("blinkEnabled", Value::Bool(true)),
            ("label", state::text("eye")),
            ("beginFrame", Value::Int(0)),
            ("endFrame", Value::Int(10)),
            ("blinkIntervalMin", Value::Int(4)),
            ("blinkIntervalMax", Value::Int(4)),
            ("blinkFrameCount", Value::Int(10)),
        ]);
        let metadata = state::record([("eyeControl", Value::Array(vec![eye]))]);
        let mut blink = BlinkControls::new(&metadata).unwrap();
        blink.advance(3.0).unwrap();
        assert_eq!(blink.value("eye", 0.0), 0.0);
        // The interval ends and closing starts with the same delta.
        blink.advance(1.0).unwrap();
        assert_eq!(blink.value("eye", 0.0), 2.5);
        // Closes, outlasts the hold and starts opening, all on one delta.
        blink.advance(3.0).unwrap();
        assert_eq!(blink.value("eye", 0.0), 2.5);
        blink.advance(1.0).unwrap();
        assert_eq!(blink.value("eye", 0.0), 0.0);
        // A delta that never lets a phase wait hits the work limit and
        // changes nothing.
        let before = blink.state().unwrap();
        assert!(blink.advance(5.0).is_err());
        assert_eq!(blink.state().unwrap(), before);
        assert_eq!(blink.value("eye", 11.0), 11.0);
        blink.advance(2.0).unwrap();
        let saved = blink.state().unwrap();
        blink.set_enabled(false);
        assert_eq!(blink.value("eye", 0.0), 0.0);
        blink.restore(&saved).unwrap();
        assert_eq!(blink.state().unwrap(), saved);
    }
}
