// SPDX-License-Identifier: GPL-3.0-or-later
//! Mouth, orbit and selector controls of a player.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::error::{Error, Result};
use crate::state;
use crate::transition::{Channels, Transition, TransitionCommand};
use crate::value::Value;

fn numeric(v: Option<&Value>) -> Result<f32> {
    match v {
        None | Some(Value::Null) => Ok(0.0),
        Some(Value::Bool(b)) => Ok(if *b { 1.0 } else { 0.0 }),
        Some(v) => state::finite(v),
    }
}

fn require(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::invalid("invalid PSB playback control"))
    }
}

fn valid_name(name: &str) -> bool {
    name.len() <= 4096 && !name.contains('\0')
}

fn label(row: &Value) -> Result<&str> {
    let name = state::field(row, "label")?.as_str();
    name.filter(|n| !n.is_empty() && valid_name(n))
        .ok_or_else(|| Error::invalid("invalid PSB playback control"))
}

fn array(v: &Value, cap: usize) -> Result<&[Value]> {
    v.as_array()
        .filter(|items| items.len() <= cap)
        .ok_or_else(|| Error::invalid("invalid PSB playback control"))
}

fn selected_index(v: f32) -> Result<i32> {
    require(v.is_finite())?;
    // `as` truncates and saturates.
    Ok(v as i32)
}

fn state_index(v: &Value) -> Result<i32> {
    let n = match *v {
        Value::Int(n) => n as f64,
        Value::Real(n) => n,
        _ => f64::NAN,
    };
    require(n >= f64::from(i32::MIN) && n <= f64::from(i32::MAX) && n == n.trunc())?;
    Ok(n as i32)
}

/// Integers keep their low 32 bits; reals saturate and NaN is 0.
fn initial_mouth_form(value: Option<&Value>) -> i32 {
    match value {
        Some(Value::Bool(b)) => i32::from(*b),
        Some(Value::Int(n)) => *n as i32,
        Some(Value::Real(n)) => *n as i32,
        _ => 0,
    }
}

#[derive(Clone, Debug)]
struct Pair {
    form_name: String,
    talk_name: String,
    form: i32,
    talk: Transition,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct MouthControls {
    pairs: Vec<Pair>,
    by_name: BTreeMap<String, usize>,
}

impl MouthControls {
    pub(crate) fn new(definitions: Option<&Value>) -> Result<Self> {
        let mut out = Self::default();
        let Some(definitions) = definitions.filter(|d| !d.is_null()) else {
            return Ok(out);
        };
        for row in array(definitions, 4096)? {
            if numeric(row.find("enabled"))? == 0.0 {
                continue;
            }
            let talk_name = match row.find("talkLabel") {
                None | Some(Value::Null) => "",
                Some(name) => {
                    let name = name.as_str().filter(|n| valid_name(n));
                    name.ok_or_else(|| Error::invalid("invalid PSB playback control"))?
                }
            };
            let pair = Pair {
                form_name: label(row)?.to_owned(),
                talk_name: talk_name.to_owned(),
                form: initial_mouth_form(row.find("beginFrame")),
                talk: Transition::channel(1, [0.0; 4]),
            };
            let index = out.pairs.len();
            out.by_name.entry(pair.form_name.clone()).or_insert(index);
            if !pair.talk_name.is_empty() {
                out.by_name.entry(pair.talk_name.clone()).or_insert(index);
            }
            out.pairs.push(pair);
        }
        Ok(out)
    }

    /// The form receiver takes the target at once; the talk receiver eases.
    pub(crate) fn command(
        &mut self,
        name: &str,
        command: TransitionCommand,
        append: bool,
    ) -> Result<()> {
        let pair = self
            .by_name
            .get(name)
            .and_then(|&i| self.pairs.get_mut(i))
            .ok_or_else(|| Error::argument("unregistered PSB mouth receiver"))?;
        if pair.form_name == name {
            pair.form = selected_index(command.target[0])?;
            Ok(())
        } else {
            pair.talk.set_command_scalar_equality(command, append)
        }
    }

    pub(crate) fn process(&mut self, frames: f32) -> Result<()> {
        for pair in &mut self.pairs {
            if pair.talk.animating() {
                pair.talk.tick(frames)?;
            }
        }
        Ok(())
    }

    pub(crate) fn publish(&self, buffer: &mut BTreeMap<String, f32>) {
        let mut put = |name: &str, value: f32| match buffer.get_mut(name) {
            Some(slot) => *slot = value,
            None => {
                buffer.insert(name.to_owned(), value);
            }
        };
        for pair in &self.pairs {
            put(&pair.form_name, pair.form as f32);
            if !pair.talk_name.is_empty() {
                put(&pair.talk_name, pair.talk.value());
            }
        }
    }

    pub(crate) fn skip(&mut self) {
        self.pairs.iter_mut().for_each(|p| p.talk.skip());
    }

    pub(crate) fn assign_controls(&mut self, source: &Self) {
        for from in &source.pairs {
            if let Some(to) = self
                .pairs
                .iter_mut()
                .find(|p| p.form_name == from.form_name)
            {
                to.form = from.form;
                to.talk = from.talk.clone();
            }
        }
    }

    /// Whether a mouth is talking that no timeline drives.
    pub(crate) fn animating(&self, owns: &dyn Fn(&str) -> bool) -> bool {
        self.pairs
            .iter()
            .any(|p| p.talk.animating() && !owns(&p.form_name) && !owns(&p.talk_name))
    }

    pub(crate) fn empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub(crate) fn state(&self) -> Result<Value> {
        let rows = self.pairs.iter().map(|pair| {
            Ok(state::record([
                ("label", state::text(&*pair.form_name)),
                ("talkLabel", state::text(&*pair.talk_name)),
                ("form", state::number(pair.form.into())?),
                ("talk", state::transition_state(&pair.talk)?),
            ]))
        });
        rows.collect::<Result<_>>().map(Value::Array)
    }

    /// Rows before a bad one stay applied.
    pub(crate) fn restore(&mut self, saved: &Value) -> Result<()> {
        let rows = array(saved, self.pairs.len())?;
        require(rows.len() == self.pairs.len())?;
        for (pair, row) in self.pairs.iter_mut().zip(rows) {
            let talk_name = state::field(row, "talkLabel")?;
            require(label(row)? == pair.form_name && talk_name.as_str() == Some(&pair.talk_name))?;
            let talk = state::transition_from_state(state::field(row, "talk")?)?;
            require(talk.state().dimension == 1)?;
            pair.form = state_index(state::field(row, "form")?)?;
            pair.talk = talk;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Orbit {
    label: String,
    interval: f32,
    phase: f32,
    first: bool,
    tween: bool,
    frames: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct OrbitControls {
    items: Vec<Orbit>,
}

impl OrbitControls {
    pub(crate) fn new(definitions: Option<&Value>) -> Result<Self> {
        let mut items = Vec::new();
        let Some(definitions) = definitions.filter(|d| !d.is_null()) else {
            return Ok(Self { items });
        };
        let mut remaining = 65536;
        for row in array(definitions, 4096)? {
            if numeric(row.find("enabled"))? == 0.0 {
                continue;
            }
            let label = label(row)?.to_owned();
            let interval = numeric(row.find("interval"))?;
            let tween = numeric(row.find("tween"))? != 0.0;
            let frames = array(state::field(row, "orbitFrameList")?, remaining)?;
            require(interval > 0.0 && !frames.is_empty())?;
            remaining -= frames.len();
            let frames = frames.iter().map(|v| numeric(Some(v)));
            items.push(Orbit {
                label,
                interval,
                phase: 0.0,
                first: true,
                tween,
                frames: frames.collect::<Result<_>>()?,
            });
        }
        Ok(Self { items })
    }

    /// Calls `write(label, value, duration)` for each orbit entering a new step.
    pub(crate) fn advance(
        &mut self,
        delta: f32,
        write: &mut dyn FnMut(&str, f32, f32) -> Result<()>,
    ) -> Result<()> {
        for orbit in &mut self.items {
            let n = orbit.frames.len() as f32;
            let interval = orbit.interval;
            let index_at = |phase: f32| -> Result<usize> {
                let scaled = phase * n / interval;
                require(scaled.is_finite() && scaled >= 0.0)?;
                Ok(scaled.min(n - 1.0) as usize)
            };
            let mut index = 0;
            if orbit.first {
                orbit.phase = 0.0;
                orbit.first = false;
            } else {
                let previous = index_at(orbit.phase)?;
                orbit.phase = (orbit.phase + delta) % interval;
                index = index_at(orbit.phase)?;
                if index == previous {
                    continue;
                }
            }
            let duration = if orbit.tween {
                (interval / n) * (index + 1) as f32 - orbit.phase
            } else {
                0.0
            };
            let value = orbit.frames.get(index).copied().unwrap_or_default();
            write(&orbit.label, value, duration)?;
        }
        Ok(())
    }

    pub(crate) fn empty(&self) -> bool {
        self.items.is_empty()
    }

    pub(crate) fn state(&self) -> Result<Value> {
        let rows = self.items.iter().map(|o| {
            Ok(state::record([
                ("enabled", state::number(1.0)?),
                ("label", state::text(&*o.label)),
                ("interval", state::number(o.interval.into())?),
                ("tween", state::number(o.tween.into())?),
                ("orbitFrameList", state::pack(&o.frames)?),
                ("first", state::number(o.first.into())?),
                ("phase", state::number(o.phase.into())?),
            ]))
        });
        rows.collect::<Result<_>>().map(Value::Array)
    }

    /// Replaces the orbits with the saved ones, definitions included.
    pub(crate) fn restore(&mut self, saved: &Value) -> Result<()> {
        let mut staged = Self::new(Some(saved))?;
        let rows = saved.as_array();
        let rows = rows
            .filter(|r| r.len() == staged.items.len())
            .ok_or_else(|| Error::invalid("invalid PSB playback control"))?;
        for (o, row) in staged.items.iter_mut().zip(rows) {
            o.first = state::flag(state::field(row, "first")?)?;
            o.phase = state::finite(state::field(row, "phase")?)?;
            require(o.phase >= 0.0 && o.phase < o.interval && (!o.first || o.phase == 0.0))?;
        }
        *self = staged;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Selection {
    value: i32,
    duration: f32,
    exponent: f32,
}

#[derive(Clone, Debug, Default)]
struct Playback {
    value: i32,
    rate: f32,
    phase: f32,
    running: bool,
    pending: VecDeque<Selection>,
}

#[derive(Clone, Debug)]
struct Choice {
    /// Empty when the option drives no transition variable.
    receiver: String,
    off: f32,
    on: f32,
}

#[derive(Clone, Debug)]
struct Selector {
    label: String,
    options: Vec<Choice>,
    playback: Playback,
}

fn receiver<'a>(channels: &'a mut Channels, name: &str) -> Result<&'a mut Transition> {
    channels
        .get_mut(name)
        .ok_or_else(|| Error::argument("missing E-mote selector channel"))
}

impl Selector {
    fn select(
        &mut self,
        value: i32,
        duration: f32,
        exponent: f32,
        channels: &mut Channels,
    ) -> Result<()> {
        self.playback.value = value;
        for (i, option) in self.options.iter().enumerate() {
            if option.receiver.is_empty() {
                continue;
            }
            let child = receiver(channels, &option.receiver)?;
            let target = if i as i32 == value {
                option.on
            } else {
                option.off
            };
            child.tick(0.0)?;
            let sample = child.value();
            if !child.animating() && (sample - target).abs() < f32::EPSILON {
                continue;
            }
            let span = option.on - option.off;
            let frames = if duration > 0.0 && span != 0.0 {
                ((sample - target) / span).abs() * duration
            } else {
                0.0
            };
            child.set_command(
                TransitionCommand {
                    target: [target, 0.0, 0.0, 0.0],
                    duration: frames,
                    exponent,
                },
                false,
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SelectorControls {
    selectors: Vec<Selector>,
    by_name: BTreeMap<String, usize>,
    owned: BTreeSet<String>,
}

impl SelectorControls {
    /// Reads `selectorControl` and selects the first option of each selector.
    /// Options named in `transitions` are owned and need a channel.
    pub(crate) fn initialize(
        &mut self,
        list: Option<&Value>,
        transitions: &BTreeSet<String>,
        channels: &mut Channels,
    ) -> Result<()> {
        let Some(list) = list.filter(|l| !l.is_null()) else {
            return Ok(());
        };
        let mut remaining = 65536;
        for row in array(list, 4096)? {
            if numeric(row.find("enabled"))? == 0.0 {
                continue;
            }
            let mut selector = Selector {
                label: label(row)?.to_owned(),
                options: Vec::new(),
                playback: Playback::default(),
            };
            if let Some(options) = row.find("optionList").filter(|o| !o.is_null()) {
                let options = array(options, remaining)?;
                remaining -= options.len();
                for entry in options {
                    let name = label(entry)?;
                    let mut choice = Choice {
                        receiver: String::new(),
                        off: numeric(entry.find("offValue"))?,
                        on: numeric(entry.find("onValue"))?,
                    };
                    if transitions.contains(name) {
                        choice.receiver = name.to_owned();
                        self.owned.insert(name.to_owned());
                    }
                    selector.options.push(choice);
                }
            }
            selector.select(0, 0.0, 1.0, channels)?;
            let index = self.selectors.len();
            self.by_name.entry(selector.label.clone()).or_insert(index);
            self.selectors.push(selector);
        }
        Ok(())
    }

    pub(crate) fn owns(&self, option: &str) -> bool {
        self.owned.contains(option)
    }

    pub(crate) fn animating(&self, label: &str) -> bool {
        self.by_name
            .get(label)
            .and_then(|&i| self.selectors.get(i))
            .is_some_and(|s| s.playback.running || !s.playback.pending.is_empty())
    }

    pub(crate) fn command(
        &mut self,
        label: &str,
        value: f32,
        duration: f32,
        exponent: f32,
        append: bool,
        channels: &mut Channels,
    ) -> Result<()> {
        let value = selected_index(value)?;
        let found = self.by_name.get(label);
        let Some(selector) = found.and_then(|&i| self.selectors.get_mut(i)) else {
            return Ok(());
        };
        let p = &mut selector.playback;
        if !append || duration <= 0.0 {
            p.pending.clear();
            p.running = false;
        }
        if duration <= 0.0 {
            return selector.select(value, 0.0, 1.0, channels);
        }
        require((1.0 / duration).is_finite())?;
        if p.pending.len() >= 1024 {
            return Err(Error::limit("PSB selector queue limit"));
        }
        p.pending.push_back(Selection {
            value,
            duration,
            exponent,
        });
        Ok(())
    }

    pub(crate) fn process(&mut self, frames: f32, channels: &mut Channels) -> Result<()> {
        for selector in &mut self.selectors {
            loop {
                if !selector.playback.running {
                    let Some(c) = selector.playback.pending.pop_front() else {
                        break;
                    };
                    selector.select(c.value, c.duration, c.exponent, channels)?;
                    let p = &mut selector.playback;
                    p.rate = 1.0 / c.duration;
                    p.phase = 0.0;
                    p.running = true;
                }
                let p = &mut selector.playback;
                p.phase += frames * p.rate;
                if p.phase - 1.0 < -0.0001 {
                    break;
                }
                p.phase = 1.0;
                p.running = false;
            }
            let value = selector.playback.value as f32;
            receiver(channels, &selector.label)?.set_command(
                TransitionCommand {
                    target: [value, 0.0, 0.0, 0.0],
                    duration: 0.0,
                    exponent: 1.0,
                },
                false,
            )?;
        }
        Ok(())
    }

    pub(crate) fn skip(&mut self, channels: &mut Channels) -> Result<()> {
        for selector in &mut self.selectors {
            let p = &selector.playback;
            if !p.pending.is_empty() || p.running {
                let value = p.pending.back().map_or(p.value, |c| c.value);
                selector.select(value, 0.0, 1.0, channels)?;
                selector.playback.pending.clear();
                selector.playback.running = false;
            }
        }
        Ok(())
    }

    pub(crate) fn assign_controls(&mut self, source: &Self) {
        for selector in &mut self.selectors {
            let from = source.by_name.get(&selector.label);
            if let Some(from) = from.and_then(|&i| source.selectors.get(i)) {
                selector.playback = from.playback.clone();
            }
        }
    }

    pub(crate) fn empty(&self) -> bool {
        self.selectors.is_empty()
    }

    pub(crate) fn state(&self) -> Result<Value> {
        let rows = self.selectors.iter().map(|selector| {
            let p = &selector.playback;
            let queue = p.pending.iter().map(|c| {
                Ok(Value::Array(vec![
                    state::number(c.value.into())?,
                    state::number(c.duration.into())?,
                    state::number(c.exponent.into())?,
                ]))
            });
            Ok(state::record([
                ("label", state::text(&*selector.label)),
                ("value", state::number(p.value.into())?),
                ("running", state::number(p.running.into())?),
                ("rate", state::number(p.rate.into())?),
                ("phase", state::number(p.phase.into())?),
                ("queue", Value::Array(queue.collect::<Result<_>>()?)),
            ]))
        });
        rows.collect::<Result<_>>().map(Value::Array)
    }

    /// Rows before a bad one stay applied.
    pub(crate) fn restore(&mut self, saved: &Value) -> Result<()> {
        let rows = array(saved, self.selectors.len())?;
        require(rows.len() == self.selectors.len())?;
        for (selector, row) in self.selectors.iter_mut().zip(rows) {
            require(label(row)? == selector.label)?;
            let mut p = Playback {
                value: state_index(state::field(row, "value")?)?,
                running: state::flag(state::field(row, "running")?)?,
                rate: state::finite(state::field(row, "rate")?)?,
                phase: state::finite(state::field(row, "phase")?)?,
                pending: VecDeque::new(),
            };
            require(
                p.phase >= 0.0
                    && p.phase <= 1.0
                    && p.rate >= 0.0
                    && (!p.running || (p.rate > 0.0 && p.phase < 1.0)),
            )?;
            for row in array(state::field(row, "queue")?, 1024)? {
                let Some([value, duration, exponent]) = row.as_array() else {
                    return require(false);
                };
                let c = Selection {
                    value: state_index(value)?,
                    duration: state::finite(duration)?,
                    exponent: state::finite(exponent)?,
                };
                require(c.duration > 0.0 && (1.0 / c.duration).is_finite() && c.exponent > 0.0)?;
                p.pending.push_back(c);
            }
            selector.playback = p;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{record, text};

    fn int(n: i64) -> Value {
        Value::Int(n)
    }

    #[test]
    fn orbit_writes_on_each_new_step() {
        let row = record([
            ("enabled", int(1)),
            ("label", text("o")),
            ("interval", int(10)),
            ("tween", int(1)),
            ("orbitFrameList", Value::Array(vec![int(3), int(4)])),
        ]);
        let mut orbits = OrbitControls::new(Some(&Value::Array(vec![row]))).unwrap();
        let mut log = Vec::new();
        for delta in [0.0, 1.0, 5.0, 5.0] {
            let mut write = |_: &str, v, d| {
                log.push((v, d));
                Ok(())
            };
            orbits.advance(delta, &mut write).unwrap();
        }
        assert_eq!(log, [(3.0, 5.0), (4.0, 4.0), (3.0, 4.0)]);
    }

    #[test]
    fn selector_drives_its_options() {
        let option = |name: &str| record([("label", text(name)), ("onValue", int(10))]);
        let row = record([
            ("enabled", int(1)),
            ("label", text("s")),
            ("optionList", Value::Array(vec![option("a"), option("b")])),
        ]);
        let mut channels: Channels = ["s", "a", "b"]
            .map(|n| (n.to_owned(), Transition::channel(1, [0.0; 4])))
            .into();
        let owned = ["a", "b"].map(String::from).into();
        let mut selectors = SelectorControls::default();
        let list = Value::Array(vec![row]);
        selectors
            .initialize(Some(&list), &owned, &mut channels)
            .unwrap();
        assert_eq!(channels["a"].value(), 10.0);
        selectors
            .command("s", 1.0, 4.0, 1.0, false, &mut channels)
            .unwrap();
        selectors.process(2.0, &mut channels).unwrap();
        assert!(selectors.animating("s"));
        assert_eq!(channels["s"].value(), 1.0);
        selectors.skip(&mut channels).unwrap();
        assert_eq!(channels["b"].value(), 10.0);
        assert_eq!(channels["a"].value(), 0.0);
    }
}
