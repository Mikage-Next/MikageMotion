// SPDX-License-Identifier: GPL-3.0-or-later
//! Eye and eyebrow expressions: travel over a graph of frame intervals.

use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::state;
use crate::value::Value;

type Segment = (f32, f32);

fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::invalid("invalid E-mote eye or eyebrow graph"))
    }
}

fn length(array: &Value, maximum: usize) -> Result<&[Value]> {
    let Some(items) = array.as_array() else {
        return Err(Error::invalid("invalid E-mote eye or eyebrow graph"));
    };
    if items.len() > maximum {
        return Err(Error::limit("E-mote expression graph limit"));
    }
    Ok(items)
}

/// Set key of a frame number; both zeros are the same frame.
fn key(frame: f32) -> u32 {
    (frame + 0.0).to_bits()
}

#[derive(Debug)]
struct Layout {
    initial: f32,
    edges: Vec<Segment>,
    /// Groups of frame numbers joined without interpolation.
    nodes: Vec<Vec<f32>>,
}

impl Layout {
    fn edge(&self, value: f32) -> Option<usize> {
        self.edges.iter().position(|e| e.0 <= value && value <= e.1)
    }

    fn route(
        &self,
        from: f32,
        target: f32,
        result: &mut VecDeque<Segment>,
        distance: &mut f32,
    ) -> Result<()> {
        let mut path: VecDeque<Segment> = VecDeque::new();
        let mut previous: Vec<f32> = Vec::new();
        let mut passed = BTreeSet::new();
        let destination = self.edge(target);
        let mut current = self.edge(from);
        let (mut at, mut cost, mut best) = (from, 0.0f32, 99999.0f32);
        let mut right = true;
        let mut candidates = 0;
        let mut count = 0;
        // Visited frames are kept across alternative paths. After a failure the
        // search backs up and tries the same end at the predecessor.
        while let (Some(here), Some(goal)) = (current, destination) {
            if count >= 65536 {
                return Err(Error::limit("E-mote graph search limit"));
            }
            count += 1;
            let edge = self.edges[here];
            if here == goal {
                let length = cost + (target - at).abs();
                if length < best {
                    best = length;
                    result.clone_from(&path);
                    result.push_back((at, target));
                }
                candidates += 1;
                if candidates == 10 || previous.is_empty() {
                    break;
                }
                passed.remove(&key(edge.0));
                passed.remove(&key(edge.1));
                path.clear();
                previous.clear();
                cost = 0.0;
                at = from;
                current = self.edge(from);
                right = true;
                continue;
            }
            let mut departure = if right { edge.1 } else { edge.0 };
            let exact = self.nodes.iter().find(|g| g.contains(&departure));
            let next = |group: &[f32], passed: &BTreeSet<u32>| {
                let point = group.iter().find(|&&f| !passed.contains(&key(f)));
                point.map_or(-1.0, |&f| f)
            };
            let mut arrival = -1.0;
            if let Some(group) = exact {
                passed.insert(key(departure));
                arrival = next(group, &passed);
            }
            if arrival == -1.0 {
                if let Some(back) = previous.pop() {
                    at = back;
                    if let Some(segment) = path.pop_back() {
                        cost -= (segment.1 - segment.0).abs();
                    }
                    current = self.edge(at);
                    continue;
                }
                if right {
                    right = false;
                    continue;
                }
                let interior = self
                    .nodes
                    .iter()
                    .find(|g| g.iter().any(|&f| f >= edge.0 && f <= edge.1));
                let Some(group) = interior else { break };
                departure = next(group, &passed);
                passed.insert(key(departure));
                arrival = next(group, &passed);
                if arrival == -1.0 {
                    break;
                }
            }
            passed.insert(key(arrival));
            previous.push(at);
            path.push_back((at, departure));
            cost += (departure - at).abs();
            at = arrival;
            current = self.edge(at);
        }
        if result.is_empty() {
            result.push_back((target, target));
            *distance = 0.0;
        } else {
            *distance = best;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Command {
    target: f32,
    duration: f32,
    exponent: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct GraphControl {
    layout: Arc<Layout>,
    pending: VecDeque<Command>,
    segments: VecDeque<Segment>,
    total: f32,
    travelled: f32,
    rate: f32,
    exponent: f32,
    on_segment: bool,
}

impl GraphControl {
    pub(crate) fn new(row: &Value) -> Result<Self> {
        let mut layout = Layout {
            initial: 0.0,
            edges: Vec::new(),
            nodes: Vec::new(),
        };
        if let Some(begin) = row.find("beginFrame") {
            layout.initial = state::finite(begin)?.trunc();
        }
        if let Some(edges) = row.find("edge").filter(|e| !e.is_null()) {
            for item in length(edges, 4096)? {
                let Some([first, second, ..]) = item.as_array() else {
                    return Err(Error::invalid("invalid E-mote eye or eyebrow graph"));
                };
                let edge = (state::finite(first)?, state::finite(second)?);
                layout.edges.push(edge);
            }
        }
        if let Some(nodes) = row.find("node").filter(|n| !n.is_null()) {
            let mut remaining = 65536;
            for item in length(nodes, 4096)? {
                let group = length(item, remaining)?;
                remaining -= group.len();
                let group = group.iter().map(state::finite);
                layout.nodes.push(group.collect::<Result<_>>()?);
            }
        }
        Ok(Self {
            layout: Arc::new(layout),
            pending: VecDeque::new(),
            segments: VecDeque::new(),
            total: 0.0,
            travelled: 0.0,
            rate: 0.0,
            exponent: 1.0,
            on_segment: false,
        })
    }

    pub(crate) fn initial(&self) -> f32 {
        self.layout.initial
    }

    pub(crate) fn running(&self) -> bool {
        !self.pending.is_empty() || !self.segments.is_empty()
    }

    fn clear(&mut self) {
        self.pending.clear();
        self.segments.clear();
        self.on_segment = false;
    }

    pub(crate) fn command(
        &mut self,
        value: &mut f32,
        target: f32,
        duration: f32,
        exponent: f32,
        append: bool,
    ) -> Result<()> {
        check(
            target.is_finite() && duration.is_finite() && exponent.is_finite() && exponent > 0.0,
        )?;
        if duration <= 0.0 {
            self.clear();
            *value = target;
            return Ok(());
        }
        if !append && self.on_segment && self.segments.back().is_some_and(|s| s.1 == target) {
            let done = (self.travelled / self.total).powf(1.0 / self.exponent);
            let remaining = (1.0 - done) / self.rate;
            if remaining < duration {
                return Ok(());
            }
        }
        check((1.0 / duration).is_finite())?;
        if append && self.pending.len() >= 1024 {
            return Err(Error::limit("E-mote expression command limit"));
        }
        if !append {
            self.clear();
        }
        self.pending.push_back(Command {
            target,
            duration,
            exponent,
        });
        Ok(())
    }

    pub(crate) fn process(&mut self, value: &mut f32, frames: f32) -> Result<()> {
        while self.running() {
            if self.segments.is_empty() {
                let Some(&c) = self.pending.front() else {
                    break;
                };
                self.layout
                    .route(*value, c.target, &mut self.segments, &mut self.total)?;
                self.pending.pop_front();
                self.travelled = 0.0;
                self.exponent = c.exponent;
                self.rate = 1.0 / c.duration;
            }
            let Some(&(start, end)) = self.segments.front() else {
                break;
            };
            if !self.on_segment {
                *value = start;
                if start == end {
                    self.segments.pop_front();
                    continue;
                }
                self.on_segment = true;
            }
            let dir = if end >= start { 1.0f32 } else { -1.0 };
            let done = (self.travelled / self.total).powf(1.0 / self.exponent);
            let projected = self.total * (done + self.rate * frames).powf(self.exponent);
            let delta = projected - self.travelled;
            let sample = *value + dir * delta;
            check(sample.is_finite())?;
            if dir * (sample - end) < -0.0001 {
                *value = sample;
                self.travelled += delta;
                return Ok(());
            }
            // The next segment gets the same delta time; the distance
            // correction makes up for the overshoot.
            self.travelled += dir * (end - sample);
            *value = end;
            self.segments.pop_front();
            self.on_segment = false;
        }
        Ok(())
    }

    pub(crate) fn skip(&mut self, value: &mut f32) {
        if let Some(command) = self.pending.back() {
            *value = command.target;
        } else if let Some(segment) = self.segments.back() {
            *value = segment.1;
        }
        self.clear();
    }

    /// Takes the other control's motion but keeps this graph.
    pub(crate) fn assign_playback(&mut self, source: &Self) {
        let layout = Arc::clone(&self.layout);
        self.clone_from(source);
        self.layout = layout;
    }

    pub(crate) fn state(&self) -> Result<Value> {
        let commands = self
            .pending
            .iter()
            .map(|c| state::pack(&[c.target, c.duration, c.exponent]));
        let segments = self.segments.iter().map(|s| state::pack(&[s.0, s.1]));
        Ok(state::record([
            ("commands", Value::Array(commands.collect::<Result<_>>()?)),
            ("segments", Value::Array(segments.collect::<Result<_>>()?)),
            ("on_segment", state::number(self.on_segment.into())?),
            ("total", state::number(self.total.into())?),
            ("travelled", state::number(self.travelled.into())?),
            ("rate", state::number(self.rate.into())?),
            ("exponent", state::number(self.exponent.into())?),
        ]))
    }

    pub(crate) fn restore(&mut self, saved: &Value) -> Result<()> {
        let mut pending = VecDeque::new();
        for row in length(state::field(saved, "commands")?, 1024)? {
            let Some([target, duration, exponent]) = row.as_array() else {
                return check(false);
            };
            let c = Command {
                target: state::finite(target)?,
                duration: state::finite(duration)?,
                exponent: state::finite(exponent)?,
            };
            check(c.duration > 0.0 && (1.0 / c.duration).is_finite() && c.exponent > 0.0)?;
            pending.push_back(c);
        }
        let mut segments = VecDeque::new();
        for row in length(state::field(saved, "segments")?, 65536)? {
            let Some([first, second]) = row.as_array() else {
                return check(false);
            };
            segments.push_back((state::finite(first)?, state::finite(second)?));
        }
        let total = state::finite(state::field(saved, "total")?)?;
        let travelled = state::finite(state::field(saved, "travelled")?)?;
        let rate = state::finite(state::field(saved, "rate")?)?;
        let exponent = state::finite(state::field(saved, "exponent")?)?;
        let on_segment = state::flag(state::field(saved, "on_segment")?)?;
        check(
            total >= 0.0
                && rate >= 0.0
                && exponent > 0.0
                && match segments.front() {
                    None => !on_segment,
                    Some(s) => on_segment && rate > 0.0 && total > 0.0 && s.0 != s.1,
                },
        )?;
        *self = Self {
            layout: Arc::clone(&self.layout),
            pending,
            segments,
            total,
            travelled,
            rate,
            exponent,
            on_segment,
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(a: i64, b: i64) -> Value {
        Value::Array(vec![Value::Int(a), Value::Int(b)])
    }

    #[test]
    fn jumps_across_a_junction() {
        let row = state::record([
            ("edge", Value::Array(vec![pair(0, 10), pair(20, 30)])),
            ("node", Value::Array(vec![pair(10, 20)])),
        ]);
        let mut graph = GraphControl::new(&row).unwrap();
        let mut value = 5.0;
        graph.command(&mut value, 25.0, 10.0, 1.0, false).unwrap();
        graph.process(&mut value, 2.0).unwrap();
        assert_eq!(value, 7.0);
        // Overshoots the first edge and goes on over the second.
        graph.process(&mut value, 4.0).unwrap();
        assert!(value > 20.0 && value < 25.0);
        graph.skip(&mut value);
        assert_eq!((value, graph.running()), (25.0, false));
    }
}
