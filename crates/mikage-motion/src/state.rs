// SPDX-License-Identifier: GPL-3.0-or-later
//! Saved player state: helpers over `Value` and its binary form.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::transition::{Transition, TransitionCommand, TransitionState};
use crate::value::Value;

const MAGIC: &[u8] = b"SERICAP1";
const MAX_BYTES: usize = 8 << 20;
const MAX_NODES: usize = 262_144;
const MAX_ITEMS: usize = 65536;
const MAX_DEPTH: usize = 64;

fn invalid() -> Error {
    Error::argument("invalid or oversized Bridge PSB state")
}

pub(crate) fn number(value: f64) -> Result<Value> {
    if value.is_finite() {
        Ok(Value::Real(value))
    } else {
        Err(Error::argument("nonfinite PSB state"))
    }
}

pub(crate) fn text(value: impl Into<String>) -> Value {
    Value::String(value.into())
}

#[cfg(test)]
fn list() -> Value {
    Value::Array(Vec::new())
}

/// An object with the given members.
pub(crate) fn record<const N: usize>(members: [(&str, Value); N]) -> Value {
    Value::Object(members.map(|(k, v)| (k.to_owned(), v)).into())
}

pub(crate) fn field<'a>(object: &'a Value, key: &str) -> Result<&'a Value> {
    object
        .as_object()
        .ok_or_else(|| Error::argument("PSB state requires object"))?
        .get(key)
        .ok_or_else(|| Error::argument("PSB state missing field"))
}

fn scalar(value: &Value) -> f64 {
    match *value {
        Value::Int(n) => n as f64,
        Value::Real(n) => n,
        _ => f64::NAN,
    }
}

pub(crate) fn finite(value: &Value) -> Result<f32> {
    let n = scalar(value);
    if !n.is_finite() || n.abs() > f64::from(f32::MAX) {
        return Err(Error::argument("invalid finite PSB state scalar"));
    }
    Ok(n as f32)
}

pub(crate) fn integer(value: &Value, max: u32) -> Result<u32> {
    let n = scalar(value);
    if !n.is_finite() || n < 0.0 || n > f64::from(max) || n.trunc() != n {
        return Err(Error::argument("invalid PSB state integer"));
    }
    Ok(n as u32)
}

pub(crate) fn flag(value: &Value) -> Result<bool> {
    Ok(integer(value, 1)? != 0)
}

struct Writer {
    output: Vec<u8>,
    nodes: usize,
}

impl Writer {
    fn bytes(&mut self, source: &[u8]) -> Result<()> {
        if source.len() > MAX_BYTES - self.output.len() {
            return Err(invalid());
        }
        self.output.extend_from_slice(source);
        Ok(())
    }

    fn count(&mut self, count: usize) -> Result<()> {
        self.bytes(&(count as u32).to_le_bytes())
    }

    fn text(&mut self, value: &str) -> Result<()> {
        self.count(value.len())?;
        self.bytes(value.as_bytes())
    }

    fn value(&mut self, value: &Value, depth: usize) -> Result<()> {
        self.nodes += 1;
        if depth > MAX_DEPTH || self.nodes > MAX_NODES {
            return Err(invalid());
        }
        match value {
            Value::Null => self.bytes(&[0]),
            Value::Bool(v) => self.bytes(&[1, u8::from(*v)]),
            Value::Int(v) => {
                self.bytes(&[2])?;
                self.bytes(&v.to_le_bytes())
            }
            Value::Real(v) => {
                self.bytes(&[3])?;
                if !v.is_finite() {
                    return Err(invalid());
                }
                self.bytes(&v.to_bits().to_le_bytes())
            }
            Value::String(v) => {
                self.bytes(&[4])?;
                self.text(v)
            }
            Value::Array(items) => {
                self.bytes(&[7])?;
                if items.len() > MAX_ITEMS {
                    return Err(invalid());
                }
                self.count(items.len())?;
                items
                    .iter()
                    .try_for_each(|item| self.value(item, depth + 1))
            }
            Value::Object(members) => {
                self.bytes(&[8])?;
                if members.len() > MAX_ITEMS {
                    return Err(invalid());
                }
                self.count(members.len())?;
                members.iter().try_for_each(|(key, item)| {
                    self.text(key)?;
                    self.value(item, depth + 1)
                })
            }
            Value::Chunk(_) | Value::ExtraChunk(_) => Err(invalid()),
        }
    }
}

pub(crate) fn encode_state(value: &Value) -> Result<Vec<u8>> {
    let mut writer = Writer {
        output: MAGIC.to_vec(),
        nodes: 0,
    };
    writer.value(value, 0)?;
    Ok(writer.output)
}

struct Reader<'a> {
    input: &'a [u8],
    pos: usize,
    /// Declared children are charged before a container is reserved, so that
    /// nested empty containers cannot reserve against the same input twice.
    remaining_nodes: usize,
    /// Unread type tags and object key length fields.
    required_bytes: usize,
}

impl<'a> Reader<'a> {
    fn available(&self) -> usize {
        self.input.len() - self.pos - self.required_bytes
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        if count > self.available() {
            return Err(invalid());
        }
        let out = &self.input[self.pos..self.pos + count];
        self.pos += count;
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| invalid())
    }

    fn length(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.array()?) as usize)
    }

    fn children(&mut self, minimum_wire_bytes: usize) -> Result<usize> {
        let count = self.length()?;
        if count > MAX_ITEMS
            || count > self.remaining_nodes
            || count > self.available() / minimum_wire_bytes
        {
            return Err(invalid());
        }
        self.remaining_nodes -= count;
        self.required_bytes += count * minimum_wire_bytes;
        Ok(count)
    }

    fn text(&mut self) -> Result<String> {
        let count = self.length()?;
        String::from_utf8(self.take(count)?.to_vec()).map_err(|_| invalid())
    }

    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth > MAX_DEPTH {
            return Err(invalid());
        }
        self.required_bytes -= 1;
        let [tag] = self.array()?;
        Ok(match tag {
            0 => Value::Null,
            1 => match self.array()? {
                [v @ (0 | 1)] => Value::Bool(v != 0),
                _ => return Err(invalid()),
            },
            2 => Value::Int(i64::from_le_bytes(self.array()?)),
            3 => {
                let v = f64::from_bits(u64::from_le_bytes(self.array()?));
                if !v.is_finite() {
                    return Err(invalid());
                }
                Value::Real(v)
            }
            4 => Value::String(self.text()?),
            7 => {
                let count = self.children(1)?;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.value(depth + 1)?);
                }
                Value::Array(items)
            }
            8 => {
                let count = self.children(5)?;
                let mut members = BTreeMap::new();
                for _ in 0..count {
                    self.required_bytes -= 4;
                    let key = self.text()?;
                    if members.contains_key(&key) {
                        return Err(invalid());
                    }
                    let item = self.value(depth + 1)?;
                    members.insert(key, item);
                }
                Value::Object(members)
            }
            _ => return Err(invalid()),
        })
    }
}

pub(crate) fn decode_state(bytes: &[u8]) -> Result<Value> {
    if bytes.len() < 9 || bytes.len() > MAX_BYTES || !bytes.starts_with(MAGIC) {
        return Err(invalid());
    }
    let mut reader = Reader {
        input: bytes,
        pos: MAGIC.len(),
        remaining_nodes: MAX_NODES - 1,
        required_bytes: 1,
    };
    let result = reader.value(0)?;
    if reader.pos != bytes.len() {
        return Err(invalid());
    }
    Ok(result)
}

pub(crate) fn pack(values: &[f32]) -> Result<Value> {
    values
        .iter()
        .map(|&x| number(f64::from(x)))
        .collect::<Result<_>>()
        .map(Value::Array)
}

fn floats<const N: usize>(items: &[Value]) -> Result<[f32; N]> {
    let mut out = [0.0; N];
    for (out, item) in out.iter_mut().zip(items) {
        *out = finite(item)?;
    }
    Ok(out)
}

/// A solver snapshot array of exactly `N` numbers.
pub(crate) fn unpack<const N: usize>(value: &Value) -> Result<[f32; N]> {
    match value.as_array() {
        Some(items) if items.len() == N => floats(items),
        _ => Err(Error::invalid("invalid E-mote solver snapshot")),
    }
}

pub(crate) fn transition_state(control: &Transition) -> Result<Value> {
    let s = control.state();
    let queue = control
        .commands()
        .iter()
        .map(|c| {
            Ok(record([
                ("target", pack(&c.target)?),
                ("duration", number(c.duration.into())?),
                ("exponent", number(c.exponent.into())?),
            ]))
        })
        .collect::<Result<_>>()?;
    Ok(record([
        ("dimension", number(s.dimension.into())?),
        ("state", number(s.state.into())?),
        ("current", pack(&s.current)?),
        ("start", pack(&s.start)?),
        ("target", pack(&s.target)?),
        ("progress", number(s.progress.into())?),
        ("inverse", number(s.inverse_duration.into())?),
        ("exponent", number(s.exponent.into())?),
        ("queue", Value::Array(queue)),
    ]))
}

fn four(value: &Value) -> Result<[f32; 4]> {
    match value.as_array() {
        Some(items) if items.len() == 4 => floats(items),
        _ => Err(invalid()),
    }
}

pub(crate) fn transition_from_state(v: &Value) -> Result<Transition> {
    let s = TransitionState {
        dimension: integer(field(v, "dimension")?, 4)?,
        state: integer(field(v, "state")?, 1)?,
        current: four(field(v, "current")?)?,
        start: four(field(v, "start")?)?,
        target: four(field(v, "target")?)?,
        progress: finite(field(v, "progress")?)?,
        inverse_duration: finite(field(v, "inverse")?)?,
        exponent: finite(field(v, "exponent")?)?,
    };
    if s.dimension == 0
        || (s.state != 0
            && (s.progress < 0.0
                || s.progress >= 1.0
                || s.inverse_duration <= 0.0
                || s.exponent <= 0.0))
    {
        return Err(invalid());
    }
    let mut result = Transition::new(s)?;
    let queue = field(v, "queue")?
        .as_array()
        .filter(|q| q.len() <= 1024)
        .ok_or_else(invalid)?;
    for c in queue {
        let command = TransitionCommand {
            target: four(field(c, "target")?)?,
            duration: finite(field(c, "duration")?)?,
            exponent: finite(field(c, "exponent")?)?,
        };
        if command.duration <= 0.0 || command.exponent <= 0.0 {
            return Err(invalid());
        }
        result.queue_command(command)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_form() {
        let value = record([("b", Value::Bool(true)), ("a", list())]);
        let bytes = encode_state(&value).unwrap();
        assert_eq!(
            bytes,
            b"SERICAP1\x08\x02\0\0\0\x01\0\0\0a\x07\0\0\0\0\x01\0\0\0b\x01\x01"
        );
        assert_eq!(decode_state(&bytes).unwrap(), value);
        for end in 0..bytes.len() {
            assert!(decode_state(&bytes[..end]).is_err());
        }
        assert!(decode_state(b"SERICAP1\x07\xff\xff\0\0").is_err());
        assert!(encode_state(&Value::Chunk(0)).is_err());
    }

    #[test]
    fn transition_round_trip() {
        let mut c = Transition::channel(2, [1.0, 2.0, 0.0, 0.0]);
        c.set([5.0, 6.0, 0.0, 0.0], 8.0, -1.0, false).unwrap();
        c.tick(3.0).unwrap();
        c.set([0.0; 4], 4.0, 0.0, true).unwrap();
        let saved = transition_state(&c).unwrap();
        let back = transition_from_state(&saved).unwrap();
        assert_eq!(back.state(), c.state());
        assert_eq!(back.commands(), c.commands());
    }
}
