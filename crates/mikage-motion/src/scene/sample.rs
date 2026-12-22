// SPDX-License-Identifier: GPL-3.0-or-later
//! Field readers, motion and icon lookup, key frame selection and sampling.

use super::curve::Curves;
use crate::error::{Error, Result};
use crate::model::{Atlas, Icon, Model};
use crate::plan::interpolate_color;
use crate::pose::Pose;
use crate::value::Value;

/// A missing or null field gives `fallback`.
pub(super) fn number(value: Option<&Value>, fallback: f64) -> Result<f64> {
    match value {
        None | Some(Value::Null) => Ok(fallback),
        Some(&Value::Int(i)) => Ok(i as f64),
        Some(&Value::Real(r)) if r.is_finite() => Ok(r),
        _ => Err(Error::invalid("invalid E-mote numeric frame field")),
    }
}

pub(super) fn string_field<'a>(node: &'a Value, field: &str) -> &'a str {
    node.find(field).and_then(Value::as_str).unwrap_or("")
}

pub(super) fn bool_field(value: Option<&Value>) -> Result<bool> {
    bool_field_or(value, false)
}

fn bool_field_or(value: Option<&Value>, fallback: bool) -> Result<bool> {
    match value {
        None | Some(Value::Null) => Ok(fallback),
        Some(&Value::Bool(b)) => Ok(b),
        _ => Ok(number(value, 0.0)? != 0.0),
    }
}

/// An integer bit mask field, or `fallback` for any other kind.
pub(super) fn bits_field(node: &Value, field: &str, fallback: u32) -> u32 {
    match node.find(field) {
        Some(&Value::Int(i)) => i as u32,
        _ => fallback,
    }
}

pub(super) fn component(array: Option<&Value>, index: usize, fallback: f64) -> Result<f64> {
    match array.and_then(Value::as_array).and_then(|a| a.get(index)) {
        Some(value) => number(Some(value), 0.0),
        None => Ok(fallback),
    }
}

/// Finds a motion, preferring the archive that holds the parent. The returned
/// model owns the motion's tables and textures.
pub(super) fn find_motion<'m>(
    model: &'m Model,
    owner: Option<&'m Model>,
    chara: &str,
    name: &str,
) -> Option<(&'m Model, &'m Value)> {
    let lookup = |archive: &'m Model| {
        let motion = archive.object.find(chara)?.find("motion")?.find(name)?;
        Some((archive, motion))
    };
    if model.archives.is_empty() {
        return lookup(model);
    }
    if let Some(hit) = owner.and_then(lookup) {
        return Some(hit);
    }
    model
        .archives
        .iter()
        .map(|a| &**a)
        .filter(|a| !owner.is_some_and(|o| std::ptr::eq(o, *a)))
        .find_map(lookup)
}

pub(super) fn find_icon<'m>(
    model: &'m Model,
    owner: &'m Model,
    source: &'m str,
    icon: &'m str,
) -> Result<Option<(&'m Atlas, &'m Icon)>> {
    // A rename stays in effect for the archives searched afterwards.
    let (mut source, mut icon) = (source, icon);
    let mut lookup = |archive: &'m Model| -> Result<Option<(&'m Atlas, &'m Icon)>> {
        if !archive.source_icon_renames.is_null() {
            let key = format!("{source}/{icon}");
            if let Some(rename) = archive.source_icon_renames.find(&key) {
                match rename.as_array() {
                    Some([Value::String(s), Value::String(i), ..]) => {
                        source = s;
                        icon = i;
                    }
                    _ => return Err(Error::invalid("invalid E-mote icon rename pair")),
                }
            }
        }
        Ok(archive
            .sources
            .get(source)
            .and_then(|atlas| Some((atlas, atlas.icons.get(icon)?))))
    };
    if let Some(local) = lookup(owner)? {
        return Ok(Some(local));
    }
    if model.archives.is_empty() {
        return lookup(owner);
    }
    for archive in &model.archives {
        if let Some(hit) = lookup(archive)? {
            return Ok(Some(hit));
        }
    }
    Ok(None)
}

/// Index of the first key later than `frame` (libstdc++ `upper_bound` probes).
pub(super) fn upper_bound_time(keys: &[Value], frame: f64) -> Result<usize> {
    let (mut first, mut len) = (0, keys.len());
    while len > 0 {
        let half = len >> 1;
        let middle = first + half;
        if frame < number(keys[middle].find("time"), 0.0)? {
            len = half;
        } else {
            first = middle + 1;
            len -= half + 1;
        }
    }
    Ok(first)
}

/// The key time of `owner` inside `motion`: its parameter if it has one.
pub(super) fn parameter_frame(
    owner: &Value,
    motion: &Value,
    pose: &Pose,
    frame: f64,
) -> Result<f64> {
    let index = match owner.find("parameterize") {
        None | Some(Value::Null) => return Ok(frame),
        Some(&Value::Int(i)) => usize::try_from(i).ok(),
        Some(_) => None,
    };
    let par = motion
        .find("parameter")
        .and_then(Value::as_array)
        .zip(index)
        .and_then(|(list, i)| list.get(i))
        .ok_or_else(|| Error::invalid("invalid E-mote layer parameter index"))?;
    if !bool_field_or(par.find("enabled"), true)? {
        return Ok(frame);
    }
    let start = number(par.find("rangeBegin"), 0.0)? as f32;
    let end = number(par.find("rangeEnd"), 0.0)? as f32;
    let mut value = pose
        .variables
        .get(string_field(par, "id"))
        .copied()
        .unwrap_or(0.0);
    let divisions = number(par.find("division"), 0.0)? as f32;
    if !value.is_finite() || !start.is_finite() || !end.is_finite() || !divisions.is_finite() {
        return Err(Error::invalid("non-finite E-mote motion parameter"));
    }
    // A discretized input is truncated before it is clamped.
    if bool_field(par.find("discretization"))? {
        value = value.trunc();
    }
    let low = if end < start { end } else { start };
    let high = if start < end { end } else { start };
    value = value.clamp(low, high);
    Ok(f64::from(if end == start || divisions <= 0.0 {
        0.0
    } else {
        (divisions * (value - start)) / (end - start)
    }))
}

/// The two key contents around a time and the position between them.
#[derive(Clone, Copy, Default)]
pub(super) struct Sample<'m> {
    pub a: Option<&'m Value>,
    pub b: Option<&'m Value>,
    pub fraction: f64,
}

pub(super) fn select_frame<'m>(
    layer: &'m Value,
    motion: &Value,
    pose: &Pose,
    frame: f64,
    evaluated_fraction: Option<&mut f32>,
) -> Result<Sample<'m>> {
    let none = Sample::default();
    let frame = parameter_frame(layer, motion, pose, frame)?;
    let frames = match layer.find("frameList").and_then(Value::as_array) {
        Some(frames) if !frames.is_empty() => frames,
        _ => return Ok(none),
    };
    let next = upper_bound_time(frames, frame)?;
    if next == 0 {
        return Ok(none);
    }
    let key = &frames[next - 1];
    let a = match key.find("content") {
        Some(a) if !a.is_null() => a,
        _ => return Ok(none),
    };
    let held = Sample {
        a: Some(a),
        b: Some(a),
        fraction: 0.0,
    };
    if next == frames.len() || number(key.find("type"), 0.0)? != 3.0 {
        return Ok(held);
    }
    let b = frames[next].find("content");
    let start = number(key.find("time"), 0.0)?;
    let end = number(frames[next].find("time"), 0.0)?;
    let b = match b {
        Some(b) if !b.is_null() && end > start => b,
        _ => return Ok(held),
    };
    if let Some(out) = evaluated_fraction {
        let (from, to) = (start as f32, end as f32);
        if to > from {
            *out = (frame as f32 - from) / (to - from);
        }
    }
    let fraction = ((frame - start) / (end - start)).clamp(0.0, 1.0);
    Ok(Sample {
        a: Some(a),
        b: Some(b),
        fraction,
    })
}

/// One key content. Its `mask` says which field groups are present.
#[derive(Clone, Copy)]
pub(super) struct Fields<'m> {
    source: &'m Value,
    mask: u32,
}

impl<'m> Fields<'m> {
    pub fn new(source: &'m Value) -> Self {
        Self {
            source,
            mask: bits_field(source, "mask", u32::MAX),
        }
    }
    pub fn get(&self, bits: u32, key: &str) -> Option<&'m Value> {
        if self.mask & bits != 0 {
            self.source.find(key)
        } else {
            None
        }
    }
}

/// The pair of keys a layer is between.
pub(super) struct Keys<'m> {
    pub a_content: &'m Value,
    pub b_content: &'m Value,
    pub a: Fields<'m>,
    pub b: Fields<'m>,
    pub fraction: f64,
}

impl<'m> Keys<'m> {
    pub fn new(a: &'m Value, b: &'m Value, fraction: f64) -> Self {
        let first = Fields::new(a);
        let second = if std::ptr::eq(a, b) {
            first
        } else {
            Fields::new(b)
        };
        Self {
            a_content: a,
            b_content: b,
            a: first,
            b: second,
            fraction,
        }
    }

    /// True if the layer sits on one key.
    pub fn held(&self) -> bool {
        std::ptr::eq(self.a_content, self.b_content)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scalar(
        &self,
        curves: &mut Curves,
        table: &[Value],
        bits: u32,
        key: &str,
        fallback: f32,
        curve_bit: u32,
        curve: &str,
    ) -> Result<f64> {
        let fallback = f64::from(fallback);
        let first = number(self.a.get(bits, key), fallback)? as f32;
        if self.held() {
            return Ok(f64::from(first));
        }
        let last = number(self.b.get(bits, key), fallback)? as f32;
        if first == last {
            return Ok(f64::from(first));
        }
        let w = curves.weight(table, self.a.get(curve_bit, curve), self.fraction as f32)?;
        Ok(f64::from(first * (1.0 - w) + last * w))
    }

    /// Degrees, turning the short way round.
    pub fn angle(&self, curves: &mut Curves, table: &[Value]) -> Result<f64> {
        let from = number(self.a.get(16, "angle"), 0.0)? as f32;
        if self.held() {
            return Ok(f64::from(from));
        }
        let to = number(self.b.get(16, "angle"), 0.0)? as f32;
        if from == to {
            return Ok(f64::from(from));
        }
        let mut last = to;
        if last - from > 180.0 {
            last -= 360.0;
        } else if from - last > 180.0 {
            last += 360.0;
        }
        let mut result = from;
        if last != from {
            let w = curves.weight(table, self.a.get(1 << 12, "acc"), self.fraction as f32)?;
            result = from * (1.0 - w) + last * w;
        }
        Ok(f64::from(if result < 0.0 {
            result + 360.0
        } else if result >= 360.0 {
            result - 360.0
        } else {
            result
        }))
    }

    pub fn opacity(&self) -> Result<u32> {
        let read = |fields: &Fields| -> Result<u32> {
            let value = number(fields.get(1 << 10, "opa"), 255.0)?;
            if value < f64::from(i32::MIN) || value > f64::from(u32::MAX) {
                return Err(Error::invalid("invalid E-mote frame opacity"));
            }
            Ok(value as i64 as u32 & 255)
        };
        let first = read(&self.a)?;
        if self.held() {
            return Ok(first);
        }
        let last = read(&self.b)?;
        if first == last {
            return Ok(first);
        }
        let w = self.fraction as f32;
        Ok((first as f32 * (1.0 - w) + last as f32 * w).round() as u32)
    }

    /// The packed frame colour, and the four corners when they differ.
    pub fn color(
        &self,
        curves: &mut Curves,
        table: &[Value],
        mode: u32,
    ) -> Result<(Option<u32>, Option<[u32; 4]>)> {
        let f = self.a.get(1 << 9, "color");
        let g = if self.held() {
            f
        } else {
            self.b.get(1 << 9, "color")
        };
        if f.is_none() && g.is_none() {
            return Ok((None, None));
        }
        let decode = |field: Option<&Value>| -> Result<u32> {
            if field.is_none_or(Value::is_null) {
                return Ok(if mode & 16 != 0 {
                    0x8080_80ff
                } else {
                    0xffff_ffff
                });
            }
            let n = number(field, 0.0)?;
            if n < f64::from(i32::MIN) || n > f64::from(u32::MAX) || n != n.trunc() {
                return Err(Error::invalid("invalid E-mote packed frame color"));
            }
            Ok(n as i64 as u32)
        };
        let same = match (f, g) {
            (Some(f), Some(g)) => std::ptr::eq(f, g),
            (f, g) => f.is_none() && g.is_none(),
        };
        let mut weight = || -> Result<u32> {
            let value = curves.weight(table, self.a.get(1 << 15, "occ"), self.fraction as f32)?;
            Ok((f64::from(value) * 256.0).clamp(0.0, f64::from(u32::MAX)) as u32)
        };
        let is_array = |v: Option<&Value>| matches!(v, Some(Value::Array(_)));
        if is_array(f) || is_array(g) {
            let corners = |field: Option<&Value>| -> Result<[u32; 4]> {
                match field {
                    Some(Value::Array(items)) => match items.first_chunk::<4>() {
                        Some([a, b, c, d]) => Ok([
                            decode(Some(a))?,
                            decode(Some(b))?,
                            decode(Some(c))?,
                            decode(Some(d))?,
                        ]),
                        None => Err(Error::invalid("incomplete E-mote frame color corners")),
                    },
                    _ => Ok([decode(field)?; 4]),
                }
            };
            let mut result = corners(f)?;
            if !same {
                let next = corners(g)?;
                if result != next {
                    let w = weight()?;
                    for (value, next) in result.iter_mut().zip(next) {
                        *value = interpolate_color(*value, next, w);
                    }
                }
            }
            let gradient = result.iter().any(|&c| c != result[0]).then_some(result);
            return Ok((Some(result[0]), gradient));
        }
        let first = decode(f)?;
        if same {
            return Ok((Some(first), None));
        }
        let last = decode(g)?;
        if first == last {
            return Ok((Some(first), None));
        }
        Ok((Some(interpolate_color(first, last, weight()?)), None))
    }

    pub fn position(&self, curves: &mut Curves, table: &[Value], xz: bool) -> Result<[f64; 3]> {
        let from = self.a.get(2, "coord");
        let mut first = [0.0; 3];
        if from.is_some() {
            for (i, value) in first.iter_mut().enumerate() {
                *value = component(from, i, 0.0)?;
            }
        }
        if self.held() {
            return Ok(first);
        }
        let to = self.b.get(2, "coord");
        let mut end = [0.0; 3];
        for (i, value) in end.iter_mut().enumerate() {
            *value = component(to, i, 0.0)?;
        }
        if first == end {
            return Ok(first);
        }
        let path = self.a.get(1 << 16, "cp");
        let easing = self.a.get(1 << 11, "ccc");
        if path.is_none() && easing.is_none() {
            let lerp = |i: usize| first[i] + (end[i] - first[i]) * self.fraction;
            return Ok([lerp(0), lerp(1), lerp(2)]);
        }
        if self.fraction.abs() < f64::from(f32::EPSILON) {
            return Ok(first);
        }
        let f = curves.weight(table, easing, self.fraction as f32)?;
        let a = first.map(|v| v as f32);
        let b = end.map(|v| v as f32);
        let mut result: [f64; 3] = std::array::from_fn(|i| f64::from(a[i] * (1.0 - f) + b[i] * f));
        if let Some(path) = path.filter(|p| !p.is_null()) {
            let [u, v] = curves.path(path, f)?;
            let axis = if xz { 2 } else { 1 };
            let (dx, dy) = (b[0] - a[0], b[axis] - a[axis]);
            result[0] = f64::from((a[0] + u * dx) - v * dy);
            result[axis] = f64::from(v * dx + (a[axis] + u * dy));
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err(Error::unsupported(
                "E-mote interpolated coordinate exceeds the finite binary32 domain",
            ));
        }
        Ok(result)
    }
}
