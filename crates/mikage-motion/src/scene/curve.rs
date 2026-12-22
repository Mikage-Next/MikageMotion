// SPDX-License-Identifier: GPL-3.0-or-later
//! Easing splines and coordinate paths, evaluated in binary32.

use std::collections::BTreeMap;

use super::sample::number;
use crate::error::{Error, Result};
use crate::value::Value;

#[derive(Clone, Copy)]
struct Knot {
    x: f32,
    y: f32,
    curvature: f32,
}
type Spline = Vec<Knot>;
type Curve = Vec<Spline>;

struct CoordinatePath {
    time: Vec<f32>,
    control: Vec<[f32; 2]>,
    splines: Vec<Spline>,
}

/// Parsed curves of one frame, with a shared budget of control points.
pub(super) struct Curves {
    easing: BTreeMap<usize, Curve>,
    paths: BTreeMap<usize, CoordinatePath>,
    remaining: usize,
}

impl Default for Curves {
    fn default() -> Self {
        Self {
            easing: BTreeMap::new(),
            paths: BTreeMap::new(),
            remaining: 65536,
        }
    }
}

impl Curves {
    /// The eased fraction of a key whose curve index is `index`.
    pub fn weight(&mut self, table: &[Value], index: Option<&Value>, t: f32) -> Result<f32> {
        let curve = match index {
            None | Some(Value::Null) => return Ok(t),
            Some(&Value::Int(i)) => usize::try_from(i).ok().and_then(|i| table.get(i)),
            Some(_) => None,
        }
        .ok_or_else(|| Error::invalid("invalid E-mote keyframe easing index"))?;
        if !self.easing.contains_key(&curve.id()) {
            let parsed = read_curve(curve, &mut self.remaining)?;
            self.easing.insert(curve.id(), parsed);
        }
        project_curve(&self.easing[&curve.id()], t)
    }

    /// Where a coordinate path is at the eased fraction `t`.
    pub fn path(&mut self, path: &Value, t: f32) -> Result<[f32; 2]> {
        if !self.paths.contains_key(&path.id()) {
            let parsed = read_coordinate_path(path, &mut self.remaining)?;
            self.paths.insert(path.id(), parsed);
        }
        project_coordinate_path(&self.paths[&path.id()], t)
    }
}

fn curve_number(v: &Value) -> Result<f32> {
    if !matches!(v, Value::Real(_) | Value::Int(_)) {
        return Err(Error::unsupported("E-mote curves require numeric values"));
    }
    let n = number(Some(v), 0.0)? as f32;
    if !n.is_finite() {
        return Err(Error::unsupported(
            "E-mote curve value exceeds the finite binary32 domain",
        ));
    }
    Ok(n)
}

fn charge(points: usize, remaining: &mut usize) -> Result<()> {
    *remaining = remaining
        .checked_sub(points)
        .ok_or_else(|| Error::limit("E-mote curve point budget exceeded"))?;
    Ok(())
}

fn read_spline(segment: &Value, remaining: &mut usize) -> Result<Spline> {
    let array = |key| segment.find(key).and_then(Value::as_array);
    let (x, y, p) = match (array("x"), array("y"), array("p")) {
        (Some(x), Some(y), Some(p)) if x.len() >= 2 && x.len() == y.len() && x.len() == p.len() => {
            (x, y, p)
        }
        _ => {
            return Err(Error::unsupported(
                "E-mote spline requires matching x/y/p arrays with at least two knots",
            ))
        }
    };
    charge(x.len(), remaining)?;
    let mut knots = Spline::with_capacity(x.len());
    for ((x, y), p) in x.iter().zip(y).zip(p) {
        let knot = Knot {
            x: curve_number(x)?,
            y: curve_number(y)?,
            curvature: curve_number(p)?,
        };
        if knots.last().is_some_and(|last| last.x >= knot.x) {
            return Err(Error::unsupported(
                "E-mote spline requires strictly increasing knot times",
            ));
        }
        knots.push(knot);
    }
    Ok(knots)
}

fn read_curve(entry: &Value, remaining: &mut usize) -> Result<Curve> {
    let segments = match entry.as_array() {
        Some(segments) if !segments.is_empty() => segments,
        _ => {
            return Err(Error::unsupported(
                "E-mote easing requires a nonempty array of spline segments",
            ))
        }
    };
    let mut curve = Curve::new();
    for segment in segments {
        let knots = read_spline(segment, remaining)?;
        // The native reader retains its current segment on shared edges.
        if let Some(last) = curve.last().and_then(|s| s.last()) {
            if last.x != knots[0].x || last.y != knots[0].y {
                return Err(Error::unsupported(
                    "discontinuous E-mote easing segments are unsupported",
                ));
            }
        }
        curve.push(knots);
    }
    Ok(curve)
}

/// `knots` holds at least two entries with increasing `x`.
fn project_spline(knots: &[Knot], t: f32) -> Result<f32> {
    let (first, last) = (knots[0], knots[knots.len() - 1]);
    if t <= first.x {
        return Ok(first.y);
    }
    if t >= last.x {
        return Ok(last.y);
    }
    let upper = 1 + knots[1..].partition_point(|k| k.x < t);
    // Only a NaN time reaches the clamp.
    let upper = upper.min(knots.len() - 1);
    let (left, right) = (knots[upper - 1], knots[upper]);
    let h = right.x - left.x;
    let b = (t - left.x) / h;
    let a = 1.0 - b;
    let linear = b * right.y + a * left.y;
    let left_term = left.curvature * (a * (a * a) - a);
    let right_term = right.curvature * (b * (b * b) - b);
    let correction = (h * h) * (right_term + left_term) / 6.0;
    let projected = linear + correction;
    if !projected.is_finite() {
        return Err(Error::unsupported(
            "E-mote spline projection exceeds the finite binary32 domain",
        ));
    }
    Ok(projected)
}

fn project_curve(curve: &[Spline], t: f32) -> Result<f32> {
    let index = curve.partition_point(|knots| knots[knots.len() - 1].x < t);
    match curve.get(index) {
        Some(segment) if t >= segment[0].x || t.is_nan() => project_spline(segment, t),
        _ => Err(Error::unsupported(
            "E-mote easing does not cover this frame fraction",
        )),
    }
}

fn read_coordinate_path(path: &Value, remaining: &mut usize) -> Result<CoordinatePath> {
    let array = |key| path.find(key).and_then(Value::as_array);
    let (x, y, t, s) = match (array("x"), array("y"), array("t"), array("s")) {
        (Some(x), Some(y), Some(t), Some(s))
            if !s.is_empty()
                && t.len() == s.len() + 1
                && x.len() == 3 * s.len() + 1
                && y.len() == x.len() =>
        {
            (x, y, t, s)
        }
        _ => return Err(Error::unsupported("invalid E-mote coordinate path arrays")),
    };
    charge(x.len(), remaining)?;
    let mut time = Vec::with_capacity(t.len());
    for value in t {
        let value = curve_number(value)?;
        if time.last().is_some_and(|&last| last >= value) {
            return Err(Error::unsupported(
                "E-mote coordinate path requires strictly increasing segment times",
            ));
        }
        time.push(value);
    }
    let mut control = Vec::with_capacity(x.len());
    for (x, y) in x.iter().zip(y) {
        control.push([curve_number(x)?, curve_number(y)?]);
    }
    let splines = s
        .iter()
        .map(|s| read_spline(s, remaining))
        .collect::<Result<_>>()?;
    Ok(CoordinatePath {
        time,
        control,
        splines,
    })
}

pub(super) fn bezier_weights(t: f32) -> [f32; 4] {
    let inverse = 1.0 - t;
    let triple = 3.0 * inverse;
    [
        inverse * (inverse * inverse),
        t * (inverse * triple),
        t * (t * triple),
        t * (t * t),
    ]
}

fn project_coordinate_path(path: &CoordinatePath, t: f32) -> Result<[f32; 2]> {
    let uncovered =
        || Error::unsupported("E-mote coordinate path does not cover the eased frame fraction");
    let count = path.time.len();
    if t < path.time[0] || t > path.time[count - 1] {
        return Err(uncovered());
    }
    // `time` has at least two entries. Only a NaN time reaches the clamp.
    let right = (1 + path.time[1..].partition_point(|&time| time < t)).min(count - 1);
    let segment = right - 1;
    let left = path.time[segment];
    let u = project_spline(
        &path.splines[segment],
        (t - left) / (path.time[right] - left),
    )?;
    let mut point = [0.0f32; 2];
    for (weight, control) in bezier_weights(u).iter().zip(&path.control[3 * segment..]) {
        point[0] += weight * control[0];
        point[1] += weight * control[1];
    }
    if point.iter().any(|v| !v.is_finite()) {
        return Err(Error::unsupported(
            "E-mote coordinate path exceeds the finite binary32 domain",
        ));
    }
    Ok(point)
}
