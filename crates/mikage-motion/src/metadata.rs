// SPDX-License-Identifier: GPL-3.0-or-later
//! Read-only facts about a model that the player reports, and value clamps.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Error, Result};
use crate::model::Model;
use crate::pose::Pose;
use crate::value::Value;

#[derive(Debug)]
struct Clamp {
    x: String,
    y: String,
    minimum: f32,
    span: f32,
    /// Square-to-disc warp (0) or plain radial limit (1).
    disc_limit: bool,
}

#[derive(Debug)]
struct Entry {
    label: String,
    value: f32,
}

#[derive(Debug)]
struct Variable {
    label: String,
    frames: Vec<Entry>,
}

#[derive(Debug)]
pub(crate) struct PlayerMetadata {
    clamps: Vec<Clamp>,
    mirror_patterns: Vec<String>,
    overlapping_clamps: bool,
    variables: Vec<Variable>,
    main: Vec<String>,
    diff: Vec<String>,
    markers: Vec<Entry>,
    has_profile: bool,
    height: f32,
    scale: f32,
    clear_color: u32,
}

fn label(record: &Value) -> String {
    let field = record.find("label").and_then(Value::as_str);
    field.unwrap_or_default().to_owned()
}

fn scalar(v: Option<&Value>) -> Result<f32> {
    let n = match v {
        None | Some(Value::Null) => return Ok(0.0),
        Some(Value::Int(n)) => *n as f64,
        Some(Value::Real(n)) => *n,
        Some(Value::Bool(b)) => f64::from(u8::from(*b)),
        Some(_) => return Err(Error::invalid("invalid PSB reflection number")),
    };
    if !n.is_finite() || n.abs() > f64::from(f32::MAX) {
        return Err(Error::invalid("PSB reflection number exceeds float range"));
    }
    Ok(n as f32)
}

fn items(v: Option<&Value>) -> &[Value] {
    v.and_then(Value::as_array).unwrap_or_default()
}

/// A list of at most 4096 entries, or nothing if absent or null.
fn list<'a>(v: Option<&'a Value>, message: &'static str) -> Result<&'a [Value]> {
    match v {
        None | Some(Value::Null) => Ok(&[]),
        Some(v) => v
            .as_array()
            .filter(|l| l.len() <= 4096)
            .ok_or_else(|| Error::invalid(message)),
    }
}

fn name(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str)
        .filter(|s| s.len() <= 4096 && !s.contains('\0'))
}

fn mirror_patterns(metadata: &Value) -> Result<Vec<String>> {
    if scalar(metadata.find("mirror"))? == 0.0 {
        return Ok(Vec::new());
    }
    let control = metadata.find("mirrorControl");
    let patterns = control.and_then(|c| c.find("variableMatchList"));
    list(patterns, "invalid PSB mirror variable list")?
        .iter()
        .map(|p| {
            let p = name(Some(p)).ok_or_else(|| Error::invalid("invalid PSB mirror pattern"))?;
            Ok(p.to_owned())
        })
        .collect()
}

/// The enabled clamps, and whether one reads what an earlier one writes.
fn clamps(metadata: &Value) -> Result<(Vec<Clamp>, bool)> {
    let mut clamps = Vec::new();
    let mut overlapping = false;
    let mut written = BTreeSet::new();
    let rows = metadata.find("clampControl");
    for row in list(rows, "invalid E-mote clamp control list")? {
        if row.as_object().is_none() {
            return Err(Error::invalid("invalid E-mote clamp record"));
        }
        if scalar(row.find("enabled"))? == 0.0 {
            continue;
        }
        let axis = |key: &str, alias: &str| {
            name(row.find(key).or_else(|| row.find(alias)))
                .filter(|s| !s.is_empty())
                .ok_or_else(|| Error::invalid("invalid E-mote clamp variable"))
        };
        let (Some(&Value::Int(kind)), Some(minimum), Some(maximum)) =
            (row.find("type"), row.find("min"), row.find("max"))
        else {
            return Err(Error::invalid("invalid E-mote clamp parameters"));
        };
        if kind != 0 && kind != 1 {
            continue;
        }
        let minimum = scalar(Some(minimum))?;
        let span = scalar(Some(maximum))? - minimum;
        if !span.is_finite() {
            return Err(Error::invalid("invalid E-mote clamp range"));
        }
        let x = axis("var_lr", "labelX")?;
        let y = axis("var_ud", "labelY")?;
        if span == 0.0 {
            continue;
        }
        overlapping |= written.contains(x) || written.contains(y);
        written.insert(x);
        written.insert(y);
        clamps.push(Clamp {
            x: x.to_owned(),
            y: y.to_owned(),
            minimum,
            span,
            disc_limit: kind == 1,
        });
    }
    Ok((clamps, overlapping))
}

/// A variable keeps its first position; frames of later records with the same
/// label go before the earlier ones.
fn variables(metadata: &Value) -> Result<Vec<Variable>> {
    let mut indices = BTreeMap::new();
    let mut groups: Vec<(String, Vec<&Value>)> = Vec::new();
    for record in items(metadata.find("variableList")) {
        let key = label(record);
        let index = *indices.entry(key.clone()).or_insert_with(|| {
            groups.push((key, Vec::new()));
            groups.len() - 1
        });
        if let Some(frames) = record.find("frameList") {
            groups[index].1.push(frames);
        }
    }
    groups
        .into_iter()
        .map(|(name, lists)| {
            let frames = lists
                .into_iter()
                .rev()
                .flat_map(|l| items(Some(l)))
                .map(|frame| {
                    let value = frame.find("frame").or_else(|| frame.find("value"));
                    Ok(Entry {
                        label: label(frame),
                        value: scalar(value)?,
                    })
                })
                .collect::<Result<_>>()?;
            Ok(Variable {
                label: name,
                frames,
            })
        })
        .collect()
}

fn count(n: usize) -> u32 {
    n as u32
}

impl PlayerMetadata {
    pub(crate) fn new(model: &Model) -> Result<Self> {
        let metadata = &model.metadata;
        let mirror_patterns = mirror_patterns(metadata)?;
        let (clamps, overlapping_clamps) = clamps(metadata)?;
        let [r, g, b, _] = model.clear_color;
        let (mut main, mut diff) = (Vec::new(), Vec::new());
        for timeline in &model.timelines {
            let list = if timeline.diff != 0 {
                &mut diff
            } else {
                &mut main
            };
            list.push(timeline.label.clone());
        }
        let (mut has_profile, mut height, mut markers) = (false, 0.0, Vec::new());
        if let Some(profile @ Value::Object(_)) = metadata.find("charaProfile") {
            has_profile = true;
            height = scalar(profile.find("height"))?;
            let found = profile
                .find("pixelMarker")
                .or_else(|| profile.find("profile"));
            for (name, value) in found.and_then(Value::as_object).into_iter().flatten() {
                markers.push(Entry {
                    label: name.clone(),
                    value: scalar(Some(value))?,
                });
            }
        }
        Ok(Self {
            clamps,
            mirror_patterns,
            overlapping_clamps,
            variables: variables(metadata)?,
            main,
            diff,
            markers,
            has_profile,
            height,
            scale: model.scale as f32,
            clear_color: u32::from_be_bytes([r, g, b, 0]),
        })
    }

    /// Mirrors matching variables and keeps paired variables inside their disc.
    pub(crate) fn reflect_clamps(&self, pose: &mut Pose) -> Result<()> {
        if self.clamps.is_empty() && self.mirror_patterns.is_empty() {
            return Ok(());
        }
        // Clamps read the values from before any write of this pass.
        let need_input = self.overlapping_clamps
            || (!self.clamps.is_empty() && !self.mirror_patterns.is_empty());
        let saved = need_input.then(|| pose.variables.clone());
        let mirrored = |name: &str| self.mirror_patterns.iter().any(|p| name.contains(p));
        if !self.mirror_patterns.is_empty() {
            for (name, sample) in pose.variables.iter_mut() {
                if mirrored(name) {
                    *sample = -*sample;
                }
            }
        }
        const HALF_PI: f64 = std::f64::consts::FRAC_PI_2;
        for clamp in &self.clamps {
            let input = saved.as_ref().unwrap_or(&pose.variables);
            let value = |key: &str| input.get(key).copied().unwrap_or(0.0);
            let mut x = 2.0f32 * ((value(&clamp.x) - clamp.minimum) / clamp.span) - 1.0;
            let mut y = 2.0f32 * ((value(&clamp.y) - clamp.minimum) / clamp.span) - 1.0;
            if x != 0.0 && y != 0.0 {
                if !clamp.disc_limit {
                    let ratio = (x / y).abs();
                    let t = if ratio > 1.0 { 1.0 / ratio } else { ratio };
                    let inv = 1.0 / (t * t + 1.0).sqrt();
                    x *= inv;
                    y *= inv;
                    let r = (x * x + y * y).sqrt();
                    let sine = if r == 0.0 {
                        HALF_PI as f32
                    } else {
                        ((f64::from(r) * HALF_PI) as f32).sin() / r
                    };
                    let cosine = 1.0 - ((f64::from(t) * HALF_PI) as f32).cos();
                    let factor = cosine * (sine - 1.0) + 1.0;
                    x *= factor;
                    y *= factor;
                } else if (x * x + y * y).sqrt() > 1.0 {
                    let angle = y.atan2(x);
                    x = angle.cos();
                    y = angle.sin();
                }
            }
            x = clamp.minimum + clamp.span * ((x + 1.0) * 0.5);
            y = clamp.minimum + clamp.span * ((y + 1.0) * 0.5);
            if !x.is_finite() || !y.is_finite() {
                return Err(Error::invalid("non-finite E-mote clamp result"));
            }
            let x = if mirrored(&clamp.x) { -x } else { x };
            for (name, value) in [(&clamp.x, x), (&clamp.y, y)] {
                match pose.variables.get_mut(name) {
                    Some(slot) => *slot = value,
                    None => {
                        pose.variables.insert(name.clone(), value);
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn variable_count(&self) -> u32 {
        count(self.variables.len())
    }

    fn variable(&self, index: u32) -> Option<&Variable> {
        self.variables.get(index as usize)
    }

    pub(crate) fn variable_label(&self, index: u32) -> Option<&str> {
        self.variable(index).map(|v| v.label.as_str())
    }

    pub(crate) fn variable_frame_count(&self, index: u32) -> u32 {
        self.variable(index).map_or(0, |v| count(v.frames.len()))
    }

    fn frame(&self, index: u32, frame: u32) -> Option<&Entry> {
        self.variable(index)?.frames.get(frame as usize)
    }

    pub(crate) fn variable_frame_label(&self, index: u32, frame: u32) -> Option<&str> {
        self.frame(index, frame).map(|f| f.label.as_str())
    }

    pub(crate) fn variable_frame_value(&self, index: u32, frame: u32) -> f32 {
        self.frame(index, frame).map_or(0.0, |f| f.value)
    }

    pub(crate) fn main_timelines(&self) -> &[String] {
        &self.main
    }

    pub(crate) fn diff_timelines(&self) -> &[String] {
        &self.diff
    }

    /// `0xRRGGBB00`.
    pub(crate) fn clear_color(&self) -> u32 {
        self.clear_color
    }

    pub(crate) fn has_profile(&self) -> bool {
        self.has_profile
    }

    pub(crate) fn height(&self) -> f32 {
        self.height
    }

    pub(crate) fn profile_count(&self) -> u32 {
        count(self.markers.len())
    }

    pub(crate) fn profile_label(&self, index: u32) -> Option<&str> {
        self.markers.get(index as usize).map(|m| m.label.as_str())
    }

    pub(crate) fn profile(&self, name: &str, original_scale: bool) -> f32 {
        let Some(marker) = self.markers.iter().find(|m| m.label == name) else {
            return 0.0;
        };
        if original_scale && self.scale > 0.0 {
            marker.value / self.scale
        } else {
            marker.value
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{record, text};

    #[test]
    fn clamps_to_the_disc_and_mirrors() {
        let clamp = record([
            ("enabled", Value::Int(1)),
            ("type", Value::Int(1)),
            ("min", Value::Int(-10)),
            ("max", Value::Int(10)),
            ("var_lr", text("lr")),
            ("labelY", text("ud")),
        ]);
        let model = Model {
            metadata: record([
                ("clampControl", Value::Array(vec![clamp])),
                ("mirror", Value::Int(1)),
                (
                    "mirrorControl",
                    record([("variableMatchList", Value::Array(vec![text("l")]))]),
                ),
            ]),
            clear_color: [1, 2, 3, 4],
            ..Model::default()
        };
        let metadata = PlayerMetadata::new(&model).unwrap();
        assert_eq!(metadata.clear_color(), 0x0102_0300);
        let mut pose = Pose::default();
        pose.variables.insert("lr".into(), 10.0);
        pose.variables.insert("ud".into(), 10.0);
        metadata.reflect_clamps(&mut pose).unwrap();
        let edge = 10.0 * std::f32::consts::FRAC_1_SQRT_2;
        assert!((pose.variables["lr"] + edge).abs() < 1e-5);
        assert!((pose.variables["ud"] - edge).abs() < 1e-5);
    }
}
