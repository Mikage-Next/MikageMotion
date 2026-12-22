// SPDX-License-Identifier: GPL-3.0-or-later
//! Remaps the listed variables into one range per eye.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::model::Model;
use crate::pose::Pose;
use crate::scene::motion_variable_ranges;
use crate::value::Value;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StereoSettings {
    pub enabled: bool,
    pub volume: f32,
    pub parallax: f32,
    pub screen: u32,
}

impl Default for StereoSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            volume: 1.0,
            parallax: 0.2,
            screen: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Linear {
    scale: f32,
    offset: f32,
}

#[derive(Clone, Copy, Debug)]
struct Binding {
    range: [f32; 2],
    eyes: [Linear; 2],
}

#[derive(Clone, Debug)]
pub(crate) struct Stereovision {
    settings: StereoSettings,
    bindings: BTreeMap<String, Binding>,
    mirrored: bool,
    dirty: bool,
}

impl Stereovision {
    pub(crate) fn new(model: &Model, initial: &Pose) -> Result<Self> {
        let mut this = Self {
            settings: StereoSettings::default(),
            bindings: BTreeMap::new(),
            mirrored: false,
            dirty: true,
        };
        let metadata = &model.primary_archive().metadata;
        let format = metadata.find("format").and_then(Value::as_str);
        let names = metadata
            .find("stereovisionControl")
            .and_then(|control| control.find("variableMatchList"))
            .and_then(Value::as_array)
            .unwrap_or_default();
        if format != Some("emote") || names.is_empty() {
            return Ok(this);
        }
        let ranges = motion_variable_ranges(model, initial)?;
        for name in names.iter().filter_map(Value::as_str) {
            // The native lookup takes a C string.
            let name = name.split('\0').next().unwrap_or_default();
            if let Some((name, &range)) = ranges.get_key_value(name) {
                if range[0] < range[1] {
                    this.bindings.entry(name.clone()).or_insert(Binding {
                        range,
                        eyes: [Linear::default(); 2],
                    });
                }
            }
        }
        this.mirrored = match metadata.find("mirror") {
            Some(&Value::Bool(b)) => b,
            Some(&Value::Int(i)) => i != 0,
            Some(&Value::Real(r)) => r != 0.0,
            _ => false,
        };
        Ok(this)
    }

    pub(crate) fn settings(&self) -> StereoSettings {
        self.settings
    }

    pub(crate) fn assign(&mut self, value: StereoSettings) {
        self.settings = value;
        self.dirty = true;
    }

    pub(crate) fn set_enabled(&mut self, value: bool) {
        self.settings.enabled = value;
    }

    pub(crate) fn set_screen(&mut self, value: u32) {
        self.settings.screen = value;
    }

    pub(crate) fn set_volume(&mut self, value: f32) {
        if self.settings.volume != value {
            self.settings.volume = value;
            self.dirty = true;
        }
    }

    pub(crate) fn set_parallax(&mut self, value: f32) {
        if self.settings.parallax != value {
            self.settings.parallax = value;
            self.dirty = true;
        }
    }

    /// The rounded subtraction after adding the span to each eye's lower end
    /// is intentional.
    fn update_parameters(&mut self) -> Result<()> {
        let shift = self.settings.parallax * self.settings.volume;
        for binding in self.bindings.values_mut() {
            let [lower, upper] = binding.range;
            let span = upper - lower;
            let eye_shift = shift * span;
            let eye_span = (1.0 - shift) * span;
            let reciprocal = 1.0 / span;
            for (eye, step) in binding.eyes.iter_mut().zip([1.0f32, 0.0]) {
                let start = lower + eye_shift * step;
                let width = (start + eye_span) - start;
                let scale = reciprocal * width;
                let offset = start - lower * scale;
                if !scale.is_finite() || !offset.is_finite() {
                    return Err(Error::invalid(
                        "E-mote stereovision exceeds finite binary32 range",
                    ));
                }
                *eye = Linear { scale, offset };
            }
        }
        self.dirty = false;
        Ok(())
    }

    /// With two views active, moves `primary` to the main eye and returns the
    /// other one. On an error `primary` is left unchanged.
    pub(crate) fn try_apply(&mut self, primary: &mut Pose) -> Result<Option<Pose>> {
        if !self.settings.enabled || self.bindings.is_empty() {
            return Ok(None);
        }
        if self.dirty {
            self.update_parameters()?;
        }
        let mut main = primary.clone();
        let mut secondary = primary.clone();
        let (first, second) = if self.mirrored { (1, 0) } else { (0, 1) };
        for (name, binding) in &self.bindings {
            let Some(&value) = primary.variables.get(name) else {
                continue;
            };
            let map = |eye: Linear| {
                let result = value * eye.scale + eye.offset;
                if result.is_finite() {
                    Ok(result)
                } else {
                    Err(Error::invalid("non-finite E-mote stereo variable"))
                }
            };
            main.variables
                .insert(name.clone(), map(binding.eyes[first])?);
            secondary
                .variables
                .insert(name.clone(), map(binding.eyes[second])?);
        }
        *primary = main;
        Ok(Some(secondary))
    }

    /// [`Stereovision::try_apply`], drawing a single view if it fails.
    #[cfg(test)]
    pub(crate) fn apply(&mut self, primary: &mut Pose) -> Option<Pose> {
        self.try_apply(primary).unwrap_or(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_a_variable_into_two_eyes() {
        let mut stereo = Stereovision {
            settings: StereoSettings::default(),
            bindings: BTreeMap::from([(
                "head".to_owned(),
                Binding {
                    range: [-30.0, 30.0],
                    eyes: [Linear::default(); 2],
                },
            )]),
            mirrored: false,
            dirty: true,
        };
        let mut pose = Pose::default();
        pose.variables.insert("head".to_owned(), 0.0);
        assert!(stereo.apply(&mut pose).is_none());
        stereo.set_enabled(true);
        let other = stereo.apply(&mut pose).unwrap();
        assert!((pose.variables["head"] - 6.0).abs() < 1e-5);
        assert!((other.variables["head"] + 6.0).abs() < 1e-5);
    }
}
