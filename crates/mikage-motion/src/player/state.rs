// SPDX-License-Identifier: GPL-3.0-or-later
//! Saving, loading and transferring the playback state.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::playing::{loops, Playing};
use super::{checked_name, Player, Route, MAX_VARIABLES};
use crate::error::{Error, Result};
use crate::state::{
    decode_state, encode_state, field, finite, flag, integer, number, record, text,
    transition_from_state, transition_state,
};
use crate::stereovision::StereoSettings;
use crate::timeline::ForwardTimeline;
use crate::transition::{Channels, Transition};
use crate::value::Value;

const MAX_PLAYING: usize = 1024;

fn bad(message: &'static str) -> Error {
    Error::argument(message)
}

fn channels_state(channels: &Channels) -> Result<Value> {
    let rows = channels
        .iter()
        .map(|(name, c)| Ok((name.clone(), transition_state(c)?)));
    Ok(Value::Object(rows.collect::<Result<_>>()?))
}

fn saved_name(name: &str) -> Result<&str> {
    let name = checked_name(name)?;
    if name.contains('\0') {
        return Err(bad("saved name contains NUL"));
    }
    Ok(name)
}

fn channel_of(value: &Value, dimension: u32) -> Result<Transition> {
    let channel = transition_from_state(value)?;
    if channel.state().dimension != dimension {
        return Err(bad("saved channel has wrong dimension"));
    }
    Ok(channel)
}

fn channels_from_state(value: &Value) -> Result<Channels> {
    let table = value.as_object().filter(|t| t.len() <= MAX_VARIABLES);
    let table = table.ok_or_else(|| bad("invalid PSB state controller table"))?;
    let rows = table.iter().map(|(name, row)| {
        saved_name(name)?;
        Ok((name.clone(), channel_of(row, 1)?))
    });
    rows.collect()
}

fn samples(values: &BTreeMap<&str, f32>) -> Result<Value> {
    let rows = values
        .iter()
        .map(|(&name, &v)| Ok((name.to_owned(), number(v.into())?)));
    Ok(Value::Object(rows.collect::<Result<_>>()?))
}

fn boolean(value: bool) -> Result<Value> {
    number(u8::from(value).into())
}

impl Player {
    fn capture(&self) -> Result<Value> {
        let anim = &self.anim;
        let mut out: BTreeMap<String, Value> = BTreeMap::new();
        let mut put = |key: &str, value: Value| {
            out.insert(key.to_owned(), value);
        };
        put("version", number(1.0)?);
        put("variables", channels_state(&anim.variables)?);
        if !anim.user_transitions.is_empty() {
            let names = anim.user_transitions.iter().map(|n| text(n.as_str()));
            put("user_transitions", Value::Array(names.collect()));
        }
        let buffer = anim.buffer.iter().map(|(n, &v)| (n.as_str(), v));
        put("variable_buffer", samples(&buffer.collect())?);
        if !anim.graphs.is_empty() {
            let rows = anim
                .graphs
                .iter()
                .map(|(name, c)| Ok((name.clone(), c.state()?)));
            put("graphs", Value::Object(rows.collect::<Result<_>>()?));
        }
        if !anim.selectors.empty() {
            put("selectors", anim.selectors.state()?);
        }
        if !anim.mouths.empty() {
            put("mouths", anim.mouths.state()?);
        }
        // An empty list can have been assigned to a model with authored orbits.
        let authored = &self.model.primary_archive().metadata;
        if !anim.orbits.empty() || authored.find("orbitControl").is_some() {
            put("orbits", anim.orbits.state()?);
        }
        let differences = anim.differences.iter().map(|((module, name), c)| {
            Ok(record([
                ("module", text(module.as_str())),
                ("name", text(name.as_str())),
                ("channel", transition_state(c)?),
            ]))
        });
        put(
            "differences",
            Value::Array(differences.collect::<Result<_>>()?),
        );
        put("coord", transition_state(&anim.coord)?);
        put("scale", transition_state(&anim.scale)?);
        put("color", transition_state(&anim.color)?);
        put("grayscale", transition_state(&anim.grayscale)?);
        put("rot", anim.rot.state()?);
        put("outer_rot", anim.outer_rot.state()?);
        put("physics", anim.physics.state()?);
        put("eyes", anim.eyes.state()?);
        // Version 1 readers cap this map at 4096 entries, so a larger pose
        // stores its non-buffered channels apart.
        let extended = anim.displayed.len() > MAX_VARIABLES;
        let mut display = BTreeMap::new();
        let mut offsets = BTreeMap::new();
        for (name, &value) in &anim.displayed {
            if extended && !anim.buffer.contains_key(name) {
                offsets.insert(name.as_str(), value);
            } else {
                display.insert(name.as_str(), value);
            }
        }
        put("displayed_physics", samples(&display)?);
        if !offsets.is_empty() {
            put("displayed_offsets", samples(&offsets)?);
        }
        put("mesh", number(anim.mesh_ratio.into())?);
        put("hair", number(anim.hair_scale.into())?);
        put("bust", number(anim.bust_scale.into())?);
        put("parts", number(anim.parts_scale.into())?);
        put("hidden", boolean(anim.hidden)?);
        put("smoothing", boolean(anim.smoothing)?);
        put("queuing", boolean(anim.queuing)?);
        put("original", boolean(anim.original_scale)?);
        if anim.dirty {
            put("controls_dirty", number(1.0)?);
        }
        let stereo = self.stereo.settings();
        put(
            "stereovision",
            Value::Array(vec![
                boolean(stereo.enabled)?,
                number(stereo.volume.into())?,
                number(stereo.parallax.into())?,
                number(stereo.screen.into())?,
            ]),
        );
        let timelines = &self.model.primary_archive().timelines;
        let mut playing = Vec::with_capacity(anim.active.len());
        for play in &anim.active {
            let label = timelines.get(play.timeline).map_or("", |t| &t.label);
            let tracks = play.forward.as_ref().map_or(&[][..], |f| f.tracks());
            let cursors = tracks.iter().map(|t| number(t.cursor.into()));
            let mut row = BTreeMap::new();
            let mut put = |key: &str, value: Value| {
                row.insert(key.to_owned(), value);
            };
            put("label", text(label));
            put("differential", boolean(play.differential)?);
            put("fading", boolean(play.fading_out)?);
            put("passed", boolean(play.passed)?);
            put("loop_cued", boolean(play.loop_cued)?);
            if play.skip_instant {
                put("skip_instant", number(1.0)?);
            }
            put("weight", transition_state(&play.weight)?);
            put("offsets", channels_state(&play.offsets)?);
            put("frame", number(play.current_frame().into())?);
            put("cursors", Value::Array(cursors.collect::<Result<_>>()?));
            playing.push(Value::Object(row));
        }
        put("active", Value::Array(playing));
        Ok(Value::Object(out))
    }

    /// The playback state in the `SERICAP1` format.
    pub fn save_state(&self) -> Result<Vec<u8>> {
        encode_state(&self.capture()?)
    }

    /// Loads a state saved by a player of the same model. On an error this
    /// player is left unchanged.
    pub fn load_state(&mut self, bytes: &[u8]) -> Result<()> {
        let staged = self.restored(&decode_state(bytes)?)?;
        self.adopt(staged);
        Ok(())
    }

    fn restore_playing(&mut self, row: &Value) -> Result<Playing> {
        let label = field(row, "label")?
            .as_str()
            .ok_or_else(|| bad("invalid saved timeline label"))?;
        let timelines = &self.model.primary_archive().timelines;
        let index = self
            .setup
            .timelines
            .get(super::timeline_key(label).as_ref())
            .copied()
            .filter(|&i| timelines.get(i).is_some_and(|t| t.label == label))
            .ok_or_else(|| bad("saved timeline absent from model"))?;
        if self.anim.active.iter().any(|p| p.timeline == index) {
            return Err(bad("duplicate saved active timeline"));
        }
        let looping = timelines.get(index).is_some_and(loops);
        let mut play = Playing::new(index, flag(field(row, "differential")?)?, false);
        play.fading_out = flag(field(row, "fading")?)?;
        play.passed = flag(field(row, "passed")?)?;
        play.loop_cued = flag(field(row, "loop_cued")?)?;
        if let Some(value) = row.find("skip_instant") {
            play.skip_instant = flag(value)?;
        }
        let frame = finite(field(row, "frame")?)?;
        if frame < 0.0
            || (play.loop_cued && !looping)
            || (play.passed && (looping || !play.differential))
        {
            return Err(bad("invalid saved timeline flags or clock"));
        }
        self.cue(&mut play, frame)?;
        let mut tracks = play
            .forward
            .as_ref()
            .map_or_else(Vec::new, |f| f.tracks().to_vec());
        let cursors = field(row, "cursors")?
            .as_array()
            .filter(|c| c.len() == tracks.len())
            .ok_or_else(|| bad("saved timeline track mismatch"))?;
        for (track, cursor) in tracks.iter_mut().zip(cursors) {
            let cursor = integer(cursor, track.logical_count - 1)?;
            // Pass freezes instant tracks where the command was issued.
            if play.passed && track.instant {
                track.cursor = cursor;
            } else if cursor != track.cursor {
                return Err(bad("saved timeline cursor disagrees with its frame"));
            }
        }
        play.forward = Some(ForwardTimeline::new(tracks, play.flags(), frame)?);
        play.weight = channel_of(field(row, "weight")?, 1)?;
        let offsets = channels_from_state(field(row, "offsets")?)?;
        if !offsets.keys().eq(play.offsets.keys()) {
            return Err(bad("saved timeline offsets do not match model"));
        }
        play.offsets = offsets;
        Ok(play)
    }

    /// A fresh player of this model in the saved state.
    fn restored(&self, saved: &Value) -> Result<Player> {
        if integer(field(saved, "version")?, 1)? != 1 {
            return Err(bad("unsupported PSB Player state version"));
        }
        let mut staged = Player::new(Arc::clone(&self.model))?;
        let playing = field(saved, "active")?
            .as_array()
            .filter(|p| p.len() <= MAX_PLAYING)
            .ok_or_else(|| bad("invalid PSB active state"))?;
        for row in playing {
            let play = staged.restore_playing(row)?;
            staged.anim.active.push(play);
        }
        let variables = channels_from_state(field(saved, "variables")?)?;
        let saved_buffer = field(saved, "variable_buffer")?;
        if let Some(names) = saved.find("user_transitions") {
            let names = names
                .as_array()
                .filter(|n| n.len() <= variables.len())
                .ok_or_else(|| bad("invalid saved user transitions"))?;
            let mut users = BTreeSet::new();
            for item in names {
                let valid = item.as_str().filter(|&name| {
                    variables.contains_key(name)
                        && !staged.setup.routes.contains_key(name)
                        && !staged.setup.instant.contains(name)
                });
                if !valid.is_some_and(|name| users.insert(name.to_owned())) {
                    return Err(bad("invalid saved user transition"));
                }
            }
            staged.anim.user_transitions = users;
        }
        let anim = &mut staged.anim;
        if !anim.variables.keys().all(|n| variables.contains_key(n)) {
            return Err(bad("saved state omits a model variable"));
        }
        anim.variables = variables;
        if let Some(graphs) = saved.find("graphs") {
            if graphs.as_object().map(BTreeMap::len) != Some(anim.graphs.len()) {
                return Err(bad("saved expression graph controller layout mismatch"));
            }
            for (name, control) in &mut anim.graphs {
                control.restore(field(graphs, name)?)?;
            }
        }
        if let Some(selectors) = saved.find("selectors") {
            anim.selectors.restore(selectors)?;
        }
        if !anim.mouths.empty() || saved.find("mouths").is_some() {
            anim.mouths.restore(field(saved, "mouths")?)?;
        }
        if let Some(orbits) = saved.find("orbits") {
            anim.orbits.restore(orbits)?;
        }
        let differences = field(saved, "differences")?
            .as_array()
            .filter(|d| d.len() <= MAX_VARIABLES)
            .ok_or_else(|| bad("invalid saved module differences"))?;
        for row in differences {
            let (Some(module), Some(name)) =
                (field(row, "module")?.as_str(), field(row, "name")?.as_str())
            else {
                return Err(bad("invalid saved module name"));
            };
            let channel = channel_of(field(row, "channel")?, 1)?;
            let key = (saved_name(module)?.to_owned(), saved_name(name)?.to_owned());
            if anim.differences.insert(key, channel).is_some() {
                return Err(bad("duplicate saved difference channel"));
            }
        }
        anim.coord = channel_of(field(saved, "coord")?, 2)?;
        anim.scale = channel_of(field(saved, "scale")?, 1)?;
        anim.color = channel_of(field(saved, "color")?, 4)?;
        anim.grayscale = channel_of(field(saved, "grayscale")?, 1)?;
        anim.rot.restore(field(saved, "rot")?)?;
        anim.outer_rot.restore(field(saved, "outer_rot")?)?;
        anim.physics.restore(field(saved, "physics")?)?;
        anim.eyes.restore(field(saved, "eyes")?)?;
        let buffer = saved_buffer
            .as_object()
            .filter(|b| b.len() <= MAX_VARIABLES)
            .ok_or_else(|| bad("invalid saved logical variable buffer"))?;
        anim.buffer.clear();
        for (name, sample) in buffer {
            saved_name(name)?;
            anim.buffer.insert(name.clone(), finite(sample)?);
        }
        let display = field(saved, "displayed_physics")?
            .as_object()
            .filter(|d| d.len() <= MAX_VARIABLES)
            .ok_or_else(|| bad("invalid published physical state"))?;
        for (name, sample) in display {
            saved_name(name)?;
            anim.displayed.insert(name.clone(), finite(sample)?);
        }
        if let Some(offsets) = saved.find("displayed_offsets") {
            let offsets = offsets
                .as_object()
                .ok_or_else(|| bad("invalid published offset state"))?;
            let mut declared = crate::pose::Pose::default();
            super::write_pose(&staged.model, &staged.setup, &staged.anim, &mut declared)?;
            if offsets.len() > declared.variables.len() {
                return Err(bad("too many published offsets"));
            }
            let anim = &mut staged.anim;
            for (name, sample) in offsets {
                if anim.buffer.contains_key(name)
                    || !declared.variables.contains_key(name)
                    || saved_name(name).is_err()
                    || anim
                        .displayed
                        .insert(name.clone(), finite(sample)?)
                        .is_some()
                {
                    return Err(bad("invalid published offset channel"));
                }
            }
        }
        let anim = &mut staged.anim;
        anim.mesh_ratio = finite(field(saved, "mesh")?)?;
        anim.hair_scale = finite(field(saved, "hair")?)?;
        anim.bust_scale = finite(field(saved, "bust")?)?;
        anim.parts_scale = finite(field(saved, "parts")?)?;
        if anim.mesh_ratio < 0.0 {
            return Err(bad("negative saved mesh ratio"));
        }
        anim.hidden = flag(field(saved, "hidden")?)?;
        anim.smoothing = flag(field(saved, "smoothing")?)?;
        anim.queuing = flag(field(saved, "queuing")?)?;
        anim.original_scale = flag(field(saved, "original")?)?;
        anim.dirty = match saved.find("controls_dirty") {
            Some(dirty) => flag(dirty)?,
            None => false,
        };
        if let Some(stereo) = saved.find("stereovision") {
            let Some([enabled, volume, parallax, screen]) = stereo.as_array() else {
                return Err(bad("invalid PSB stereovision state"));
            };
            staged.stereo.assign(StereoSettings {
                enabled: flag(enabled)?,
                volume: finite(volume)?,
                parallax: finite(parallax)?,
                screen: integer(screen, u32::MAX)?,
            });
        }
        let pose = staged.display_pose()?;
        staged.buffer_frame(pose, true)?;
        Ok(staged)
    }

    /// Takes over what `source` is doing, as far as this model has the same
    /// controls. On an error this player is left unchanged.
    pub fn assign_state(&mut self, source: &Player) -> Result<()> {
        let mut staged = self.try_clone()?;
        staged.assign_playback(source)?;
        let mut pose = crate::pose::Pose::default();
        staged.write_logical_pose(&mut pose)?;
        staged.buffer_frame(pose, false)?;
        self.adopt(staged);
        Ok(())
    }

    fn assign_playback(&mut self, source: &Player) -> Result<()> {
        let from = &source.anim;
        let anim = &mut self.anim;
        anim.coord = from.coord.clone();
        anim.scale = from.scale.clone();
        anim.color = from.color.clone();
        anim.grayscale = from.grayscale.clone();
        anim.rot = from.rot.clone();
        anim.outer_rot = from.outer_rot.clone();
        anim.mesh_ratio = from.mesh_ratio;
        anim.hair_scale = from.hair_scale;
        anim.bust_scale = from.bust_scale;
        anim.parts_scale = from.parts_scale;
        anim.queuing = from.queuing;
        anim.original_scale = from.original_scale;
        anim.hidden = from.hidden;
        anim.smoothing = from.smoothing;
        self.stereo.assign(source.stereo.settings());
        anim.physics.assign_controls(&from.physics)?;
        anim.orbits = from.orbits.clone();
        anim.selectors.assign_controls(&from.selectors);
        anim.mouths.assign_controls(&from.mouths);
        for (name, graph) in &mut anim.graphs {
            if let Some(other) = from.graphs.get(name) {
                if self.setup.routes.get(name) == source.setup.routes.get(name) {
                    graph.assign_playback(other);
                }
            }
        }
        if Arc::ptr_eq(&self.model, &source.model) {
            self.anim.eyes.share_random_state(&from.eyes);
        }
        self.anim.buffer = from.buffer.clone();
        for (name, channel) in &from.variables {
            let target = self.route_for(name);
            if source.route_for(name) != target || target == Route::Physics {
                continue;
            }
            self.anim.variables.insert(name.clone(), channel.clone());
        }
        if self.anim.variables.len() > MAX_VARIABLES {
            return Err(Error::limit("PSB variable budget exceeded"));
        }
        self.anim.active.clear();
        let timelines = &source.model.primary_archive().timelines;
        for theirs in &from.active {
            let Some(timeline) = timelines.get(theirs.timeline) else {
                continue;
            };
            let flags = super::PlayFlags {
                parallel: true,
                differential: theirs.differential,
                skip_instant: theirs.skip_instant || theirs.passed,
            };
            self.play_copy(&timeline.label, flags, theirs)?;
        }
        self.anim.dirty |= from.dirty;
        // The solver history stays, but the displayed samples must follow the
        // transferred variables.
        self.anim.displayed.clear();
        Ok(())
    }
}
