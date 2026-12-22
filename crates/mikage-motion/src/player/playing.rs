// SPDX-License-Identifier: GPL-3.0-or-later
//! Timeline playback: starting, advancing, fading, skipping and passing.

use std::sync::Arc;

use super::{checked_name, finite, set_channel, timeline_key, write_pose, Player};
use crate::error::{Error, Result};
use crate::model::{Model, Timeline};
use crate::pose::Pose;
use crate::timeline::{ForwardTimeline, Record, TimelineSink, Track};
use crate::transition::{Channels, Transition, TransitionCommand};

const MAX_WRAPS: u32 = 1024;

/// How a timeline is started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlayFlags {
    /// Keep the other timelines playing.
    pub parallel: bool,
    /// Add the values on top, scaled by the blend ratio.
    pub differential: bool,
    /// Leave out the variables that change instantly.
    pub skip_instant: bool,
}

#[derive(Clone)]
pub(super) struct Playing {
    /// Index into the primary archive's timelines.
    pub(super) timeline: usize,
    /// Set by `cue`, so present on every entry of the active list.
    pub(super) forward: Option<ForwardTimeline>,
    /// Definition track of each track of `forward`.
    channels: Vec<usize>,
    pub(super) offsets: Channels,
    pub(super) weight: Transition,
    end: f32,
    pub(super) differential: bool,
    pub(super) fading_out: bool,
    pub(super) passed: bool,
    pub(super) loop_cued: bool,
    pub(super) skip_instant: bool,
}

impl Playing {
    pub(super) fn new(timeline: usize, differential: bool, skip_instant: bool) -> Self {
        Self {
            timeline,
            forward: None,
            channels: Vec::new(),
            offsets: Channels::new(),
            weight: super::scalar_channel(1.0),
            end: 0.0,
            differential,
            fading_out: false,
            passed: false,
            loop_cued: false,
            skip_instant,
        }
    }

    /// Bits 2 (differential) and 4 (instant tracks suppressed).
    pub(super) fn flags(&self) -> u32 {
        let differential = if self.differential { 2 } else { 0 };
        let instant = if self.skip_instant || self.passed {
            4
        } else {
            0
        };
        differential | instant
    }

    pub(super) fn current_frame(&self) -> f32 {
        self.forward
            .as_ref()
            .map_or(0.0, ForwardTimeline::current_frame)
    }

    fn tick(&mut self, delta: f32) -> Result<()> {
        for offset in self.offsets.values_mut() {
            offset.tick(delta)?;
        }
        self.weight.tick(delta)
    }
}

pub(super) fn records(model: &Model) -> Vec<Vec<Arc<[Record]>>> {
    let record = |f: &crate::model::VariableKey| Record {
        time: f.time as f32,
        skip: f.kind == 0,
        value: f.content.as_ref().map_or(0.0, |c| c.value as f32),
        easing: f.content.as_ref().map_or(0.0, |c| c.easing as f32),
    };
    let timelines = model.timelines.iter();
    timelines
        .map(|t| {
            let tracks = t.variables.iter();
            tracks
                .map(|v| v.frames.iter().map(record).collect())
                .collect()
        })
        .collect()
}

/// A loop with a nonpositive span could not advance, so it plays once.
pub(super) fn loops(timeline: &Timeline) -> bool {
    let begin = timeline.loop_begin as f32;
    begin >= 0.0 && timeline.loop_end as f32 > begin
}

struct Sink<'a> {
    player: &'a mut Player,
    timeline: &'a Timeline,
    channels: &'a [usize],
    offsets: &'a mut Channels,
}

impl TimelineSink for Sink<'_> {
    fn set_variable(&mut self, name: &str, value: f32, duration: f32, easing: f32) -> Result<()> {
        let append = self.player.anim.queuing;
        self.player
            .write_variable(name, value, duration, easing, append)
            .map(drop)
    }

    fn append(&self) -> bool {
        self.player.anim.queuing
    }

    fn set_transition(
        &mut self,
        track: usize,
        value: f32,
        duration: f32,
        exponent: f32,
        append: bool,
    ) -> Result<()> {
        let missing = || Error::invalid("missing E-mote timeline channel");
        let track = self.channels.get(track).ok_or_else(missing)?;
        let name = &self
            .timeline
            .variables
            .get(*track)
            .ok_or_else(missing)?
            .label;
        let channel = if self.player.setup.instant.contains(name) {
            self.player.anim.variables.get_mut(name)
        } else {
            self.offsets.get_mut(name)
        };
        let command = TransitionCommand {
            target: [value, 0.0, 0.0, 0.0],
            duration,
            exponent,
        };
        channel.ok_or_else(missing)?.set_command(command, append)
    }
}

fn unknown() -> Error {
    Error::invalid("unknown E-mote timeline")
}

impl Player {
    fn find_timeline(&self, name: &str) -> Option<usize> {
        let key = timeline_key(name);
        self.setup.timelines.get(key.as_ref()).copied()
    }

    /// Position of `name` in the active list.
    fn find_playing(&self, name: &str) -> Option<usize> {
        let timeline = self.find_timeline(name)?;
        self.anim.active.iter().position(|p| p.timeline == timeline)
    }

    /// (Re)starts a playing entry at `start` and applies the keys in effect.
    pub(super) fn cue(&mut self, play: &mut Playing, start: f32) -> Result<()> {
        let model = Arc::clone(&self.model);
        let setup = Arc::clone(&self.setup);
        let index = play.timeline;
        let timeline = model
            .primary_archive()
            .timelines
            .get(index)
            .ok_or_else(unknown)?;
        let records = setup.records.get(index).ok_or_else(unknown)?;
        let mut tracks = Vec::new();
        play.channels.clear();
        let last_time = timeline.last_time as f32;
        play.end = if 0.0 < last_time { last_time } else { 0.0 };
        for (slot, (variable, records)) in timeline.variables.iter().zip(records).enumerate() {
            let Some(last) = variable.frames.last() else {
                continue;
            };
            if last.content.is_some() {
                return Err(Error::unsupported(
                    "E-mote timeline lacks terminal lookahead",
                ));
            }
            if records.len() == 1 {
                continue;
            }
            let instant = setup.instant.contains(&variable.label);
            let mut track = Track {
                name: variable.label.clone(),
                instant,
                logical_count: (records.len() - 1) as u32,
                cursor: 0,
                records: Arc::clone(records),
            };
            if timeline.last_time < 0.0 {
                let time = records.last().map_or(0.0, |r| r.time);
                if play.end < time {
                    play.end = time;
                }
            }
            play.channels.push(slot);
            if play.flags() & 4 != 0 && instant {
                tracks.push(track);
                continue;
            }
            let offset = play.differential && !instant;
            if offset && !play.offsets.contains_key(&variable.label) {
                play.offsets
                    .insert(variable.label.clone(), super::scalar_channel(0.0));
            }
            let mut cursor = 0;
            while cursor + 2 < records.len() && records[cursor + 1].time <= start {
                cursor += 1;
            }
            track.cursor = cursor as u32;
            while cursor > 0 && records[cursor].skip {
                cursor -= 1;
            }
            let key = records[cursor];
            if !key.skip && key.time <= start && !(play.passed && instant) {
                let rest = records[cursor + 1].time - start - 1.0;
                let duration = if 0.0 < rest { rest } else { 0.0 };
                let append = self.anim.queuing;
                if offset {
                    if let Some(channel) = play.offsets.get_mut(&variable.label) {
                        set_channel(channel, key.value, duration, key.easing, append)?;
                    }
                } else {
                    self.write_variable(&variable.label, key.value, duration, key.easing, append)?;
                }
            }
            tracks.push(track);
        }
        play.forward = Some(ForwardTimeline::new(tracks, play.flags(), start)?);
        Ok(())
    }

    /// Issues the keys of a playing entry up to `frame`.
    fn advance_play(&mut self, play: &mut Playing, frame: f32, inclusive: bool) -> Result<()> {
        let model = Arc::clone(&self.model);
        let timeline = model
            .primary_archive()
            .timelines
            .get(play.timeline)
            .ok_or_else(unknown)?;
        let Some(forward) = play.forward.as_mut() else {
            return Ok(());
        };
        let mut sink = Sink {
            player: self,
            timeline,
            channels: &play.channels,
            offsets: &mut play.offsets,
        };
        forward.forward(frame, inclusive, &mut sink)
    }

    /// Returns the position of the entry, or `None` for an unknown name.
    fn play(&mut self, name: &str, flags: PlayFlags) -> Result<Option<usize>> {
        if !flags.parallel {
            self.anim.active.clear();
        }
        let Some(timeline) = self.find_timeline(name) else {
            return Ok(None);
        };
        // Playing it again restarts the entry in its place.
        let existing = self.find_playing(name);
        let mut play = Playing::new(timeline, flags.differential, flags.skip_instant);
        self.cue(&mut play, 0.0)?;
        let active = &mut self.anim.active;
        match existing {
            Some(at) => {
                active[at] = play;
                Ok(Some(at))
            }
            None => {
                active.push(play);
                Ok(Some(active.len() - 1))
            }
        }
    }

    /// Starts `name` here and moves it to where `source` is.
    pub(super) fn play_copy(
        &mut self,
        name: &str,
        flags: PlayFlags,
        source: &Playing,
    ) -> Result<()> {
        let Some(at) = self.play(name, flags)? else {
            return Ok(());
        };
        let mut active = std::mem::take(&mut self.anim.active);
        let result = self.advance_play(&mut active[at], source.current_frame(), true);
        let play = &mut active[at];
        play.weight = source.weight.clone();
        play.fading_out = source.fading_out;
        for (name, offset) in &mut play.offsets {
            if let Some(previous) = source.offsets.get(name) {
                *offset = previous.clone();
            }
        }
        self.anim.active = active;
        result
    }

    /// Unknown names only stop the other timelines of a non-parallel start.
    pub fn play_timeline(&mut self, name: &str, flags: PlayFlags) -> Result<()> {
        self.play(name, flags).map(drop)
    }

    /// Raises the blend ratio to 1, starting the timeline if needed.
    pub fn fade_in_timeline(&mut self, name: &str, frames: f32, easing: f32) -> Result<()> {
        let playing = self.find_playing(name);
        if playing.is_none() && self.find_timeline(name).is_none() {
            return Ok(());
        }
        let command = Transition::eased_command([1.0, 0.0, 0.0, 0.0], frames, easing)?;
        let at = match playing {
            Some(at) => at,
            None => {
                let flags = PlayFlags {
                    parallel: true,
                    differential: true,
                    skip_instant: false,
                };
                let Some(at) = self.play(name, flags)? else {
                    return Ok(());
                };
                set_channel(&mut self.anim.active[at].weight, 0.0, 0.0, 0.0, false)?;
                at
            }
        };
        let append = self.anim.queuing;
        let play = &mut self.anim.active[at];
        play.weight.set_command(command, append)?;
        play.fading_out = false;
        Ok(())
    }

    /// Lowers the blend ratio to 0 and then stops the timeline.
    pub fn fade_out_timeline(&mut self, name: &str, frames: f32, easing: f32) -> Result<()> {
        if let Some(at) = self.find_playing(name) {
            let append = self.anim.queuing;
            let play = &mut self.anim.active[at];
            set_channel(&mut play.weight, 0.0, frames, easing, append)?;
            play.fading_out = true;
        }
        Ok(())
    }

    /// An empty name stops all timelines.
    pub fn stop_timeline(&mut self, name: &str) {
        if name.is_empty() {
            self.stop_all_timelines();
        } else if let Some(at) = self.find_playing(name) {
            self.anim.active.remove(at);
        }
    }

    pub fn stop_all_timelines(&mut self) {
        self.anim.active.clear();
    }

    pub fn is_timeline_playing(&self, name: &str) -> bool {
        self.find_playing(name).is_some()
    }

    /// Labels and flags of the playing timelines, oldest first.
    pub fn playing_timelines(&self) -> impl ExactSizeIterator<Item = (&str, PlayFlags)> {
        let timelines = &self.model.primary_archive().timelines;
        self.anim.active.iter().map(move |play| {
            let label = timelines.get(play.timeline).map_or("", |t| &t.label);
            let flags = PlayFlags {
                parallel: true,
                differential: play.differential,
                skip_instant: play.skip_instant || play.passed,
            };
            (label, flags)
        })
    }

    pub fn set_timeline_blend_ratio(
        &mut self,
        name: &str,
        ratio: f32,
        duration: f32,
        easing: f32,
        stop_when_done: bool,
    ) -> Result<()> {
        finite(ratio)?;
        finite(duration)?;
        finite(easing)?;
        if let Some(at) = self.find_playing(name) {
            let append = self.anim.queuing;
            let play = &mut self.anim.active[at];
            set_channel(&mut play.weight, ratio, duration, easing, append)?;
            play.fading_out = stop_when_done;
        }
        Ok(())
    }

    /// 0 for a timeline that is not playing.
    pub fn timeline_blend_ratio(&self, name: &str) -> f32 {
        let at = self.find_playing(name);
        at.map_or(0.0, |at| self.anim.active[at].weight.value())
    }

    fn timeline(&self, name: &str) -> Option<&Timeline> {
        let index = self.find_timeline(checked_name(name).ok()?)?;
        self.model.primary_archive().timelines.get(index)
    }

    pub fn is_loop_timeline(&self, name: &str) -> bool {
        self.timeline(name).is_some_and(loops)
    }

    /// Length in frames; 0 for loops and unknown names.
    pub fn timeline_total_frames(&self, name: &str) -> f32 {
        let Some(timeline) = self.timeline(name).filter(|t| !loops(t)) else {
            return 0.0;
        };
        let last_time = timeline.last_time as f32;
        let mut end = if 0.0 < last_time { last_time } else { 0.0 };
        if timeline.last_time < 0.0 {
            for last in timeline.variables.iter().filter_map(|v| v.frames.last()) {
                let time = last.time as f32;
                if end < time {
                    end = time;
                }
            }
        }
        end
    }

    /// The labels of all timelines of the model.
    pub fn timelines(&self) -> impl ExactSizeIterator<Item = &str> {
        let timelines = &self.model.primary_archive().timelines;
        timelines.iter().map(|t| t.label.as_str())
    }

    pub(super) fn progress_timelines(&mut self, delta: f32) -> Result<()> {
        let mut active = std::mem::take(&mut self.anim.active);
        let result = self.progress_list(&mut active, delta);
        self.anim.active = active;
        result
    }

    fn progress_list(&mut self, active: &mut Vec<Playing>, delta: f32) -> Result<()> {
        let model = Arc::clone(&self.model);
        let mut at = 0;
        while at < active.len() {
            let play = &mut active[at];
            let timeline = model
                .primary_archive()
                .timelines
                .get(play.timeline)
                .ok_or_else(unknown)?;
            let mut target = finite(play.current_frame() + delta)?;
            let looping = loops(timeline);
            if looping {
                if play.differential {
                    play.tick(delta)?;
                }
                let mut wraps = 0;
                while f64::from(target) >= timeline.loop_end {
                    wraps += 1;
                    if wraps > MAX_WRAPS {
                        return Err(Error::limit("E-mote loop crossing budget exceeded"));
                    }
                    self.advance_play(play, timeline.loop_end as f32, false)?;
                    target = (timeline.loop_begin + f64::from(target) - timeline.loop_end) as f32;
                    self.cue(play, timeline.loop_begin as f32)?;
                    play.loop_cued = true;
                }
            }
            self.advance_play(play, target, true)?;
            if !looping && play.differential {
                play.tick(delta)?;
            }
            let weight_finished = !play.weight.animating();
            if (!looping && target >= play.end) || (play.fading_out && weight_finished) {
                active.remove(at);
            } else {
                at += 1;
            }
        }
        Ok(())
    }

    /// Jumps to the end of everything that is in motion.
    pub fn skip(&mut self) -> Result<()> {
        self.finish(false)
    }

    /// Like [`Player::skip`], and also moves loops to their loop start.
    pub fn step(&mut self) -> Result<()> {
        self.finish(true)
    }

    /// Hands the rest of the non-looping timelines to the variables.
    pub fn pass(&mut self) -> Result<()> {
        let mut active = std::mem::take(&mut self.anim.active);
        let result = self.pass_list(&mut active);
        self.anim.active = active;
        result
    }

    fn pass_list(&mut self, active: &mut Vec<Playing>) -> Result<()> {
        let model = Arc::clone(&self.model);
        let mut at = 0;
        while at < active.len() {
            let play = &mut active[at];
            let timeline = model
                .primary_archive()
                .timelines
                .get(play.timeline)
                .ok_or_else(unknown)?;
            if loops(timeline) {
                at += 1;
            } else if play.differential {
                if play.flags() & 4 == 0 {
                    let append = self.anim.queuing;
                    set_channel(&mut play.weight, 0.0, 20.0, 0.0, append)?;
                    play.fading_out = true;
                    self.pass_remaining(play, timeline)?;
                    play.passed = true;
                    if let Some(forward) = &mut play.forward {
                        forward.suppress_instant_tracks();
                    }
                }
                at += 1;
            } else {
                self.pass_remaining(play, timeline)?;
                if play.skip_instant {
                    at += 1;
                } else {
                    active.remove(at);
                }
            }
        }
        Ok(())
    }

    /// Sends the remaining keys with their authored times as durations.
    fn pass_remaining(&mut self, play: &Playing, timeline: &Timeline) -> Result<()> {
        let Some(forward) = &play.forward else {
            return Ok(());
        };
        let tracks = timeline.variables.iter().filter(|v| v.frames.len() >= 2);
        for (slot, variable) in tracks.enumerate() {
            let cursor = forward.cursor(slot) as usize;
            if play.differential && !self.setup.instant.contains(&variable.label) {
                continue;
            }
            for frame in variable.frames.iter().skip(cursor + 1) {
                if let Some(content) = frame.content.as_ref().filter(|_| frame.kind != 0) {
                    self.set_variable(
                        &variable.label,
                        content.value as f32,
                        frame.time as f32,
                        content.easing as f32,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn current_pose(&self) -> Result<Pose> {
        let mut pose = Pose::default();
        write_pose(&self.model, &self.setup, &self.anim, &mut pose)?;
        Ok(pose)
    }

    fn finish_list(&mut self, active: &mut Vec<Playing>, step: bool) -> Result<()> {
        let model = Arc::clone(&self.model);
        let mut at = 0;
        while at < active.len() {
            let play = &mut active[at];
            let timeline = model
                .primary_archive()
                .timelines
                .get(play.timeline)
                .ok_or_else(unknown)?;
            if !loops(timeline) || (step && play.fading_out) {
                let end = play.end;
                self.advance_play(play, end, true)?;
                active.remove(at);
                continue;
            }
            if step && !play.loop_cued {
                let (begin, end) = (timeline.loop_begin as f32, timeline.loop_end as f32);
                let distance = end - play.current_frame();
                self.advance_play(play, end, false)?;
                self.cue(play, begin)?;
                play.loop_cued = true;
                self.advance_play(play, begin, true)?;
                if play.differential {
                    play.weight.tick(distance)?;
                    for offset in play.offsets.values_mut() {
                        offset.tick(distance)?;
                    }
                }
            }
            play.weight.skip();
            at += 1;
        }
        Ok(())
    }

    fn finish(&mut self, step: bool) -> Result<()> {
        let has_offsets = !self.anim.differences.is_empty()
            || self.anim.active.iter().any(|p| !p.offsets.is_empty());
        let mut previous = match has_offsets {
            true => Some(self.current_pose()?),
            false => None,
        };
        let mut active = std::mem::take(&mut self.anim.active);
        let result = self.finish_list(&mut active, step);
        self.anim.active = active;
        result?;
        let anim = &mut self.anim;
        anim.rot.skip();
        anim.outer_rot.skip();
        anim.differences.values_mut().for_each(Transition::skip);
        anim.coord.skip();
        anim.scale.skip();
        anim.color.skip();
        anim.mouths.skip();
        anim.selectors.skip(&mut anim.variables)?;
        for (name, graph) in &mut anim.graphs {
            if !graph.running() {
                continue;
            }
            if let Some(receiver) = anim.variables.get_mut(name) {
                let mut sample = receiver.value();
                graph.skip(&mut sample);
                set_channel(receiver, sample, 0.0, 0.0, false)?;
            }
        }
        anim.variables.values_mut().for_each(Transition::skip);
        anim.physics.reset();
        // Queries see the reset at once; the picture keeps the evaluated
        // samples until the next progress.
        let outputs: Vec<String> = self.anim.physics.variables().keys().cloned().collect();
        for name in outputs {
            if self.anim.displayed.contains_key(&name) {
                continue;
            }
            if previous.is_none() {
                previous = Some(self.current_pose()?);
            }
            let sample = previous.as_ref().and_then(|p| p.variables.get(&name));
            let sample = sample.copied().unwrap_or(0.0);
            self.anim.displayed.insert(name, sample);
        }
        self.anim.publish_physics()?;
        if has_offsets {
            // Ending or rewinding a differential timeline also changes the
            // pose between evaluations. Keep the affected samples.
            let next = self.current_pose()?;
            for (name, value) in previous.into_iter().flat_map(|p| p.variables) {
                if next.variables.get(&name) != Some(&value) {
                    self.anim.displayed.entry(name).or_insert(value);
                }
            }
        }
        Ok(())
    }
}
