// SPDX-License-Identifier: GPL-3.0-or-later
//! Wind pulses along hair and parts, and the eased model rotation.

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::{PI, TAU};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::state;
use crate::transition::controller_exponent;
use crate::value::Value;

/// -0x1.a36e2ep-14: progress this close to one counts as finished.
const FINISH_THRESHOLD: f32 = f32::from_bits(0xb8d1_b717);
const MAX_ROTATION_COMMANDS: usize = 1024;
const MAX_WIND_STEP: f32 = 1.1;
const PULSES: usize = 128;

/// Rejects a saved state that fails a consistency check.
pub(crate) fn require(passed: bool) -> Result<()> {
    if passed {
        Ok(())
    } else {
        Err(Error::invalid("invalid E-mote solver snapshot"))
    }
}

fn require_finite(value: f32) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid("non-finite E-mote force input"))
    }
}

fn wrapped(mut angle: f32) -> Result<f32> {
    require_finite(angle)?;
    // The native receiver repeatedly adds or subtracts one binary32 turn, so
    // the input is bounded before that loop starts.
    if angle.abs() > TAU * 4096.0 {
        return Err(Error::limit("E-mote rotation exceeds wrapping budget"));
    }
    while angle < 0.0 {
        angle += TAU;
    }
    while angle >= TAU {
        angle -= TAU;
    }
    Ok(angle)
}

#[derive(Clone, Copy, Debug)]
struct Command {
    target: f32,
    rate: f32,
    exponent: f32,
}

#[derive(Clone, Copy, Debug)]
struct Tween {
    begin: f32,
    end: f32,
    exponent: f32,
    progress: f32,
    rate: f32,
}

/// Radians modulo one turn. A timed command takes the shortest path.
#[derive(Clone, Debug, Default)]
pub(crate) struct Rotation {
    commands: VecDeque<Command>,
    current: f32,
    tween: Option<Tween>,
}

impl Rotation {
    pub(crate) fn set(
        &mut self,
        radians: f32,
        duration: f32,
        easing: f32,
        append: bool,
    ) -> Result<()> {
        let value = wrapped(radians)?;
        require_finite(duration)?;
        require_finite(easing)?;
        if duration <= 0.0 {
            self.current = value;
            self.commands.clear();
            self.tween = None;
            return Ok(());
        }
        if let (false, Some(t)) = (append, self.tween) {
            if wrapped(t.end)? == value && (1.0 - t.progress) / t.rate < duration {
                return Ok(());
            }
        }
        let rate = 1.0 / duration;
        require_finite(rate)?;
        let exponent = controller_exponent(easing);
        if exponent.is_nan() {
            return Err(Error::argument(
                "E-mote easing is too negative for a portable transition",
            ));
        }
        let command = Command {
            target: value,
            rate,
            exponent,
        };
        if append {
            if self.commands.len() >= MAX_ROTATION_COMMANDS {
                return Err(Error::limit("E-mote rotation command budget exceeded"));
            }
        } else {
            self.commands.clear();
            self.tween = None;
        }
        self.commands.push_back(command);
        Ok(())
    }

    pub(crate) fn advance(&mut self, frames: f32) -> Result<()> {
        require_finite(frames)?;
        if frames < 0.0 {
            return Err(Error::invalid("negative E-mote rotation step"));
        }
        loop {
            let mut tween = match self.tween {
                Some(tween) => tween,
                None => {
                    let Some(command) = self.commands.pop_front() else {
                        return Ok(());
                    };
                    let begin = self.current;
                    let mut end = command.target;
                    if end - begin > PI {
                        end -= TAU;
                    } else if begin - end > PI {
                        end += TAU;
                    }
                    Tween {
                        begin,
                        end,
                        exponent: command.exponent,
                        progress: 0.0,
                        rate: command.rate,
                    }
                }
            };
            tween.progress += tween.rate * frames;
            self.tween = Some(tween);
            if tween.progress - 1.0 < FINISH_THRESHOLD {
                self.current = wrapped(
                    tween.begin + (tween.end - tween.begin) * tween.progress.powf(tween.exponent),
                )?;
                return Ok(());
            }
            self.current = wrapped(tween.end)?;
            self.tween = None;
            // A command dequeued now reuses this call's whole delta.
        }
    }

    pub(crate) fn skip(&mut self) {
        if let Some(command) = self.commands.back() {
            self.current = command.target;
        } else if let Some(t) = self.tween {
            self.current = t.end;
            if self.current < 0.0 {
                self.current += TAU;
            }
            if self.current >= TAU {
                self.current -= TAU;
            }
        }
        self.commands.clear();
        self.tween = None;
    }

    pub(crate) fn get(&self) -> f32 {
        self.current
    }

    pub(crate) fn animating(&self) -> bool {
        !self.commands.is_empty() || self.tween.is_some()
    }

    pub(crate) fn state(&self) -> Result<Value> {
        let mut map = BTreeMap::new();
        map.insert("current".into(), state::number(f64::from(self.current))?);
        let running = if self.tween.is_some() { 1.0 } else { 0.0 };
        map.insert("running".into(), state::number(running)?);
        if let Some(t) = self.tween {
            let values = [t.begin, t.end, t.exponent, t.progress, t.rate];
            map.insert("tween".into(), state::pack(&values)?);
        }
        let queue = self
            .commands
            .iter()
            .map(|c| state::pack(&[c.target, c.rate, c.exponent]))
            .collect::<Result<Vec<_>>>()?;
        map.insert("queue".into(), Value::Array(queue));
        Ok(Value::Object(map))
    }

    pub(crate) fn restore(&mut self, s: &Value) -> Result<()> {
        let mut next = Rotation {
            current: state::finite(state::field(s, "current")?)?,
            ..Rotation::default()
        };
        require(next.current >= 0.0 && next.current < TAU)?;
        if state::integer(state::field(s, "running")?, 1)? != 0 {
            let [begin, end, exponent, progress, rate] =
                state::unpack::<5>(state::field(s, "tween")?)?;
            require((0.0..TAU).contains(&begin) && (end - begin).abs() <= PI + 1.0 / 1_048_576.0)?;
            require(exponent > 0.0 && (0.0..1.0).contains(&progress) && rate > 0.0)?;
            next.tween = Some(Tween {
                begin,
                end,
                exponent,
                progress,
                rate,
            });
        }
        let queue = state::field(s, "queue")?.as_array();
        require(queue.is_some_and(|q| q.len() <= MAX_ROTATION_COMMANDS))?;
        for row in queue.unwrap_or_default() {
            let [target, rate, exponent] = state::unpack::<3>(row)?;
            require((0.0..TAU).contains(&target) && rate > 0.0 && exponent > 0.0)?;
            next.commands.push_back(Command {
                target,
                rate,
                exponent,
            });
        }
        *self = next;
        Ok(())
    }
}

/// The xorshift stream behind the wind pulses.
#[derive(Clone, Debug)]
pub(crate) struct WindRandom {
    words: [u32; 4],
}

impl WindRandom {
    pub(crate) fn new(seed: u32) -> Self {
        Self {
            words: [123_456_789, 362_436_069, 521_288_629, seed],
        }
    }

    /// Uniform in `[0, 1)`. Named after the C++ method; the stream never ends.
    #[allow(clippy::should_implement_trait)]
    pub(crate) fn next(&mut self) -> f32 {
        let [a, b, c, d] = self.words;
        let t = a ^ (a << 11);
        let w = (t ^ (t >> 8)) ^ d ^ (d >> 19);
        self.words = [b, c, d, w];
        f32::from_bits(0x3f80_0000 | (w & 0x007f_ffff)) - 1.0
    }
}

/// All players share one stream, seeded from the clock at first use.
static SHARED_RANDOM: Mutex<Option<WindRandom>> = Mutex::new(None);

fn clock_seed() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs() as u32)
}

#[derive(Clone, Copy, Debug, Default)]
struct Pulse {
    center: f32,
    power: f32,
    live: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Wind {
    pulses: [Pulse; PULSES],
    input_start: f32,
    input_goal: f32,
    start: f32,
    goal: f32,
    input_speed: f32,
    speed: f32,
    low: f32,
    high: f32,
    timer: f32,
    active: bool,
}

impl Default for Wind {
    fn default() -> Self {
        Self {
            pulses: [Pulse::default(); PULSES],
            input_start: 0.0,
            input_goal: 0.0,
            start: 0.0,
            goal: 0.0,
            input_speed: 0.0,
            speed: 0.0,
            low: 0.0,
            high: 0.0,
            timer: 0.0,
            active: false,
        }
    }
}

impl Wind {
    pub(crate) fn start(
        &mut self,
        mut start: f32,
        mut goal: f32,
        mut speed: f32,
        low: f32,
        high: f32,
        model_scale: f32,
    ) -> Result<()> {
        for v in [start, goal, speed, low, high, model_scale] {
            require_finite(v)?;
        }
        if speed < 0.0 {
            std::mem::swap(&mut start, &mut goal);
            speed = -speed;
        }
        if start == goal || speed == 0.0 || (low == 0.0 && high == 0.0) {
            self.stop();
            return Ok(());
        }
        if model_scale == 0.0 {
            return Err(Error::invalid("zero E-mote wind model scale"));
        }
        let next_start = start / model_scale;
        let next_goal = goal / model_scale;
        let next_speed = speed / model_scale;
        require_finite(next_start)?;
        require_finite(next_goal)?;
        require_finite(next_speed)?;
        require_finite(low - high)?;
        if !self.active || start != self.input_start || goal != self.input_goal {
            self.pulses = [Pulse::default(); PULSES];
            self.input_start = start;
            self.input_goal = goal;
            self.start = next_start;
            self.goal = next_goal;
        }
        self.speed = if self.goal - self.start >= 0.0 {
            next_speed
        } else {
            -next_speed
        };
        self.input_speed = speed;
        self.low = low;
        self.high = high;
        self.timer = 0.0;
        self.active = true;
        Ok(())
    }

    pub(crate) fn stop(&mut self) {
        self.active = false;
        self.pulses = [Pulse::default(); PULSES];
    }

    pub(crate) fn assign_configuration(&mut self, source: &Wind, model_scale: f32) -> Result<()> {
        // The five saved start arguments are copied before starting, so an
        // existing wind keeps its own pulses and endpoints.
        self.input_start = source.input_start;
        self.input_goal = source.input_goal;
        self.input_speed = source.input_speed;
        self.low = source.low;
        self.high = source.high;
        self.start(
            self.input_start,
            self.input_goal,
            self.input_speed,
            self.low,
            self.high,
            model_scale,
        )
    }

    fn update(&mut self, frames: f32, random: &mut WindRandom) {
        self.timer += frames;
        while self.timer >= 0.0 {
            self.timer -= 1.0;
            if random.next() >= 0.0625 {
                continue;
            }
            if let Some(slot) = self.pulses.iter_mut().find(|p| !p.live) {
                *slot = Pulse {
                    center: self.start,
                    power: self.high + (self.low - self.high) * random.next(),
                    live: true,
                };
            }
        }
        for pulse in self.pulses.iter_mut().filter(|p| p.live) {
            pulse.center += self.speed * frames;
            if (self.speed > 0.0 && pulse.center > self.goal)
                || (self.speed < 0.0 && pulse.center < self.goal)
            {
                pulse.live = false;
            }
        }
    }

    pub(crate) fn advance_with(&mut self, mut frames: f32, random: &mut WindRandom) -> Result<()> {
        require_finite(frames)?;
        if !(0.0..=4096.0 * MAX_WIND_STEP).contains(&frames) {
            return Err(Error::limit("E-mote wind step budget exceeded"));
        }
        if !self.active {
            return Ok(());
        }
        while frames > 0.0 {
            let step = if MAX_WIND_STEP < frames {
                MAX_WIND_STEP
            } else {
                frames
            };
            self.update(step, random);
            frames -= step;
        }
        Ok(())
    }

    /// [`Wind::advance_with`] on the shared stream.
    pub(crate) fn advance(&mut self, frames: f32) -> Result<()> {
        if !self.active || frames == 0.0 {
            return Ok(());
        }
        let mut shared = SHARED_RANDOM.lock().unwrap_or_else(PoisonError::into_inner);
        let random = shared.get_or_insert_with(|| WindRandom::new(clock_seed()));
        self.advance_with(frames, random)
    }

    /// Wind speed at a horizontal position: the first pulse covering it.
    pub(crate) fn at(&self, position: f32) -> f32 {
        if self.active {
            for pulse in self.pulses.iter().filter(|p| p.live) {
                let radius = (pulse.power * 0.5) * 4.0;
                if position > pulse.center - radius && position < pulse.center + radius {
                    return if self.speed >= 0.0 {
                        pulse.power
                    } else {
                        -pulse.power
                    };
                }
            }
        }
        0.0
    }

    pub(crate) fn active(&self) -> bool {
        self.active
    }

    pub(crate) fn state(&self) -> Result<Value> {
        let mut map = BTreeMap::new();
        let on = if self.active { 1.0 } else { 0.0 };
        map.insert("on".into(), state::number(on)?);
        if self.input_speed != 0.0 {
            let request = [
                self.input_start,
                self.input_goal,
                self.input_speed,
                self.low,
                self.high,
            ];
            map.insert("request".into(), state::pack(&request)?);
        }
        if !self.active {
            return Ok(Value::Object(map));
        }
        let field = [
            self.input_start,
            self.input_goal,
            self.start,
            self.goal,
            self.speed,
            self.low,
            self.high,
            self.timer,
        ];
        map.insert("field".into(), state::pack(&field)?);
        let pulses = self
            .pulses
            .iter()
            .enumerate()
            .filter(|(_, p)| p.live)
            .map(|(i, p)| state::pack(&[i as f32, p.center, p.power]))
            .collect::<Result<Vec<_>>>()?;
        map.insert("pulses".into(), Value::Array(pulses));
        Ok(Value::Object(map))
    }

    pub(crate) fn restore(&mut self, s: &Value, model_scale: f32) -> Result<()> {
        let mut next = Wind {
            active: state::integer(state::field(s, "on")?, 1)? != 0,
            ..Wind::default()
        };
        if next.active {
            let a = state::unpack::<8>(state::field(s, "field")?)?;
            require(a[0] != a[1] && a[7] >= -1.0 && a[7] <= 0.0)?;
            [
                next.input_start,
                next.input_goal,
                next.start,
                next.goal,
                next.speed,
                next.low,
                next.high,
                next.timer,
            ] = a;
            if s.find("request").is_none() {
                next.input_speed = (next.speed * model_scale).abs();
                require_finite(next.input_speed)?;
            }
            let rows = state::field(s, "pulses")?.as_array();
            require(rows.is_some_and(|r| r.len() <= PULSES))?;
            let mut prior = None;
            for row in rows.unwrap_or_default() {
                let [index, center, power] = state::unpack::<3>(row)?;
                require((0.0..128.0).contains(&index) && index.trunc() == index)?;
                let slot = index as usize;
                require(prior.is_none_or(|p| slot > p))?;
                prior = Some(slot);
                next.pulses[slot] = Pulse {
                    center,
                    power,
                    live: true,
                };
            }
        }
        if let Some(request) = s.find("request") {
            let p = state::unpack::<5>(request)?;
            require(p[0] != p[1] && p[2] > 0.0 && (p[3] != 0.0 || p[4] != 0.0))?;
            require(
                !next.active
                    || (next.input_start == p[0]
                        && next.input_goal == p[1]
                        && next.low == p[3]
                        && next.high == p[4]),
            )?;
            [
                next.input_start,
                next.input_goal,
                next.input_speed,
                next.low,
                next.high,
            ] = p;
        }
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_takes_the_short_way_and_finishes() {
        let mut r = Rotation::default();
        r.set(TAU - 1.0, 2.0, 0.0, false).unwrap();
        r.advance(1.0).unwrap();
        assert_eq!(r.get(), wrapped(-0.5).unwrap());
        r.advance(1.0).unwrap();
        assert_eq!(r.get(), wrapped(-1.0).unwrap());
        assert!(!r.animating());
    }

    #[test]
    fn random_stream_is_fixed_by_the_seed() {
        let mut r = WindRandom::new(1);
        let mut s = r.clone();
        for _ in 0..100 {
            let v = r.next();
            assert!((0.0..1.0).contains(&v));
            assert_eq!(v, s.next());
        }
    }

    #[test]
    fn negative_speed_swaps_the_ends_and_state_round_trips() {
        let mut w = Wind::default();
        w.start(-100.0, 100.0, -4.0, 1.0, 2.0, 2.0).unwrap();
        assert_eq!((w.start, w.goal, w.speed), (50.0, -50.0, -2.0));
        w.advance_with(200.0, &mut WindRandom::new(7)).unwrap();
        let saved = w.state().unwrap();
        let mut other = Wind::default();
        other.restore(&saved, 2.0).unwrap();
        assert_eq!(other.state().unwrap(), saved);
    }
}
