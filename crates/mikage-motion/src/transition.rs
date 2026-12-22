// SPDX-License-Identifier: GPL-3.0-or-later
//! Eased transition of one to four values, with a command queue.

use std::collections::{BTreeMap, VecDeque};

use crate::error::{Error, Result};

const MAX_COMMANDS: usize = 1024;

pub(crate) type Channels = BTreeMap<String, Transition>;

/// Only the first `dimension` components take part in value operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TransitionState {
    pub(crate) dimension: u32,
    pub(crate) state: u32,
    pub(crate) current: [f32; 4],
    pub(crate) start: [f32; 4],
    pub(crate) target: [f32; 4],
    pub(crate) progress: f32,
    pub(crate) inverse_duration: f32,
    pub(crate) exponent: f32,
}

impl Default for TransitionState {
    fn default() -> Self {
        Self {
            dimension: 0,
            state: 0,
            current: [0.0; 4],
            start: [0.0; 4],
            target: [0.0; 4],
            progress: 0.0,
            inverse_duration: 0.0,
            exponent: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TransitionCommand {
    pub(crate) target: [f32; 4],
    pub(crate) duration: f32,
    pub(crate) exponent: f32,
}

fn finite(value: f32) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(Error::argument(
            "non-finite E-mote transition values are unsupported",
        ))
    }
}

fn checked(value: f32) -> Result<f32> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::argument(
            "E-mote finite transition arithmetic overflow is unsupported",
        ))
    }
}

/// Power of the easing curve. Returns NaN for an easing that has no usable
/// curve (not finite, or so negative that the power would be subnormal);
/// callers must treat that as an argument error.
pub(crate) fn controller_exponent(easing: f32) -> f32 {
    if !easing.is_finite() {
        return f32::NAN;
    }
    if easing == 0.0 {
        return 1.0;
    }
    if easing > 0.0 {
        return easing + 1.0;
    }
    let exponent = 1.0 / (1.0 - easing);
    if exponent < f32::MIN_POSITIVE {
        f32::NAN
    } else {
        exponent
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Transition {
    state: TransitionState,
    commands: VecDeque<TransitionCommand>,
}

impl Transition {
    pub(crate) fn new(state: TransitionState) -> Result<Self> {
        if state.dimension > 4 {
            return Err(Error::argument(
                "E-mote finite transition dimension must be 0..4",
            ));
        }
        let n = state.dimension as usize;
        for values in [&state.current, &state.start, &state.target] {
            values[..n].iter().try_for_each(|&v| finite(v))?;
        }
        finite(state.progress)?;
        finite(state.inverse_duration)?;
        finite(state.exponent)?;
        Ok(Self {
            state,
            commands: VecDeque::new(),
        })
    }

    /// An idle channel. `dimension` is at most 4.
    pub(crate) fn channel(dimension: u32, current: [f32; 4]) -> Self {
        Self {
            state: TransitionState {
                dimension: dimension.min(4),
                current,
                ..TransitionState::default()
            },
            commands: VecDeque::new(),
        }
    }

    pub(crate) fn eased_command(
        value: [f32; 4],
        duration: f32,
        easing: f32,
    ) -> Result<TransitionCommand> {
        finite(easing)?;
        let exponent = if duration > 0.0 {
            controller_exponent(easing)
        } else {
            1.0
        };
        if exponent.is_nan() {
            return Err(Error::argument(
                "E-mote easing is too negative for a portable transition",
            ));
        }
        Ok(TransitionCommand {
            target: value,
            duration,
            exponent,
        })
    }

    pub(crate) fn set(
        &mut self,
        value: [f32; 4],
        duration: f32,
        easing: f32,
        append: bool,
    ) -> Result<()> {
        self.set_command(Self::eased_command(value, duration, easing)?, append)
    }

    fn len(&self) -> usize {
        self.state.dimension as usize
    }

    fn check_command(&self, command: &TransitionCommand) -> Result<()> {
        command.target[..self.len()]
            .iter()
            .try_for_each(|&v| finite(v))?;
        finite(command.duration)?;
        finite(command.exponent)
    }

    /// Queues behind whatever is running. A negative duration is kept as is.
    pub(crate) fn queue_command(&mut self, command: TransitionCommand) -> Result<()> {
        if self.commands.len() >= MAX_COMMANDS {
            return Err(Error::limit("E-mote transition command capacity exceeded"));
        }
        self.check_command(&command)?;
        if command.duration == 0.0 {
            return Err(Error::argument(
                "zero-duration queued E-mote commands require unsupported admission policy",
            ));
        }
        checked(1.0 / command.duration)?;
        self.commands.push_back(command);
        Ok(())
    }

    /// A nonpositive duration jumps to the target and drops the queue.
    pub(crate) fn set_command(&mut self, command: TransitionCommand, append: bool) -> Result<()> {
        self.admit(command, append, false)
    }

    /// Mouth controls compare the repeated target as a number, not as bits.
    pub(crate) fn set_command_scalar_equality(
        &mut self,
        command: TransitionCommand,
        append: bool,
    ) -> Result<()> {
        self.admit(command, append, true)
    }

    fn admit(
        &mut self,
        command: TransitionCommand,
        append: bool,
        scalar_equality: bool,
    ) -> Result<()> {
        self.check_command(&command)?;
        let n = self.len();
        if command.duration <= 0.0 {
            self.commands.clear();
            self.state.state = 0;
            self.state.current[..n].copy_from_slice(&command.target[..n]);
            return Ok(());
        }
        if !append && self.state.state != 0 {
            let same = if scalar_equality {
                command.target[0] == self.state.target[0]
            } else {
                command.target[..n]
                    .iter()
                    .zip(&self.state.target[..n])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            };
            if same {
                if self.state.inverse_duration == 0.0 {
                    return Err(Error::argument(
                        "zero-rate E-mote remaining-duration comparison is unsupported",
                    ));
                }
                let rest = checked(1.0 - self.state.progress)?;
                let remaining = checked(rest / self.state.inverse_duration)?;
                if remaining < command.duration {
                    return Ok(());
                }
            }
        }
        checked(1.0 / command.duration)?;
        if append && self.commands.len() >= MAX_COMMANDS {
            return Err(Error::limit("E-mote transition command capacity exceeded"));
        }
        if !append {
            self.commands.clear();
            self.state.state = 0;
        }
        self.commands.push_back(command);
        Ok(())
    }

    pub(crate) fn tick(&mut self, delta: f32) -> Result<()> {
        finite(delta)?;
        let n = self.len();
        let s = &mut self.state;
        loop {
            if s.state == 1 {
                let step = checked(s.inverse_duration * delta)?;
                let progress = checked(s.progress + step)?;
                // Stored before the branch and the power call.
                s.progress = progress;
                let distance = checked(progress + -1.0)?;
                if distance >= f32::from_bits(0xb8d1_b717) {
                    s.progress = 1.0;
                    s.current[..n].copy_from_slice(&s.target[..n]);
                    s.state -= 1;
                    continue;
                }
                let weight = progress.powf(s.exponent);
                finite(weight)?;
                let mut next = s.current;
                for ((out, &start), &target) in next.iter_mut().zip(&s.start).zip(&s.target).take(n)
                {
                    let difference = checked(target - start)?;
                    let scaled = checked(weight * difference)?;
                    *out = checked(start + scaled)?;
                }
                s.current = next;
                break;
            }
            if s.state != 0 {
                break;
            }
            let Some(command) = self.commands.pop_front() else {
                break;
            };
            s.start[..n].copy_from_slice(&s.current[..n]);
            s.target[..n].copy_from_slice(&command.target[..n]);
            s.inverse_duration = checked(1.0 / command.duration)?;
            s.progress = 0.0;
            s.state += 1;
            s.exponent = command.exponent;
            // The new command gets the whole delta; nothing is subtracted.
        }
        Ok(())
    }

    pub(crate) fn skip(&mut self) {
        let n = self.len();
        if let Some(last) = self.commands.back() {
            self.state.state = 0;
            self.state.current[..n].copy_from_slice(&last.target[..n]);
            self.commands.clear();
        } else if self.state.state != 0 {
            self.state.state = 0;
            self.state.current[..n].copy_from_slice(&self.state.target[..n]);
        }
    }

    pub(crate) fn state(&self) -> &TransitionState {
        &self.state
    }

    pub(crate) fn commands(&self) -> &VecDeque<TransitionCommand> {
        &self.commands
    }

    #[allow(dead_code)]
    pub(crate) fn queued_commands(&self) -> usize {
        self.commands.len()
    }

    pub(crate) fn value(&self) -> f32 {
        self.state.current[0]
    }

    pub(crate) fn animating(&self) -> bool {
        self.state.state != 0 || !self.commands.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn eases_and_reuses_delta_for_the_next_command() {
        let mut c = Transition::channel(1, [0.0; 4]);
        c.set([10.0, 0.0, 0.0, 0.0], 10.0, 1.0, false).unwrap();
        c.set([20.0, 0.0, 0.0, 0.0], 10.0, 0.0, true).unwrap();
        c.tick(5.0).unwrap();
        assert_eq!(c.value(), 0.0 + 10.0 * 0.5f32.powf(2.0));
        // Ends the first command, then the second consumes all 5 frames too.
        c.tick(5.0).unwrap();
        assert_eq!(c.value(), 15.0);
        c.skip();
        assert_eq!(c.value(), 20.0);
        assert!(!c.animating());
    }

    #[test]
    fn zero_duration_jumps_and_bad_easing_fails() {
        let mut c = Transition::channel(1, [0.0; 4]);
        c.set([3.0, 0.0, 0.0, 0.0], -1.0, 0.0, true).unwrap();
        assert_eq!(c.value(), 3.0);
        assert!(controller_exponent(f32::MIN).is_nan());
        let error = c.set([1.0; 4], 1.0, f32::MIN, false).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Argument);
    }
}
