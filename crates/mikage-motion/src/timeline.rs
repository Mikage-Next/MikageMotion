// SPDX-License-Identifier: GPL-3.0-or-later
//! Forward playback of the variable tracks of one timeline.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::transition::controller_exponent;

const MAX_TRACKS: usize = 1024;
const MAX_RECORDS: usize = 65536;
const MAX_NAME_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Record {
    pub(crate) time: f32,
    /// A key without content: passed over without a command.
    pub(crate) skip: bool,
    pub(crate) value: f32,
    pub(crate) easing: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct Track {
    pub(crate) name: String,
    pub(crate) instant: bool,
    /// `records` holds at least one more entry than this, as lookahead.
    pub(crate) logical_count: u32,
    pub(crate) cursor: u32,
    pub(crate) records: Arc<[Record]>,
}

/// Receiver of the commands a timeline passes over.
pub(crate) trait TimelineSink {
    fn set_variable(&mut self, name: &str, value: f32, duration: f32, easing: f32) -> Result<()>;
    /// Whether transition commands queue behind the running one.
    fn append(&self) -> bool;
    fn set_transition(
        &mut self,
        track: usize,
        value: f32,
        duration: f32,
        exponent: f32,
        append: bool,
    ) -> Result<()>;
}

#[derive(Clone, Debug)]
pub(crate) struct ForwardTimeline {
    tracks: Vec<Track>,
    flags: u32,
    current_frame: f32,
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

fn remaining_duration(next: f32, target: f32) -> Result<f32> {
    let difference = checked(next - target)?;
    let adjusted = checked(difference + -1.0)?;
    Ok(if adjusted > 0.0 { adjusted } else { 0.0 })
}

impl ForwardTimeline {
    pub(crate) fn new(tracks: Vec<Track>, flags: u32, current_frame: f32) -> Result<Self> {
        finite(current_frame)?;
        if tracks.len() > MAX_TRACKS {
            return Err(Error::limit(
                "E-mote timeline exceeds its declared embedding limits",
            ));
        }
        let (mut records, mut names) = (0, 0);
        for track in &tracks {
            if track.name.contains('\0') {
                return Err(Error::argument(
                    "E-mote finite track names cannot contain NUL",
                ));
            }
            if track.logical_count == 0
                || track.cursor >= track.logical_count
                || (track.records.len() as u64) < u64::from(track.logical_count) + 1
            {
                return Err(Error::argument(
                    "E-mote timeline requires explicit count, cursor and following-record storage",
                ));
            }
            if track.records.len() > MAX_RECORDS - records
                || track.name.len() > MAX_NAME_BYTES - names
            {
                return Err(Error::limit(
                    "E-mote timeline records/name capacity exceeded",
                ));
            }
            records += track.records.len();
            names += track.name.len();
            for record in track.records.iter() {
                finite(record.time)?;
                finite(record.value)?;
                finite(record.easing)?;
            }
        }
        Ok(Self {
            tracks,
            flags,
            current_frame,
        })
    }

    /// Issues every key up to `target` (including it when `inclusive`). Flag 2
    /// sends non-instant tracks to `set_transition`, flag 4 skips instant ones.
    /// On error, earlier tracks stay advanced and the failing one does not.
    pub(crate) fn forward(
        &mut self,
        target: f32,
        inclusive: bool,
        sink: &mut dyn TimelineSink,
    ) -> Result<()> {
        finite(target)?;
        let flags = self.flags;
        for (index, track) in self.tracks.iter_mut().enumerate() {
            if flags & 4 != 0 && track.instant {
                continue;
            }
            let mut cursor = track.cursor as usize;
            // `new` guarantees records[logical_count] exists.
            while cursor < track.logical_count as usize - 1 {
                let following = cursor + 1;
                let record = track.records[following];
                let ahead = if inclusive {
                    record.time > target
                } else {
                    record.time >= target
                };
                if ahead {
                    break;
                }
                if !record.skip {
                    let duration = remaining_duration(track.records[cursor + 2].time, target)?;
                    if !track.instant && flags & 2 != 0 {
                        let exponent = controller_exponent(record.easing);
                        if exponent.is_nan() {
                            return Err(Error::argument(
                                "E-mote easing is too negative for a portable transition",
                            ));
                        }
                        let append = sink.append();
                        sink.set_transition(index, record.value, duration, exponent, append)?;
                    } else {
                        sink.set_variable(&track.name, record.value, duration, record.easing)?;
                    }
                }
                cursor = following;
            }
            track.cursor = cursor as u32;
        }
        self.current_frame = target;
        Ok(())
    }

    pub(crate) fn cursor(&self, track: usize) -> u32 {
        self.tracks.get(track).map_or(0, |t| t.cursor)
    }

    pub(crate) fn current_frame(&self) -> f32 {
        self.current_frame
    }

    #[allow(dead_code)]
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn suppress_instant_tracks(&mut self) {
        self.flags |= 4;
    }

    pub(crate) fn tracks(&self) -> &[Track] {
        &self.tracks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Log(Vec<(String, f32, f32)>);

    impl TimelineSink for Log {
        fn set_variable(&mut self, name: &str, value: f32, duration: f32, _: f32) -> Result<()> {
            self.0.push((name.into(), value, duration));
            Ok(())
        }
        fn append(&self) -> bool {
            false
        }
        fn set_transition(&mut self, _: usize, v: f32, d: f32, _: f32, _: bool) -> Result<()> {
            self.0.push((String::new(), v, d));
            Ok(())
        }
    }

    #[test]
    fn issues_passed_keys_with_the_time_left_to_the_next() {
        let key = |time, value, skip| Record {
            time,
            skip,
            value,
            easing: 0.0,
        };
        let records: Arc<[Record]> = [
            key(0.0, 1.0, false),
            key(10.0, 2.0, false),
            key(20.0, 3.0, true),
            key(30.0, 0.0, true),
        ]
        .into();
        let track = Track {
            name: "a".into(),
            instant: false,
            logical_count: 3,
            cursor: 0,
            records,
        };
        let mut line = ForwardTimeline::new(vec![track], 0, 0.0).unwrap();
        let mut log = Log::default();
        line.forward(10.0, false, &mut log).unwrap();
        assert!(log.0.is_empty());
        line.forward(10.0, true, &mut log).unwrap();
        assert_eq!(log.0, [("a".to_string(), 2.0, 9.0)]);
        line.forward(100.0, true, &mut log).unwrap();
        assert_eq!((log.0.len(), line.cursor(0)), (1, 2));
    }
}
