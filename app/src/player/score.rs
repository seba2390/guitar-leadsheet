//! What the player's guitar plays: the transcribed notes, or the chords in the
//! song's strumming pattern.

use super::timeline::Timeline;
use crate::model::Analysis;

/// The open strings as MIDI notes, low E first.
const OPEN: [u8; 6] = [40, 45, 50, 55, 59, 64];

#[derive(Debug, Clone, PartialEq)]
pub struct Note {
    /// Seconds in the recording.
    pub start: f64,
    pub end: f64,
    /// 0 = low E: a string sounds one note at a time.
    pub string: u8,
    pub pitch: u8,
    /// How hard it is played, 0 to 1.
    pub force: f32,
}

#[derive(Debug, Default)]
pub struct Score {
    pub tab: Vec<Note>,
    pub chords: Vec<Note>,
    /// Every beat, and whether it starts a bar.
    pub clicks: Vec<(f64, bool)>,
}

impl Score {
    /// `bars`: the song's bar numbers.
    pub fn new(a: &Analysis, t: &Timeline, bars: std::ops::Range<i32>) -> Self {
        let mut tab: Vec<Note> = (a.heard.iter())
            .filter(|n| n.end > n.start && n.string < 6)
            .map(|n| Note {
                start: n.start,
                end: n.end,
                string: n.string,
                pitch: n.pitch,
                force: force(t, n.start, n.string),
            })
            .collect();
        tab.sort_by(|a, b| a.start.total_cmp(&b.start));
        let per_bar = t.beats_per_bar() as i32;
        let clicks = ((bars.start - 1) * per_bar..(bars.end - 1) * per_bar)
            .map(|beat| (t.seconds(f64::from(beat)), beat.rem_euclid(per_bar) == 0))
            .filter(|c| c.0 >= 0.)
            .collect();
        Self {
            tab,
            chords: strummed(a, t, bars),
            clicks,
        }
    }
}

/// The transcription doesn't say how loud a note was, so the beat it falls on
/// does, with a little unevenness (always the same for the same note).
fn force(t: &Timeline, seconds: f64, string: u8) -> f32 {
    let beat = t.beat(seconds);
    let on_beat = (beat - beat.round()).abs() < 0.12;
    let on_one = on_beat && beat.round().rem_euclid(t.beats_per_bar() as f64) == 0.;
    let mut force = if on_beat { 0.72 } else { 0.56 };
    force += if string < 2 { 0.1 } else { 0. } + if on_one { 0.08 } else { 0. };
    let uneven = (seconds * 7919. + f64::from(string) * 3.7).sin().abs() as f32;
    (force + 0.08 * uneven).min(1.)
}

/// The chords as they are fingered, on the hits of the strumming pattern: the
/// fingers where it has them, the thumb on the strong beats and leading into them.
fn strummed(a: &Analysis, t: &Timeline, bars: std::ops::Range<i32>) -> Vec<Note> {
    let beats = t.beats_per_bar();
    let (subdiv, fingers, thumb) = match &a.pattern {
        Some(p) if p.treble.iter().any(|hit| *hit) => {
            (p.subdiv.max(1), p.treble.as_slice(), p.bass.as_slice())
        }
        _ => (1, [].as_slice(), [].as_slice()), // on every beat
    };
    let slots = beats * subdiv;
    let strong = |slot: usize| {
        slot.is_multiple_of(slots) || (beats.is_multiple_of(2) && slot % slots == slots / 2)
    };
    let hit = |hits: &[bool], slot: usize| hits.get(slot).copied().unwrap_or(hits.is_empty());
    let mut notes = Vec::new();
    let mut last = None;
    for bar in bars {
        for slot in 0..slots {
            let beat = f64::from(bar - 1) * beats as f64 + slot as f64 / subdiv as f64;
            let at = t.seconds(beat);
            let found = a.segments.partition_point(|s| s.start <= at + 0.04);
            let Some(i) = found.checked_sub(1).filter(|_| at >= 0.) else {
                continue;
            };
            let strings: Vec<(u8, u8)> = (a.segments[i].shape.iter().zip(OPEN).enumerate())
                .filter_map(|(string, (fret, open))| Some((string as u8, open + (*fret)?)))
                .collect();
            let changed = last.replace(i) != Some(i);
            let bass = strong(slot) || (strong(slot + subdiv / 2) && hit(thumb, slot));
            let treble = hit(fingers, slot);
            let long = t.seconds(beat + 1.6) - at;
            for (k, (string, pitch)) in strings.into_iter().enumerate() {
                if changed || (if k == 0 { bass } else { treble }) {
                    let start = at + k as f64 * 0.007;
                    notes.push(Note {
                        start,
                        end: start + long,
                        string,
                        pitch,
                        force: force(t, at, string),
                    });
                }
            }
        }
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chords_follow_the_pattern_and_change_on_time() {
        let a: Analysis = serde_json::from_value(serde_json::json!({
            "meta": {"title": "", "key": "C", "bpm": 60, "beats_per_bar": 4, "bar1_beat": 0},
            "vocab": [], "beats": [0, 1, 2, 3, 4, 5, 6, 7, 8],
            "pattern": {"treble": [false, true, false, false, false, false, false, true],
                        "bass": [true, false, false, true, true, false, false, false], "subdiv": 2},
            "segments": [
                {"bar": 1, "chord": "E", "beats": 4, "shape": [0, 2, null, null, null, null],
                 "start": 0.0, "end": 4.0},
                {"bar": 2, "chord": "A", "beats": 4, "shape": [null, 0, 2, null, null, null],
                 "start": 4.0, "end": 8.0}]
        }))
        .unwrap();
        let t = Timeline::new(&a).unwrap();
        let score = Score::new(&a, &t, 1..3);
        let at = |pitch: u8| -> Vec<f64> {
            let of = score.chords.iter().filter(|n| n.pitch == pitch);
            of.map(|n| (n.start * 10.).round() / 10.).collect()
        };
        // the thumb: on one, into the middle, the middle
        assert_eq!(at(40), [0., 1.5, 2.]);
        // the fingers: with the first chord, then the pattern
        assert_eq!(at(47), [0., 0.5, 3.5]);
        assert_eq!(at(45), [4., 5.5, 6.]);
        assert_eq!(score.clicks.len(), 8);
        assert_eq!(score.clicks[4], (4., true));
        assert!(!score.clicks[5].1);
    }
}
