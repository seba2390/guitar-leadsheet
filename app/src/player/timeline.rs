//! Where every beat falls in the recording, so that bars, notes and the
//! metronome follow the players instead of a fixed tempo.

use crate::model::Analysis;

/// A bar starts this much before its first beat, so a note played a hair early
/// is still heard when playback starts there.
const LEAD: f64 = 0.03;

#[derive(Debug, Clone)]
pub struct Timeline {
    /// (beat, seconds), both rising; beat 0 is the first of bar 1.
    points: Vec<(f64, f64)>,
    beats_per_bar: f64,
}

impl Timeline {
    /// From the beats the engine heard, or for a song from an older engine
    /// from when its chords start.
    pub fn new(a: &Analysis) -> Option<Self> {
        let per_bar = f64::from(a.meta.beats_per_bar.max(1));
        let heard = a.meta.bar1_beat.filter(|_| a.beats.len() > 1);
        let all: Vec<(f64, f64)> = match heard {
            Some(first) => (a.beats.iter().enumerate())
                .map(|(i, t)| (i as f64 - f64::from(first), *t))
                .collect(),
            None => (a.segments.iter())
                .flat_map(|s| {
                    let beat = f64::from(s.bar - 1) * per_bar + f64::from(s.beat_in_bar - 1);
                    [(beat, s.start), (beat + f64::from(s.beats), s.end)]
                })
                .collect(),
        };
        let mut points: Vec<(f64, f64)> = Vec::new();
        for (beat, t) in all {
            let rises = points.last().is_none_or(|l| beat > l.0 && t > l.1 + 0.01);
            if rises && t.is_finite() {
                points.push((beat, t));
            }
        }
        (points.len() > 1).then_some(Self {
            points,
            beats_per_bar: per_bar,
        })
    }

    pub fn beats_per_bar(&self) -> usize {
        self.beats_per_bar as usize
    }

    /// The straight line through the points around `at`, also past the ends.
    fn between(&self, at: f64, key: fn(&(f64, f64)) -> (f64, f64)) -> f64 {
        let i = self.points.partition_point(|p| key(p).0 <= at);
        let i = i.clamp(1, self.points.len() - 1);
        let ((x0, y0), (x1, y1)) = (key(&self.points[i - 1]), key(&self.points[i]));
        y0 + (at - x0) / (x1 - x0) * (y1 - y0)
    }

    pub fn seconds(&self, beat: f64) -> f64 {
        self.between(beat, |p| *p)
    }

    pub fn beat(&self, seconds: f64) -> f64 {
        self.between(seconds, |p| (p.1, p.0))
    }

    /// When playback of a bar begins.
    pub fn bar_start(&self, number: i32) -> f64 {
        (self.seconds(f64::from(number - 1) * self.beats_per_bar) - LEAD).max(0.)
    }

    /// The bar being played and how far into it (0 to 1).
    pub fn bar_at(&self, seconds: f64) -> (i32, f64) {
        // a hair more than the lead, or rounding could land a bar early
        let bars = self.beat(seconds + LEAD + 1e-6) / self.beats_per_bar;
        let within = self.beat(seconds) / self.beats_per_bar - bars.floor();
        (bars.floor() as i32 + 1, within.clamp(0., 1.))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(json: serde_json::Value) -> Analysis {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn bars_follow_the_beats_that_were_heard() {
        // a pickup beat, then a bar that slows down
        let t = Timeline::new(&song(serde_json::json!({
            "meta": {"title": "", "key": "C", "bpm": 100, "beats_per_bar": 2, "bar1_beat": 1},
            "segments": [], "vocab": [], "pattern": null,
            "beats": [0.5, 1.0, 1.5, 2.1, 2.8]
        })))
        .unwrap();
        assert_eq!(t.seconds(0.), 1.0);
        assert!((t.seconds(2.5) - 2.45).abs() < 1e-9);
        assert!((t.bar_start(2) - (2.1 - LEAD)).abs() < 1e-9);
        assert_eq!(t.bar_at(1.0).0, 1);
        assert_eq!(t.bar_at(t.bar_start(2)), (2, 0.));
        assert_eq!(t.bar_at(0.6).0, 0);
        // on past the last beat at its pace
        assert!((t.seconds(4.) - 3.5).abs() < 1e-9);
        assert!((t.beat(t.seconds(1.3)) - 1.3).abs() < 1e-9);
    }

    #[test]
    fn an_older_song_goes_by_its_chords() {
        let t = Timeline::new(&song(serde_json::json!({
            "meta": {"title": "", "key": "C", "bpm": 120, "beats_per_bar": 4},
            "vocab": [], "pattern": null,
            "segments": [
                {"bar": 1, "beat_in_bar": 1, "chord": "C", "beats": 4, "start": 1.0, "end": 3.0},
                {"bar": 2, "beat_in_bar": 1, "chord": "G", "beats": 4, "start": 3.0, "end": 5.0}]
        })))
        .unwrap();
        assert!((t.seconds(4.) - 3.0).abs() < 1e-9);
        assert!((t.seconds(6.) - 4.0).abs() < 1e-9);
    }

    #[test]
    fn without_times_there_is_no_timeline() {
        let a = song(serde_json::json!({
            "meta": {"title": "", "key": "C", "bpm": 120, "beats_per_bar": 4},
            "vocab": [], "pattern": null,
            "segments": [{"bar": 1, "beat_in_bar": 1, "chord": "C", "beats": 4}]
        }));
        assert!(Timeline::new(&a).is_none());
    }
}
