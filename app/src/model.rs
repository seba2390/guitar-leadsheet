//! The pipeline's `analysis.json`, as far as the UI needs it.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Analysis {
    pub meta: Meta,
    pub segments: Vec<Segment>,
    pub vocab: Vec<ChordShape>,
    pub pattern: Option<Pattern>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Meta {
    pub title: String,
    /// Tonic and mode, e.g. "G Dorian".
    pub key: String,
    pub bpm: f64,
    pub beats_per_bar: u32,
    pub tonality: Tonality,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tonality {
    /// The scale madmom detected, i.e. the key signature ("F major").
    pub madmom_key: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Segment {
    pub bar: i32,
    /// 1-based beat the chord starts on.
    #[serde(default = "one")]
    pub beat_in_bar: i32,
    pub chord: String,
    pub beats: i32,
    #[serde(default)]
    pub uncertain: bool,
}

/// One fret per string, low E first; `None` = not played.
pub type Shape = Vec<Option<u8>>;

#[derive(Debug, Clone, Deserialize)]
pub struct ChordShape {
    pub chord: String,
    pub shape: Shape,
    pub count: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Pattern {
    /// 16th-note slots of one bar: chord (fingers) hits.
    pub treble: Vec<bool>,
    /// 16th-note slots of one bar: bass (thumb) hits.
    pub bass: Vec<bool>,
}

fn one() -> i32 {
    1
}

/// One bar of the chart: the chords that start in it, with their beat.
pub struct Bar {
    pub number: i32,
    pub chords: Vec<(i32, String, bool)>,
}

impl Analysis {
    /// Bars from the first chord to the last, so the progression reads like a
    /// chart. A bar with no new chord continues the previous one.
    pub fn bars(&self) -> Vec<Bar> {
        let bpb = self.meta.beats_per_bar.max(1) as i32;
        let (Some(first), Some(last)) = (self.segments.first(), self.segments.last()) else {
            return Vec::new();
        };
        let end_beat = (last.bar - 1) * bpb + (last.beat_in_bar - 1) + last.beats;
        let last_bar = (end_beat - 1).div_euclid(bpb) + 1;
        let mut bars: Vec<Bar> = (first.bar..=last_bar.max(first.bar))
            .map(|number| Bar { number, chords: Vec::new() })
            .collect();
        for s in &self.segments {
            if let Some(bar) = bars.get_mut((s.bar - first.bar) as usize) {
                bar.chords.push((s.beat_in_bar, s.chord.clone(), s.uncertain));
            }
        }
        bars
    }

    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
}
