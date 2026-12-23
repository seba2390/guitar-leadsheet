//! The pipeline's `analysis.json`, as far as the UI needs it.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Analysis {
    pub meta: Meta,
    pub segments: Vec<Segment>,
    pub vocab: Vec<ChordShape>,
    pub pattern: Option<Pattern>,
    /// When each beat falls, in seconds (engine v2).
    #[serde(default)]
    pub beats: Vec<f64>,
    /// Every note heard, with its times (engine v2).
    #[serde(default, rename = "tab")]
    pub heard: Vec<Heard>,
    /// Plain-text tab of every note (`tab.txt` beside `analysis.json`).
    #[serde(skip)]
    pub tab: Option<String>,
    /// The same tab as data, for the engraved view (`tab.json`).
    #[serde(skip)]
    pub tab_data: Option<TabData>,
}

/// A note as it was played.
#[derive(Debug, Clone, Deserialize)]
pub struct Heard {
    /// Seconds in the recording.
    pub start: f64,
    pub end: f64,
    /// The MIDI note.
    pub pitch: u8,
    /// 0 = low E.
    pub string: u8,
}

/// Every note on a grid, bar by bar (`tab.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct TabData {
    /// Columns per beat: 4 (sixteenths) or 3 (eighths in compound meters).
    pub subdiv: u32,
    pub beats_per_bar: u32,
    /// The first bar's number: 0 when it is a pickup.
    #[serde(default = "one")]
    pub first_bar: i32,
    pub bars: Vec<TabBar>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TabBar {
    /// (column, string with 0 = low E, fret, columns long)
    pub notes: Vec<(u32, u8, u32, u32)>,
    /// (column, chord name): the chords that start in this bar.
    pub chords: Vec<(u32, String)>,
    /// How each of `chords` is played there, once matched with the segments.
    #[serde(skip)]
    pub shapes: Vec<Option<Shape>>,
}

impl TabData {
    pub fn columns(&self) -> u32 {
        (self.subdiv * self.beats_per_bar).max(1)
    }

    /// Finds each chord's shape: as played at that spot, or else the chord's usual one.
    fn match_shapes(&mut self, segments: &[Segment], vocab: &[ChordShape]) {
        let subdiv = self.subdiv.max(1);
        for (number, bar) in (self.first_bar..).zip(&mut self.bars) {
            bar.shapes = bar
                .chords
                .iter()
                .map(|(col, name)| {
                    let beat = (col / subdiv) as i32 + 1;
                    let here = segments
                        .iter()
                        .find(|s| s.bar == number && s.beat_in_bar == beat && s.chord == *name);
                    here.map(|s| &s.shape)
                        .filter(|shape| !shape.is_empty())
                        .or_else(|| vocab.iter().find(|c| c.chord == *name).map(|c| &c.shape))
                        .cloned()
                })
                .collect();
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Meta {
    pub title: String,
    /// Who plays it, when the link or the file name says so.
    #[serde(default)]
    pub artist: Option<String>,
    /// Tonic and mode, e.g. "G Dorian".
    pub key: String,
    pub bpm: f64,
    pub beats_per_bar: u32,
    /// The time signature, e.g. "6/8" (engine v2); older songs have none.
    #[serde(default)]
    pub meter: Option<String>,
    /// "straight", "swing", "shuffle" or "compound".
    #[serde(default)]
    pub feel: Option<String>,
    /// What the open strings sound, capo included, low E first; older songs
    /// have none and are in standard tuning, like the next three.
    #[serde(default = "standard")]
    pub open: [u8; 6],
    #[serde(default)]
    pub capo: u8,
    /// What the strings are tuned to, e.g. "D A D G B E".
    #[serde(default)]
    pub tuning: Option<String>,
    /// What that is called, e.g. "Drop D".
    #[serde(default)]
    pub tuning_name: Option<String>,
    /// The recording's length in seconds.
    #[serde(default)]
    pub duration: Option<f64>,
    /// Which of `beats` starts bar 1.
    #[serde(default)]
    pub bar1_beat: Option<i32>,
    /// The tempos the engine weighed (the one it chose, half, double), scored.
    #[serde(default)]
    pub tempo_alternatives: Vec<TempoAlt>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TempoAlt {
    pub bpm: f64,
    #[serde(default)]
    pub score: Option<f64>,
}

/// E2 A2 D3 G3 B3 E4 as MIDI notes.
fn standard() -> [u8; 6] {
    [40, 45, 50, 55, 59, 64]
}

impl Meta {
    /// The song's name and who plays it. A video's title often holds both, as
    /// in `"Song" Artist, Live`.
    pub fn heading(&self) -> (String, Option<String>) {
        let artist = self.artist.clone().filter(|a| !a.trim().is_empty());
        let title = self.title.trim();
        let quoted = title
            .strip_prefix(['"', '“'])
            .and_then(|rest| rest.split_once(['"', '”']))
            .map(|(song, rest)| {
                (
                    song.trim(),
                    rest.trim_matches([' ', '-', '–', '—', ',', '|', ':']),
                )
            })
            .filter(|(song, _)| !song.is_empty());
        match (quoted, artist) {
            (Some((song, "")), artist) => (song.to_string(), artist),
            (Some((song, rest)), None) => (song.to_string(), Some(rest.to_string())),
            (_, artist) => (title.to_string(), artist),
        }
    }

    /// "A♭ major", "F♯ minor", "G Dorian".
    pub fn key_label(&self) -> String {
        let (tonic, mode) = self.key.split_once(' ').unwrap_or((&self.key, ""));
        let mode = match mode {
            m if m.contains("major") => "major",
            m if m.contains("minor") => "minor",
            m => m,
        };
        format!("{} {mode}", crate::chord_name::pretty(tonic))
            .trim_end()
            .to_string()
    }

    /// "Standard", "Drop C♯", "Standard, capo 2".
    pub fn tuning_label(&self) -> String {
        let name = self.tuning_name.as_deref().unwrap_or("Standard");
        let letters = self.tuning.as_deref() == Some(name);
        let mut label = if letters || name.starts_with("Drop ") {
            crate::chord_name::pretty(name)
        } else {
            name.to_string()
        };
        if self.capo > 0 {
            label += &format!(", capo {}", self.capo);
        }
        label
    }

    /// Another way to count the beat that came close (half or double tempo).
    pub fn close_tempo(&self) -> Option<f64> {
        let chosen = self
            .tempo_alternatives
            .iter()
            .find(|t| (t.bpm - self.bpm).abs() < 1.0)?
            .score?;
        self.tempo_alternatives
            .iter()
            .filter(|t| (t.bpm - self.bpm).abs() >= 1.0)
            .filter_map(|t| Some((t.bpm, t.score?)))
            .filter(|&(_, s)| s > chosen - 1.0)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(bpm, _)| bpm)
    }

    /// "4/4", "3/4", "6/8".
    pub fn time_signature(&self) -> String {
        self.meter
            .clone()
            .unwrap_or_else(|| format!("{}/4", self.beats_per_bar))
    }

    /// "4/4 swing", "6/8".
    pub fn meter_label(&self) -> String {
        match self.feel.as_deref() {
            Some(feel @ ("swing" | "shuffle")) => format!("{} {feel}", self.time_signature()),
            _ => self.time_signature(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Segment {
    pub bar: i32,
    /// 1-based beat the chord starts on.
    #[serde(default = "one")]
    pub beat_in_bar: i32,
    pub chord: String,
    pub beats: i32,
    /// Seconds in the recording.
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub end: f64,
    #[serde(default)]
    pub uncertain: bool,
    /// The voicing played here.
    #[serde(default)]
    pub shape: Shape,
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
    /// Slots per beat: 4 (16ths), or 3 (8ths) in compound meters.
    #[serde(default = "four")]
    pub subdiv: usize,
}

fn four() -> usize {
    4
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
            .map(|number| Bar {
                number,
                chords: Vec::new(),
            })
            .collect();
        for s in &self.segments {
            if let Some(bar) = bars.get_mut((s.bar - first.bar) as usize) {
                bar.chords
                    .push((s.beat_in_bar, s.chord.clone(), s.uncertain));
            }
        }
        bars
    }

    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        let mut analysis: Self = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        analysis.tab = path
            .parent()
            .and_then(|dir| std::fs::read_to_string(dir.join("tab.txt")).ok())
            .filter(|t| !t.trim().is_empty());
        analysis.tab_data = path
            .parent()
            .and_then(|dir| std::fs::read_to_string(dir.join("tab.json")).ok())
            .and_then(|t| serde_json::from_str::<TabData>(&t).ok())
            .filter(|t| !t.bars.is_empty());
        if let Some(tab) = &mut analysis.tab_data {
            tab.match_shapes(&analysis.segments, &analysis.vocab);
        }
        Ok(analysis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(title: &str, artist: &str, key: &str) -> Meta {
        serde_json::from_value(serde_json::json!({
            "title": title, "artist": artist, "key": key, "bpm": 92.3, "beats_per_bar": 4
        }))
        .unwrap()
    }

    #[test]
    fn a_quoted_title_is_split_from_the_artist() {
        let heading = |title, artist| meta(title, artist, "C").heading();
        assert_eq!(
            heading("\"Just Us\" Ann & Bo, Live @ Joe's", ""),
            ("Just Us".into(), Some("Ann & Bo, Live @ Joe's".into()))
        );
        assert_eq!(
            heading("\"Just Us\"", "Ann"),
            ("Just Us".into(), Some("Ann".into()))
        );
        assert_eq!(
            heading("\"Heroes\" (live)", "Ann"),
            ("\"Heroes\" (live)".into(), Some("Ann".into()))
        );
        assert_eq!(heading("Song", ""), ("Song".into(), None));
    }

    #[test]
    fn keys_read_like_music() {
        let label = |key| meta("", "", key).key_label();
        assert_eq!(label("Ab Ionian (major)"), "A♭ major");
        assert_eq!(label("F# Aeolian (natural minor)"), "F♯ minor");
        assert_eq!(label("G Dorian"), "G Dorian");
    }

    #[test]
    fn tunings_read_like_a_guitarist_says_them() {
        let mut song = meta("", "", "C"); // from an engine that didn't tell
        assert_eq!(
            (song.tuning_label(), song.open),
            ("Standard".into(), standard())
        );
        song.capo = 2;
        assert_eq!(song.tuning_label(), "Standard, capo 2");
        for (name, letters, label) in [
            ("Drop C#", "C# G# C# F# A# D#", "Drop C♯"),
            ("Double drop D", "D A D G B D", "Double drop D"),
            ("Eb A D G B E", "Eb A D G B E", "E♭ A D G B E"),
        ] {
            (song.tuning_name, song.tuning, song.capo) =
                (Some(name.into()), Some(letters.into()), 0);
            assert_eq!(song.tuning_label(), label);
        }
    }

    #[test]
    fn tab_chords_get_the_shape_played_there() {
        let segments: Vec<Segment> = serde_json::from_str(
            r#"[{"bar": 0, "beat_in_bar": 4, "chord": "Db", "beats": 1, "shape": [9, 8, null, 8, null, null]},
                {"bar": 1, "beat_in_bar": 3, "chord": "Fm7", "beats": 2, "shape": [1, null, 1, 1, 1, null]}]"#,
        )
        .unwrap();
        let vocab: Vec<ChordShape> = serde_json::from_str(
            r#"[{"chord": "Fm7", "shape": [null, 8, 10, 8, 9, 8], "count": 3}]"#,
        )
        .unwrap();
        let mut tab: TabData = serde_json::from_str(
            r#"{"subdiv": 4, "beats_per_bar": 4, "first_bar": 0, "bars": [
                {"notes": [], "chords": [[12, "Db"]]},
                {"notes": [], "chords": [[0, "Fm7"], [8, "Fm7"], [12, "G"]]}]}"#,
        )
        .unwrap();
        tab.match_shapes(&segments, &vocab);
        assert_eq!(tab.bars[0].shapes, [Some(segments[0].shape.clone())]);
        assert_eq!(
            tab.bars[1].shapes,
            [
                Some(vocab[0].shape.clone()),
                Some(segments[1].shape.clone()),
                None
            ]
        );
    }
}
