//! The songs transcribed so far: one folder each in the library folder.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::model::Analysis;

pub struct Song {
    pub dir: PathBuf,
    pub title: String,
    pub key: String,
    pub bpm: f64,
    /// "4/4", "6/8".
    pub meter: String,
    pub bars: usize,
    pub added: SystemTime,
}

impl Song {
    /// "G Dorian · 158 BPM"
    pub fn summary(&self) -> String {
        format!("{} · {:.0} BPM", self.key, self.bpm)
    }
}

/// Every finished song in `dir`, newest first.
pub fn scan(dir: &Path) -> Vec<Song> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut songs: Vec<Song> = entries
        .flatten()
        .filter_map(|entry| {
            let dir = entry.path();
            let json = dir.join("analysis.json");
            if !dir.join("leadsheet.pdf").exists() {
                return None;
            }
            let analysis = Analysis::load(&json).ok()?;
            let added = std::fs::metadata(&json)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            Some(Song {
                title: analysis.meta.title.clone(),
                key: analysis.meta.key.clone(),
                bpm: analysis.meta.bpm,
                meter: analysis.meta.time_signature(),
                bars: analysis.bars().len(),
                added,
                dir,
            })
        })
        .collect();
    songs.sort_by_key(|s| std::cmp::Reverse(s.added));
    songs
}

/// "Today", "Yesterday", "3 days ago", "5 weeks ago".
pub fn ago(time: SystemTime) -> String {
    let days = SystemTime::now()
        .duration_since(time)
        .map_or(0, |d| d.as_secs() / 86_400);
    match days {
        0 => "Today".into(),
        1 => "Yesterday".into(),
        2..=13 => format!("{days} days ago"),
        14..=59 => format!("{} weeks ago", days / 7),
        _ => format!("{} months ago", days / 30),
    }
}
