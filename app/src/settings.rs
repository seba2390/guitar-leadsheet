//! The few things the user can set, kept in `settings.json`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Appearance {
    #[default]
    System,
    Light,
    Dark,
}

/// The guitar the player plays Tab and Chords on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Guitar {
    #[default]
    NylonA,
    NylonB,
    Steel,
}

impl Guitar {
    pub const ALL: [Self; 3] = [Self::NylonA, Self::NylonB, Self::Steel];

    pub fn name(self) -> &'static str {
        match self {
            Self::NylonA => "Nylon A",
            Self::NylonB => "Nylon B",
            Self::Steel => "Steel",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default)]
    pub appearance: Appearance,
    /// The browser whose sign-in links may use (Instagram), as yt-dlp names it.
    #[serde(default)]
    pub browser: Option<String>,
    /// Keep a copy of that browser's YouTube and Instagram sign-in, so that it is not
    /// read (and macOS does not ask for a password) for every song.
    #[serde(default)]
    pub remember_sign_in: bool,
    /// How new songs are transcribed.
    #[serde(default)]
    pub transcription: Transcription,
    #[serde(default)]
    pub guitar: Guitar,
    /// Look for a new version at launch.
    #[serde(default = "yes")]
    pub check_updates: bool,
    /// A version the user chose to skip: not offered again at launch.
    #[serde(default)]
    pub skipped_version: Option<String>,
}

fn yes() -> bool {
    true
}

/// The engine's choices for new songs, passed to `python -m leadsheet`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Transcription {
    /// The Demucs model that isolates the guitar, or "none".
    pub separation: String,
    /// Chord symbols: "triads", "sevenths" or "full".
    pub detail: String,
    /// "auto" or a fixed meter such as "6/8".
    pub meter: String,
    /// "auto", "standard" or the six strings from the lowest, such as "D A D G B E".
    pub tuning: String,
    /// "auto" or the fret the capo is on, "0" for none.
    pub capo: String,
    /// The sheet shows every note with its tab below, not only a chord chart.
    /// (Saved as `score`: before 0.1.3 the setting was `tab`, off unless chosen.)
    #[serde(rename = "score")]
    pub tab: bool,
    /// Where Demucs runs: "auto", "cpu" or "gpu".
    pub device: String,
}

impl Default for Transcription {
    fn default() -> Self {
        Self {
            separation: "htdemucs".into(),
            detail: "full".into(),
            meter: "auto".into(),
            tuning: "auto".into(),
            capo: "auto".into(),
            tab: true,
            device: "auto".into(),
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            appearance: Appearance::default(),
            browser: None,
            remember_sign_in: false,
            transcription: Transcription::default(),
            guitar: Guitar::default(),
            check_updates: true,
            skipped_version: None,
        }
    }
}

impl Settings {
    fn path() -> std::path::PathBuf {
        crate::paths::config_dir().join("settings.json")
    }

    pub fn load() -> Self {
        let mut settings: Self = std::fs::read_to_string(Self::path())
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        // up to 0.1.3 odd meters were a choice of their own
        if settings.transcription.meter == "auto+odd" {
            settings.transcription.meter = "auto".into();
        }
        settings
    }

    /// Where links find the remembered sign-in, when there is one to use or to make.
    pub fn sign_in_file(&self) -> Option<std::path::PathBuf> {
        (self.remember_sign_in && self.browser.is_some()).then(crate::paths::sign_in_file)
    }

    pub fn save(&self) {
        let path = Self::path();
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(text) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, text);
        }
    }
}
