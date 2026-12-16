//! What the engine is made of: each part with where it comes from, its size and
//! license (shown before setup and in Settings, like Pistachio's download
//! details), and the separation models, which can be downloaded and removed one
//! by one.

use std::path::{Path, PathBuf};

/// One thing the engine downloads, or needs installed beside it.
pub struct Part {
    pub name: &'static str,
    /// What it does here.
    pub note: &'static str,
    pub link: &'static str,
    pub license: &'static str,
    /// About how much room it takes once installed, in bytes; `None` when it
    /// is installed separately.
    pub size: Option<u64>,
}

const MB: u64 = 1_000_000;

/// What setup puts into the engine's folder.
pub const ENGINE: [Part; 7] = [
    Part {
        name: "Demucs 4.1",
        note: "Separates the guitar from the voice and the rest of the band",
        link: "https://github.com/facebookresearch/demucs",
        license: "MIT",
        size: Some(2 * MB),
    },
    Part {
        name: "Demucs model (htdemucs)",
        note: "The default separation model, from Meta's download server",
        link: "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
        license: "MIT",
        size: Some(84 * MB),
    },
    Part {
        name: "madmom",
        note: "Beats, downbeats, chords and key, with its trained networks",
        link: "https://github.com/CPJKU/madmom",
        license: "BSD-2-Clause; its models CC BY-NC-SA 4.0 (non-commercial)",
        size: Some(31 * MB),
    },
    Part {
        name: "Basic Pitch 0.4",
        note: "Transcribes every note the guitar plays, for voicings and tablature",
        link: "https://github.com/spotify/basic-pitch",
        license: "Apache-2.0",
        size: Some(30 * MB),
    },
    Part {
        name: "PyTorch",
        note: "Runs Demucs, on the CPU or the GPU",
        link: "https://pytorch.org",
        license: "BSD-3-Clause",
        size: Some(730 * MB),
    },
    Part {
        name: "NumPy, SciPy, scikit-learn, Numba, librosa",
        note: "The numerical libraries the models are built on",
        link: "https://scientific-python.org",
        license: "BSD-3-Clause",
        size: Some(380 * MB),
    },
    Part {
        name: "yt-dlp",
        note: "Reads YouTube and Instagram links",
        link: "https://github.com/yt-dlp/yt-dlp",
        license: "Unlicense",
        size: Some(25 * MB),
    },
];

/// What comes inside the app itself: nothing to download.
pub const BUNDLED: [Part; 2] = [
    Part {
        name: "FretNet",
        note: "Hears which string and fret each note is played on, for voicings and tablature; \
               trained for this app on GuitarSet (Xi et al., 2018, CC BY 4.0)",
        link: "https://guitarset.weebly.com",
        license: "MIT, like the app",
        size: Some(15 * MB),
    },
    Part {
        name: "Voicing statistics",
        note: "How often guitarists use each chord shape, learned from GuitarSet",
        link: "https://guitarset.weebly.com",
        license: "MIT, like the app",
        size: None,
    },
];

/// What the engine needs but does not download: installed with Homebrew or
/// the system's package manager.
pub const SYSTEM: [Part; 3] = [
    Part {
        name: "Python 3.11",
        note: "The engine gets a private environment; your own packages are not touched",
        link: "https://www.python.org",
        license: "PSF-2.0",
        size: None,
    },
    Part {
        name: "FFmpeg",
        note: "Reads the sound of audio and video files",
        link: "https://ffmpeg.org",
        license: "LGPL-2.1 or later",
        size: None,
    },
    Part {
        name: "LilyPond 2.24",
        note: "Engraves the PDF lead sheet",
        link: "https://lilypond.org",
        license: "GPL-3.0",
        size: None,
    },
];

/// The engine's size on disk, in bytes (about).
pub fn engine_disk() -> u64 {
    ENGINE.iter().filter_map(|p| p.size).sum()
}

/// A way to isolate the guitar: a Demucs model, or none.
pub struct Separation {
    /// What `python -m leadsheet --separation` takes.
    pub id: &'static str,
    pub name: &'static str,
    pub note: &'static str,
    /// Its checkpoint files on Meta's server, with their sizes.
    pub files: &'static [(&'static str, u64)],
    pub license: &'static str,
    pub link: &'static str,
}

const DEMUCS: &str = "https://github.com/facebookresearch/demucs";

pub const SEPARATIONS: [Separation; 4] = [
    Separation {
        id: "htdemucs",
        name: "Demucs",
        note: "Takes the voice out and keeps everything else. Fast, and right for most songs.",
        files: &[("955717e8-8726e21a.th", 84_141_911)],
        license: "MIT",
        link: DEMUCS,
    },
    Separation {
        id: "htdemucs_6s",
        name: "Demucs, six stems",
        note: "Has a guitar stem of its own: for band recordings with bass, drums and keys.",
        files: &[("5c90dfd2-34c22ccb.th", 54_996_327)],
        license: "MIT",
        link: DEMUCS,
    },
    Separation {
        id: "htdemucs_ft",
        name: "Demucs, fine-tuned",
        note: "Four models, one per source: a little cleaner, four times slower.",
        files: &[
            ("f7e0c4bc-ba3fe64a.th", 84_141_271),
            ("d12395a8-e57c48e6.th", 84_141_271),
            ("92cfc3b6-ef3bcb9c.th", 84_141_271),
            ("04573f0d-f3cf25b2.th", 84_141_271),
        ],
        license: "MIT",
        link: DEMUCS,
    },
    Separation {
        id: "none",
        name: "No separation",
        note: "Listens to the whole recording. Fastest; best for solo guitar or guitar and voice.",
        files: &[],
        license: "",
        link: "",
    },
];

/// Where the engine keeps downloaded models: `TORCH_HOME` for the pipeline.
pub fn torch_home() -> PathBuf {
    crate::paths::data_dir().join("models").join("torch")
}

fn checkpoints() -> PathBuf {
    torch_home().join("hub").join("checkpoints")
}

impl Separation {
    pub fn size(&self) -> u64 {
        self.files.iter().map(|(_, n)| n).sum()
    }

    /// Downloaded (or needs nothing).
    pub fn installed(&self) -> bool {
        let dir = checkpoints();
        self.files.iter().all(|(f, _)| dir.join(f).exists())
    }

    /// Bytes of it on disk so far, while it downloads: the finished files and
    /// torch's temporary file.
    pub fn downloaded(&self) -> u64 {
        let dir = checkpoints();
        let done: u64 = self
            .files
            .iter()
            .filter_map(|(f, _)| std::fs::metadata(dir.join(f)).ok())
            .map(|m| m.len())
            .sum();
        let partial: u64 = std::fs::read_dir(&dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().is_none_or(|x| x != "th"))
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len())
            .sum();
        done + partial
    }

    pub fn remove(&self) {
        let dir = checkpoints();
        for (f, _) in self.files {
            let _ = std::fs::remove_file(dir.join(f));
        }
    }
}

/// "84 MB", "1.3 GB".
pub fn size_label(bytes: u64) -> String {
    let mb = bytes as f64 / MB as f64;
    if mb >= 1000. {
        format!("{:.1} GB", mb / 1000.)
    } else if mb >= 10. {
        format!("{mb:.0} MB")
    } else {
        format!("{mb:.1} MB")
    }
}

/// The size of everything under `dir`.
pub fn dir_size(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_size(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map_or(0, |m| m.len()),
            _ => 0,
        })
        .sum()
}
