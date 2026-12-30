//! What the engine is made of: each part with where it comes from, its size and
//! license (shown before setup and in Settings, like Pistachio's download
//! details), and the separation models, which can be downloaded and removed one
//! by one.

use std::path::{Path, PathBuf};

/// One thing the engine downloads, or needs installed beside it.
pub struct Part {
    /// What sort of thing it is, for its symbol.
    pub kind: Kind,
    pub name: &'static str,
    /// What it does here.
    pub note: &'static str,
    pub link: &'static str,
    pub license: &'static str,
    /// About how much room it takes once installed, in bytes; `None` when it
    /// is installed separately.
    pub size: Option<u64>,
}

/// What sort of thing a part is: each kind has its own symbol in Settings.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Splits the guitar from the rest of the recording.
    Separation,
    /// A trained network's weights.
    Model,
    /// Beats, chords and key.
    Rhythm,
    /// Notes and tablature.
    Notes,
    /// Learned statistics.
    Data,
    /// A library or runtime the models run on.
    Library,
    /// Reads links or files.
    Reader,
    /// A program installed on the system.
    Program,
    /// Prints the sheet.
    Engraver,
}

const MB: u64 = 1_000_000;

/// What setup puts into the engine's folder.
pub const ENGINE: [Part; 13] = [
    Part {
        kind: Kind::Separation,
        name: "Demucs 4.1",
        note: "Separates the guitar from the voice and the rest of the band",
        link: "https://github.com/facebookresearch/demucs",
        license: "MIT",
        size: Some(2 * MB),
    },
    Part {
        kind: Kind::Model,
        name: "Demucs separation model",
        note: "The default separation model's weights, downloaded from Hugging Face",
        link: "https://huggingface.co/adefossez/HTDemucs",
        license: "MIT",
        size: Some(84 * MB),
    },
    Part {
        kind: Kind::Model,
        name: "Demucs, six stems",
        note: "Hears the guitar by itself; downloaded from Hugging Face",
        link: "https://huggingface.co/adefossez/HTDemucs-6s",
        license: "MIT",
        size: Some(55 * MB),
    },
    Part {
        kind: Kind::Separation,
        name: "Stem Fission v1-Small",
        note: "Takes voice, drums and bass out before the guitar's notes are chosen (Meta, 2026); not on Macs with under 16 GB",
        link: "https://github.com/facebookresearch/stem-fission",
        license: "MIT",
        size: Some(1774 * MB),
    },
    Part {
        kind: Kind::Rhythm,
        name: "madmom",
        note: "Beats, bar lines, chords and key, with its trained networks",
        link: "https://github.com/CPJKU/madmom",
        license: "BSD-2-Clause; its models CC BY-NC-SA 4.0 (non-commercial)",
        size: Some(31 * MB),
    },
    Part {
        kind: Kind::Rhythm,
        name: "Beat This!",
        note: "Beats and bar lines, weighed together with madmom's (Foscarin et al., 2024)",
        link: "https://github.com/CPJKU/beat_this",
        license: "MIT",
        size: Some(83 * MB),
    },
    Part {
        kind: Kind::Rhythm,
        name: "lv-chordia",
        note: "Chords with their sevenths, from a large vocabulary (Jiang et al., 2019)",
        link: "https://pypi.org/project/lv-chordia/",
        license: "MIT",
        size: Some(27 * MB),
    },
    Part {
        kind: Kind::Notes,
        name: "High-resolution guitar transcription",
        note: "Hears every note the guitar plays, for voicings and tablature \
               (Riley et al., 2024)",
        link: "https://huggingface.co/xavriley/midi-transcription-models",
        license: "MIT",
        size: Some(99 * MB),
    },
    Part {
        kind: Kind::Notes,
        name: "Dettato",
        note: "Hears the notes of the whole band; what it, the guitar's own network and the \
               beat agree on goes into the tab (KobiMusic, 2026)",
        link: "https://github.com/kobimusic/dettato",
        license: "Apache-2.0",
        size: Some(61 * MB),
    },
    Part {
        kind: Kind::Library,
        name: "PyTorch",
        note: "Runs the networks, on the CPU or the GPU",
        link: "https://pytorch.org",
        license: "BSD-3-Clause",
        size: Some(730 * MB),
    },
    Part {
        kind: Kind::Library,
        name: "NumPy, SciPy, scikit-learn, Numba, librosa",
        note: "The numerical libraries the models are built on",
        link: "https://scientific-python.org",
        license: "BSD-3-Clause",
        size: Some(380 * MB),
    },
    Part {
        kind: Kind::Reader,
        name: "yt-dlp",
        note: "Reads YouTube and Instagram links",
        link: "https://github.com/yt-dlp/yt-dlp",
        license: "Unlicense",
        size: Some(40 * MB),
    },
    Part {
        kind: Kind::Library,
        name: "Deno",
        note: "Runs the scripts YouTube asks for before it gives a recording's sound",
        link: "https://deno.com",
        license: "MIT",
        size: Some(80 * MB),
    },
];

/// What comes inside the app itself: nothing to download.
pub const BUNDLED: [Part; 5] = [
    Part {
        kind: Kind::Model,
        name: "FretNet",
        note: "Hears which string and fret each note is played on, for voicings and tablature; \
               trained for this app on GuitarSet (Xi et al., 2018, CC BY 4.0)",
        link: "https://guitarset.weebly.com",
        license: "MIT, like the app",
        size: Some(15 * MB),
    },
    Part {
        kind: Kind::Data,
        name: "Voicing statistics",
        note: "How often guitarists use each chord shape, learned from GuitarSet",
        link: "https://guitarset.weebly.com",
        license: "MIT, like the app",
        size: None,
    },
    Part {
        kind: Kind::Notes,
        name: "FluidR3 guitars",
        note: "The recorded notes of the sounds Nylon A and Steel, by Frank Wen",
        link: "https://github.com/gleitz/midi-js-soundfonts",
        license: "CC BY 3.0",
        size: Some(2 * MB),
    },
    Part {
        kind: Kind::Notes,
        name: "Musyng Kite guitar",
        note: "The recorded notes of the sound Nylon B",
        link: "https://github.com/gleitz/midi-js-soundfonts",
        license: "CC BY-SA 3.0",
        size: Some(MB),
    },
    Part {
        kind: Kind::Library,
        name: "Symphonia and CPAL",
        note: "Read the recording and play the sound",
        link: "https://github.com/pdeljanov/Symphonia",
        license: "MPL-2.0 and Apache-2.0",
        size: None,
    },
];

/// What the engine needs but does not download: installed with Homebrew or
/// the system's package manager.
pub const SYSTEM: [Part; 3] = [
    Part {
        kind: Kind::Program,
        name: "Python 3.11",
        note: "The engine gets a private environment; your own packages are not touched",
        link: "https://www.python.org",
        license: "PSF-2.0",
        size: None,
    },
    Part {
        kind: Kind::Reader,
        name: "FFmpeg",
        note: "Reads the sound of audio and video files",
        link: "https://ffmpeg.org",
        license: "LGPL-2.1 or later",
        size: None,
    },
    Part {
        kind: Kind::Engraver,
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
    /// Its repository on Hugging Face (under adefossez), where Demucs 4.1
    /// downloads it from.
    pub repo: &'static str,
    /// What it downloads.
    pub files: &'static [ModelFile],
    pub license: &'static str,
    pub link: &'static str,
    /// How fast it is, 1 (slowest) to 4 (fastest), for the row's meter.
    pub speed: u8,
    /// How right the chords come out on band recordings, 1 to 4, from the
    /// song benchmark of 0.1.2: six stems 0.814 vs 0.825 for
    /// Demucs, no separation 0.839 vs 0.876 on 18 songs (chord changes 0.45
    /// vs 0.54). Fine-tuned is not measured yet: shown as Demucs, which
    /// it refines.
    pub accuracy: u8,
}

/// One file a separation model downloads.
pub struct ModelFile {
    /// What it is, in words.
    pub name: &'static str,
    pub note: &'static str,
    /// Its name in the repository and on disk.
    pub file: &'static str,
    pub size: u64,
}

const DEMUCS: &str = "https://github.com/facebookresearch/demucs";

pub const SEPARATIONS: [Separation; 4] = [
    Separation {
        id: "htdemucs",
        repo: "HTDemucs",
        name: "Demucs",
        note: "Takes the voice out and keeps everything else. Fast, and right for most songs.",
        files: &[ModelFile {
            name: "Hybrid Transformer Demucs",
            note: "One network for voice, drums, bass and everything else",
            file: "955717e8.safetensors",
            size: 84_025_440,
        }],
        license: "MIT",
        link: DEMUCS,
        speed: 3,
        accuracy: 4,
    },
    Separation {
        id: "htdemucs_6s",
        repo: "HTDemucs-6s",
        name: "Demucs, six stems",
        note: "Has a guitar stem of its own, which every song's notes are checked against. Choose it for band recordings with bass, drums and keys.",
        files: &[ModelFile {
            name: "Hybrid Transformer Demucs, six stems",
            note: "One network for guitar, piano, voice, drums, bass and the rest",
            file: "5c90dfd2.safetensors",
            size: 54_885_744,
        }],
        license: "MIT",
        link: DEMUCS,
        speed: 3,
        accuracy: 3,
    },
    Separation {
        id: "htdemucs_ft",
        repo: "HTDemucs-ft",
        name: "Demucs, fine-tuned",
        note: "Four models, one per source: a little cleaner, four times slower.",
        files: &[
            ModelFile {
                name: "Fine-tuned Demucs: drums",
                note: "Trained to pick out the drums",
                file: "f7e0c4bc.safetensors",
                size: 84_025_440,
            },
            ModelFile {
                name: "Fine-tuned Demucs: bass",
                note: "Trained to pick out the bass",
                file: "d12395a8.safetensors",
                size: 84_025_440,
            },
            ModelFile {
                name: "Fine-tuned Demucs: other instruments",
                note: "Trained to pick out everything that is not voice, drums or bass: the guitar",
                file: "92cfc3b6.safetensors",
                size: 84_025_440,
            },
            ModelFile {
                name: "Fine-tuned Demucs: voice",
                note: "Trained to pick out the voice",
                file: "04573f0d.safetensors",
                size: 84_025_440,
            },
        ],
        license: "MIT",
        link: DEMUCS,
        speed: 1,
        accuracy: 4,
    },
    Separation {
        id: "none",
        repo: "",
        name: "No separation",
        note: "Listens to the whole recording. Fastest; best for solo guitar or guitar and voice.",
        files: &[],
        license: "",
        link: "",
        speed: 4,
        accuracy: 2,
    },
];

/// Where the engine keeps downloaded models: `TORCH_HOME` for the pipeline.
pub fn torch_home() -> PathBuf {
    crate::paths::data_dir().join("models").join("torch")
}

/// Where Demucs 4.1 keeps the models it downloads: the Hugging Face cache.
pub fn hf_hub() -> PathBuf {
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if let Some(dir) = env("HF_HUB_CACHE") {
        return dir;
    }
    if let Some(dir) = env("HF_HOME") {
        return dir.join("hub");
    }
    let home = env("HOME").unwrap_or_default();
    env("XDG_CACHE_HOME")
        .unwrap_or_else(|| home.join(".cache"))
        .join("huggingface")
        .join("hub")
}

impl Separation {
    /// Where its files go: its folder in the Hugging Face cache.
    pub fn folder(&self) -> PathBuf {
        hf_hub().join(format!("models--adefossez--{}", self.repo))
    }

    /// Its page on Hugging Face.
    pub fn page(&self) -> String {
        format!("https://huggingface.co/adefossez/{}", self.repo)
    }

    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Downloaded (or needs nothing): every file in one of its snapshots.
    pub fn installed(&self) -> bool {
        if self.files.is_empty() {
            return true;
        }
        std::fs::read_dir(self.folder().join("snapshots"))
            .into_iter()
            .flatten()
            .flatten()
            .any(|snap| {
                self.files.iter().all(|f| {
                    std::fs::metadata(snap.path().join(f.file)).is_ok_and(|m| m.len() == f.size)
                })
            })
    }

    /// Bytes of it on disk so far, while it downloads: the finished and
    /// unfinished files in its folder.
    pub fn downloaded(&self) -> u64 {
        std::fs::read_dir(self.folder().join("blobs"))
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len())
            .sum()
    }

    pub fn remove(&self) {
        if !self.files.is_empty() {
            let _ = std::fs::remove_dir_all(self.folder());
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
