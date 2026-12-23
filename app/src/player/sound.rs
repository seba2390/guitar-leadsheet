//! Sound files decoded for the player: the recording, and the guitar's notes.

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::errors::Error;
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::probe::Hint;

use crate::settings::Guitar;

/// The lowest note there is a sound file for: the open low E.
const LOWEST: usize = 40;
const NOTES: usize = 49;
/// Semitones a guitar tuned down or with a capo goes past the files, at either
/// end: there the last file is played slower or faster.
const BEYOND: usize = 7;

macro_rules! notes {
    ($dir:literal: $($n:literal)*) => {
        [$(include_bytes!(concat!("../../assets/sounds/", $dir, "/", $n, ".mp3")).as_slice()),*]
    };
}
macro_rules! guitar {
    ($dir:literal) => {
        notes!($dir: 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64
            65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88)
    };
}
static NYLON_A: [&[u8]; NOTES] = guitar!("nylon-a");
static NYLON_B: [&[u8]; NOTES] = guitar!("nylon-b");
static STEEL: [&[u8]; NOTES] = guitar!("steel");

/// Stereo sound.
pub struct Pcm {
    pub rate: f64,
    pub frames: Vec<[f32; 2]>,
}

impl Pcm {
    /// The sound at a point between two frames; silence outside.
    pub fn at(&self, frame: f64) -> [f32; 2] {
        let i = frame.floor();
        let part = (frame - i) as f32;
        let get = |i: f64| -> [f32; 2] {
            let inside = i >= 0. && (i as usize) < self.frames.len();
            if inside {
                self.frames[i as usize]
            } else {
                [0.; 2]
            }
        };
        let (a, b) = (get(i), get(i + 1.));
        [0, 1].map(|c| a[c] + (b[c] - a[c]) * part)
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        decode(Box::new(std::fs::File::open(path)?), "wav")
    }
}

/// One plucked note, in mono.
pub struct Pluck {
    pub rate: f64,
    pub samples: Arc<[f32]>,
}

impl Pluck {
    fn moved(&self, semitones: f64) -> Self {
        Self {
            rate: self.rate * (semitones / 12.).exp2(),
            samples: self.samples.clone(),
        }
    }
}

/// A guitar: a sound for every note.
pub struct Bank(Vec<Pluck>);

impl Bank {
    pub fn load(guitar: Guitar) -> anyhow::Result<Self> {
        let files = match guitar {
            Guitar::NylonA => &NYLON_A,
            Guitar::NylonB => &NYLON_B,
            Guitar::Steel => &STEEL,
        };
        let files = (files.iter())
            .map(|file| Ok(pluck(decode(Box::new(Cursor::new(*file)), "mp3")?)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let (first, last) = (&files[0], &files[NOTES - 1]);
        let below = (1..=BEYOND).rev().map(|k| first.moved(-(k as f64)));
        let above = (1..=BEYOND).map(|k| last.moved(k as f64));
        let (below, above): (Vec<_>, Vec<_>) = (below.collect(), above.collect());
        Ok(Self(below.into_iter().chain(files).chain(above).collect()))
    }

    pub fn note(&self, pitch: u8) -> Option<&Pluck> {
        self.0.get((pitch as usize).checked_sub(LOWEST - BEYOND)?)
    }
}

/// As loud as the other notes, and without the silence before the attack.
fn pluck(sound: Pcm) -> Pluck {
    let mono = |f: &[f32; 2]| (f[0] + f[1]) / 2.;
    let peak = (sound.frames.iter()).fold(1e-6_f32, |m, f| m.max(mono(f).abs()));
    let loud = (sound.frames.iter()).position(|f| mono(f).abs() > 0.03 * peak);
    let start = (loud.unwrap_or(0)).saturating_sub((0.002 * sound.rate) as usize);
    Pluck {
        rate: sound.rate,
        samples: (sound.frames[start..].iter())
            .map(|f| mono(f) / peak)
            .collect(),
    }
}

fn decode(source: Box<dyn MediaSource>, extension: &str) -> anyhow::Result<Pcm> {
    let stream = MediaSourceStream::new(source, Default::default());
    let mut hint = Hint::new();
    hint.with_extension(extension);
    let probed = symphonia::default::get_probe().format(
        &hint,
        stream,
        &Default::default(),
        &Default::default(),
    )?;
    let mut format = probed.format;
    let track = (format.default_track()).ok_or_else(|| anyhow::anyhow!("no sound in the file"))?;
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &Default::default())?;
    let mut sound = Pcm {
        rate: f64::from(track.codec_params.sample_rate.unwrap_or(44100)),
        frames: Vec::with_capacity(track.codec_params.n_frames.unwrap_or(0) as usize),
    };
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(Error::DecodeError(_)) => continue, // a damaged packet is skipped
            Err(e) => return Err(e.into()),
        };
        let channels = decoded.spec().channels.count().max(1);
        let mut samples = SampleBuffer::<f32>::new(decoded.capacity() as u64, *decoded.spec());
        samples.copy_interleaved_ref(decoded);
        let frames = samples.samples().chunks_exact(channels);
        (sound.frames).extend(frames.map(|f| [f[0], f[1.min(channels - 1)]]));
    }
    anyhow::ensure!(!sound.frames.is_empty(), "no sound in the file");
    Ok(sound)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How well a sound repeats after `period` samples, a while into the note.
    fn repeats(p: &Pluck, period: f64) -> f32 {
        let s = &p.samples[(0.15 * p.rate) as usize..];
        let at = |x: f64| {
            let (i, part) = (x as usize, x.fract() as f32);
            s[i] + (s[i + 1] - s[i]) * part
        };
        let (mut ab, mut aa, mut bb) = (0., 0., 0.);
        for (k, &a) in s[..3000].iter().enumerate() {
            let b = at(k as f64 + period);
            ab += a * b;
            aa += a * a;
            bb += b * b;
        }
        ab / (aa * bb).sqrt()
    }

    #[test]
    fn every_guitar_has_every_note_in_tune_and_prompt() {
        for guitar in Guitar::ALL {
            let bank = Bank::load(guitar).unwrap();
            for pitch in 33..=95_u8 {
                let p = bank.note(pitch).unwrap();
                let period = p.rate / (440. * 2_f64.powf((f64::from(pitch) - 69.) / 12.));
                let right = repeats(p, period);
                let off = [-0.5, 0.5].map(|s| repeats(p, period * 2_f64.powf(s / 12.)));
                assert!(
                    right > off[0].max(off[1]),
                    "{guitar:?} {pitch}: {right} {off:?}"
                );
                let attack = p.samples[..(0.06 * p.rate) as usize].iter();
                assert!(attack.fold(0_f32, |m, s| m.max(s.abs())) > 0.3, "{pitch}");
            }
            assert!(bank.note(32).is_none() && bank.note(96).is_none());
        }
    }
}
