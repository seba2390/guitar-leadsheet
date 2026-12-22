//! Plays a song: its recording, or a guitar playing the transcribed tab or the
//! chords, with a metronome, at any speed and any part of it on repeat.

mod mixer;
mod score;
mod sound;
mod stretch;
mod timeline;

use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use cpal::traits::{DeviceTrait as _, HostTrait as _, StreamTrait as _};

pub use mixer::{Mixer, Source};
pub use sound::{Bank, Pcm};
use timeline::Timeline;

use crate::model::Analysis;

pub struct Player {
    mixer: Arc<Mutex<Mixer>>,
    timeline: Timeline,
    /// The song's bars, and those to play.
    all: RangeInclusive<i32>,
    bars: RangeInclusive<i32>,
    has_tab: bool,
    /// The recording, if it is still there.
    recording: Option<PathBuf>,
    /// The open sound card, while there is something to hear.
    output: Option<Output>,
}

struct Output {
    _stream: cpal::Stream,
    /// The card went away (headphones unplugged).
    lost: Arc<AtomicBool>,
}

impl Player {
    /// `bars`: the song's bar numbers. None when nothing says when they are.
    pub fn new(a: &Analysis, dir: &Path, bars: std::ops::Range<i32>) -> Option<Self> {
        let timeline = Timeline::new(a).filter(|_| !bars.is_empty())?;
        let score = score::Score::new(a, &timeline, bars.clone());
        let has_tab = !score.tab.is_empty();
        let all = bars.start..=bars.end - 1;
        let mut mixer = Mixer::new(Arc::new(score), seconds(&timeline, &all));
        if !has_tab {
            mixer.set_source(Source::Chords);
        }
        Some(Self {
            mixer: Arc::new(Mutex::new(mixer)),
            timeline,
            bars: all.clone(),
            all,
            has_tab,
            recording: Some(dir.join("mix.wav")).filter(|p| p.is_file()),
            output: None,
        })
    }

    pub fn mixer(&self) -> MutexGuard<'_, Mixer> {
        self.mixer.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn offers(&self, source: Source) -> bool {
        match source {
            Source::Song => self.recording.is_some(),
            Source::Tab => self.has_tab,
            Source::Chords => true,
        }
    }

    pub fn recording(&self) -> Option<&Path> {
        self.recording.as_deref()
    }

    pub fn all(&self) -> &RangeInclusive<i32> {
        &self.all
    }

    pub fn bars(&self) -> &RangeInclusive<i32> {
        &self.bars
    }

    /// Chooses the bars to play.
    pub fn set_bars(&mut self, first: i32, last: i32) {
        let first = first.clamp(*self.all.start(), *self.all.end());
        let last = last.clamp(first, *self.all.end());
        self.bars = first..=last;
    }

    /// Plays the chosen bars from now on; a moment apart from choosing them, as
    /// a knob passes many on its way.
    pub fn apply_bars(&self) {
        self.mixer().set_range(seconds(&self.timeline, &self.bars));
    }

    /// The bar being played and how far into it; the chosen bars' first or last
    /// at their very edges.
    pub fn now(&self) -> (i32, f64) {
        let at = self.mixer().at();
        match self.timeline.bar_at(at) {
            (bar, _) if bar < *self.bars.start() => (*self.bars.start(), 0.),
            (bar, _) if bar > *self.bars.end() => (*self.bars.end(), 1.),
            now => now,
        }
    }

    pub fn seek_bar(&self, number: i32) {
        self.mixer().seek(self.timeline.bar_start(number));
    }

    /// Opens the sound card and plays.
    pub fn play(&mut self) -> anyhow::Result<()> {
        if self.output.as_ref().is_none_or(Output::is_lost) {
            self.output = None;
            self.output = Some(open(&self.mixer)?);
        }
        self.mixer().play();
        Ok(())
    }

    pub fn lost(&self) -> bool {
        self.output.as_ref().is_some_and(Output::is_lost)
    }

    /// Lets go of the sound card: the next time the one in use then is opened.
    pub fn close(&mut self) {
        self.mixer().pause();
        self.output = None;
    }
}

impl Output {
    fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }
}

fn seconds(t: &Timeline, bars: &RangeInclusive<i32>) -> (f64, f64) {
    let start = t.bar_start(*bars.start());
    (start, t.bar_start(bars.end() + 1).max(start + 0.1))
}

fn open(mixer: &Arc<Mutex<Mixer>>) -> anyhow::Result<Output> {
    let device = (cpal::default_host().default_output_device())
        .ok_or_else(|| anyhow::anyhow!("there is no sound output"))?;
    let config = device.default_output_config()?;
    let lost = Arc::new(AtomicBool::new(false));
    let format = config.sample_format();
    let config = config.config();
    {
        let mut mixer = mixer.lock().unwrap_or_else(|e| e.into_inner());
        mixer.set_rate(f64::from(config.sample_rate.0));
    }
    let stream = match format {
        cpal::SampleFormat::I16 => stream::<i16>(&device, &config, mixer, &lost)?,
        cpal::SampleFormat::U16 => stream::<u16>(&device, &config, mixer, &lost)?,
        cpal::SampleFormat::I32 => stream::<i32>(&device, &config, mixer, &lost)?,
        _ => stream::<f32>(&device, &config, mixer, &lost)?,
    };
    stream.play()?;
    Ok(Output {
        _stream: stream,
        lost,
    })
}

fn stream<T: cpal::SizedSample + cpal::FromSample<f32>>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    mixer: &Arc<Mutex<Mixer>>,
    lost: &Arc<AtomicBool>,
) -> anyhow::Result<cpal::Stream> {
    let (mixer, lost) = (Arc::clone(mixer), Arc::clone(lost));
    let channels = usize::from(config.channels);
    let mut sound = Vec::new();
    Ok(device.build_output_stream(
        config,
        move |out: &mut [T], _| {
            sound.resize(out.len(), 0.);
            let mut mixer = mixer.lock().unwrap_or_else(|e| e.into_inner());
            mixer.render(&mut sound, channels);
            for (to, from) in out.iter_mut().zip(&sound) {
                *to = T::from_sample(*from);
            }
        },
        move |e| {
            crate::diagnostics::error(format!("sound output: {e}"));
            // a short hiccup is only logged
            if matches!(e, cpal::StreamError::DeviceNotAvailable) {
                lost.store(true, Ordering::Relaxed);
            }
        },
        None,
    )?)
}
