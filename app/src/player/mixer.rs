//! Everything the player sounds, frame by frame: the song or a guitar playing
//! its tab or chords, and the metronome. It knows nothing of the sound card.

use std::f64::consts::TAU;
use std::sync::Arc;

use super::score::{Note, Score};
use super::sound::{Bank, Pcm, Pluck};
use super::stretch::Stretch;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Song,
    Tab,
    Chords,
}

/// The guitar's level beside the recordings.
const GUITAR: f32 = 0.22;

pub struct Mixer {
    /// Frames a second.
    rate: f64,
    score: Arc<Score>,
    pub song: Option<Arc<Pcm>>,
    bank: Option<Arc<Bank>>,
    source: Source,
    speed: f64,
    pub metronome: bool,
    pub repeat: bool,
    /// The part of the song to play, in seconds.
    range: (f64, f64),
    at: f64,
    playing: bool,
    /// The first note and click still to come.
    note: usize,
    click: usize,
    voices: Vec<Voice>,
    ticks: Vec<Tick>,
    room: Room,
    stretch: Stretch,
}

impl Mixer {
    pub fn new(score: Arc<Score>, range: (f64, f64)) -> Self {
        Self {
            rate: 48000.,
            score,
            song: None,
            bank: None,
            source: Source::Tab,
            speed: 1.,
            metronome: false,
            repeat: true,
            range,
            at: range.0,
            playing: false,
            note: 0,
            click: 0,
            voices: Vec::new(),
            ticks: Vec::new(),
            room: Room::new(48000.),
            stretch: Stretch::default(),
        }
    }

    /// For another sound card.
    pub fn set_rate(&mut self, rate: f64) {
        self.rate = rate;
        self.voices.clear();
        self.ticks.clear();
        self.room = Room::new(rate);
    }

    pub fn at(&self) -> f64 {
        self.at
    }

    pub fn playing(&self) -> bool {
        self.playing
    }

    pub fn source(&self) -> Source {
        self.source
    }

    pub fn speed(&self) -> f64 {
        self.speed
    }

    /// What the source plays with is loaded.
    pub fn ready(&self) -> bool {
        match self.source {
            Source::Song => self.song.is_some(),
            Source::Tab | Source::Chords => self.bank.is_some(),
        }
    }

    pub fn play(&mut self) {
        let inside = self.at >= self.range.0 && self.at < self.range.1 - 0.02;
        self.seek(if inside { self.at } else { self.range.0 });
        self.playing = true;
    }

    pub fn pause(&mut self) {
        self.playing = false;
        self.let_go();
    }

    pub fn seek(&mut self, seconds: f64) {
        self.at = seconds;
        self.let_go();
        self.stretch.jump();
        self.find();
    }

    /// Plays only this part; from its start if the song is elsewhere.
    pub fn set_range(&mut self, range: (f64, f64)) {
        self.range = range;
        if self.at < range.0 || self.at >= range.1 {
            self.seek(range.0);
        }
    }

    pub fn set_source(&mut self, source: Source) {
        self.source = source;
        self.seek(self.at);
    }

    pub fn set_speed(&mut self, speed: f64) {
        self.speed = speed;
    }

    pub fn set_bank(&mut self, bank: Option<Arc<Bank>>) {
        self.let_go();
        self.bank = bank;
    }

    fn notes(&self) -> &[Note] {
        match self.source {
            Source::Song => &[],
            Source::Tab => &self.score.tab,
            Source::Chords => &self.score.chords,
        }
    }

    /// The first note and click from here on.
    fn find(&mut self) {
        let at = self.at;
        self.note = self.notes().partition_point(|n| n.start < at);
        self.click = self.score.clicks.partition_point(|c| c.0 < at);
    }

    /// Lets the strings ring out quickly.
    fn let_go(&mut self) {
        for voice in &mut self.voices {
            voice.damp(0.03 * self.rate);
        }
    }

    /// Fills interleaved frames of `channels`.
    pub fn render(&mut self, out: &mut [f32], channels: usize) {
        for frame in out.chunks_mut(channels.max(1)) {
            let sound = self.next();
            match frame {
                [one] => *one = (sound[0] + sound[1]) / 2.,
                [left, right, rest @ ..] => {
                    (*left, *right) = (sound[0], sound[1]);
                    rest.fill(0.);
                }
                [] => {}
            }
        }
    }

    fn next(&mut self) -> [f32; 2] {
        let mut out = [0.; 2];
        // while it loads the song waits
        let running = self.playing && self.ready();
        if running {
            self.start_due();
        }
        if self.source == Source::Song
            && running
            && let Some(song) = &self.song
        {
            out = (self.stretch).next(song, self.at, self.speed, self.rate);
        } else {
            out = [0, 1].map(|c| out[c] + self.stretch.silence(self.rate)[c]);
        }

        let mut dry = 0.;
        if let Some(bank) = &self.bank {
            for voice in &mut self.voices {
                if let Some(pluck) = bank.note(voice.pitch) {
                    dry += voice.next(pluck);
                }
            }
        }
        self.voices.retain(|v| v.level > 1e-4);
        let wet = self.room.next(dry);
        let mut tick = 0.;
        for t in &mut self.ticks {
            tick += t.next();
        }
        self.ticks.retain(|t| t.level > 1e-4);
        for c in [0, 1] {
            out[c] = soft(out[c] + (dry + wet[c]) * GUITAR + tick);
        }

        if running {
            self.at += self.speed / self.rate;
            if self.at >= self.range.1 {
                if self.repeat {
                    self.at = self.range.0 + (self.at - self.range.1);
                    self.stretch.jump();
                    self.find();
                } else {
                    self.pause();
                    self.at = self.range.0;
                }
            }
        }
        out
    }

    /// Plucks the notes and sounds the clicks whose time has come.
    fn start_due(&mut self) {
        while let Some(n) = self.notes().get(self.note).filter(|n| n.start <= self.at) {
            let long = ((n.end - n.start) / self.speed).max(0.12) * self.rate;
            let new = Voice::new(n, long, self.rate);
            // a string sounds one note at a time
            for voice in self.voices.iter_mut().filter(|v| v.string == new.string) {
                voice.damp(0.012 * self.rate);
            }
            self.voices.push(new);
            self.note += 1;
        }
        while let Some(&(_, one)) = self.score.clicks.get(self.click).filter(|c| c.0 <= self.at) {
            if self.metronome {
                self.ticks.push(Tick::new(one, self.rate));
            }
            self.click += 1;
        }
    }
}

/// Up to a level untouched, above it rounded off instead of cut.
fn soft(x: f32) -> f32 {
    const KNEE: f32 = 0.7;
    if x.abs() <= KNEE {
        return x;
    }
    x.signum() * (KNEE + (1. - KNEE) * ((x.abs() - KNEE) / (1. - KNEE)).tanh())
}

/// A string sounding.
struct Voice {
    string: u8,
    pitch: u8,
    at: f64,
    rate: f64,
    /// Frames until the finger lifts.
    held: f64,
    level: f32,
    fade: f32,
    tone: LowPass,
}

impl Voice {
    fn new(note: &Note, held: f64, rate: f64) -> Self {
        Self {
            string: note.string,
            pitch: note.pitch,
            at: 0.,
            rate,
            held,
            level: note.force,
            fade: decay(0.09 * rate),
            // played softly, a string is duller too
            tone: LowPass::new(1800. + 5200. * f64::from(note.force), rate),
        }
    }

    fn damp(&mut self, frames: f64) {
        self.held = 0.;
        self.fade = self.fade.min(decay(frames));
    }

    fn next(&mut self, pluck: &Pluck) -> f32 {
        let i = self.at as usize;
        let Some(&[a, b]) = pluck.samples.get(i..i + 2) else {
            self.level = 0.;
            return 0.;
        };
        let out = self.tone.next(a + (b - a) * self.at.fract() as f32) * self.level;
        self.at += pluck.rate / self.rate;
        self.held -= 1.;
        if self.held <= 0. {
            self.level *= self.fade;
        }
        out
    }
}

/// The factor per frame that fades to a third in so many frames.
fn decay(frames: f64) -> f32 {
    (-1. / frames).exp() as f32
}

struct LowPass {
    b: f32,
    a: [f32; 2],
    x: [f32; 2],
    y: [f32; 2],
}

impl LowPass {
    fn new(cutoff: f64, rate: f64) -> Self {
        let w = TAU * (cutoff / rate).min(0.45);
        let alpha = w.sin() / std::f64::consts::SQRT_2;
        let a0 = 1. + alpha;
        Self {
            b: ((1. - w.cos()) / 2. / a0) as f32,
            a: [(-2. * w.cos() / a0) as f32, ((1. - alpha) / a0) as f32],
            x: [0.; 2],
            y: [0.; 2],
        }
    }

    fn next(&mut self, x: f32) -> f32 {
        let y = self.b * (x + 2. * self.x[0] + self.x[1])
            - self.a[0] * self.y[0]
            - self.a[1] * self.y[1];
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}

/// A click of the metronome, higher on the one.
struct Tick {
    level: f32,
    fade: f32,
    phase: f32,
    step: f32,
}

impl Tick {
    fn new(one: bool, rate: f64) -> Self {
        Self {
            level: if one { 0.28 } else { 0.18 },
            fade: decay(0.007 * rate),
            phase: 0.,
            step: (if one { 1650. } else { 1100. } / rate) as f32,
        }
    }

    fn next(&mut self) -> f32 {
        self.phase = (self.phase + self.step).fract();
        self.level *= self.fade;
        // a triangle, from zero
        let x = (self.phase + 0.25).fract();
        (1. - 4. * (x - 0.5).abs()) * self.level
    }
}

/// A small room around the guitar (Schroeder's reverb).
struct Room {
    combs: [Vec<(Echo, f32)>; 2],
    all_pass: [Vec<Echo>; 2],
}

struct Echo {
    line: Vec<f32>,
    at: usize,
}

impl Echo {
    fn new(seconds: f64, rate: f64) -> Self {
        Self {
            line: vec![0.; (seconds * rate).max(1.) as usize],
            at: 0,
        }
    }

    fn read(&self) -> f32 {
        self.line[self.at]
    }

    fn write(&mut self, x: f32) {
        // so small that it only slows the processor down
        self.line[self.at] = if x.abs() < 1e-15 { 0. } else { x };
        self.at = (self.at + 1) % self.line.len();
    }
}

impl Room {
    fn new(rate: f64) -> Self {
        // the right ear hears each echo a little later
        let sides = [0., 0.0005];
        Self {
            combs: sides.map(|late| {
                let echoes = [0.0297, 0.0371, 0.0411, 0.0437];
                echoes.map(|s| (Echo::new(s + late, rate), 0.)).into()
            }),
            all_pass: sides.map(|late| [0.005, 0.0017].map(|s| Echo::new(s + late, rate)).into()),
        }
    }

    fn next(&mut self, dry: f32) -> [f32; 2] {
        [0, 1].map(|side| {
            let mut out = 0.;
            for (echo, dull) in &mut self.combs[side] {
                let y = echo.read();
                // every round trip takes away highs
                *dull = y * 0.6 + *dull * 0.4;
                echo.write(dry * 0.05 + *dull * 0.72);
                out += y;
            }
            for echo in &mut self.all_pass[side] {
                let y = echo.read();
                let x = out + y * 0.5;
                echo.write(x);
                out = y - x * 0.5;
            }
            out
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Guitar;

    const RATE: f64 = 48000.;

    fn note(start: f64, string: u8, pitch: u8) -> Note {
        Note {
            start,
            end: start + 0.4,
            string,
            pitch,
            force: 0.8,
        }
    }

    fn score() -> Arc<Score> {
        Arc::new(Score {
            tab: vec![note(1.0, 5, 64), note(1.5, 5, 67), note(2.0, 0, 40)],
            chords: vec![],
            clicks: vec![(1.0, true), (1.5, false), (2.0, false), (2.5, false)],
        })
    }

    fn render(m: &mut Mixer, seconds: f64) -> Vec<f32> {
        let mut out = vec![0.; (seconds * RATE) as usize * 2];
        m.render(&mut out, 2);
        out.into_iter().step_by(2).collect()
    }

    fn loudest(sound: &[f32], from: f64, to: f64) -> f32 {
        let part = &sound[(from * RATE) as usize..(to * RATE) as usize];
        part.iter().fold(0., |m, s| m.max(s.abs()))
    }

    /// The pitch of a steady sound, by its rising zero crossings.
    fn hertz(sound: &[f32]) -> f64 {
        let up: Vec<usize> = (1..sound.len())
            .filter(|&i| sound[i - 1] < 0. && sound[i] >= 0.)
            .collect();
        (up.len() - 1) as f64 * RATE / (up[up.len() - 1] - up[0]) as f64
    }

    fn tone(seconds: f64) -> Arc<Pcm> {
        let rate = 44100.;
        let frame = |i: usize| [(i as f64 / rate * 220. * TAU).sin() as f32 * 0.5; 2];
        let frames = (0..(seconds * rate) as usize).map(frame).collect();
        Arc::new(Pcm { rate, frames })
    }

    #[test]
    fn notes_sound_when_they_are_due_and_the_part_repeats() {
        let mut m = Mixer::new(score(), (0.5, 2.5));
        m.set_bank(Some(Arc::new(Bank::load(Guitar::NylonA).unwrap())));
        m.play();
        let sound = render(&mut m, 5.);
        assert_eq!(loudest(&sound, 0., 0.49), 0.);
        assert!(loudest(&sound, 0.5, 0.56) > 0.1);
        assert!(loudest(&sound, 2.51, 2.56) > 0.1, "again after the end");
        assert!(sound.iter().all(|s| s.abs() <= 1.));
        assert!((m.at() - 1.5).abs() < 0.001 && m.playing());
        m.repeat = false;
        render(&mut m, 1.1);
        assert!(!m.playing());
        assert_eq!(m.at(), 0.5);
    }

    #[test]
    fn half_speed_spreads_the_notes() {
        let mut m = Mixer::new(score(), (0.5, 2.5));
        m.set_bank(Some(Arc::new(Bank::load(Guitar::Steel).unwrap())));
        m.set_speed(0.5);
        m.play();
        let sound = render(&mut m, 1.2);
        assert_eq!(loudest(&sound, 0., 0.99), 0.);
        assert!(loudest(&sound, 1., 1.06) > 0.1);
        assert!((m.at() - 1.1).abs() < 0.001);
    }

    #[test]
    fn a_string_stops_for_its_next_note_and_others_ring_on() {
        let mut m = Mixer::new(score(), (1.0, 4.));
        m.set_bank(Some(Arc::new(Bank::load(Guitar::NylonB).unwrap())));
        m.play();
        render(&mut m, 0.52);
        assert_eq!(m.voices.len(), 2);
        render(&mut m, 0.2);
        assert_eq!(m.voices.len(), 1);
        render(&mut m, 0.35);
        assert_eq!(m.voices.len(), 2);
    }

    #[test]
    fn the_metronome_clicks_only_when_on() {
        let mut m = Mixer::new(score(), (0.5, 2.6));
        m.song = Some(Arc::new(Pcm {
            rate: RATE,
            frames: vec![[0.; 2]; 200_000],
        }));
        m.set_source(Source::Song);
        m.play();
        assert_eq!(loudest(&render(&mut m, 2.), 0., 2.), 0.);
        m.metronome = true;
        m.seek(0.5);
        let sound = render(&mut m, 2.05);
        let one = loudest(&sound, 0.5, 0.53);
        assert!(one > loudest(&sound, 1., 1.03) && loudest(&sound, 1., 1.03) > 0.1);
        assert!(loudest(&sound, 0.6, 0.99) < 0.001);
    }

    #[test]
    fn the_song_keeps_its_pitch_at_any_speed() {
        for speed in [0.4, 0.5, 0.75, 1., 1.2] {
            let mut m = Mixer::new(score(), (0., 4.));
            m.song = Some(tone(5.));
            m.set_source(Source::Song);
            m.set_speed(speed);
            m.play();
            let sound = render(&mut m, 2.);
            assert!((m.at() - 2. * speed).abs() < 0.001);
            assert!(
                (hertz(&sound) - 220.).abs() < 1.5,
                "{speed}: {}",
                hertz(&sound)
            );
            // no gaps where pieces meet
            for k in 1..19 {
                let level = loudest(&sound, f64::from(k) * 0.1, f64::from(k) * 0.1 + 0.02);
                assert!((0.42..0.56).contains(&level), "{speed}: {level}");
            }
        }
    }

    #[test]
    fn jumps_and_pauses_do_not_click() {
        let mut m = Mixer::new(score(), (0.1, 0.4567));
        m.song = Some(tone(5.));
        m.set_source(Source::Song);
        m.play();
        let mut sound = render(&mut m, 0.9);
        m.seek(0.2345);
        sound.extend(render(&mut m, 0.1));
        m.pause();
        sound.extend(render(&mut m, 0.1));
        // at the very start the tone itself begins abruptly
        let steps = sound.windows(2).skip(500).map(|w| (w[1] - w[0]).abs());
        assert!(steps.fold(0_f32, f32::max) < 0.03);
        assert!(loudest(&sound, 1.05, 1.1) < 0.001);
    }
}
