//! The recording at another speed and the same pitch (WSOLA): it is played in
//! short pieces, each starting where the song should be by then, moved by a few
//! milliseconds to where its wave continues the piece before it.

use super::sound::Pcm;

const PIECE: f64 = 0.06; // seconds
const OVERLAP: f64 = 0.015;
const SEARCH: f64 = 0.015;

#[derive(Default)]
pub struct Stretch {
    /// Where the current piece starts, and the one before it, in frames.
    piece: Option<(f64, Option<f64>)>,
    /// How far into the piece, in frames.
    at: f64,
    /// What a jump left hanging, faded out so that it doesn't click.
    rest: [f32; 2],
    last: [f32; 2],
    jumped: bool,
}

impl Stretch {
    /// The song continues somewhere else.
    pub fn jump(&mut self) {
        self.piece = None;
        self.at = 0.;
        self.jumped = true;
    }

    /// The next frame, `rate` a second, with the song at `seconds`.
    pub fn next(&mut self, song: &Pcm, seconds: f64, speed: f64, rate: f64) -> [f32; 2] {
        let piece = (PIECE * song.rate).floor();
        let overlap = OVERLAP * song.rate;
        let (start, before) = match self.piece {
            Some(p) if self.at < piece => p,
            now => {
                let target = seconds * song.rate;
                // where the piece before would go on by itself
                let next = now.map(|(start, _)| start + piece);
                self.at = if now.is_some() { self.at - piece } else { 0. };
                let start = match next {
                    Some(next) if speed == 1. && (next - target).abs() < 0.002 * song.rate => next,
                    Some(next) => alike(song, next, target, overlap as usize),
                    None => target,
                };
                *self.piece.insert((start, next))
            }
        };
        let mut out = song.at(start + self.at);
        if let Some(before) = before.filter(|b| self.at < overlap && *b != start) {
            let old = song.at(before + self.at);
            let part = (self.at / overlap) as f32;
            out = [0, 1].map(|c| old[c] + (out[c] - old[c]) * part);
        }
        if std::mem::take(&mut self.jumped) {
            self.rest = [0, 1].map(|c| self.last[c] - out[c]);
        }
        let fade = (-1. / (0.003 * rate)).exp() as f32;
        for c in [0, 1] {
            out[c] += self.rest[c];
            self.rest[c] *= fade;
        }
        self.last = out;
        self.at += song.rate / rate;
        out
    }

    /// Fades out what sounded last.
    pub fn silence(&mut self, rate: f64) -> [f32; 2] {
        let fade = (-1. / (0.003 * rate)).exp() as f32;
        self.last = self.last.map(|s| s * fade);
        self.last
    }
}

/// The frame near `target` from where the song sounds most like it does from `next`.
fn alike(song: &Pcm, next: f64, target: f64, len: usize) -> f64 {
    const STEP: usize = 4; // every fourth frame is enough to compare
    let mono = |i: i64| {
        let frame = usize::try_from(i).ok().and_then(|i| song.frames.get(i));
        frame.map_or(0., |f| f[0] + f[1])
    };
    let goal: Vec<f32> = (0..len)
        .step_by(STEP)
        .map(|k| mono(next as i64 + k as i64))
        .collect();
    let score = |from: i64| {
        let (mut same, mut power) = (0_f32, 1e-9_f32);
        for (k, g) in goal.iter().enumerate() {
            let s = mono(from + (k * STEP) as i64);
            same += g * s;
            power += s * s;
        }
        same / power.sqrt()
    };
    let best = |around: i64, reach: i64, step: usize| {
        ((around - reach)..=(around + reach))
            .step_by(step)
            .map(|from| (score(from), from))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(around, |b| b.1)
    };
    let rough = best(target as i64, (SEARCH * song.rate) as i64, STEP);
    best(rough, STEP as i64 - 1, 1) as f64
}
