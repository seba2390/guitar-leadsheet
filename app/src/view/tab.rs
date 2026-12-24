//! The tab engraved like printed music: a staff of six lines with a TAB clef,
//! bar lines and numbers, and every fret on its string.
//!
//! A line of tab holds dozens of numbers, so the staff is painted directly
//! instead of being built from elements; the chord names above are elements.

use std::sync::Arc;

use gpui_kit::*;

use super::song::Lines;
use crate::model::{Analysis, TabBar, TabData};
use crate::palette::Palette;

const GAP: f32 = 13.; // between strings
const TOP: f32 = 9.; // above the first string, so numbers on it fit
pub(super) const STAFF_H: f32 = TOP * 2. + GAP * 5.;
/// Above the staff: the bar numbers and the chord names.
pub(super) const HEAD: f32 = 46.;
/// Between a line's staff and the next line.
pub(super) const LINE_GAP: f32 = 14.;
pub(super) const LINE_H: f32 = HEAD + STAFF_H + LINE_GAP;
const CLEF_W: f32 = 30.;
const PAD_L: f32 = 11.; // inside a bar, before its first column
const PAD_R: f32 = 4.;
const NUMBER_H: f32 = 14.;
const FRET: f32 = 12.5; // the numbers' size

const DIGIT: f32 = 8.; // a digit's width at that size
const AIR: f32 = 3.; // between two numbers on a string, more of it beside two digits
const STEP: f32 = 6.; // the least from one column to the next

/// As many bars on a line as leave room for the numbers of the fullest one, at most
/// four: all of a song's bars are as wide.
pub(super) fn bars_per_line(t: &TabData, width: f32) -> usize {
    let cols = t.columns();
    let needs = t.bars.iter().map(|b| spread(b, cols, STEP).1);
    let bar = PAD_L + PAD_R + needs.fold(cols as f32 * 11., f32::max);
    (((width - CLEF_W) / bar) as usize).clamp(1, 4)
}

/// The middle of each column with `step` from one to the next, but more where numbers
/// on a string would touch, and the width all of them take.
fn spread(bar: &TabBar, cols: u32, step: f32) -> (Vec<f32>, f32) {
    let half = |fret: u32| if fret < 10 { DIGIT / 2. } else { DIGIT + 0.5 };
    let mut middles: Vec<f32> = Vec::with_capacity(cols as usize);
    // where the last number on each string ends
    let mut ends = [f32::MIN; 6];
    let mut end = 0.;
    for col in 0..cols {
        let here = || bar.notes.iter().filter(move |n| n.0 == col);
        let string = |n: &(u32, u8, u32, u32)| n.1.min(5) as usize;
        let least = middles.last().map_or(step / 2., |last| last + step);
        let x = here().fold(least, |x, n| x.max(ends[string(n)] + AIR + half(n.2)));
        for n in here() {
            ends[string(n)] = x + half(n.2);
            end = x + half(n.2);
        }
        middles.push(x);
    }
    let last = middles.last().map_or(0., |x| x + step / 2.);
    (middles, ends.into_iter().fold(last.max(end), f32::max))
}

/// The middles of a bar's columns, as evenly over its width as its numbers allow.
fn middles(bar: &TabBar, cols: u32, width: f32) -> Vec<f32> {
    let (mut fits, mut wide) = (0., width / cols as f32);
    let even = spread(bar, cols, wide);
    if even.1 <= width + 0.01 {
        return even.0;
    }
    for _ in 0..12 {
        let step = (fits + wide) / 2.;
        if spread(bar, cols, step).1 <= width {
            fits = step;
        } else {
            wide = step;
        }
    }
    let (mut middles, taken) = spread(bar, cols, fits);
    // what is left over, or on a very narrow line lacks, is shared by all
    let scale = width / taken;
    middles.iter_mut().for_each(|x| *x *= scale);
    middles
}

/// Where a bar stands on its line.
#[derive(Clone)]
pub(super) struct Slot {
    /// Which of the song's bars.
    pub bar: usize,
    pub x: f32,
    pub w: f32,
    /// The middle of each column, where its numbers stand.
    middles: Vec<f32>,
}

impl Slot {
    fn middle(&self, col: u32) -> f32 {
        let last = self.x + self.w;
        self.middles.get(col as usize).copied().unwrap_or(last)
    }

    /// The left edge of a column.
    pub fn column(&self, col: u32) -> f32 {
        match col.checked_sub(1) {
            Some(before) => (self.middle(before) + self.middle(col)) / 2.,
            None => self.x + PAD_L,
        }
    }

    /// Where a moment is, in columns from the start of the bar.
    fn moment(&self, at: f32) -> f32 {
        let col = at as u32;
        let here = self.middle(col);
        here + (self.middle(col + 1) - here) * at.fract()
    }
}

/// The bars of a line, all as wide; those of a short last line too.
pub(super) fn slots(t: &TabData, lines: Lines, line: usize, width: f32) -> Vec<Slot> {
    let w = (width - CLEF_W) / lines.per_line as f32;
    (lines.line(line).enumerate())
        .map(|(k, bar)| {
            let x = CLEF_W + w * k as f32;
            let mut middles = middles(&t.bars[bar], t.columns(), w - PAD_L - PAD_R);
            middles.iter_mut().for_each(|m| *m += x + PAD_L);
            Slot { bar, x, w, middles }
        })
        .collect()
}

/// A line of tab, with the picked bar marked and a line where the song is:
/// `now`, a bar and how far into it.
pub(super) fn staff(
    a: &Arc<Analysis>,
    slots: Vec<Slot>,
    width: f32,
    picked: Option<i32>,
    now: Option<(i32, f64)>,
    p: &Palette,
) -> impl IntoElement + use<> {
    let (a, p) = (Arc::clone(a), *p);
    canvas(
        |_, _, _| (),
        move |bounds, (), window, cx| {
            if let Some(t) = &a.tab_data
                && bounds.intersects(&window.content_mask().bounds)
            {
                // one layer: its parts need no sorting among each other
                window.paint_layer(|window| {
                    paint_staff(t, &slots, picked, now, bounds, &p, window, cx);
                });
            }
        },
    )
    .absolute()
    .top_0()
    .left_0()
    .w(px(width))
    .h(px(HEAD + STAFF_H))
}

#[allow(clippy::too_many_arguments)]
fn paint_staff(
    t: &TabData,
    slots: &[Slot],
    picked: Option<i32>,
    now: Option<(i32, f64)>,
    bounds: Bounds<Pixels>,
    p: &Palette,
    window: &mut Window,
    cx: &mut App,
) {
    let cols = t.columns();
    let left = bounds.left();
    let staff = bounds.top() + px(HEAD);
    let string_y = |s: usize| staff + px(TOP + GAP * s as f32);
    let (line, bar_line) = (p.faint.opacity(0.55), p.muted.opacity(0.8));
    let quad = |x, y, w, h, color: Hsla, window: &mut Window| {
        window.paint_quad(fill(Bounds::new(point(x, y), size(w, h)), color));
    };
    let number = |slot: &Slot| t.first_bar + slot.bar as i32;
    let ground = |slot: &Slot| {
        if picked == Some(number(slot)) {
            p.selected
        } else {
            p.bg
        }
    };
    for slot in slots.iter().filter(|s| picked == Some(number(s))) {
        let x = left + px(slot.x);
        quad(x, staff, px(slot.w), px(STAFF_H), p.selected, window);
    }
    let end = slots.last().map_or(CLEF_W, |s| s.x + s.w);
    for s in 0..6 {
        quad(left, string_y(s), px(end), px(1.), line, window);
    }
    let bar_h = px(GAP * 5. + 1.);
    quad(left, string_y(0), px(1.5), bar_h, bar_line, window);

    let ui = window.text_style().font();
    let weight = |weight| Font {
        weight,
        ..ui.clone()
    };
    let (bold, semibold) = (weight(FontWeight::BOLD), weight(FontWeight::SEMIBOLD));
    let text = |s: SharedString, size: f32, font: &Font, color: Hsla, window: &Window| {
        let run = TextRun {
            len: s.len(),
            font: font.clone(),
            color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        window.text_system().shape_line(s, px(size), &[run], None)
    };
    let paint = |l: &ShapedLine, x, y, h: f32, window: &mut Window, cx: &mut App| {
        // a glyph that cannot be drawn leaves a gap; there is nothing better to do
        let _ = l.paint(point(x, y), px(h), TextAlign::Left, None, window, cx);
    };

    for (k, letter) in ["T", "A", "B"].into_iter().enumerate() {
        let l = text(letter.into(), 14.5, &bold, p.muted, window);
        let x = left + px(15.) - l.width / 2.;
        let y = staff + px(TOP + 7. + 17. * k as f32);
        quad(x - px(2.), y, l.width + px(4.), px(17.), p.bg, window);
        paint(&l, x, y, 17., window, cx);
    }

    for slot in slots {
        let x = left + px(slot.x);
        let l = text(number(slot).to_string().into(), 11., &ui, p.muted, window);
        paint(&l, x + px(3.), bounds.top(), NUMBER_H, window, cx);
        let right = x + px(slot.w - 1.);
        quad(right, string_y(0), px(1.), bar_h, bar_line, window);
        let bar = &t.bars[slot.bar];
        // the column being played, in this bar
        let playing =
            (now.filter(|now| now.0 == number(slot))).map(|now| now.1 as f32 * cols as f32);
        for &(col, string, fret, long) in bar.notes.iter().filter(|n| n.0 < cols) {
            let sounds = playing.is_some_and(|at| {
                let since = at - col as f32;
                (-0.2..(long as f32).min(2.)).contains(&since)
            });
            let ink = if sounds { p.accent } else { p.ink };
            let l = text(fret.to_string().into(), FRET, &semibold, ink, window);
            let center = left + px(slot.middle(col));
            let y = string_y(5 - string.min(5) as usize) - px(7.);
            let fx = center - l.width / 2.;
            let back = ground(slot);
            quad(fx - px(1.5), y, l.width + px(3.), px(14.), back, window);
            paint(&l, fx, y, 14.5, window, cx);
        }
        if let Some(at) = playing {
            let x = (left + px(slot.moment(at))).min(right);
            quad(x - px(1.), staff, px(2.), px(STAFF_H), p.accent, window);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CLEF_W, DIGIT, Lines, PAD_L, Slot, TabData, bars_per_line, slots};

    /// A song with these (column, string, fret) in its bars.
    fn tab(bars: &[&[(u32, u8, u32)]]) -> TabData {
        let bar = |notes: &&[(u32, u8, u32)]| {
            let notes = notes.iter().map(|(c, s, f)| format!("[{c},{s},{f},1]"));
            let notes = notes.collect::<Vec<_>>().join(",");
            format!(r#"{{"notes": [{notes}], "chords": []}}"#)
        };
        let bars = bars.iter().map(bar).collect::<Vec<_>>().join(",");
        serde_json::from_str(&format!(
            r#"{{"subdiv": 4, "beats_per_bar": 4, "first_bar": 0, "bars": [{bars}]}}"#
        ))
        .unwrap()
    }

    fn all(t: &TabData, width: f32) -> (usize, Vec<Slot>) {
        let lines = Lines {
            first: t.first_bar,
            bars: t.bars.len(),
            per_line: bars_per_line(t, width),
        };
        let slots = (0..lines.count()).flat_map(|l| slots(t, lines, l, width));
        (lines.per_line, slots.collect())
    }

    const RUN: &[(u32, u8, u32)] = &[(1, 4, 10), (2, 4, 7), (3, 4, 12), (4, 4, 13), (15, 4, 11)];

    #[test]
    fn numbers_stand_apart_in_bars_of_one_width() {
        let dense: Vec<_> = (0..16).map(|c| (c, 5, 9 + c % 4)).collect();
        for t in [
            tab(&[RUN, &[], &[(0, 0, 3)], RUN, &[]]),
            tab(&[&[], RUN, &dense, &[(15, 0, 3)], &[], RUN]),
        ] {
            for width in [400., 560., 700., 832., 1100., 1600.] {
                let (per_line, slots) = all(&t, width);
                assert_eq!(slots.len(), t.bars.len());
                let w = (width - CLEF_W) / per_line as f32;
                for slot in &slots {
                    assert!((slot.w - w).abs() < 0.01);
                    let half = |fret: u32| if fret < 10 { DIGIT / 2. } else { DIGIT };
                    let notes = &t.bars[slot.bar].notes;
                    for pair in notes.windows(2) {
                        let (a, b) = (pair[0], pair[1]);
                        let gap = slot.middle(b.0) - slot.middle(a.0) - half(a.2) - half(b.2);
                        assert!(gap > 2.9, "{width} bar {}: {a:?} {b:?} {gap}", slot.bar);
                    }
                    for n in notes {
                        assert!(slot.middle(n.0) - half(n.2) >= slot.x);
                        assert!(slot.middle(n.0) + half(n.2) <= slot.x + slot.w);
                    }
                }
            }
        }
    }

    #[test]
    fn columns_are_even_while_their_numbers_fit() {
        let (per_line, slots) = all(&tab(&[&[(0, 0, 3), (1, 0, 5)], &[], &[], RUN]), 832.);
        assert_eq!(per_line, 4);
        let step = slots[0].middle(1) - slots[0].middle(0);
        assert!((1..15).all(|c| (slots[0].middle(c + 1) - slots[0].middle(c) - step).abs() < 0.01));
        assert!((slots[0].column(0) - (CLEF_W + PAD_L)).abs() < 0.01);
        assert!((slots[0].column(4) - (CLEF_W + PAD_L + 4. * step)).abs() < 0.01);
    }

    #[test]
    fn the_cursor_goes_from_number_to_number() {
        let slot = &all(&tab(&[RUN]), 832.).1[0];
        assert!((slot.moment(2.) - slot.middle(2)).abs() < 0.01);
        let at: Vec<f32> = (0..64).map(|k| slot.moment(k as f32 / 4.)).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]) && at[63] < slot.x + slot.w);
    }

    #[test]
    fn fewer_bars_on_a_narrow_line() {
        let t = tab(&[&[], &[], &[]]);
        assert_eq!(bars_per_line(&t, 832.), 4);
        assert_eq!(bars_per_line(&t, 632.), 3);
        assert_eq!(bars_per_line(&t, 200.), 1);
    }
}
