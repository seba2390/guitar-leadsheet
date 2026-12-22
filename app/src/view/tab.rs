//! The tab engraved like printed music: a staff of six lines with a TAB clef,
//! bar lines and numbers, and every fret on its string.
//!
//! A line of tab holds dozens of numbers, so the staff is painted directly
//! instead of being built from elements; the chord names above are elements.

use std::sync::Arc;

use gpui_kit::*;

use super::song::Lines;
use crate::model::{Analysis, TabData};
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

/// As many bars on a line as keep neighbouring numbers apart, at most four.
pub(super) fn bars_per_line(cols: u32, width: f32) -> usize {
    let bar = cols as f32 * 11. + PAD_L + PAD_R;
    (((width - CLEF_W) / bar) as usize).clamp(1, 4)
}

/// Where a bar stands on its line.
#[derive(Clone)]
pub(super) struct Slot {
    /// Which of the song's bars.
    pub bar: usize,
    pub x: f32,
    pub w: f32,
    /// The first column shown: a pickup starts with its first note.
    from: u32,
    col_w: f32,
}

impl Slot {
    /// The left edge of a column.
    pub fn column(&self, col: u32) -> f32 {
        self.x + PAD_L + self.col_w * col.saturating_sub(self.from) as f32
    }
}

/// The bars of a line, sharing its width; those of a short last line are as
/// wide as the others.
pub(super) fn slots(t: &TabData, lines: Lines, line: usize, width: f32) -> Vec<Slot> {
    let cols = t.columns();
    let range = lines.line(line);
    let lead = if line == 0 { lines.lead } else { 0 };
    let from = |bar: usize| {
        if bar >= lead || line > 0 {
            return 0;
        }
        let b = &t.bars[bar];
        let notes = b.notes.iter().map(|n| n.0);
        let first = notes.chain(b.chords.iter().map(|c| c.0)).min();
        // from the beat it is on
        first.map_or(cols - t.subdiv.clamp(1, cols), |c| {
            (c / t.subdiv.max(1) * t.subdiv).min(cols - 1)
        })
    };
    let lead_cols: u32 = (0..lead).map(|bar| cols - from(bar)).sum();
    let bars = (lines.per_line + lead) as f32;
    let all_cols = lead_cols + cols * lines.per_line as u32;
    let col_w = (width - CLEF_W - bars * (PAD_L + PAD_R)) / all_cols as f32;
    let mut x = CLEF_W;
    range
        .map(|bar| {
            let from = from(bar);
            let w = PAD_L + PAD_R + col_w * (cols - from) as f32;
            let slot = Slot {
                bar,
                x,
                w,
                from,
                col_w,
            };
            x += w;
            slot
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
            let center = left + px(slot.column(col) + slot.col_w / 2.);
            let y = string_y(5 - string.min(5) as usize) - px(7.);
            let fx = center - l.width / 2.;
            let back = ground(slot);
            quad(fx - px(1.5), y, l.width + px(3.), px(14.), back, window);
            paint(&l, fx, y, 14.5, window, cx);
        }
        if let Some(at) = playing {
            let x =
                left + px(slot.x + PAD_L + slot.col_w * ((at - slot.from as f32).max(0.) + 0.5));
            let x = x.min(right);
            quad(x - px(1.), staff, px(2.), px(STAFF_H), p.accent, window);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CLEF_W, Lines, PAD_L, TabData, bars_per_line, slots};

    #[test]
    fn a_line_fills_its_width_and_a_pickup_is_short() {
        let t: TabData = serde_json::from_str(
            r#"{"subdiv": 4, "beats_per_bar": 4, "first_bar": 0, "bars": [
                {"notes": [[13, 2, 8, 1]], "chords": [[12, "Db"]]},
                {"notes": [], "chords": []}, {"notes": [], "chords": []},
                {"notes": [], "chords": []}]}"#,
        )
        .unwrap();
        let lines = Lines::from_bar_one(0, 4, 2);
        let first = slots(&t, lines, 0, 600.);
        assert_eq!(first.len(), 3);
        assert!(first[0].w < first[1].w / 2.);
        assert!((first[2].x + first[2].w - 600.).abs() < 0.01);
        assert!((first[0].column(12) - (CLEF_W + PAD_L)).abs() < 0.01);
        let last = slots(&t, lines, 1, 600.);
        assert_eq!(last.len(), 1);
        assert!((last[0].w - (600. - CLEF_W) / 2.).abs() < 0.01);
    }

    #[test]
    fn fewer_bars_on_a_narrow_line() {
        assert_eq!(bars_per_line(16, 832.), 4);
        assert_eq!(bars_per_line(16, 632.), 3);
        assert_eq!(bars_per_line(16, 200.), 1);
    }
}
