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
const EMPTY: f32 = 6.; // the narrowest column

/// As many bars on a line as leave room for a number in every column, at most four.
fn bars_per_line(cols: u32, width: f32) -> usize {
    let bar = cols as f32 * 11. + PAD_L + PAD_R;
    (((width - CLEF_W) / bar) as usize).clamp(1, 4)
}

/// How the bars fall into lines of this width: as many on each, but fewer where
/// their numbers need more room.
pub(super) fn lines(t: &TabData, width: f32) -> Lines {
    let per_line = bars_per_line(t.columns(), width);
    let needs: Vec<f32> = (t.bars.iter())
        .map(|b| PAD_L + PAD_R + column_needs(b, t.columns()).iter().sum::<f32>())
        .collect();
    Lines::from_bar_one(t.first_bar, t.bars.len(), per_line)
        .split(|line| CLEF_W + needs[line].iter().sum::<f32>() <= width)
}

/// How wide each column of a bar has to be: a number with another beside it on its
/// string takes its own width and some air, more of it with two digits.
fn column_needs(bar: &TabBar, cols: u32) -> Vec<f32> {
    let mut needs = vec![EMPTY; cols as usize];
    for &(col, string, fret, _) in bar.notes.iter().filter(|n| n.0 < cols) {
        let beside =
            |n: &(u32, u8, u32, u32)| n.1 == string && (1..=2).contains(&n.0.abs_diff(col));
        if col + 1 == cols || bar.notes.iter().any(beside) {
            let need = if fret < 10 {
                DIGIT + 3.
            } else {
                DIGIT * 2. + 5.
            };
            let column = &mut needs[col as usize];
            *column = column.max(need);
        }
    }
    needs
}

/// Shares a width among parts, each given as what it needs and its weight: by weight,
/// except that a part gets what it needs at the others' expense. Too little for all
/// the needs is shared by need.
fn share(width: f32, parts: &[(f32, f32)]) -> Vec<f32> {
    let needed: f32 = parts.iter().map(|p| p.0).sum();
    if needed >= width {
        return parts.iter().map(|p| p.0 * width / needed).collect();
    }
    let mut unit = 0.;
    // each round only lowers the unit, so parts that keep to their need stay with it
    let mut at_need = vec![false; parts.len()];
    loop {
        let (mut left, mut weight) = (width, 0.);
        for (part, at_need) in parts.iter().zip(&at_need) {
            if *at_need {
                left -= part.0;
            } else {
                weight += part.1;
            }
        }
        if weight > 0. {
            unit = left / weight;
        }
        let mut changed = false;
        for (part, at_need) in parts.iter().zip(&mut at_need) {
            if !*at_need && part.0 > unit * part.1 {
                (*at_need, changed) = (true, true);
            }
        }
        if !changed {
            break;
        }
    }
    (parts.iter().zip(at_need))
        .map(|(part, at_need)| if at_need { part.0 } else { unit * part.1 })
        .collect()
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
    /// The left edges of the columns shown, and the right one of the last.
    edges: Vec<f32>,
}

impl Slot {
    fn index(&self, col: u32) -> usize {
        (col.saturating_sub(self.from) as usize).min(self.edges.len() - 2)
    }

    /// The left edge of a column.
    pub fn column(&self, col: u32) -> f32 {
        self.edges[self.index(col)]
    }

    /// The middle of a column, where its numbers stand.
    fn center(&self, col: u32) -> f32 {
        let i = self.index(col);
        (self.edges[i] + self.edges[i + 1]) / 2.
    }

    /// Where a moment is, in columns from the start of the bar.
    fn moment(&self, at: f32) -> f32 {
        let at = at.max(self.from as f32);
        let col = at as u32;
        let next = if self.index(col) + 2 < self.edges.len() {
            self.center(col + 1)
        } else {
            self.x + self.w
        };
        let here = self.center(col);
        here + (next - here) * at.fract()
    }
}

/// The bars of a line, sharing its width; those of a short last line are about as
/// wide as the others.
pub(super) fn slots(t: &TabData, lines: &Lines, line: usize, width: f32) -> Vec<Slot> {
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
    let columns: Vec<Vec<(f32, f32)>> = (range.clone())
        .map(|bar| {
            let needs = column_needs(&t.bars[bar], cols);
            needs[from(bar) as usize..]
                .iter()
                .map(|n| (*n, 1.))
                .collect()
        })
        .collect();
    let mut parts: Vec<(f32, f32)> = (columns.iter())
        .map(|c| (c.iter().map(|c| c.0).sum(), c.len() as f32))
        .collect();
    // the bars a short last line lacks; half of a split one has its line to itself
    let whole = line == 0 || (range.start - lines.lead).is_multiple_of(lines.per_line);
    if line + 1 == lines.count() && whole {
        parts.resize(parts.len().max(lead + lines.per_line), (0., cols as f32));
    }
    let widths = share(
        width - CLEF_W - parts.len() as f32 * (PAD_L + PAD_R),
        &parts,
    );
    let mut x = CLEF_W;
    (range.zip(&columns).zip(widths))
        .map(|((bar, columns), inner)| {
            let mut edges = vec![x + PAD_L];
            for w in share(inner, columns) {
                edges.push(edges[edges.len() - 1] + w);
            }
            let slot = Slot {
                bar,
                x,
                w: PAD_L + inner + PAD_R,
                from: from(bar),
                edges,
            };
            x += slot.w;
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
            let center = left + px(slot.center(col));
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
    use super::{CLEF_W, DIGIT, Lines, PAD_L, TabData, bars_per_line, lines, share, slots};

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
        let first = slots(&t, &lines, 0, 600.);
        assert_eq!(first.len(), 3);
        assert!(first[0].w < first[1].w / 2.);
        assert!((first[2].x + first[2].w - 600.).abs() < 0.01);
        assert!((first[0].column(12) - (CLEF_W + PAD_L)).abs() < 0.01);
        let last = slots(&t, &lines, 1, 600.);
        assert_eq!(last.len(), 1);
        assert!((last[0].w - (600. - CLEF_W) / 2.).abs() < 0.01);
    }

    /// A bar with these (column, string, fret).
    fn bar(notes: &[(u32, u8, u32)]) -> String {
        let notes: Vec<_> = notes
            .iter()
            .map(|(c, s, f)| format!("[{c},{s},{f},1]"))
            .collect();
        format!(r#"{{"notes": [{}], "chords": []}}"#, notes.join(","))
    }

    fn tab(bars: &[String]) -> TabData {
        let bars = bars.join(",");
        serde_json::from_str(&format!(
            r#"{{"subdiv": 4, "beats_per_bar": 4, "bars": [{bars}]}}"#
        ))
        .unwrap()
    }

    #[test]
    fn two_digit_numbers_stand_apart() {
        let run = bar(&[
            (1, 4, 10),
            (2, 4, 7),
            (3, 4, 12),
            (4, 4, 13),
            (6, 4, 10),
            (15, 4, 11),
        ]);
        let dense = bar(&(0..16).map(|c| (c, 5, 10 + c % 3)).collect::<Vec<_>>());
        let few = bar(&[(0, 0, 3)]);
        let t = tab(&[
            run,
            few.clone(),
            few.clone(),
            few.clone(),
            dense.clone(),
            dense.clone(),
            dense,
            few.clone(),
            few,
        ]);
        for width in [560., 700., 832., 1100.] {
            let lines = lines(&t, width);
            for line in 0..lines.count() {
                let slots = slots(&t, &lines, line, width);
                let end = slots.last().map_or(0., |s| s.x + s.w);
                assert!(end < width + 0.01, "{width} {line}: ends at {end}");
                for slot in &slots {
                    let half = |fret: u32| DIGIT * if fret < 10 { 0.5 } else { 1. };
                    let notes = &t.bars[slot.bar].notes;
                    for pair in notes.windows(2) {
                        let (a, b) = (pair[0], pair[1]);
                        let gap = slot.center(b.0) - slot.center(a.0) - half(a.2) - half(b.2);
                        assert!(gap > 2.9, "{width} bar {}: {a:?} {b:?} {gap}", slot.bar);
                    }
                }
            }
        }
    }

    #[test]
    fn bars_are_even_while_their_numbers_fit() {
        let (run, few) = (bar(&[(1, 4, 10), (2, 4, 7), (3, 4, 12)]), bar(&[(0, 0, 3)]));
        let t = tab(&[run, few.clone(), few.clone(), few]);
        let slots = slots(&t, &lines(&t, 832.), 0, 832.);
        assert_eq!(slots.len(), 4);
        assert!(slots.iter().all(|s| (s.w - slots[0].w).abs() < 0.01));
        // the cursor goes from number to number, and on to the bar line
        assert!((slots[0].moment(2.) - slots[0].center(2)).abs() < 0.01);
        let at: Vec<f32> = (0..64).map(|k| slots[0].moment(k as f32 / 4.)).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]) && at[63] < slots[1].x);
    }

    #[test]
    fn a_width_is_shared_by_weight_and_need() {
        assert_eq!(share(12., &[(0., 1.), (0., 2.)]), [4., 8.]);
        assert_eq!(share(12., &[(8., 1.), (1., 1.), (1., 1.)]), [8., 2., 2.]);
        assert_eq!(share(12., &[(5., 1.), (4., 1.), (0., 1.)]), [5., 4., 3.]);
        assert_eq!(share(6., &[(8., 1.), (4., 1.)]), [4., 2.]);
    }

    #[test]
    fn fewer_bars_on_a_narrow_line() {
        assert_eq!(bars_per_line(16, 832.), 4);
        assert_eq!(bars_per_line(16, 632.), 3);
        assert_eq!(bars_per_line(16, 200.), 1);
    }
}
