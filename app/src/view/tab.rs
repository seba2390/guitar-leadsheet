//! The Song page's Tablature view: the tab engraved like printed music.
//!
//! A song is a hundred bars of a dozen notes each, and GPUI draws the page anew
//! on every frame of a scroll. So the staves are painted directly instead of
//! being built from elements, and only those on screen; the chord names are
//! elements, to show their diagram when the pointer rests on one.

use std::sync::Arc;
use std::time::Duration;

use gpui_kit::*;

use super::MONO;
use crate::diagram::{chord_diagram, fingering};
use crate::model::{Analysis, Shape, TabData};
use crate::palette::Palette;

const GAP: f32 = 14.; // between strings
const TOP: f32 = 8.; // above the first string, so numbers on it fit
const NUMBER_H: f32 = 14.; // the bar numbers
const CHORD_H: f32 = 20.; // the chord names
const HEAD: f32 = NUMBER_H + CHORD_H;
const STAFF_H: f32 = TOP * 2. + GAP * 5.;
const CLEF_W: f32 = 30.;
const PAD_L: f32 = 10.; // inside a bar, before its first column
const PAD_R: f32 = 4.;

/// Systems of a few bars, each a staff of six lines with a TAB clef, bar lines
/// and bar numbers, the chord names above where they start, and every fret
/// number sitting on its string.
pub(super) fn engraved_tab(a: &Arc<Analysis>, t: &TabData, p: &Palette) -> impl IntoElement {
    let cols = t.columns();
    let per_line = bars_per_line(cols);
    let p = *p;
    let systems = t.bars.chunks(per_line).enumerate().map(|(sys, bars)| {
        let first = sys * per_line;
        let analysis = Arc::clone(a);
        let staff = canvas(
            |_, _, _| (),
            move |bounds, (), window, cx| {
                if let Some(t) = &analysis.tab_data
                    && bounds.intersects(&window.content_mask().bounds)
                {
                    paint_system(t, first, per_line, bounds, &p, window, cx);
                }
            },
        )
        .absolute()
        .size_full();
        let names = bars.iter().enumerate().flat_map(|(i, bar)| {
            bar.chords.iter().enumerate().map(move |(k, (col, name))| {
                let c = (*col).min(cols - 1) as f32 / cols as f32;
                chord_name(
                    (first + i) * cols as usize + *col as usize,
                    name,
                    bar.shapes.get(k).cloned().flatten(),
                    &p,
                )
                .absolute()
                .left(relative((i as f32 + c) / per_line as f32))
                .ml(px(PAD_L - (PAD_L + PAD_R) * c))
                .bottom(px(2.))
            })
        });
        div()
            .relative()
            .w_full()
            .h(px(HEAD + STAFF_H))
            .child(staff)
            .child(
                div()
                    .absolute()
                    .left(px(CLEF_W))
                    .right_0()
                    .top(px(NUMBER_H))
                    .h(px(CHORD_H))
                    .children(names),
            )
    });
    let tuning = div()
        .flex()
        .gap_3()
        .text_xs()
        .text_color(p.muted)
        .child("Standard tuning, E A D G B e")
        .child(div().text_color(p.faint).child("·"))
        .child("Numbers are frets; lines are strings, high E on top")
        .child(div().text_color(p.faint).child("·"))
        .child("Point at a chord to see its shape");
    div()
        .mt_4()
        .flex()
        .flex_col()
        .gap_8()
        .child(tuning)
        .children(systems)
}

fn bars_per_line(cols: u32) -> usize {
    (48 / cols as usize).clamp(1, 4)
}

/// A chord's name above the staff; pointing at it shows how it is played there.
fn chord_name(id: usize, name: &str, shape: Option<Shape>, p: &Palette) -> Stateful<Div> {
    let ink = p.ink;
    let label = div()
        .id(("tab-chord", id))
        .whitespace_nowrap()
        .text_sm()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(p.accent)
        .child(name.to_string());
    let Some(shape) = shape else { return label };
    let (name, p) = (SharedString::from(name.to_string()), *p);
    label
        .hover(move |s| s.text_color(ink))
        .tooltip_show_delay(Duration::from_millis(60))
        .tooltip(move |_, cx| {
            let (name, shape) = (name.clone(), shape.clone());
            cx.new(|_| ChordCard { name, shape, p }).into()
        })
}

/// What pointing at a chord shows: its name, diagram and frets.
struct ChordCard {
    name: SharedString,
    shape: Shape,
    p: Palette,
}

impl Render for ChordCard {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let p = &self.p;
        // clear of the pointer
        div().pt_3().pl_2().child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap_1p5()
                .px_3()
                .py_2p5()
                .rounded(px(8.))
                .bg(p.surface)
                .border_1()
                .border_color(p.border)
                .shadow_md()
                .child(
                    div()
                        .text_base()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(p.ink)
                        .child(self.name.clone()),
                )
                .child(chord_diagram(&self.shape, p))
                .child(
                    div()
                        .text_xs()
                        .font_family(MONO)
                        .text_color(p.muted)
                        .child(fingering(&self.shape)),
                ),
        )
    }
}

/// Paints the staff of the bars from `first` on, with clef, bar numbers and frets.
fn paint_system(
    t: &TabData,
    first: usize,
    per_line: usize,
    bounds: Bounds<Pixels>,
    p: &Palette,
    window: &mut Window,
    cx: &mut App,
) {
    let bars = &t.bars[first..(first + per_line).min(t.bars.len())];
    let cols = t.columns();
    let left = bounds.left();
    let staff = bounds.top() + px(HEAD);
    let string_y = |s: usize| staff + px(TOP + GAP * s as f32);
    // a short last system keeps the full bar width
    let bar_w = (bounds.size.width - px(CLEF_W)) / per_line as f32;
    let bar_x = |i: usize| left + px(CLEF_W) + bar_w * i as f32;
    let col_w = (bar_w - px(PAD_L + PAD_R)) / cols as f32;
    let (line, bar_line) = (p.faint.opacity(0.55), p.muted.opacity(0.8));
    let quad = |x, y, w, h, color: Hsla, window: &mut Window| {
        window.paint_quad(fill(Bounds::new(point(x, y), size(w, h)), color));
    };

    for s in 0..6 {
        let w = bar_x(bars.len()) - left;
        quad(left, string_y(s), w, px(1.), line, window);
    }
    quad(left, staff, px(2.), px(STAFF_H), bar_line, window);

    let ui = window.text_style().font();
    let bold = Font {
        weight: FontWeight::BOLD,
        ..ui.clone()
    };
    let mono = Font {
        family: MONO.into(),
        weight: FontWeight::MEDIUM,
        ..ui.clone()
    };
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

    let (clef_x, clef_w) = (left + px(8.), px(CLEF_W - 14.));
    quad(clef_x, staff + px(TOP + 6.), clef_w, px(54.), p.bg, window);
    for (k, letter) in ["T", "A", "B"].into_iter().enumerate() {
        let l = text(letter.into(), 15., &bold, p.ink, window);
        let y = staff + px(TOP + 6. + 18. * k as f32);
        paint(&l, clef_x + (clef_w - l.width) / 2., y, 18., window, cx);
    }

    for (i, bar) in bars.iter().enumerate() {
        let x = bar_x(i);
        let number = t.first_bar + (first + i) as i32;
        let l = text(number.to_string().into(), 10., &ui, p.faint, window);
        paint(&l, x + px(2.), bounds.top(), NUMBER_H, window, cx);
        quad(
            x + bar_w - px(1.),
            staff,
            px(1.),
            px(STAFF_H),
            bar_line,
            window,
        );
        for &(col, string, fret, _) in bar.notes.iter().filter(|n| n.0 < cols) {
            let l = text(fret.to_string().into(), 12., &mono, p.ink, window);
            let center = x + px(PAD_L) + col_w * (col as f32 + 0.5);
            let y = string_y(5 - string.min(5) as usize) - px(7.);
            let fx = center - l.width / 2.;
            quad(fx - px(1.5), y, l.width + px(3.), px(14.), p.bg, window);
            paint(&l, fx, y, 14., window, cx);
        }
    }
}
