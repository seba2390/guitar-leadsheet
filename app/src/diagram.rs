//! A guitar chord diagram drawn with plain GPUI elements (no images).

use gpui_kit::*;

use crate::model::Shape;
use crate::palette::Palette;

const STRING_GAP: f32 = 14.0;
const FRET_GAP: f32 = 17.0;
const FRETS: usize = 4;
const LEFT: f32 = 20.0; // room for the "5fr" label
const TOP: f32 = 15.0; // room for the × / ○ markers
const DOT: f32 = 11.0;

/// The diagram's first fret: 1 when the shape fits below fret `FRETS`.
fn base_fret(shape: &Shape) -> u8 {
    let fretted: Vec<u8> = shape.iter().flatten().copied().filter(|&f| f > 0).collect();
    match (fretted.iter().min(), fretted.iter().max()) {
        (Some(_), Some(&max)) if max as usize <= FRETS => 1,
        (Some(&min), _) => min,
        _ => 1,
    }
}

pub fn chord_diagram(shape: &Shape, p: &Palette) -> impl IntoElement {
    let base = base_fret(shape);
    let grid_w = STRING_GAP * 5.0;
    let grid_h = FRET_GAP * FRETS as f32;
    let mut d = div()
        .relative()
        .w(px(LEFT + grid_w + LEFT))
        .h(px(TOP + grid_h + 4.0));

    for s in 0..6 {
        d = d.child(
            div()
                .absolute()
                .left(px(LEFT + s as f32 * STRING_GAP))
                .top(px(TOP))
                .w(px(1.0))
                .h(px(grid_h))
                .bg(p.faint),
        );
    }
    for f in 0..=FRETS {
        let nut = f == 0 && base == 1;
        d = d.child(
            div()
                .absolute()
                .left(px(LEFT))
                .top(px(TOP + f as f32 * FRET_GAP - if nut { 2.0 } else { 0.0 }))
                .w(px(grid_w + 1.0))
                .h(px(if nut { 3.0 } else { 1.0 }))
                .rounded(px(1.0))
                .bg(if nut { p.ink } else { p.faint }),
        );
    }
    if base > 1 {
        d = d.child(
            div()
                .absolute()
                .left(px(-6.0))
                .w(px(LEFT - DOT / 2.0 - 2.0 + 6.0))
                .top(px(TOP + FRET_GAP / 2.0 - 6.0))
                .text_size(px(10.0))
                .line_height(px(12.0))
                .text_right()
                .text_color(p.muted)
                .child(format!("{base}fr")),
        );
    }

    for (s, fret) in shape.iter().enumerate().take(6) {
        let x = LEFT + s as f32 * STRING_GAP;
        match fret {
            None | Some(0) => {
                d = d.child(
                    div()
                        .absolute()
                        .left(px(x - 5.0))
                        .top(px(0.0))
                        .w(px(10.0))
                        .text_size(px(10.0))
                        .line_height(px(11.0))
                        .text_center()
                        .text_color(p.muted)
                        .child(if fret.is_none() { "×" } else { "○" }),
                );
            }
            Some(f) => {
                let row = f32::from(f.saturating_sub(base));
                d = d.child(
                    div()
                        .absolute()
                        .left(px(x - DOT / 2.0 + 0.5))
                        .top(px(TOP + (row + 0.5) * FRET_GAP - DOT / 2.0))
                        .size(px(DOT))
                        .rounded_full()
                        .bg(p.ink),
                );
            }
        }
    }
    d
}

/// "x-3-5-3-4-x", low E first.
pub fn fingering(shape: &Shape) -> String {
    shape
        .iter()
        .map(|f| f.map_or_else(|| "x".to_string(), |f| f.to_string()))
        .collect::<Vec<_>>()
        .join(" ")
}
