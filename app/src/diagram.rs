//! A guitar chord diagram painted with GPUI (no images).

use gpui_kit::*;

use crate::model::Shape;
use crate::palette::Palette;

const STRING_GAP: f32 = 14.0;
const FRET_GAP: f32 = 17.0;
const FRETS: usize = 4;
const LEFT: f32 = 20.0; // room for the "5fr" label
const TOP: f32 = 15.0; // room for the × / ○ markers
const DOT: f32 = 11.0;
const GRID_W: f32 = STRING_GAP * 5.0;
const GRID_H: f32 = FRET_GAP * FRETS as f32;

/// The diagram's first fret: 1 when the shape fits below fret `FRETS`.
fn base_fret(shape: &Shape) -> u8 {
    let fretted: Vec<u8> = shape.iter().flatten().copied().filter(|&f| f > 0).collect();
    match (fretted.iter().min(), fretted.iter().max()) {
        (Some(_), Some(&max)) if max as usize <= FRETS => 1,
        (Some(&min), _) => min,
        _ => 1,
    }
}

/// The diagram, painted in one go: a page of them scrolls smoothly.
pub fn chord_diagram(shape: &Shape, p: &Palette) -> impl IntoElement {
    let (shape, p) = (shape.clone(), *p);
    canvas(
        |_, _, _| (),
        move |bounds, (), window, cx| {
            if bounds.intersects(&window.content_mask().bounds) {
                paint_diagram(&shape, bounds.origin, &p, window, cx);
            }
        },
    )
    .w(px(LEFT + GRID_W + LEFT))
    .h(px(TOP + GRID_H + 4.0))
}

fn paint_diagram(
    shape: &Shape,
    origin: Point<Pixels>,
    p: &Palette,
    window: &mut Window,
    cx: &mut App,
) {
    let base = base_fret(shape);
    let area = |x: f32, y: f32, w: f32, h: f32| {
        Bounds::new(origin + point(px(x), px(y)), size(px(w), px(h)))
    };
    for s in 0..6 {
        let x = LEFT + s as f32 * STRING_GAP;
        window.paint_quad(fill(area(x, TOP, 1.0, GRID_H), p.faint));
    }
    for f in 0..=FRETS {
        let y = TOP + f as f32 * FRET_GAP;
        window.paint_quad(if f == 0 && base == 1 {
            fill(area(LEFT, y - 2.0, GRID_W + 1.0, 3.0), p.ink).corner_radii(px(1.0))
        } else {
            fill(area(LEFT, y, GRID_W + 1.0, 1.0), p.faint)
        });
    }

    let font = window.text_style().font();
    let text = |s: SharedString, window: &Window| {
        let run = TextRun {
            len: s.len(),
            font: font.clone(),
            color: p.muted,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        window.text_system().shape_line(s, px(10.0), &[run], None)
    };
    let paint = |l: &ShapedLine, x: Pixels, y: f32, window: &mut Window, cx: &mut App| {
        let at = origin + point(x, px(y));
        // a glyph that cannot be drawn leaves a gap; there is nothing better to do
        let _ = l.paint(at, px(12.0), TextAlign::Left, None, window, cx);
    };
    if base > 1 {
        let l = text(format!("{base}fr").into(), window);
        let right = px(LEFT - DOT / 2.0 - 2.0);
        paint(&l, right - l.width, TOP + FRET_GAP / 2.0 - 6.0, window, cx);
    }
    for (s, fret) in shape.iter().enumerate().take(6) {
        let x = LEFT + s as f32 * STRING_GAP;
        match fret {
            None | Some(0) => {
                let l = text(if fret.is_none() { "×" } else { "○" }.into(), window);
                paint(&l, px(x) - l.width / 2.0, -0.5, window, cx);
            }
            Some(f) => {
                let y = TOP + (f32::from(f.saturating_sub(base)) + 0.5) * FRET_GAP;
                let dot = area(x - DOT / 2.0 + 0.5, y - DOT / 2.0, DOT, DOT);
                window.paint_quad(fill(dot, p.ink).corner_radii(px(DOT / 2.0)));
            }
        }
    }
}

/// "x-3-5-3-4-x", low E first.
pub fn fingering(shape: &Shape) -> String {
    shape
        .iter()
        .map(|f| f.map_or_else(|| "x".to_string(), |f| f.to_string()))
        .collect::<Vec<_>>()
        .join(" ")
}
