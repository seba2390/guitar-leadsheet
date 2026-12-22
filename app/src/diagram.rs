//! A guitar chord diagram painted with GPUI (no images).

use gpui_kit::*;

use crate::model::Shape;
use crate::palette::Palette;

const FRETS: usize = 4;

/// The diagram's first fret: 1 when the shape fits below fret `FRETS`.
fn base_fret(shape: &Shape) -> u8 {
    let fretted: Vec<u8> = shape.iter().flatten().copied().filter(|&f| f > 0).collect();
    match (fretted.iter().min(), fretted.iter().max()) {
        (Some(_), Some(&max)) if max as usize <= FRETS => 1,
        (Some(&min), _) => min,
        _ => 1,
    }
}

/// The diagram with its strings `gap` apart, painted in one go: a page of them
/// scrolls smoothly.
pub fn chord_diagram(shape: &Shape, gap: f32, p: &Palette) -> impl IntoElement + use<> {
    let (shape, p) = (shape.clone(), *p);
    let m = Measures::new(gap);
    canvas(
        |_, _, _| (),
        move |bounds, (), window, cx| {
            if bounds.intersects(&window.content_mask().bounds) {
                // one layer: its parts need no sorting among each other
                window.paint_layer(|window| {
                    paint_diagram(&shape, &m, bounds.origin, &p, window, cx);
                });
            }
        },
    )
    .flex_none()
    .w(px(m.side * 2. + gap * 5.))
    .h(px(m.top + m.fret * FRETS as f32 + 4.))
}

#[derive(Clone, Copy)]
struct Measures {
    /// Between two strings, and between two frets.
    gap: f32,
    fret: f32,
    /// Beside the grid, for the number of its first fret.
    side: f32,
    /// Above it, for the × and ○ marks.
    top: f32,
    dot: f32,
    text: f32,
}

impl Measures {
    fn new(gap: f32) -> Self {
        Self {
            gap,
            fret: (gap * 1.2).round(),
            side: (gap * 0.45 + 13.).round(),
            top: (gap * 0.5 + 8.).round(),
            dot: gap * 0.76,
            text: (gap * 0.85).clamp(9., 12.),
        }
    }
}

fn paint_diagram(
    shape: &Shape,
    m: &Measures,
    origin: Point<Pixels>,
    p: &Palette,
    window: &mut Window,
    cx: &mut App,
) {
    let base = base_fret(shape);
    let (width, height) = (m.gap * 5., m.fret * FRETS as f32);
    let area = |x: f32, y: f32, w: f32, h: f32| {
        Bounds::new(origin + point(px(x), px(y)), size(px(w), px(h)))
    };
    for s in 0..6 {
        let x = m.side + s as f32 * m.gap;
        window.paint_quad(fill(area(x, m.top, 1., height), p.faint));
    }
    for f in 0..=FRETS {
        let y = m.top + f as f32 * m.fret;
        window.paint_quad(if f == 0 && base == 1 {
            fill(area(m.side, y - 2., width + 1., 3.), p.ink).corner_radii(px(1.))
        } else {
            fill(area(m.side, y, width + 1., 1.), p.faint)
        });
    }

    let font = window.text_style().font();
    // text of a height around `y`; its left edge from its width
    let mut text = |text: String, size: f32, x: &dyn Fn(Pixels) -> Pixels, y: f32| {
        let run = TextRun {
            len: text.len(),
            font: font.clone(),
            color: p.muted,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let line = window
            .text_system()
            .shape_line(text.into(), px(size), &[run], None);
        let at = origin + point(x(line.width), px(y - size / 2. - 1.));
        // a glyph that cannot be drawn leaves a gap; there is nothing better to do
        let _ = line.paint(at, px(size + 2.), TextAlign::Left, None, window, cx);
    };
    if base > 1 {
        let right = px(m.side - m.dot / 2. - 2.);
        let y = m.top + m.fret / 2.;
        text(base.to_string(), m.text, &|w| right - w, y);
    }
    let marks = m.top - m.gap * 0.5 - 2.5; // the middle of the × and ○
    for (s, _) in shape.iter().enumerate().take(6).filter(|s| s.1.is_none()) {
        let x = px(m.side + s as f32 * m.gap + 0.5);
        text("×".into(), m.gap * 0.9, &|w| x - w / 2., marks);
    }
    for (s, fret) in shape.iter().enumerate().take(6) {
        let x = m.side + s as f32 * m.gap + 0.5;
        let y = marks;
        match fret {
            None => {}
            Some(0) => {
                let r = (m.gap * 0.22).max(2.5);
                window.paint_quad(
                    outline(
                        area(x - r, y - r, 2. * r, 2. * r),
                        p.muted,
                        BorderStyle::Solid,
                    )
                    .border_widths(px(1.2))
                    .corner_radii(px(r)),
                );
            }
            Some(f) => {
                let y = m.top + (f32::from(f.saturating_sub(base)) + 0.5) * m.fret + 0.5;
                let dot = area(x - m.dot / 2., y - m.dot / 2., m.dot, m.dot);
                window.paint_quad(fill(dot, p.ink).corner_radii(px(m.dot / 2.)));
            }
        }
    }
}

/// "x 3 5 3 4 x", low E first.
pub fn fingering(shape: &Shape) -> String {
    shape
        .iter()
        .map(|f| f.map_or_else(|| "x".to_string(), |f| f.to_string()))
        .collect::<Vec<_>>()
        .join(" ")
}
