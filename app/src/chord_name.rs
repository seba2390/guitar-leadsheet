//! Chord names set the way musicians write them: C♯m with the rest raised.

use gpui_kit::*;

/// The raised part's size, of the root's.
const RAISED: f32 = 0.7;

/// The root of a chord: "Db" of "Dbmaj9".
pub fn root(name: &str) -> &str {
    let accidental = matches!(name.as_bytes().get(1), Some(b'b' | b'#'));
    name.get(..if accidental { 2 } else { 1 }).unwrap_or(name)
}

/// Real flat and sharp signs instead of "b" and "#".
pub fn pretty(text: &str) -> String {
    text.replace('b', "♭").replace('#', "♯")
}

/// ("D♭", "maj9", ""), ("Fm", "7(♭9)", ""), ("C", "7", "/E").
fn parts(name: &str) -> (String, String, String) {
    let bass = name
        .rfind('/')
        .filter(|&i| name[i + 1..].starts_with(|c: char| ('A'..='G').contains(&c)))
        .unwrap_or(name.len());
    let (chord, bass) = name.split_at(bass);
    let mut base = root(chord).len();
    let rest = &chord[base..];
    if rest.starts_with('m') && !rest.starts_with("maj") {
        base += 1;
    }
    let (base, raised) = chord.split_at(base);
    (pretty(base), pretty(raised), pretty(bass))
}

/// The name at `size`, its weight and color inherited.
pub fn chord_symbol(name: &str, size: f32) -> Div {
    let (base, raised, bass) = parts(name);
    let line = px((size * 1.3).round());
    let part = move |text: String| div().line_height(line).child(text);
    div()
        .flex()
        .flex_none()
        .items_start()
        .whitespace_nowrap()
        .text_size(px(size))
        .child(part(base))
        .children((!raised.is_empty()).then(|| {
            div()
                .ml(px(1.))
                .text_size(px(size * RAISED))
                .line_height(px(size))
                .child(raised)
        }))
        .children((!bass.is_empty()).then(|| part(bass)))
}

/// The same name painted at the bottom left of whatever room it gets: one
/// element instead of several, for a chart full of them.
pub fn painted_symbol(name: &str, size: f32, color: Hsla) -> Canvas<()> {
    let (base, raised, bass) = parts(name);
    canvas(
        |_, _, _| (),
        move |bounds, (), window, cx| {
            let font = Font {
                weight: FontWeight::SEMIBOLD,
                ..window.text_style().font()
            };
            let line = (size * 1.3).round();
            let top = bounds.bottom() - px(line);
            let mut x = bounds.left();
            let parts = [
                (base, size, line, 0.),
                (raised, size * RAISED, size, 1.),
                (bass, size, line, 0.),
            ];
            for (text, size, height, gap) in parts {
                if text.is_empty() {
                    continue;
                }
                let run = TextRun {
                    len: text.len(),
                    font: font.clone(),
                    color,
                    background_color: None,
                    underline: None,
                    strikethrough: None,
                };
                let shaped = window
                    .text_system()
                    .shape_line(text.into(), px(size), &[run], None);
                x += px(gap);
                let at = point(x, top);
                // a glyph that cannot be drawn leaves a gap; there is nothing better to do
                let _ = shaped.paint(at, px(height), TextAlign::Left, None, window, cx);
                x += shaped.width;
            }
        },
    )
}

/// `size`, or as much smaller as makes the name fit `room`.
pub fn fitting_size(name: &str, size: f32, room: f32) -> f32 {
    let (base, raised, bass) = parts(name);
    let full = (base.chars().count() + bass.chars().count()) as f32 * 0.68;
    let width = (full + raised.chars().count() as f32 * 0.58 * RAISED) * size;
    (size * (room / width).min(1.)).max(9.)
}

#[cfg(test)]
mod tests {
    use super::{fitting_size, parts};

    #[test]
    fn names_split_at_the_raised_part() {
        let split = |name| {
            let (base, raised, bass) = parts(name);
            [base, raised, bass].join("|")
        };
        assert_eq!(split("Dbmaj9"), "D♭|maj9|");
        assert_eq!(split("Fm7(b9)"), "Fm|7(♭9)|");
        assert_eq!(split("Db6/9"), "D♭|6/9|");
        assert_eq!(split("C7/Bb"), "C|7|/B♭");
        assert_eq!(split("F#m"), "F♯m||");
        assert_eq!(split("Bb"), "B♭||");
    }

    #[test]
    fn long_names_shrink_to_fit() {
        assert_eq!(fitting_size("C7", 17., 100.), 17.);
        assert!(fitting_size("Ab7(b9,b13)", 17., 50.) < 17.);
    }
}
