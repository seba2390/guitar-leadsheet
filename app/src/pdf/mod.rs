//! The built-in PDF viewer, ported from Pistachio's (`crates/documents/src/viewer`
//! and `crates/app/src/chat/viewers/pdf.rs`). Pages are drawn by `hayro`, a
//! pure-Rust renderer, on a background thread. Pistachio draws in a helper
//! process to survive hostile files; Leadsheet only shows the PDFs it engraves
//! itself, so it draws in-process.

pub mod layout;
pub mod viewer;

use std::sync::{Arc, Mutex, PoisonError};

use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings};

pub use viewer::PdfViewer;

/// Of a page as it is drawn, in pixels.
const MAX_SIDE: f32 = 12_000.;
const MAX_AREA: f32 = 40_000_000.;

/// A page's size, in points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageSize {
    pub width: f32,
    pub height: f32,
}

/// A page as it was drawn: BGRA pixels, as GPUI's images want them.
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// An open PDF file.
#[derive(Clone)]
pub struct Document {
    pdf: Arc<Mutex<Pdf>>,
}

impl Document {
    pub fn open(path: &std::path::Path) -> Result<(Self, Vec<PageSize>), String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        let pdf = Pdf::new(bytes).map_err(|e| format!("{e:?}"))?;
        let sizes = pdf
            .pages()
            .iter()
            .map(|page| {
                let (width, height) = page.render_dimensions();
                PageSize { width, height }
            })
            .collect();
        Ok((
            Self {
                pdf: Arc::new(Mutex::new(pdf)),
            },
            sizes,
        ))
    }

    pub fn draw(&self, page: usize, scale: f32, dark: bool) -> Result<Picture, String> {
        let pdf = self.pdf.lock().unwrap_or_else(PoisonError::into_inner);
        let page = pdf.pages().get(page).ok_or("there is no such page")?;
        let (width, height) = page.render_dimensions();
        let scale = limit(width, height, scale);
        let side = |points: f32| (points * scale).round().max(1.);
        let cache = RenderCache::new();
        let pixmap = hayro::render(
            page,
            &cache,
            &InterpreterSettings::default(),
            &RenderSettings {
                hinting: false,
                ..RenderSettings::default()
            },
            &PixmapSettings {
                x_scale: (side(width) + 0.01) / width,
                y_scale: (side(height) + 0.01) / height,
                bg_color: WHITE,
            },
        );
        let mut pixels = pixmap.data_as_u8_slice().to_vec();
        if dark {
            darken(&mut pixels);
        }
        for pixel in pixels.as_chunks_mut::<4>().0 {
            pixel.swap(0, 2);
        }
        Ok(Picture {
            width: pixmap.width().into(),
            height: pixmap.height().into(),
            pixels,
        })
    }
}

/// The scale to draw a page at, at most `scale`.
fn limit(width: f32, height: f32, scale: f32) -> f32 {
    let scale = if scale.is_finite() { scale } else { 1. };
    scale
        .max(0.01)
        .min(MAX_SIDE / width.max(height))
        .min((MAX_AREA / (width * height)).sqrt())
}

// ------------------------------------------------------------------ dark pages
//
// Pistachio's transform: invert lightness but keep each color's hue, onto the
// app's own dark page and ink colors (here Sage's). Engraved sheets have no
// photos, so every pixel is turned.

/// The page and the ink of a dark page (Sage dark surface and ink).
const GROUND: [i32; 3] = [0x1D, 0x1E, 0x1C];
const INK: [i32; 3] = [0xE9, 0xEA, 0xE6];

pub const DARK_PAGE: u32 = 0x1D_1E_1C;

fn luma([red, green, blue]: [i32; 3]) -> i32 {
    (54 * red + 183 * green + 19 * blue) / 256
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // clamped to 0–255
fn turn(rgb: [u8; 3]) -> [u8; 3] {
    let inverted = rgb.map(|channel| 255 - i32::from(channel));
    let twice = 2 * luma(inverted);
    let mut out = [0; 3];
    for channel in 0..3 {
        let turned = (twice - inverted[channel]).clamp(0, 255);
        let (ground, ink) = (GROUND[channel], INK[channel]);
        out[channel] = (ground + turned * (ink - ground) / 255) as u8;
    }
    out
}

fn darken(pixels: &mut [u8]) {
    for pixel in pixels.as_chunks_mut::<4>().0 {
        let dark = turn([pixel[0], pixel[1], pixel[2]]);
        pixel[..3].copy_from_slice(&dark);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_and_black_swap_onto_the_palette() {
        assert_eq!(turn([255; 3]), [0x1D, 0x1E, 0x1C]);
        assert_eq!(turn([0; 3]), [0xE9, 0xEA, 0xE6]);
    }

    #[test]
    fn scale_is_limited() {
        assert!((limit(100., 200., 3.) - 3.).abs() < f32::EPSILON);
        assert!(limit(600., 800., 1000.) < 15.);
    }
}
