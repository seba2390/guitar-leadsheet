//! Leadsheet: a small desktop UI for the guitar-leadsheet pipeline.
//!
//! Drop a song (audio or video; only the sound is used) and get its tonality,
//! tempo, chords with voicings, right-hand pattern and a PDF lead sheet.

// A GUI app: no console window on Windows.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod diagram;
mod model;
mod palette;
mod pipeline;
mod view;

use gpui_kit::component::TitleBar;
use gpui_kit::*;

fn main() {
    gpui_kit::application().with_assets(gpui_kit::assets::AllAssets).run(|cx| {
        gpui_kit::init(cx);
        let bounds = Bounds::centered(None, size(px(1080.), px(860.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(720.), px(560.))),
            app_id: Some("leadsheet".into()),
            ..TitleBar::window_options()
        };
        let opened = gpui_kit::open_window(options, cx, |window, cx| {
            // Start in the system's light or dark mode; the header toggles it.
            let dark = matches!(
                window.appearance(),
                WindowAppearance::Dark | WindowAppearance::VibrantDark
            );
            palette::apply(dark, window, cx);
            if cfg!(target_os = "linux") {
                window.set_window_title("Leadsheet");
            }
            // `leadsheet song.mp3` starts on that file right away.
            let arg = std::env::args_os().nth(1).map(std::path::PathBuf::from);
            cx.new(|cx| {
                let mut view = view::AppView::new();
                if let Some(path) = arg {
                    view.start(path, cx);
                }
                view
            })
        });
        if let Err(e) = opened {
            eprintln!("failed to open the window: {e:#}");
            cx.quit();
        }
        cx.on_window_closed(|cx, _| cx.quit()).detach();
    });
}
