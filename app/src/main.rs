//! Leadsheet: a small desktop UI for the guitar-leadsheet pipeline.
//!
//! Drop a song (audio or video; only the sound is used) and get its tonality,
//! tempo, chords with voicings, right-hand pattern and a PDF lead sheet.

// A GUI app: no console window on Windows.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod components;
mod diagram;
mod library;
mod menu;
mod model;
mod palette;
mod paths;
mod pdf;
mod pipeline;
mod settings;
mod update;
mod view;

use gpui_kit::component::TitleBar;
use gpui_kit::*;

/// The kit's icons, plus the app's own (brand marks the kit doesn't ship).
struct Assets;

impl gpui::AssetSource for Assets {
    fn load(&self, path: &str) -> gpui::Result<Option<std::borrow::Cow<'static, [u8]>>> {
        let own: Option<&'static [u8]> = match path {
            "icons/youtube.svg" => Some(include_bytes!("../assets/icons/youtube.svg")),
            "icons/instagram.svg" => Some(include_bytes!("../assets/icons/instagram.svg")),
            _ => None,
        };
        match own {
            Some(bytes) => Ok(Some(std::borrow::Cow::Borrowed(bytes))),
            None => gpui_kit::assets::AllAssets.load(path),
        }
    }

    fn list(&self, path: &str) -> gpui::Result<Vec<gpui::SharedString>> {
        gpui_kit::assets::AllAssets.list(path)
    }
}

fn main() {
    gpui_kit::application().with_assets(Assets).run(|cx| {
        gpui_kit::init(cx);
        menu::install(cx);
        let bounds = Bounds::centered(None, size(px(1080.), px(860.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(720.), px(560.))),
            app_id: Some("leadsheet".into()),
            ..TitleBar::window_options()
        };
        let opened = gpui_kit::open_window(options, cx, |window, cx| {
            if cfg!(target_os = "linux") {
                window.set_window_title("Leadsheet");
            }
            // `leadsheet song.mp3` starts on that file right away.
            let arg = std::env::args_os().nth(1).map(std::path::PathBuf::from);
            cx.new(|cx| {
                let mut view = view::AppView::new(window, cx);
                if let Some(arg) = arg {
                    let text = arg.to_string_lossy();
                    let source = if text.starts_with("http://") || text.starts_with("https://") {
                        pipeline::Source::Link(text.into_owned())
                    } else {
                        pipeline::Source::File(arg)
                    };
                    view.start_source(source, cx);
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
