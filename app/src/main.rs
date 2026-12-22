//! Leadsheet: a small desktop UI for the guitar-leadsheet pipeline.
//!
//! Drop a song (audio or video; only the sound is used) and get its tonality,
//! tempo, chords with voicings, strumming pattern and a PDF lead sheet.

// A GUI app: no console window on Windows.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod chord_name;
mod components;
mod diagnostics;
mod diagram;
mod library;
mod menu;
mod model;
mod palette;
mod paths;
mod pdf;
mod pipeline;
mod player;
mod settings;
mod update;
mod view;

use gpui_kit::component::TitleBar;
use gpui_kit::*;

/// The kit's icons, plus the app's own (brand marks and player symbols the kit doesn't ship).
struct Assets;

impl gpui::AssetSource for Assets {
    fn load(&self, path: &str) -> gpui::Result<Option<std::borrow::Cow<'static, [u8]>>> {
        let own: Option<&'static [u8]> = match path {
            "icons/youtube.svg" => Some(include_bytes!("../assets/icons/youtube.svg")),
            "icons/instagram.svg" => Some(include_bytes!("../assets/icons/instagram.svg")),
            "icons/player-play.svg" => Some(include_bytes!("../assets/icons/player-play.svg")),
            "icons/player-pause.svg" => Some(include_bytes!("../assets/icons/player-pause.svg")),
            "icons/player-previous.svg" => {
                Some(include_bytes!("../assets/icons/player-previous.svg"))
            }
            "icons/player-next.svg" => Some(include_bytes!("../assets/icons/player-next.svg")),
            "icons/player-chords.svg" => Some(include_bytes!("../assets/icons/player-chords.svg")),
            "icons/metronome-left.svg" => {
                Some(include_bytes!("../assets/icons/metronome-left.svg"))
            }
            "icons/metronome-right.svg" => {
                Some(include_bytes!("../assets/icons/metronome-right.svg"))
            }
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
    // The log, and what the last run left if it crashed.
    let crash = diagnostics::init();
    gpui_kit::application().with_assets(Assets).run(move |cx| {
        cx.on_app_quit(|_| {
            diagnostics::clean_exit();
            async {}
        })
        .detach();
        gpui_kit::init(cx);
        menu::install(cx);
        let bounds = Bounds::centered(None, size(px(1280.), px(860.)), cx);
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
            let crash = crash.clone();
            cx.new(|cx| {
                let mut view = view::AppView::new(window, cx);
                if let Some(report) = crash {
                    view.show_crash(report, window, cx);
                }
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
            diagnostics::error(format!("failed to open the window: {e:#}"));
            eprintln!("failed to open the window: {e:#}");
            cx.quit();
        }
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        if let Some(kind) = diagnostics::crash_test() {
            cx.spawn(async move |cx| {
                cx.background_executor()
                    .timer(std::time::Duration::from_secs(3))
                    .await;
                if kind == "abort" {
                    std::process::abort();
                }
                panic!("crash test ({kind})");
            })
            .detach();
        }
    });
}
