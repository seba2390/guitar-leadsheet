//! The window: a sidebar (new transcription, library, settings, recent songs)
//! and the page it opens.
//!
//! Design rules: neutral greys carry everything; the green is only for the one
//! primary action on a page and the brand mark. No tinted icon boxes, badges
//! or cards in cards: hierarchy comes from type size, weight and space.

use std::path::{Path, PathBuf};
use std::time::Instant;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::{Icon, Sizable as _, StyledExt as _, TITLE_BAR_HEIGHT, TitleBar};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::diagram::{chord_diagram, fingering};
use crate::library::{self, Song};
use crate::model::Analysis;
use crate::palette::{self, Palette};
use crate::pdf::PdfViewer;
use crate::pdf::viewer::Close;
use crate::pipeline::{self, Event, SETUP_STEPS, STAGES, SetupEvent, Source};
use crate::settings::{Appearance, Settings};
use gpui_kit::component::input::{Input, InputEvent, InputState};

/// A fixed-width font that exists: gpui does not resolve the generic
/// "monospace" on macOS, and tab only lines up in fixed width.
#[cfg(target_os = "macos")]
const MONO: &str = "Menlo";
#[cfg(not(target_os = "macos"))]
const MONO: &str = "DejaVu Sans Mono";

mod buttons;
mod crash_dialog;
mod settings_page;
mod update_dialog;

const SIDEBAR: f32 = 232.;
const BARS_PER_LINE: usize = 4;
const RECENT: usize = 12;
#[cfg(target_os = "macos")]
const TRAFFIC_LIGHTS: f32 = 80.;
#[cfg(not(target_os = "macos"))]
const TRAFFIC_LIGHTS: f32 = 12.;

#[derive(Clone, PartialEq)]
enum Page {
    New,
    Library,
    Settings,
    Song(PathBuf),
    Sheet(PathBuf),
}

/// What the Song page shows below its header.
#[derive(Clone, Copy, PartialEq)]
enum SongView {
    Chords,
    Tab,
}

struct Setup {
    step: usize,
    line: String,
}

struct Job {
    file: String,
    stage: usize,
    started: Instant,
}

pub struct AppView {
    page: Page,
    job: Option<Job>,
    error: Option<String>,
    songs: Vec<Song>,
    /// The song on the Song page, loaded.
    open: Option<(PathBuf, Box<Analysis>)>,
    viewer: Option<Entity<PdfViewer>>,
    settings: Settings,
    song_view: SongView,
    /// A separation model downloading, and when it started.
    downloading: Option<&'static str>,
    /// What failed last in Settings (a download, a removal).
    settings_error: Option<String>,
    settings_section: settings_page::Section,
    /// The row whose Remove… was pressed: removing waits for a yes ("engine"
    /// or a separation model's id).
    removing: Option<&'static str>,
    /// The engine folder's size, once measured.
    engine_size: Option<u64>,
    _download_task: Option<Task<()>>,
    /// A newer version offered, downloading or installed.
    update: update_dialog::UpdateState,
    _update_task: Option<Task<()>>,
    /// The "paste a link" field.
    link: Entity<InputState>,
    engine_ready: bool,
    setup: Option<Setup>,
    setup_error: Option<String>,
    _setup_task: Option<Task<()>>,
    _task: Option<Task<()>>,
    _ticker: Option<Task<()>>,
    _viewer_events: Option<Subscription>,
    _appearance: Subscription,
}

impl AppView {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let appearance = cx.observe_window_appearance(window, |this, window, cx| {
            if this.settings.appearance == Appearance::System {
                this.apply_appearance(window, cx);
            }
        });
        let link = cx
            .new(|cx| InputState::new(window, cx).placeholder("https://www.youtube.com/watch?v=…"));
        let link_events = cx.subscribe_in(
            &link,
            window,
            |this, _, event: &InputEvent, window, cx| match event {
                InputEvent::PressEnter { .. } => this.submit_link(window, cx),
                InputEvent::Change => cx.notify(),
                _ => {}
            },
        );
        link_events.detach();
        let mut view = Self {
            link,
            page: Page::New,
            job: None,
            error: None,
            songs: library::scan(&crate::paths::library_dir()),
            open: None,
            viewer: None,
            settings: Settings::load(),
            song_view: SongView::Chords,
            downloading: None,
            settings_error: None,
            settings_section: settings_page::Section::default(),
            removing: None,
            engine_size: None,
            _download_task: None,
            update: update_dialog::UpdateState::None,
            _update_task: None,
            engine_ready: pipeline::engine_ready(),
            setup: None,
            setup_error: None,
            _setup_task: None,
            _task: None,
            _ticker: None,
            _viewer_events: None,
            _appearance: appearance,
        };
        view.apply_appearance(window, cx);
        // The app an update replaced, kept until now.
        let _ = std::fs::remove_dir_all(crate::update::staging());
        if view.settings.check_updates && crate::update::checks_at_launch() {
            view.check_for_updates(false, window, cx);
        }
        view
    }

    fn apply_appearance(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let dark = match self.settings.appearance {
            Appearance::System => matches!(
                window.appearance(),
                WindowAppearance::Dark | WindowAppearance::VibrantDark
            ),
            Appearance::Light => false,
            Appearance::Dark => true,
        };
        palette::apply(dark, window, cx);
        cx.notify();
    }

    // ------------------------------------------------------------- navigation

    fn go(&mut self, page: Page, window: &mut Window, cx: &mut Context<Self>) {
        match &page {
            Page::Song(dir) => {
                if self.open.as_ref().is_none_or(|(open, _)| open != dir) {
                    match Analysis::load(&dir.join("analysis.json")) {
                        Ok(a) => self.open = Some((dir.clone(), Box::new(a))),
                        Err(e) => {
                            self.error = Some(format!("Couldn't read {}: {e}", dir.display()));
                            self.page = Page::New;
                            cx.notify();
                            return;
                        }
                    }
                }
            }
            Page::Sheet(dir) => self.open_sheet(dir.clone(), window, cx),
            Page::Library => self.songs = library::scan(&crate::paths::library_dir()),
            _ => {}
        }
        if !matches!(page, Page::Sheet(_)) {
            self.viewer = None;
            self._viewer_events = None;
        }
        self.page = page;
        cx.notify();
    }

    fn open_sheet(&mut self, dir: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let title = self
            .songs
            .iter()
            .find(|s| s.dir == dir)
            .map_or_else(|| "Lead sheet".to_string(), |s| s.title.clone());
        let pdf = dir.join("leadsheet.pdf");
        let viewer = cx.new(|cx| {
            let mut viewer = PdfViewer::new(pdf, title.into(), cx);
            viewer.chrome = size(px(SIDEBAR), TITLE_BAR_HEIGHT);
            viewer
        });
        self._viewer_events =
            Some(
                cx.subscribe_in(&viewer, window, move |this, _, _: &Close, window, cx| {
                    this.go(Page::Song(dir.clone()), window, cx);
                }),
            );
        viewer.read(cx).focus_handle().focus(window, cx);
        self.viewer = Some(viewer);
    }

    fn pick_file(&mut self, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Transcribe".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await
                && let Some(path) = paths.into_iter().next()
            {
                let _ = this.update(cx, |this, cx| this.start(path, cx));
            }
        })
        .detach();
    }

    fn export(&self, dir: &Path, title: &str, cx: &mut Context<Self>) {
        let pdf = dir.join("leadsheet.pdf");
        let home = std::env::home_dir().unwrap_or_default();
        let downloads = home.join("Downloads");
        let start = if downloads.is_dir() { downloads } else { home };
        let chosen = cx.prompt_for_new_path(&start, Some(&format!("{title}.pdf")));
        cx.spawn(async move |_, _| {
            if let Ok(Ok(Some(path))) = chosen.await {
                let _ = std::fs::copy(&pdf, path);
            }
        })
        .detach();
    }

    // ------------------------------------------------------------ engine setup

    fn start_setup(&mut self, cx: &mut Context<Self>) {
        if self.setup.is_some() {
            return;
        }
        let (tx, rx) = async_channel::unbounded();
        pipeline::setup(tx);
        self.setup = Some(Setup {
            step: 0,
            line: String::new(),
        });
        self.setup_error = None;
        self.engine_ready = false;
        self.page = Page::New;
        self._setup_task = Some(cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                let done = matches!(event, SetupEvent::Done | SetupEvent::Failed(_));
                let _ = this.update(cx, |this, cx| {
                    match event {
                        SetupEvent::Step(n) => {
                            if let Some(s) = &mut this.setup {
                                s.step = n;
                            }
                        }
                        SetupEvent::Line(line) => {
                            if let Some(s) = &mut this.setup {
                                s.line = line;
                            }
                        }
                        SetupEvent::Done => {
                            this.setup = None;
                            this.engine_ready = pipeline::engine_ready();
                        }
                        SetupEvent::Failed(e) => {
                            this.setup = None;
                            this.setup_error = Some(e);
                        }
                    }
                    cx.notify();
                });
                if done {
                    break;
                }
            }
        }));
        cx.notify();
    }

    fn setup_page(&self, p: &Palette, cx: &mut Context<Self>) -> AnyElement {
        let body = if let Some(setup) = &self.setup {
            let steps = SETUP_STEPS
                .iter()
                .enumerate()
                .map(|(i, label)| step_row(i, setup.step, label, p));
            div()
                .flex()
                .flex_col()
                .gap_4()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .text_sm()
                        .text_color(p.ink)
                        .child(Spinner::new().small().color(p.muted))
                        .child("Setting up. This takes a few minutes, once."),
                )
                .child(div().flex().flex_col().children(steps))
                .child(
                    div()
                        .h(px(16.))
                        .text_xs()
                        .font_family(MONO)
                        .text_color(p.faint)
                        .truncate()
                        .child(setup.line.clone()),
                )
                .into_any_element()
        } else {
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap_4()
                .child(
                    div().text_sm().text_color(p.muted).line_height(px(21.)).child(format!(
                        "{}Leadsheet listens with open-source models: Demucs, madmom, Beat This!, \
                         lv-chordia and a guitar transcriber. They are downloaded once (about {} on disk) into a private Python \
                         environment in Leadsheet's own folder, and everything runs on this \
                         computer. You can remove it again in Settings.",
                        if pipeline::engine_outdated() {
                            "This version has new, more accurate models: set them up once more. \
                             Your songs are kept. "
                        } else {
                            ""
                        },
                        crate::components::size_label(crate::components::engine_disk())
                    )),
                )
                .child(
                    div()
                        .w_full()
                        .flex()
                        .flex_col()
                        .rounded(px(8.))
                        .border_1()
                        .border_color(p.border)
                        .child(settings_page::parts_list(
                            "setup-part",
                            &crate::components::ENGINE,
                            "What it downloads",
                            p,
                        ))
                        .child(div().h(px(1.)).bg(p.border))
                        .child(settings_page::parts_list(
                            "setup-system",
                            &crate::components::SYSTEM,
                            "Needed beside it, installed with Homebrew",
                            p,
                        )),
                )
                .child(
                    Button::new("setup")
                        .primary()
                        .label(if self.setup_error.is_some() { "Try again" } else { "Set up" })
                        .on_click(cx.listener(|this, _, _, cx| this.start_setup(cx))),
                )
                .into_any_element()
        };
        div()
            .flex()
            .flex_col()
            .gap_6()
            .child(page_header(
                "Set up Leadsheet",
                Some("One step before your first transcription."),
                p,
            ))
            .child(
                div()
                    .p_6()
                    .rounded(px(10.))
                    .border_1()
                    .border_color(p.border)
                    .bg(p.surface)
                    .child(body),
            )
            .children(self.setup_error.as_ref().map(|e| {
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(error_box("Setup failed", e, p))
                    .child(crash_dialog::report_button(
                        "report-setup",
                        "Engine setup failed",
                        e,
                        p,
                        cx,
                    ))
            }))
            .into_any_element()
    }

    // ----------------------------------------------------------- transcribing

    pub fn start(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.start_source(Source::File(path), cx);
    }

    fn submit_link(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let url = self.link.read(cx).value().trim().to_string();
        if url.is_empty() {
            return;
        }
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            self.error =
                Some("That doesn't look like a link. Paste one that starts with https://".into());
            cx.notify();
            return;
        }
        self.link
            .update(cx, |input, cx| input.set_value("", window, cx));
        self.start_source(Source::Link(url), cx);
    }

    pub fn start_source(&mut self, source: Source, cx: &mut Context<Self>) {
        if self.job.is_some() {
            return;
        }
        let file = source.label();
        let (tx, rx) = async_channel::unbounded();
        pipeline::run(
            source,
            self.settings.browser.clone(),
            self.settings.transcription.clone(),
            tx,
        );
        self.job = Some(Job {
            file,
            stage: 0,
            started: Instant::now(),
        });
        self.error = None;
        self.page = Page::New;
        self.viewer = None;
        self._task = Some(cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this
                    .update(cx, |this, cx| this.on_event(event, cx))
                    .is_err()
                {
                    break;
                }
            }
        }));
        // Repaint twice a second while running, for the elapsed time.
        self._ticker = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(500))
                    .await;
                let running = this
                    .update(cx, |this, cx| {
                        cx.notify();
                        this.job.is_some()
                    })
                    .unwrap_or(false);
                if !running {
                    break;
                }
            }
        }));
        cx.notify();
    }

    fn on_event(&mut self, event: Event, cx: &mut Context<Self>) {
        match event {
            Event::Stage(n) => {
                if let Some(job) = &mut self.job {
                    job.stage = n.min(STAGES.len() - 1);
                }
            }
            Event::Done(dir) => {
                self.job = None;
                self.songs = library::scan(&crate::paths::library_dir());
                if self.page == Page::New {
                    match Analysis::load(&dir.join("analysis.json")) {
                        Ok(a) => {
                            self.open = Some((dir.clone(), Box::new(a)));
                            self.page = Page::Song(dir);
                        }
                        Err(e) => self.error = Some(format!("Couldn't read the result: {e}")),
                    }
                }
            }
            Event::Failed(msg) => {
                self.job = None;
                self.error = Some(msg);
            }
        }
        cx.notify();
    }

    // ---------------------------------------------------------------- chrome

    fn title_bar(&self, p: &Palette) -> impl IntoElement {
        TitleBar::new().bg(transparent_black()).child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .w(px(SIDEBAR - TRAFFIC_LIGHTS))
                .pl_1()
                .child(logo(p, 18.))
                .child(
                    div()
                        .text_sm()
                        .font_semibold()
                        .text_color(p.ink)
                        .child("Leadsheet"),
                ),
        )
    }

    fn sidebar(&self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let nav = |id: &'static str,
                   icon: IconName,
                   label: &'static str,
                   page: Page,
                   cx: &mut Context<Self>| {
            let on = self.page == page;
            nav_row(id, p, on)
                .child(
                    Icon::new(icon)
                        .size(px(15.))
                        .text_color(if on { p.ink } else { p.muted }),
                )
                .child(label)
                .on_click(cx.listener(move |this, _, window, cx| this.go(page.clone(), window, cx)))
        };
        let job = self.job.as_ref().map(|job| {
            nav_row("recent-job", p, self.page == Page::New)
                .h(px(44.))
                .child(Spinner::new().xsmall().color(p.muted))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .min_w_0()
                        .child(div().truncate().text_color(p.ink).child(job.file.clone()))
                        .child(div().text_xs().text_color(p.faint).child(format!(
                            "Step {} of {}",
                            job.stage + 1,
                            STAGES.len()
                        ))),
                )
                .on_click(cx.listener(|this, _, window, cx| this.go(Page::New, window, cx)))
        });
        let songs: Vec<_> = self
            .songs
            .iter()
            .take(RECENT)
            .enumerate()
            .map(|(i, song)| {
                let on = matches!(&self.page, Page::Song(d) | Page::Sheet(d) if *d == song.dir);
                let dir = song.dir.clone();
                nav_row(("recent", i), p, on)
                    .h(px(44.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .min_w_0()
                            .child(div().truncate().text_color(p.ink).child(song.title.clone()))
                            .child(
                                div()
                                    .text_xs()
                                    .font_normal()
                                    .text_color(if on { p.muted } else { p.faint })
                                    .child(song.summary()),
                            ),
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.go(Page::Song(dir.clone()), window, cx)
                    }))
            })
            .collect();
        let has_recent = job.is_some() || !songs.is_empty();
        div()
            .w(px(SIDEBAR))
            .flex_none()
            .h_full()
            .flex()
            .flex_col()
            .px_2()
            .pt_2()
            .gap_px()
            .child(nav(
                "nav-new",
                IconName::Plus,
                "New transcription",
                Page::New,
                cx,
            ))
            .child(nav(
                "nav-library",
                IconName::Library,
                "Library",
                Page::Library,
                cx,
            ))
            .child(nav(
                "nav-settings",
                IconName::Settings,
                "Settings",
                Page::Settings,
                cx,
            ))
            .when(has_recent, |d| {
                d.child(
                    div()
                        .px_2()
                        .pt_6()
                        .pb_1()
                        .text_xs()
                        .font_medium()
                        .text_color(p.faint)
                        .child("Recent"),
                )
            })
            .child(
                div()
                    .id("recent")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .pb_3()
                    .flex()
                    .flex_col()
                    .gap_px()
                    .children(job)
                    .children(songs),
            )
    }

    // ------------------------------------------------------------------ pages

    fn new_page(&self, p: &Palette, cx: &mut Context<Self>) -> AnyElement {
        if let Some(job) = &self.job {
            return self.progress(job, p).into_any_element();
        }
        if !self.engine_ready {
            return self.setup_page(p, cx);
        }
        let site = Site::of(&self.link.read(cx).value());
        let file_half = div()
            .id("drop")
            // Each half is as wide as its content, with the same gap either side of the divider.
            .px(px(56.))
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap_2()
            .py_6()
            .rounded_l(px(10.))
            .drag_over::<ExternalPaths>({
                let p = *p;
                move |style, _, _, _| style.bg(p.hover)
            })
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                if let Some(path) = paths.paths().first() {
                    this.start(path.clone(), cx);
                }
            }))
            .child(
                Icon::new(IconName::Upload)
                    .size(px(22.))
                    .text_color(p.faint),
            )
            .child(
                div()
                    .text_base()
                    .font_medium()
                    .text_color(p.ink)
                    .child("Drop a file"),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(p.faint)
                    .child("MP3, WAV, FLAC, M4A, MP4, MOV"),
            )
            .child(
                div().pt_1().child(
                    Button::new("pick")
                        .primary()
                        .label("Choose file…")
                        .on_click(cx.listener(|this, _, _, cx| this.pick_file(cx))),
                ),
            );
        let field_icon = match site {
            Some(site) => site.icon(p),
            None => Icon::new(IconName::Link).size(px(14.)).text_color(p.faint),
        };
        let link_half = div()
            .px(px(56.))
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap_2()
            .py_6()
            .child(Icon::new(IconName::Link).size(px(22.)).text_color(p.faint))
            .child(
                div()
                    .text_base()
                    .font_medium()
                    .text_color(p.ink)
                    .child("Paste a link"),
            )
            .child(div().flex().gap_1p5().children(
                [Site::YouTube, Site::Instagram].map(|s| site_chip(s, site == Some(s), p)),
            ))
            .child(
                div()
                    .w(px(282.))
                    .pt_1()
                    .child(Input::new(&self.link).prefix(field_icon)),
            )
            .child(
                div().pt_1().child(
                    Button::new("link-go")
                        .primary()
                        .label("Transcribe")
                        .on_click(cx.listener(|this, _, window, cx| this.submit_link(window, cx))),
                ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(p.faint)
                    .child("Only the sound is downloaded"),
            );
        let divider = div()
            .relative()
            .w(px(1.))
            .my_6()
            .bg(p.border)
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .absolute()
                    .flex_none()
                    .whitespace_nowrap()
                    .w(px(28.))
                    .flex()
                    .justify_center()
                    .py_0p5()
                    .rounded_full()
                    .border_1()
                    .border_color(p.border)
                    .bg(p.surface)
                    .text_xs()
                    .text_color(p.faint)
                    .child("or"),
            );
        div()
            .flex()
            .flex_col()
            .gap_6()
            .child(page_header(
                "New transcription",
                Some("Get the key, tempo, chords with voicings and the strumming pattern of a recording."),
                p,
            ))
            .child(
                div()
                    .flex()
                    .justify_center()
                    .min_h(px(280.))
                    .rounded(px(10.))
                    .border_1()
                    .border_color(p.border)
                    .bg(p.surface)
                    .child(file_half)
                    .child(divider)
                    .child(link_half),
            )
            .children(self.error.as_ref().map(|e| {
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(error_box("Transcription failed", e, p))
                    .child(crash_dialog::report_button(
                        "report-song",
                        "Transcription failed",
                        e,
                        p,
                        cx,
                    ))
            }))
            .into_any_element()
    }

    fn progress(&self, job: &Job, p: &Palette) -> impl IntoElement {
        let progress = (job.stage as f32 + 0.5) / STAGES.len() as f32;
        let secs = job.started.elapsed().as_secs();
        let steps = STAGES
            .iter()
            .enumerate()
            .map(|(i, label)| step_row(i, job.stage, label, p));
        div()
            .flex()
            .flex_col()
            .gap_6()
            .child(page_header("Transcribing", Some(&job.file), p))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_5()
                    .p_6()
                    .rounded(px(10.))
                    .border_1()
                    .border_color(p.border)
                    .bg(p.surface)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_sm()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .text_color(p.ink)
                                    .child(Spinner::new().small().color(p.muted))
                                    .child(format!("Step {} of {}", job.stage + 1, STAGES.len())),
                            )
                            .child(div().text_color(p.faint).child(format!(
                                "{}:{:02}",
                                secs / 60,
                                secs % 60
                            ))),
                    )
                    .child(
                        div().h(px(3.)).w_full().rounded_full().bg(p.hover).child(
                            div()
                                .h_full()
                                .rounded_full()
                                .bg(p.accent)
                                .w(relative(progress)),
                        ),
                    )
                    .child(div().flex().flex_col().children(steps)),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(p.faint)
                    .child("Usually one to two minutes. Everything runs on this computer."),
            )
    }

    fn song_page(
        &self,
        dir: &Path,
        a: &Analysis,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let bars = a.bars();
        let (common, once): (Vec<_>, Vec<_>) = a.vocab.iter().partition(|c| c.count > 1);
        let dot = || div().text_color(p.faint).child("·");
        let meta = div()
            .flex()
            .flex_wrap()
            .gap_2()
            .text_color(p.muted)
            .child(a.meta.key.clone())
            .child(dot())
            .child(format!("{:.0} BPM", a.meta.bpm))
            .when_some(a.meta.close_tempo(), |d, t| {
                d.child(div().text_color(p.faint).child(format!("or {t:.0}")))
            })
            .child(dot())
            .child(a.meta.meter_label())
            .child(dot())
            .child(format!("{} bars", bars.len()));
        let header = div()
            .flex()
            .items_start()
            .justify_between()
            .gap_6()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(26.))
                            .font_semibold()
                            .text_color(p.ink)
                            .child(a.meta.title.clone()),
                    )
                    .children(
                        a.meta
                            .artist
                            .clone()
                            .filter(|artist| !artist.is_empty())
                            .map(|artist| div().text_color(p.ink).child(artist)),
                    )
                    .child(meta),
            )
            .child(
                div()
                    .flex()
                    .flex_none()
                    .gap_2()
                    .pt_1()
                    .child(
                        Button::new("export")
                            .outline()
                            .label("Export PDF")
                            .on_click({
                                let (dir, title) = (dir.to_path_buf(), a.meta.title.clone());
                                cx.listener(move |this, _, _, cx| this.export(&dir, &title, cx))
                            }),
                    )
                    .child(Button::new("view").primary().label("View sheet").on_click({
                        let dir = dir.to_path_buf();
                        cx.listener(move |this, _, window, cx| {
                            this.go(Page::Sheet(dir.clone()), window, cx)
                        })
                    })),
            );

        // chords
        let chord = |c: &crate::model::ChordShape| {
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap_1p5()
                .w(px(112.))
                .child(
                    div()
                        .flex()
                        .items_baseline()
                        .gap_1p5()
                        .child(
                            div()
                                .text_base()
                                .font_semibold()
                                .text_color(p.ink)
                                .child(c.chord.clone()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(p.faint)
                                .child(format!("×{}", c.count)),
                        ),
                )
                .child(chord_diagram(&c.shape, p))
                .child(
                    div()
                        .text_xs()
                        .font_family(MONO)
                        .text_color(p.muted)
                        .child(fingering(&c.shape)),
                )
        };
        let chords = div()
            .flex()
            .flex_wrap()
            .gap_x_4()
            .gap_y_6()
            .children(common.iter().map(|c| chord(c)));
        let heard_once = (!once.is_empty()).then(|| {
            div()
                .flex()
                .flex_wrap()
                .items_baseline()
                .gap_x_5()
                .gap_y_1()
                .text_sm()
                .child(div().text_xs().text_color(p.faint).child("Heard once"))
                .children(once.iter().map(|c| {
                    div()
                        .flex()
                        .items_baseline()
                        .gap_2()
                        .child(
                            div()
                                .font_medium()
                                .text_color(p.muted)
                                .child(c.chord.clone()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_family(MONO)
                                .text_color(p.faint)
                                .child(fingering(&c.shape)),
                        )
                }))
        });

        // right hand
        let pattern =
            a.pattern.as_ref().map(|pat| {
                let sub = pat.subdiv.max(1);
                let beats = pat.treble.len() / sub;
                let row = |hits: &[bool], color: Hsla| {
                    div().flex().flex_1().gap_3().children((0..beats).map(|b| {
                        div().flex().flex_1().gap_1().children((0..sub).map(|k| {
                            let hit = hits.get(b * sub + k).copied().unwrap_or(false);
                            div().flex_1().h(px(16.)).rounded(px(3.)).bg(if hit {
                                color
                            } else {
                                p.hover
                            })
                        }))
                    }))
                };
                let label = |t: &'static str| {
                    div()
                        .w(px(64.))
                        .flex_none()
                        .text_xs()
                        .text_color(p.muted)
                        .child(t)
                };
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(div().flex().child(label("")).child(
                        div().flex().flex_1().gap_3().children((0..beats).map(|b| {
                            div()
                                .flex_1()
                                .text_xs()
                                .text_color(p.faint)
                                .child(format!("{}", b + 1))
                        })),
                    ))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .child(label("Fingers"))
                            .child(row(&pat.treble, p.ink)),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .child(label("Thumb"))
                            .child(row(&pat.bass, p.faint)),
                    )
            });

        // progression
        let barline = p.ink.opacity(0.35);
        let chart = div()
            .flex()
            .flex_col()
            .border_t_1()
            .border_color(p.border)
            .children(bars.chunks(BARS_PER_LINE).enumerate().map(|(line, row)| {
                let last_line = (line + 1) * BARS_PER_LINE >= bars.len();
                div().flex().border_b_1().border_color(p.border).children(
                    row.iter().enumerate().map(|(i, bar)| {
                        let end = last_line && i + 1 == row.len();
                        div()
                            .relative()
                            .flex()
                            .flex_1()
                            .max_w(relative(1.0 / BARS_PER_LINE as f32))
                            .h(px(52.))
                            .items_end()
                            .pb_2()
                            .pl_3()
                            .border_l_1()
                            .border_color(barline)
                            .when(end, |d| d.border_r_2())
                            .child(
                                div()
                                    .absolute()
                                    .top(px(4.))
                                    .left(px(6.))
                                    .text_size(px(10.))
                                    .text_color(p.faint)
                                    .child(format!("{}", bar.number)),
                            )
                            .child(if bar.chords.is_empty() {
                                div().text_base().text_color(p.faint).child("%")
                            } else {
                                div().flex().gap_4().children(bar.chords.iter().map(
                                    |(_, name, unsure)| {
                                        div()
                                            .text_base()
                                            .font_semibold()
                                            .text_color(if *unsure { p.faint } else { p.ink })
                                            .child(name.clone())
                                    },
                                ))
                            })
                    }),
                )
            }));

        let view = if a.tab.is_some() {
            self.song_view
        } else {
            SongView::Chords
        };
        let toggle = a.tab.is_some().then(|| {
            div().mb_8().child(self.segmented(
                "song-view",
                vec![
                    ("Chords and voicings", SongView::Chords),
                    ("Tablature", SongView::Tab),
                ],
                &view,
                |this, v| this.song_view = v,
                p,
                cx,
            ))
        });
        let page = div()
            .flex()
            .flex_col()
            .child(header)
            .child(div().h(px(1.)).bg(p.border).mt_6().mb_8())
            .children(toggle);
        if view == SongView::Tab {
            return page
                .child(label(
                    "Tablature",
                    Some("Every note on its string and fret, with the chords above"),
                    p,
                ))
                .child(match &a.tab_data {
                    Some(t) => engraved_tab(t, p).into_any_element(),
                    None => tab_view(a.tab.as_deref().unwrap_or_default(), p).into_any_element(),
                })
                .into_any_element();
        }
        page.child(label("Chords", Some("Low E string on the left"), p))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_6()
                    .mt_4()
                    .child(chords)
                    .children(heard_once),
            )
            .children(pattern.map(|pat| {
                div()
                    .flex()
                    .flex_col()
                    .mt_10()
                    .child(label(
                        "Strumming pattern",
                        Some(if a.meta.subdivision() == 3 {
                            "The most common bar, in eighths"
                        } else {
                            "The most common bar, in sixteenths"
                        }),
                        p,
                    ))
                    .child(div().mt_4().child(pat))
            }))
            .child(
                div()
                    .mt_10()
                    .child(label("Progression", Some("% repeats the previous bar"), p)),
            )
            .child(div().mt_3().child(chart))
            .into_any_element()
    }

    fn library_page(&self, p: &Palette, cx: &mut Context<Self>) -> AnyElement {
        let dir = crate::paths::library_dir();
        let count = self.songs.len();
        let subtitle = match count {
            0 => "Nothing yet".to_string(),
            1 => "1 song".to_string(),
            n => format!("{n} songs, newest first"),
        };
        let cell = |w: f32| div().w(px(w)).flex_none();
        let head = div()
            .flex()
            .px_3()
            .pb_2()
            .text_xs()
            .text_color(p.faint)
            .border_b_1()
            .border_color(p.border)
            .child(div().flex_1().child("Title"))
            .child(cell(120.).child("Key"))
            .child(cell(80.).child("Tempo"))
            .child(cell(60.).child("Meter"))
            .child(cell(60.).child("Bars"))
            .child(cell(100.).text_right().child("Added"));
        let rows: Vec<_> = self
            .songs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let dir = s.dir.clone();
                let hover = p.hover;
                div()
                    .id(("song", i))
                    .flex()
                    .items_center()
                    .h(px(44.))
                    .px_3()
                    .text_sm()
                    .text_color(p.muted)
                    .border_b_1()
                    .border_color(p.border)
                    .cursor_pointer()
                    .hover(move |d| d.bg(hover))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .font_medium()
                            .text_color(p.ink)
                            .child(s.title.clone()),
                    )
                    .child(cell(120.).child(s.key.clone()))
                    .child(cell(80.).child(format!("{:.0} BPM", s.bpm)))
                    .child(cell(60.).child(s.meter.clone()))
                    .child(cell(60.).child(format!("{}", s.bars)))
                    .child(cell(100.).text_right().child(library::ago(s.added)))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.go(Page::Song(dir.clone()), window, cx)
                    }))
            })
            .collect();
        let body = if count == 0 {
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap_3()
                .text_sm()
                .text_color(p.muted)
                .child("Songs you transcribe are kept here.")
                .child(
                    Button::new("lib-new")
                        .primary()
                        .label("New transcription")
                        .on_click(
                            cx.listener(|this, _, window, cx| this.go(Page::New, window, cx)),
                        ),
                )
        } else {
            div().flex().flex_col().child(head).children(rows)
        };
        let shown = dir.clone();
        div()
            .flex()
            .flex_col()
            .gap_6()
            .child(page_header("Library", Some(&subtitle), p))
            .child(body)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .text_color(p.faint)
                    .child(format!("Stored in {}", dir.display()))
                    .child(
                        Button::new("lib-folder")
                            .ghost()
                            .xsmall()
                            .label("Show")
                            .on_click(move |_, _, cx| cx.open_with_system(&shown)),
                    ),
            )
            .into_any_element()
    }

    fn browser_choice(&self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let options: [(&'static str, Option<&'static str>); 5] = [
            ("Off", None),
            ("Safari", Some("safari")),
            ("Chrome", Some("chrome")),
            ("Brave", Some("brave")),
            ("Firefox", Some("firefox")),
        ];
        let current = self.settings.browser.clone();
        div()
            .flex()
            .gap_0p5()
            .p_0p5()
            .rounded(px(7.))
            .bg(p.sunken)
            .children(options.into_iter().map(|(label, value)| {
                let on = current.as_deref() == value;
                let ink = p.ink;
                div()
                    .id(label)
                    .flex()
                    .items_center()
                    .h(px(26.))
                    .px_2p5()
                    .rounded(px(5.))
                    .text_sm()
                    .cursor_pointer()
                    .map(|d| {
                        if on {
                            d.bg(p.chip).text_color(p.ink).font_medium().shadow_xs()
                        } else {
                            d.text_color(p.muted).hover(move |d| d.text_color(ink))
                        }
                    })
                    .child(label)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.settings.browser = value.map(str::to_string);
                        this.settings.save();
                        cx.notify();
                    }))
            }))
    }
}

// ---------------------------------------------------------------- pieces

impl AppView {
    /// A row of choices, one of them on.
    fn segmented<T: PartialEq + Clone + 'static>(
        &self,
        id: &'static str,
        options: Vec<(&'static str, T)>,
        current: &T,
        pick: fn(&mut AppView, T),
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> Div {
        div()
            .flex()
            .flex_none()
            .gap_0p5()
            .p_0p5()
            .rounded(px(7.))
            .bg(p.sunken)
            .children(options.into_iter().enumerate().map(|(i, (label, value))| {
                let on = *current == value;
                let ink = p.ink;
                div()
                    .id((id, i))
                    .flex()
                    .items_center()
                    .h(px(26.))
                    .px_2p5()
                    .rounded(px(5.))
                    .text_sm()
                    .cursor_pointer()
                    .map(|d| {
                        if on {
                            d.bg(p.chip).text_color(p.ink).font_medium().shadow_xs()
                        } else {
                            d.text_color(p.muted).hover(move |d| d.text_color(ink))
                        }
                    })
                    .child(label)
                    .on_click(cx.listener(move |this, _, window, cx| {
                        pick(this, value.clone());
                        this.settings.save();
                        // cheap, and the one choice that needs the window
                        this.apply_appearance(window, cx);
                    }))
            }))
    }
}

/// Plain-text tab, in blocks of six lines, scrolling sideways when wide.
fn tab_view(text: &str, p: &Palette) -> impl IntoElement {
    let blocks = rewrap_tab(text, 3);
    div().id("tab").mt_4().overflow_x_scroll().child(
        div()
            .flex()
            .flex_col()
            .gap_5()
            .font_family(MONO)
            .text_size(px(12.))
            .line_height(px(16.))
            .text_color(p.ink)
            .children(blocks.into_iter().map(|lines| {
                div().flex().flex_col().children(
                    lines
                        .into_iter()
                        .map(|l| div().whitespace_nowrap().child(l)),
                )
            })),
    )
}

/// The tab engraved like printed music: systems of a few bars, each a staff
/// of six lines with a TAB clef, bar lines and bar numbers, the chord names
/// above where they start, and every fret number sitting on its string.
fn engraved_tab(t: &crate::model::TabData, p: &Palette) -> impl IntoElement {
    const GAP: f32 = 14.; // between strings
    const TOP: f32 = 8.; // above the first string, so numbers on it fit
    let staff_h = TOP * 2. + GAP * 5.;
    let cols = t.columns();
    let per_line = (48 / cols as usize).clamp(1, 4);
    let line = p.faint.opacity(0.55);
    let bar_line = p.muted.opacity(0.8);
    let (bg, ink, muted, faint, accent) = (p.bg, p.ink, p.muted, p.faint, p.accent);
    let names = ["e", "B", "G", "D", "A", "E"];
    let first_bar = t.first_bar;
    let systems = t.bars.chunks(per_line).enumerate().map(move |(sys, bars)| {
        let first = sys * per_line;
        let clef = div()
            .flex_none()
            .w(px(30.))
            .h(px(staff_h))
            .relative()
            .border_l_2()
            .border_color(bar_line)
            .children((0..6).map(move |i| {
                div()
                    .absolute()
                    .left_0()
                    .right_0()
                    .top(px(TOP + GAP * i as f32))
                    .h(px(1.))
                    .bg(line)
            }))
            .child(
                div()
                    .absolute()
                    .top(px(TOP + 6.))
                    .left_0()
                    .right_0()
                    .flex()
                    .flex_col()
                    .items_center()
                    .bg(bg)
                    .mx(px(6.))
                    .text_size(px(15.))
                    .line_height(px(18.))
                    .font_weight(FontWeight::BOLD)
                    .text_color(ink)
                    .child("T")
                    .child("A")
                    .child("B"),
            );
        let bar_views = bars.iter().enumerate().map(move |(i, bar)| {
            let number = first_bar + (first + i) as i32;
            let mut columns: Vec<Vec<(u8, u32)>> = vec![Vec::new(); cols as usize];
            for &(c, string, fret, _) in &bar.notes {
                if let Some(col) = columns.get_mut(c as usize) {
                    col.push((string, fret));
                }
            }
            let mut chord_cols: Vec<Option<String>> = vec![None; cols as usize];
            for (c, name) in &bar.chords {
                if let Some(slot) = chord_cols.get_mut(*c as usize) {
                    *slot = Some(name.clone());
                }
            }
            let chords = div().h(px(20.)).pl(px(10.)).pr(px(4.)).flex().children(
                chord_cols.into_iter().map(move |name| {
                    div().flex_1().min_w_0().relative().children(name.map(|n| {
                        div()
                            .absolute()
                            .left_0()
                            .bottom(px(2.))
                            .whitespace_nowrap()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(accent)
                            .child(n)
                    }))
                }),
            );
            let staff = div()
                .h(px(staff_h))
                .relative()
                .border_r_1()
                .border_color(bar_line)
                .children((0..6).map(move |s| {
                    div()
                        .absolute()
                        .left_0()
                        .right_0()
                        .top(px(TOP + GAP * s as f32))
                        .h(px(1.))
                        .bg(line)
                }))
                .child(
                    div()
                        .absolute()
                        .inset_0()
                        .pl(px(10.))
                        .pr(px(4.))
                        .flex()
                        .children(columns.into_iter().map(move |notes| {
                            div()
                                .flex_1()
                                .min_w_0()
                                .relative()
                                .children(notes.into_iter().map(move |(string, fret)| {
                                    let row = 5 - string.min(5) as usize;
                                    div()
                                        .absolute()
                                        .left(px(-12.))
                                        .right(px(-12.))
                                        .top(px(TOP + GAP * row as f32 - 7.))
                                        .h(px(14.))
                                        .flex()
                                        .justify_center()
                                        .child(
                                            div()
                                                .px(px(1.5))
                                                .bg(bg)
                                                .font_family(MONO)
                                                .text_size(px(12.))
                                                .line_height(px(14.))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(ink)
                                                .child(fret.to_string()),
                                        )
                                }))
                        })),
                );
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(
                    div()
                        .h(px(14.))
                        .pl(px(2.))
                        .text_size(px(10.))
                        .text_color(faint)
                        .child(number.to_string()),
                )
                .child(chords)
                .child(staff)
        });
        // a short system keeps the full bar width
        let empty = per_line - bars.len();
        div()
            .flex()
            .items_end()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(div().h(px(34.)).w(px(30.)))
                    .child(clef),
            )
            .children(bar_views)
            .children((0..empty).map(|_| div().flex_1()))
    });
    let tuning = div()
        .flex()
        .gap_3()
        .text_xs()
        .text_color(muted)
        .child(format!(
            "Standard tuning, {}",
            names.iter().rev().cloned().collect::<Vec<_>>().join(" ")
        ))
        .child(div().text_color(faint).child("·"))
        .child("Numbers are frets; lines are strings, high E on top");
    div()
        .mt_4()
        .flex()
        .flex_col()
        .gap_8()
        .child(tuning)
        .children(systems)
}

/// The tab text in systems of `per_line` bars, so a line fits the page: each
/// system is six lines ("e|bar|bar|...|"), split at the bar lines and regrouped.
fn rewrap_tab(text: &str, per_line: usize) -> Vec<Vec<String>> {
    let mut strings: Vec<(String, Vec<String>)> = Vec::new();
    for block in text.split("\n\n") {
        let lines: Vec<&str> = block.lines().filter(|l| l.contains('|')).collect();
        if lines.len() != 6 {
            continue;
        }
        for (k, line) in lines.iter().enumerate() {
            let mut parts = line.split('|');
            let name = parts.next().unwrap_or("").to_string();
            let bars: Vec<String> = parts
                .filter(|b| !b.is_empty())
                .map(str::to_string)
                .collect();
            if strings.len() < 6 {
                strings.push((name, Vec::new()));
            }
            strings[k].1.extend(bars);
        }
    }
    if strings.len() != 6 {
        // not the layout this expects: show it as it is
        return text
            .split("\n\n")
            .map(|b| b.lines().map(str::to_string).collect())
            .filter(|b: &Vec<String>| !b.is_empty())
            .collect();
    }
    let n = strings[0].1.len();
    (0..n)
        .step_by(per_line.max(1))
        .map(|a| {
            strings
                .iter()
                .map(|(name, bars)| {
                    let end = (a + per_line).min(bars.len());
                    format!("{name}|{}|", bars[a.min(end)..end].join("|"))
                })
                .collect()
        })
        .collect()
}

/// The brand mark: the app icon in miniature.
pub fn logo(p: &Palette, size: f32) -> impl IntoElement {
    div()
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .size(px(size))
        .rounded(px(size * 0.28))
        .bg(p.accent)
        .child(
            Icon::new(IconName::AudioLines)
                .size(px(size * 0.66))
                .text_color(p.on_accent),
        )
}

fn step_row(i: usize, current: usize, label: &'static str, p: &Palette) -> impl IntoElement {
    let (done, now) = (i < current, i == current);
    let mark = div()
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .size(px(16.))
        .map(|d| {
            if done {
                d.child(Icon::new(IconName::Check).size(px(14.)).text_color(p.muted))
            } else if now {
                d.child(div().size(px(7.)).rounded_full().bg(p.accent))
            } else {
                d.child(
                    div()
                        .size(px(7.))
                        .rounded_full()
                        .border_1()
                        .border_color(p.faint),
                )
            }
        });
    div()
        .flex()
        .items_center()
        .gap_3()
        .h(px(30.))
        .child(mark)
        .child(
            div()
                .text_sm()
                .text_color(if now {
                    p.ink
                } else if done {
                    p.muted
                } else {
                    p.faint
                })
                .when(now, |d| d.font_medium())
                .child(label),
        )
}

fn error_box(title: &'static str, message: &str, p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .p_4()
        .rounded(px(8.))
        .border_1()
        .border_color(p.danger.opacity(0.35))
        .child(
            div()
                .text_sm()
                .font_medium()
                .text_color(p.danger)
                .child(title),
        )
        .child(
            div()
                .font_family(MONO)
                .text_xs()
                .text_color(p.muted)
                .child(message.to_string()),
        )
}

pub(super) fn nav_row(id: impl Into<ElementId>, p: &Palette, on: bool) -> Stateful<Div> {
    let hover = p.hover;
    div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .gap_2p5()
        .h(px(30.))
        .px_2()
        .rounded(px(6.))
        .text_sm()
        .cursor_pointer()
        .map(|d| {
            if on {
                d.bg(p.selected).text_color(p.ink).font_medium()
            } else {
                d.text_color(p.muted).hover(move |d| d.bg(hover))
            }
        })
}

fn page_header(title: &str, subtitle: Option<&str>, p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_size(px(26.))
                .font_semibold()
                .text_color(p.ink)
                .child(title.to_string()),
        )
        .children(subtitle.map(|s| div().text_color(p.muted).child(s.to_string())))
}

fn label(title: &'static str, hint: Option<&'static str>, p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .items_baseline()
        .gap_2()
        .child(
            div()
                .text_sm()
                .font_semibold()
                .text_color(p.ink)
                .child(title),
        )
        .children(hint.map(|h| div().text_xs().text_color(p.faint).child(h)))
}

fn group(title: &'static str, rows: Vec<AnyElement>, p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_2()
        .when(!title.is_empty(), |d| {
            d.child(
                div()
                    .text_sm()
                    .font_semibold()
                    .text_color(p.ink)
                    .child(title),
            )
        })
        .child(
            div()
                .flex()
                .flex_col()
                .rounded(px(10.))
                .border_1()
                .border_color(p.border)
                .bg(p.surface)
                .children(rows.into_iter().enumerate().map(|(i, row)| {
                    div()
                        .when(i > 0, |d| d.border_t_1().border_color(p.border))
                        .child(row)
                })),
        )
}

fn setting_row(
    title: &str,
    description: &str,
    control: impl IntoElement,
    p: &Palette,
) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_6()
        .px_4()
        .py_3()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_0p5()
                .min_w_0()
                .child(
                    div()
                        .text_sm()
                        .font_medium()
                        .text_color(p.ink)
                        .child(title.to_string()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(p.muted)
                        .child(description.to_string()),
                ),
        )
        .child(div().flex_none().child(control))
}

fn scroll_page(id: &'static str, content: AnyElement) -> AnyElement {
    div()
        .id(id)
        .size_full()
        .overflow_y_scroll()
        .child(
            div()
                .w_full()
                .max_w(px(900.))
                .mx_auto()
                .px_10()
                .pt_8()
                .pb_16()
                .child(content),
        )
        .into_any_element()
}

impl Render for AppView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = Palette::current(cx);
        let main: AnyElement = match self.page.clone() {
            Page::New => scroll_page("page-new", self.new_page(&p, cx)),
            Page::Library => scroll_page("page-library", self.library_page(&p, cx)),
            Page::Settings => div()
                .flex()
                .size_full()
                .child(self.settings_nav(&p, cx))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .child(scroll_page("page-settings", self.settings_page(&p, cx))),
                )
                .into_any_element(),
            Page::Song(dir) => match &self.open {
                Some((open, a)) if *open == dir => {
                    let a = a.clone();
                    scroll_page("page-song", self.song_page(&dir, &a, &p, cx))
                }
                _ => div().into_any_element(),
            },
            Page::Sheet(_) => self
                .viewer
                .clone()
                .map_or_else(|| div().into_any_element(), |v| v.into_any_element()),
        };
        div()
            .size_full()
            .relative()
            .bg(p.bg)
            .text_color(p.ink)
            .on_action(cx.listener(|this, _: &crate::menu::OpenSettings, _, cx| {
                this.page = Page::Settings;
                cx.notify();
            }))
            .on_action(
                cx.listener(|this, _: &crate::menu::CheckForUpdates, window, cx| {
                    this.check_for_updates(true, window, cx);
                }),
            )
            .on_action(|_: &crate::menu::Minimize, window, _| window.minimize_window())
            .on_action(|_: &crate::menu::Zoom, window, _| window.zoom_window())
            .on_action(|_: &crate::menu::CloseWindow, window, _| window.remove_window())
            // The sidebar's color reaches up under the title bar, as in Pistachio.
            .child(
                div()
                    .absolute()
                    .top_0()
                    .left_0()
                    .bottom_0()
                    .w(px(SIDEBAR))
                    .bg(p.sidebar)
                    .border_r_1()
                    .border_color(p.border),
            )
            .child(
                div()
                    .size_full()
                    .flex()
                    .flex_col()
                    .child(self.title_bar(&p))
                    .child(
                        div()
                            .flex()
                            .flex_1()
                            .min_h_0()
                            .child(self.sidebar(&p, cx))
                            .child(div().flex_1().min_w_0().h_full().child(main)),
                    ),
            )
    }
}

/// The sites a pasted link can come from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Site {
    YouTube,
    Instagram,
}

impl Site {
    fn of(url: &str) -> Option<Site> {
        let url = url.to_ascii_lowercase();
        if url.contains("youtube.com") || url.contains("youtu.be") {
            Some(Site::YouTube)
        } else if url.contains("instagram.com") {
            Some(Site::Instagram)
        } else {
            None
        }
    }

    fn name(self) -> &'static str {
        match self {
            Site::YouTube => "YouTube",
            Site::Instagram => "Instagram",
        }
    }

    fn color(self) -> Hsla {
        match self {
            Site::YouTube => rgb(0xE5484D).into(),
            Site::Instagram => rgb(0xD6366F).into(),
        }
    }

    fn icon(self, _p: &Palette) -> Icon {
        let path = match self {
            Site::YouTube => "icons/youtube.svg",
            Site::Instagram => "icons/instagram.svg",
        };
        Icon::empty()
            .path(path)
            .size(px(14.))
            .text_color(self.color())
    }
}

fn site_chip(site: Site, on: bool, p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap_1p5()
        .px_2p5()
        .py_0p5()
        .rounded_full()
        .border_1()
        .text_xs()
        .map(|d| {
            if on {
                d.border_color(p.accent).text_color(p.ink)
            } else {
                d.border_color(p.border).text_color(p.muted)
            }
        })
        .child(if on {
            site.icon(p)
        } else {
            site.icon(p).text_color(p.muted)
        })
        .child(site.name())
}
