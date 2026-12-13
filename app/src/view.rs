//! The one window: drop a song → progress → lead sheet.

use std::path::PathBuf;
use std::time::Instant;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::{ActiveTheme as _, Icon, Sizable as _, StyledExt as _, TitleBar};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::diagram::{chord_diagram, fingering};
use crate::model::Analysis;
use crate::palette::{self, Palette};
use crate::pipeline::{self, Event, STAGES};

const FORMATS: [&str; 6] = ["MP3", "WAV", "FLAC", "M4A", "MP4", "MOV"];
const BARS_PER_LINE: usize = 4;

enum State {
    Empty { error: Option<String> },
    Running { file: String, stage: usize, started: Instant },
    Done { analysis: Box<Analysis>, dir: PathBuf },
}

pub struct AppView {
    state: State,
    _task: Option<Task<()>>,
    _ticker: Option<Task<()>>,
}

impl AppView {
    pub fn new() -> Self {
        Self { state: State::Empty { error: None }, _task: None, _ticker: None }
    }

    fn pick_file(&mut self, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Transcribe".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = paths.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = this.update(cx, |this, cx| this.start(path, cx));
                }
            }
        })
        .detach();
    }

    pub fn start(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if matches!(self.state, State::Running { .. }) {
            return;
        }
        let file = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let (tx, rx) = async_channel::unbounded();
        pipeline::run(path, tx);
        self.state = State::Running { file, stage: 0, started: Instant::now() };
        self._task = Some(cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this.update(cx, |this, cx| this.on_event(event, cx)).is_err() {
                    break;
                }
            }
        }));
        // Repaint twice a second while running, for the elapsed-time label.
        self._ticker = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(std::time::Duration::from_millis(500)).await;
                let running = this
                    .update(cx, |this, cx| {
                        cx.notify();
                        matches!(this.state, State::Running { .. })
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
                if let State::Running { stage, .. } = &mut self.state {
                    *stage = n.min(STAGES.len() - 1);
                }
            }
            Event::Done(dir) => {
                self.state = match Analysis::load(&dir.join("analysis.json")) {
                    Ok(analysis) => State::Done { analysis: Box::new(analysis), dir },
                    Err(e) => State::Empty { error: Some(format!("Couldn't read the result: {e}")) },
                };
            }
            Event::Failed(msg) => self.state = State::Empty { error: Some(msg) },
        }
        cx.notify();
    }

    fn toggle_theme(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let dark = cx.theme().mode.is_dark();
        palette::apply(!dark, window, cx);
        cx.notify();
    }

    // ------------------------------------------------------------------ header

    fn header(&self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let dark = cx.theme().mode.is_dark();
        TitleBar::new().child(
            div()
                .flex()
                .flex_1()
                .items_center()
                .justify_between()
                .pr_2()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_center()
                                .size(px(20.))
                                .rounded(px(6.))
                                .bg(p.accent)
                                .child(Icon::new(IconName::AudioLines).size(px(13.)).text_color(p.on_accent)),
                        )
                        .child(div().text_sm().font_semibold().text_color(p.ink).child("Leadsheet")),
                )
                .child(
                    Button::new("theme")
                        .ghost()
                        .small()
                        .icon(if dark { IconName::Sun } else { IconName::Moon })
                        .tooltip(if dark { "Light mode" } else { "Dark mode" })
                        .on_click(cx.listener(|this, _, window, cx| this.toggle_theme(window, cx))),
                ),
        )
    }

    // ------------------------------------------------------------------- empty

    fn empty(&self, error: Option<&String>, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let drop_zone = div()
            .id("drop")
            .flex()
            .flex_col()
            .items_center()
            .gap_5()
            .px_10()
            .py_12()
            .rounded(px(20.))
            .border_2()
            .border_dashed()
            .border_color(p.border)
            .bg(p.surface)
            .shadow(p.card_shadow())
            .drag_over::<ExternalPaths>({
                let p = *p;
                move |style, _, _, _| style.border_color(p.accent).bg(p.accent_soft)
            })
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                if let Some(path) = paths.paths().first() {
                    this.start(path.clone(), cx);
                }
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .size(px(72.))
                    .rounded(px(20.))
                    .bg(p.accent_soft)
                    .child(Icon::new(IconName::AudioLines).size(px(34.)).text_color(p.accent)),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_size(px(26.))
                            .font_bold()
                            .text_color(p.ink)
                            .child("Turn a recording into a lead sheet"),
                    )
                    .child(
                        div()
                            .max_w(px(460.))
                            .text_center()
                            .text_color(p.muted)
                            .line_height(px(22.))
                            .child(
                                "Drop a song here. You get its key, tempo, chords with \
                                 voicings and the strumming pattern, ready to play.",
                            ),
                    ),
            )
            .child(
                Button::new("pick")
                    .primary()
                    .large()
                    .icon(IconName::FolderOpen)
                    .label("Choose a file")
                    .on_click(cx.listener(|this, _, _, cx| this.pick_file(cx))),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1p5()
                    .text_xs()
                    .text_color(p.faint)
                    .child("Audio or video, only the sound is used:")
                    .children(FORMATS.iter().map(|f| {
                        div()
                            .px_1p5()
                            .py_0p5()
                            .rounded(px(4.))
                            .bg(p.surface_alt)
                            .text_color(p.muted)
                            .font_family("monospace")
                            .child(*f)
                    })),
            );

        div()
            .flex()
            .flex_col()
            .gap_4()
            .pt(px(48.))
            .child(drop_zone)
            .children(error.map(|e| {
                div()
                    .flex()
                    .gap_3()
                    .p_4()
                    .rounded(px(12.))
                    .bg(p.danger.opacity(0.08))
                    .border_1()
                    .border_color(p.danger.opacity(0.35))
                    .child(Icon::new(IconName::CircleAlert).size_4().text_color(p.danger))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .min_w_0()
                            .child(div().text_sm().font_semibold().text_color(p.danger).child(
                                "Transcription failed",
                            ))
                            .child(
                                div()
                                    .font_family("monospace")
                                    .text_xs()
                                    .text_color(p.muted)
                                    .child(e.clone()),
                            ),
                    )
            }))
    }

    // ----------------------------------------------------------------- running

    fn running(&self, file: &str, stage: usize, started: Instant, p: &Palette) -> impl IntoElement {
        let progress = (stage as f32 + 0.5) / STAGES.len() as f32;
        let secs = started.elapsed().as_secs();
        div().pt(px(48.)).child(
            div()
                .flex()
                .flex_col()
                .gap_6()
                .p_8()
                .rounded(px(20.))
                .border_1()
                .border_color(p.border)
                .bg(p.surface)
                .shadow(p.card_shadow())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_4()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_center()
                                .size(px(48.))
                                .rounded(px(14.))
                                .bg(p.accent_soft)
                                .child(Spinner::new().color(p.accent)),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .min_w_0()
                                .child(div().text_xs().text_color(p.muted).child(format!(
                                    "Listening… {}:{:02}",
                                    secs / 60,
                                    secs % 60
                                )))
                                .child(div().text_lg().font_semibold().text_color(p.ink).child(file.to_string())),
                        ),
                )
                .child(
                    div()
                        .h(px(6.))
                        .w_full()
                        .rounded_full()
                        .bg(p.surface_alt)
                        .child(div().h_full().rounded_full().bg(p.accent).w(relative(progress))),
                )
                .child(div().flex().flex_col().gap_1().children(STAGES.iter().enumerate().map(
                    |(i, label)| {
                        let done = i < stage;
                        let current = i == stage;
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .px_3()
                            .py_2()
                            .rounded(px(10.))
                            .when(current, |d| d.bg(p.surface_alt))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(22.))
                                    .rounded_full()
                                    .text_xs()
                                    .font_semibold()
                                    .map(|d| {
                                        if done {
                                            d.bg(p.success.opacity(0.15)).child(
                                                Icon::new(IconName::Check).size(px(13.)).text_color(p.success),
                                            )
                                        } else if current {
                                            d.bg(p.accent).text_color(p.on_accent).child(format!("{}", i + 1))
                                        } else {
                                            d.border_1().border_color(p.border).text_color(p.faint).child(
                                                format!("{}", i + 1),
                                            )
                                        }
                                    }),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(if done || current { p.ink } else { p.faint })
                                    .when(current, |d| d.font_semibold())
                                    .child(*label),
                            )
                    },
                ))),
        )
    }

    // ------------------------------------------------------------------ result

    fn result(&self, a: &Analysis, dir: &PathBuf, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let pdf = dir.join("leadsheet.pdf");
        let bars = a.bars();
        let (sure, once): (Vec<_>, Vec<_>) = a.vocab.iter().partition(|c| c.count > 1);

        // title row
        let title = div()
            .flex()
            .items_end()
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
                            .text_xs()
                            .font_semibold()
                            .text_color(p.accent)
                            .child("LEAD SHEET"),
                    )
                    .child(div().text_size(px(30.)).font_bold().text_color(p.ink).child(a.meta.title.clone()))
                    .child(div().text_sm().text_color(p.muted).child(format!(
                        "{} bars · {} chord changes · {} chords",
                        bars.len(),
                        a.segments.len(),
                        sure.len()
                    ))),
            )
            .child(
                div()
                    .flex()
                    .flex_shrink_0()
                    .gap_2()
                    .child(
                        Button::new("new")
                            .outline()
                            .icon(IconName::Plus)
                            .label("New song")
                            .on_click(cx.listener(|this, _, _, cx| this.pick_file(cx))),
                    )
                    .child(
                        Button::new("pdf")
                            .primary()
                            .icon(IconName::FileText)
                            .label("Open PDF")
                            .on_click(move |_, _, cx| cx.open_with_system(&pdf)),
                    ),
            );

        // key facts
        let fact = |icon: IconName, label: &'static str, value: String, note: String| {
            div()
                .flex()
                .flex_1()
                .items_center()
                .gap_4()
                .px_5()
                .py_4()
                .child(
                    div()
                        .flex()
                        .flex_shrink_0()
                        .items_center()
                        .justify_center()
                        .size(px(40.))
                        .rounded(px(12.))
                        .bg(p.accent_soft)
                        .child(Icon::new(icon).size(px(19.)).text_color(p.accent)),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .min_w_0()
                        .child(div().text_xs().text_color(p.muted).child(label))
                        .child(div().text_xl().font_bold().text_color(p.ink).child(value))
                        .child(div().text_xs().text_color(p.faint).child(note)),
                )
        };
        let divider = || div().w(px(1.)).my_4().bg(p.border);
        let facts = card(p)
            .flex()
            .child(fact(
                IconName::Music,
                "Tonality",
                a.meta.key.clone(),
                format!("Key signature of {}", a.meta.tonality.madmom_key),
            ))
            .child(divider())
            .child(fact(
                IconName::Gauge,
                "Tempo",
                format!("{:.0} BPM", a.meta.bpm),
                format!("{:.0} in cut time", a.meta.bpm / 2.0),
            ))
            .child(divider())
            .child(fact(
                IconName::Hash,
                "Meter",
                format!("{}/4", a.meta.beats_per_bar),
                format!("{} bars", bars.len()),
            ));

        // chords
        let chord_card = |c: &crate::model::ChordShape| {
            div()
                .relative()
                .flex()
                .flex_col()
                .items_center()
                .gap_2()
                .w(px(132.))
                .pt_4()
                .pb_3()
                .rounded(px(14.))
                .bg(p.surface)
                .border_1()
                .border_color(p.border)
                .shadow(p.card_shadow())
                .child(div().text_lg().font_bold().text_color(p.ink).child(c.chord.clone()))
                .child(chord_diagram(&c.shape, p))
                .child(div().text_xs().font_family("monospace").text_color(p.muted).child(fingering(&c.shape)))
                .child(
                    div()
                        .absolute()
                        .top(px(8.))
                        .right(px(8.))
                        .px_1p5()
                        .rounded(px(6.))
                        .bg(p.accent_soft)
                        .text_xs()
                        .font_semibold()
                        .text_color(p.accent)
                        .child(format!("×{}", c.count)),
                )
        };
        let chords = div().flex().flex_wrap().gap_3().children(sure.iter().map(|c| chord_card(c)));
        let heard_once = (!once.is_empty()).then(|| {
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(div().text_xs().text_color(p.faint).mr_1().child("Heard once, possibly noise:"))
                .children(once.iter().map(|c| {
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .px_2p5()
                        .py_1()
                        .rounded(px(8.))
                        .border_1()
                        .border_color(p.border)
                        .child(div().text_sm().font_semibold().text_color(p.muted).child(c.chord.clone()))
                        .child(
                            div().text_xs().font_family("monospace").text_color(p.faint).child(fingering(&c.shape)),
                        )
                }))
        });

        // right hand
        let pattern = a.pattern.as_ref().map(|pat| {
            let beats = pat.treble.len() / 4;
            let cell = |hit: bool, color: Hsla| {
                div()
                    .flex_1()
                    .h(px(26.))
                    .rounded(px(6.))
                    .bg(if hit { color } else { p.surface_alt })
            };
            let group_row = |hits: &[bool], color: Hsla| {
                div().flex().flex_1().gap_3().children((0..beats).map(|b| {
                    div().flex().flex_1().gap_1().children((0..4).map(|k| cell(hits[b * 4 + k], color)))
                }))
            };
            let label = |t: &'static str| div().w(px(64.)).flex_shrink_0().text_xs().text_color(p.muted).child(t);
            card(p)
                .flex()
                .flex_col()
                .gap_2()
                .p_5()
                .child(
                    div().flex().child(label("")).child(div().flex().flex_1().gap_3().children((0..beats).map(|b| {
                        div()
                            .flex_1()
                            .text_xs()
                            .font_semibold()
                            .text_color(p.faint)
                            .child(format!("{}", b + 1))
                    }))),
                )
                .child(div().flex().items_center().child(label("Fingers")).child(group_row(&pat.treble, p.accent)))
                .child(div().flex().items_center().child(label("Thumb")).child(group_row(&pat.bass, p.muted)))
        });

        // progression chart
        let chart = card(p).flex().flex_col().px_5().py_3().children(bars.chunks(BARS_PER_LINE).enumerate().map(
            |(line, row)| {
                let last_line = (line + 1) * BARS_PER_LINE >= bars.len();
                div()
                    .flex()
                    .when(line > 0, |d| d.border_t_1().border_color(p.border.opacity(0.6)))
                    .children(row.iter().enumerate().map(|(i, bar)| {
                        let end = last_line && i + 1 == row.len();
                        div()
                            .relative()
                            .flex()
                            .flex_1()
                            .max_w(relative(1.0 / BARS_PER_LINE as f32))
                            .h(px(58.))
                            .items_center()
                            .border_l_1()
                            .border_color(p.ink.opacity(0.45))
                            .when(end, |d| d.border_r_4().border_color(p.ink.opacity(0.75)))
                            .pl_3()
                            .child(
                                div()
                                    .absolute()
                                    .top(px(5.))
                                    .left(px(6.))
                                    .text_size(px(10.))
                                    .text_color(p.faint)
                                    .child(format!("{}", bar.number)),
                            )
                            .child(if bar.chords.is_empty() {
                                div().pl_2().text_lg().text_color(p.faint).child("%")
                            } else {
                                div().flex().flex_1().gap_4().pt_2().children(bar.chords.iter().map(
                                    |(_, name, unsure)| {
                                        div()
                                            .text_lg()
                                            .font_bold()
                                            .text_color(if *unsure { p.faint } else { p.ink })
                                            .child(name.clone())
                                    },
                                ))
                            })
                    }))
            },
        ));

        div()
            .flex()
            .flex_col()
            .gap_6()
            .child(title)
            .child(facts)
            .child(section("Chords", "How to play each one, low E string on the left", p))
            .child(div().flex().flex_col().gap_3().child(chords).children(heard_once))
            .children(pattern.map(|pat| {
                div()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .child(section("Right hand", "The most common bar, in sixteenth notes", p))
                    .child(pat)
            }))
            .child(section("Progression", "% means the previous chord continues", p))
            .child(chart)
            .child(div().h(px(24.)))
    }
}

fn card(p: &Palette) -> Div {
    div().rounded(px(16.)).bg(p.surface).border_1().border_color(p.border).shadow(p.card_shadow())
}

fn section(title: &'static str, hint: &'static str, p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .items_baseline()
        .gap_3()
        .pt_2()
        .child(div().text_base().font_bold().text_color(p.ink).child(title))
        .child(div().text_xs().text_color(p.faint).child(hint))
}

impl Render for AppView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = Palette::current(cx);
        let body: AnyElement = match &self.state {
            State::Empty { error } => self.empty(error.as_ref(), &p, cx).into_any_element(),
            State::Running { file, stage, started } => self.running(file, *stage, *started, &p).into_any_element(),
            State::Done { analysis, dir } => self.result(analysis, dir, &p, cx).into_any_element(),
        };
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(p.bg)
            .text_color(p.ink)
            .child(self.header(&p, cx))
            .child(
                div()
                    .id("scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .child(div().max_w(px(1000.)).mx_auto().px_10().pt_6().pb_10().child(body)),
            )
    }
}
