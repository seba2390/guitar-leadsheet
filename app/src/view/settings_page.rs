//! Settings: appearance, how songs are transcribed, the separation models (each
//! with its size, license and source, to download, use or remove, like
//! Pistachio's document parsers), links, the library and the engine with what
//! it is made of.

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::{Disableable as _, Sizable as _, StyledExt as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use super::{AppView, error_box, group, page_header, setting_row};
use crate::components::{self, BUNDLED, ENGINE, Part, SEPARATIONS, SYSTEM, Separation, size_label};
use crate::palette::Palette;
use crate::pipeline;
use crate::settings::Appearance;

impl AppView {
    pub(super) fn settings_page(&mut self, p: &Palette, cx: &mut Context<Self>) -> AnyElement {
        if self.engine_size.is_none() && self.engine_ready && pipeline::checkout().is_none() {
            self.measure_engine(cx);
        }
        let theme = self.segmented(
            "theme",
            vec![
                ("System", Appearance::System),
                ("Light", Appearance::Light),
                ("Dark", Appearance::Dark),
            ],
            &self.settings.appearance,
            |this, value| this.settings.appearance = value,
            p,
            cx,
        );
        let t = self.settings.transcription.clone();
        let detail = self.segmented(
            "detail",
            vec![
                ("Triads", "triads"),
                ("Sevenths", "sevenths"),
                ("Full", "full"),
            ],
            &known(&t.detail),
            |this, v| this.settings.transcription.detail = v.into(),
            p,
            cx,
        );
        let meter = self.segmented(
            "meter",
            vec![
                ("Auto", "auto"),
                ("Odd too", "auto+odd"),
                ("3/4", "3/4"),
                ("4/4", "4/4"),
                ("6/8", "6/8"),
            ],
            &known(&t.meter),
            |this, v| this.settings.transcription.meter = v.into(),
            p,
            cx,
        );
        let tab = self.segmented(
            "tab",
            vec![("Chords", false), ("Chords and tab", true)],
            &t.tab,
            |this, v| this.settings.transcription.tab = v,
            p,
            cx,
        );
        let device = self.segmented(
            "device",
            vec![("Auto", "auto"), ("CPU", "cpu"), ("GPU", "gpu")],
            &known(&t.device),
            |this, v| this.settings.transcription.device = v.into(),
            p,
            cx,
        );
        let library = crate::paths::library_dir();
        let shown = library.clone();

        div()
            .flex()
            .flex_col()
            .gap_8()
            .child(page_header("Settings", None, p))
            .children(
                self.settings_error
                    .as_ref()
                    .map(|e| error_box("That didn't work", e, p)),
            )
            .child(group(
                "Appearance",
                vec![
                    setting_row(
                        "Theme",
                        "Follow the system, or always light or dark.",
                        theme,
                        p,
                    )
                    .into_any_element(),
                ],
                p,
            ))
            .child(group(
                "Transcription",
                vec![
                    setting_row(
                        "Chord names",
                        "How much of each chord the names show: C, C7 or C7(#9). \
                         Voicings are always the full shape.",
                        detail,
                        p,
                    )
                    .into_any_element(),
                    setting_row(
                        "Meter",
                        "Auto tells 3/4 from 4/4 and hears 6/8 when beats split in three. \
                         Odd too also tries 5/4 and 7/4. Or fix it when you know.",
                        meter,
                        p,
                    )
                    .into_any_element(),
                    setting_row(
                        "Sheet",
                        "Chord names, diagrams and the strumming pattern, or also a tab \
                         staff with every note. The app shows the tab either way.",
                        tab,
                        p,
                    )
                    .into_any_element(),
                    setting_row(
                        "Processor",
                        "Where the separation runs. The GPU is faster; Auto uses it when \
                         there is one and falls back to the CPU.",
                        device,
                        p,
                    )
                    .into_any_element(),
                ],
                p,
            ))
            .child(group(
                "Guitar separation",
                SEPARATIONS
                    .iter()
                    .map(|s| self.separation_row(s, p, cx).into_any_element())
                    .collect(),
                p,
            ))
            .child(group(
                "Links",
                vec![
                    setting_row(
                        "Sign in with",
                        "Instagram often needs you signed in. Leadsheet can use the sign-in \
                         from one of your browsers.",
                        self.browser_choice(p, cx),
                        p,
                    )
                    .into_any_element(),
                ],
                p,
            ))
            .child(group(
                "Library",
                vec![
                    setting_row(
                        "Location",
                        &library.display().to_string(),
                        Button::new("show-library")
                            .outline()
                            .small()
                            .label("Show folder")
                            .on_click(move |_, _, cx| cx.open_with_system(&shown)),
                        p,
                    )
                    .into_any_element(),
                ],
                p,
            ))
            .child(group("Engine", self.engine_rows(p, cx), p))
            .child(group(
                "About",
                vec![
                    setting_row(
                        concat!("Leadsheet ", env!("CARGO_PKG_VERSION")),
                        "Demucs separates the guitar, madmom hears beats, chords and key, \
                         Basic Pitch transcribes the notes, and Leadsheet picks the voicings \
                         and the tab from what it heard. LilyPond engraves the sheet.",
                        div(),
                        p,
                    )
                    .into_any_element(),
                ],
                p,
            ))
            .into_any_element()
    }

    /// One way to isolate the guitar: what it is good for, its size, license and
    /// source, and what can be done with it.
    fn separation_row(&self, s: &'static Separation, p: &Palette, cx: &mut Context<Self>) -> Div {
        let chosen = self.settings.transcription.separation == s.id;
        let installed = s.installed();
        let downloading = self.downloading == Some(s.id);
        let busy = self.downloading.is_some() || !self.engine_ready;
        let mut facts = Vec::new();
        if !s.files.is_empty() {
            facts.push(format!("{} download", size_label(s.size())));
            facts.push(format!("License: {}", s.license));
        }
        let mut buttons: Vec<AnyElement> = Vec::new();
        if self.removing == Some(s.id) {
            buttons.push(
                Button::new(("sep-keep", s.id.len()))
                    .ghost()
                    .xsmall()
                    .label("Keep")
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.removing = None;
                        cx.notify();
                    }))
                    .into_any_element(),
            );
            buttons.push(
                Button::new(("sep-remove-yes", s.id.len()))
                    .danger()
                    .xsmall()
                    .label(format!("Remove {}", size_label(s.size())))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        s.remove();
                        this.removing = None;
                        cx.notify();
                    }))
                    .into_any_element(),
            );
        } else if !downloading {
            if !chosen && (installed || s.files.is_empty()) {
                buttons.push(
                    Button::new(("sep-use", s.id.len()))
                        .outline()
                        .xsmall()
                        .label("Use")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.settings.transcription.separation = s.id.into();
                            this.settings.save();
                            cx.notify();
                        }))
                        .into_any_element(),
                );
            }
            if !installed {
                buttons.push(
                    Button::new(("sep-download", s.id.len()))
                        .outline()
                        .xsmall()
                        .label(format!("Download {}", size_label(s.size())))
                        .disabled(busy)
                        .on_click(cx.listener(move |this, _, _, cx| this.download(s, cx)))
                        .into_any_element(),
                );
            } else if !s.files.is_empty() {
                buttons.push(
                    Button::new(("sep-remove", s.id.len()))
                        .ghost()
                        .xsmall()
                        .label("Remove…")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.removing = Some(s.id);
                            cx.notify();
                        }))
                        .into_any_element(),
                );
            }
        }
        let problem = (chosen && !installed && !downloading)
            .then_some("Not downloaded yet: it downloads with the next song");
        div()
            .flex()
            .items_center()
            .gap_6()
            .px_4()
            .py_3()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .gap_0p5()
                    .min_w_0()
                    .child(
                        div()
                            .text_sm()
                            .font_medium()
                            .text_color(p.ink)
                            .child(s.name),
                    )
                    .child(div().text_xs().text_color(p.muted).child(s.note))
                    .when(!s.link.is_empty(), |d| {
                        d.child(
                            div()
                                .flex()
                                .flex_wrap()
                                .gap_x_1p5()
                                .text_xs()
                                .text_color(p.faint)
                                .child(facts.join(" · "))
                                .child("·")
                                .child(web_link(("sep-link", s.id.len()), s.link, p)),
                        )
                    })
                    .children(
                        problem.map(|t| div().text_xs().text_color(p.danger.opacity(0.8)).child(t)),
                    )
                    .when(downloading, |d| {
                        let done = s.downloaded().min(s.size());
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .mt_1()
                                .text_xs()
                                .text_color(p.muted)
                                .child(Spinner::new().xsmall().color(p.muted))
                                .child(format!(
                                    "Downloading… {} of {}",
                                    size_label(done),
                                    size_label(s.size())
                                )),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap_2()
                    .when(chosen, |d| {
                        d.child(div().text_xs().text_color(p.accent).child("In use"))
                    })
                    .children(buttons),
            )
    }

    fn download(&mut self, s: &'static Separation, cx: &mut Context<Self>) {
        if self.downloading.is_some() {
            return;
        }
        let (tx, rx) = async_channel::unbounded();
        pipeline::download_model(s.id, tx);
        self.downloading = Some(s.id);
        self.settings_error = None;
        self._download_task = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(400))
                    .await;
                if let Ok(result) = rx.try_recv() {
                    let _ = this.update(cx, |this, cx| {
                        this.downloading = None;
                        if let Err(e) = result {
                            this.settings_error = Some(e);
                        }
                        cx.notify();
                    });
                    break;
                }
                if this.update(cx, |_, cx| cx.notify()).is_err() {
                    break;
                }
            }
        }));
        cx.notify();
    }

    fn measure_engine(&mut self, cx: &mut Context<Self>) {
        self.engine_size = Some(0);
        let dir = pipeline::engine_path();
        cx.spawn(async move |this, cx| {
            let size = cx
                .background_executor()
                .spawn(async move { components::dir_size(&dir) })
                .await;
            let _ = this.update(cx, |this, cx| {
                this.engine_size = Some(size);
                cx.notify();
            });
        })
        .detach();
    }

    fn engine_rows(&self, p: &Palette, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let checkout = pipeline::checkout();
        let status = if checkout.is_some() {
            "Runs from this checkout's .venv".to_string()
        } else if self.engine_ready {
            match self.engine_size {
                Some(n) if n > 0 => format!(
                    "{} on disk, in {}",
                    size_label(n),
                    pipeline::engine_path().display()
                ),
                _ => pipeline::engine_path().display().to_string(),
            }
        } else {
            format!(
                "About {} once set up. Everything runs on this computer.",
                size_label(components::engine_disk())
            )
        };
        let locked = self.setup.is_some() || self.job.is_some() || checkout.is_some();
        let controls = if self.removing == Some("engine") {
            div()
                .flex()
                .gap_2()
                .child(
                    Button::new("engine-keep")
                        .ghost()
                        .small()
                        .label("Keep")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.removing = None;
                            cx.notify();
                        })),
                )
                .child(
                    Button::new("engine-remove-yes")
                        .danger()
                        .small()
                        .label("Remove engine")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.removing = None;
                            match pipeline::remove_engine() {
                                Ok(()) => {
                                    this.engine_ready = pipeline::engine_ready();
                                    this.engine_size = None;
                                }
                                Err(e) => {
                                    this.settings_error =
                                        Some(format!("Couldn't remove the engine: {e}"))
                                }
                            }
                            cx.notify();
                        })),
                )
        } else {
            div()
                .flex()
                .gap_2()
                .when(self.engine_ready && checkout.is_none(), |d| {
                    d.child(
                        Button::new("engine-remove")
                            .ghost()
                            .small()
                            .label("Remove…")
                            .disabled(locked)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.removing = Some("engine");
                                cx.notify();
                            })),
                    )
                })
                .child(
                    Button::new("reinstall")
                        .outline()
                        .small()
                        .label(if self.engine_ready {
                            "Reinstall"
                        } else {
                            "Set up"
                        })
                        .disabled(locked)
                        .on_click(cx.listener(|this, _, _, cx| this.start_setup(cx))),
                )
        };
        let mut rows = vec![
            setting_row(
                if self.engine_ready {
                    "Ready"
                } else {
                    "Not set up"
                },
                &status,
                controls,
                p,
            )
            .into_any_element(),
        ];
        if self.removing == Some("engine") {
            rows.push(
                div()
                    .px_4()
                    .py_3()
                    .text_xs()
                    .text_color(p.muted)
                    .child(
                        "Removes the Python environment with the models in it. Your songs and \
                         the separation models stay; set the engine up again to transcribe.",
                    )
                    .into_any_element(),
            );
        }
        rows.push(parts_list("engine-part", &ENGINE, "What it installs", p).into_any_element());
        rows.push(parts_list("bundled-part", &BUNDLED, "Comes with the app", p).into_any_element());
        rows.push(
            parts_list(
                "system-part",
                &SYSTEM,
                "Needed beside it, installed with Homebrew",
                p,
            )
            .into_any_element(),
        );
        rows
    }
}

/// The option `value` names, as the `'static` string the choices hold.
fn known(value: &str) -> &'static str {
    [
        "triads", "sevenths", "full", "auto", "auto+odd", "3/4", "4/4", "6/8", "cpu", "gpu",
    ]
    .into_iter()
    .find(|v| *v == value)
    .unwrap_or("")
}

/// A link that opens in the browser, shown as its address.
fn web_link(id: impl Into<ElementId>, url: &'static str, p: &Palette) -> impl IntoElement {
    let shown = url
        .trim_start_matches("https://")
        .trim_start_matches("www.")
        .split('/')
        .take(3)
        .collect::<Vec<_>>()
        .join("/");
    let ink = p.ink;
    div()
        .id(id.into())
        .cursor_pointer()
        .text_color(p.muted)
        .hover(move |d| d.text_color(ink).underline())
        .child(shown)
        .on_click(move |_, _, cx| cx.open_url(url))
}

/// The parts of the engine: each with what it does, its size, license and a
/// link to where it comes from (Pistachio's download details).
pub(super) fn parts_list(
    id: &'static str,
    parts: &'static [Part],
    title: &'static str,
    p: &Palette,
) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_2()
        .px_4()
        .py_3()
        .child(
            div()
                .text_xs()
                .font_medium()
                .text_color(p.muted)
                .child(title),
        )
        .children(parts.iter().enumerate().map(|(i, part)| {
            let mut facts = Vec::new();
            if let Some(n) = part.size {
                facts.push(format!("about {}", size_label(n)));
            }
            facts.push(format!("License: {}", part.license));
            div().flex().items_start().gap_4().child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_w_0()
                    .child(div().text_sm().text_color(p.ink).child(part.name))
                    .child(div().text_xs().text_color(p.muted).child(part.note))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_x_1p5()
                            .text_xs()
                            .text_color(p.faint)
                            .child(facts.join(" · "))
                            .child("·")
                            .child(web_link((id, i), part.link, p)),
                    ),
            )
        }))
}
