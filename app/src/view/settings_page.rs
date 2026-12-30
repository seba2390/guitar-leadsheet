//! Settings: appearance, how songs are transcribed, the separation models (each
//! with its size, license and source, to download, use or remove, like
//! Pistachio's document parsers), links, the library and the engine with what
//! it is made of.

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::{Disableable as _, Sizable as _, StyledExt as _, WindowExt as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use super::{AppView, error_box, group, page_header, setting_row, wide_setting_row};
use crate::components::{
    self, BUNDLED, ENGINE, Kind, Part, SEPARATIONS, SYSTEM, Separation, size_label,
};
use crate::palette::Palette;
use crate::pipeline;
use crate::settings::Appearance;

/// The sections of Settings, listed in its own sidebar (as in Pistachio).
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Section {
    #[default]
    Appearance,
    Transcription,
    Separation,
    Links,
    Library,
    Engine,
    About,
}

impl Section {
    pub const ALL: [Section; 7] = [
        Section::Appearance,
        Section::Transcription,
        Section::Separation,
        Section::Links,
        Section::Library,
        Section::Engine,
        Section::About,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Section::Appearance => "Appearance",
            Section::Transcription => "Transcription",
            Section::Separation => "Guitar separation",
            Section::Links => "Links",
            Section::Library => "Library",
            Section::Engine => "Engine",
            Section::About => "About",
        }
    }

    pub fn blurb(self) -> &'static str {
        match self {
            Section::Appearance => "How Leadsheet looks.",
            Section::Transcription => "What the lead sheet names, and how the work is done.",
            Section::Separation => {
                "The models that take the guitar out of a band recording. \
                 Click one for what it downloads."
            }
            Section::Links => "Reading YouTube and Instagram links.",
            Section::Library => "Where your songs are kept.",
            Section::Engine => "The programs and models that do the listening.",
            Section::About => "What Leadsheet is made of.",
        }
    }

    fn icon(self) -> gpui_kit::assets::IconName {
        use gpui_kit::assets::IconName as I;
        match self {
            Section::Appearance => I::Palette,
            Section::Transcription => I::Music,
            Section::Separation => I::Split,
            Section::Links => I::Link,
            Section::Library => I::Library,
            Section::Engine => I::Cpu,
            Section::About => I::Info,
        }
    }
}

impl AppView {
    /// Settings' own sidebar: its sections, one page each.
    pub(super) fn settings_nav(&self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .w(px(210.))
            .flex_none()
            .h_full()
            .flex()
            .flex_col()
            .gap_px()
            .px_2()
            .pt_4()
            .border_r_1()
            .border_color(p.border)
            .child(
                div()
                    .px_2()
                    .pb_2()
                    .text_xs()
                    .font_medium()
                    .text_color(p.faint)
                    .child("Settings"),
            )
            .children(Section::ALL.into_iter().map(|section| {
                let on = self.settings_section == section;
                super::nav_row(("settings-nav", section as usize), p, on)
                    .child(
                        gpui_kit::component::Icon::new(section.icon())
                            .size(px(15.))
                            .text_color(if on { p.ink } else { p.muted }),
                    )
                    .child(section.title())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.settings_section = section;
                        this.settings_error = None;
                        cx.notify();
                    }))
            }))
    }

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
                ("3/4", "3/4"),
                ("4/4", "4/4"),
                ("6/8", "6/8"),
            ],
            &known(&t.meter),
            |this, v| this.settings.transcription.meter = v.into(),
            p,
            cx,
        );
        let tuning = self.segmented(
            "tuning",
            vec![
                ("Auto", "auto"),
                ("Standard", "standard"),
                ("E♭", "Eb Ab Db Gb Bb Eb"),
                ("D", "D G C F A D"),
                ("Drop D", "D A D G B E"),
                ("Drop C♯", "C# G# C# F# A# D#"),
                ("Drop C", "C G C F A D"),
                ("DADGAD", "D A D G A D"),
                ("Open D", "D A D F# A D"),
                ("Open G", "D G D G B D"),
            ],
            &known(&t.tuning),
            |this, v| this.settings.transcription.tuning = v.into(),
            p,
            cx,
        );
        let capo = self.segmented(
            "capo",
            vec![
                ("Auto", "auto"),
                ("None", "0"),
                ("1", "1"),
                ("2", "2"),
                ("3", "3"),
                ("4", "4"),
                ("5", "5"),
                ("6", "6"),
                ("7", "7"),
            ],
            &known(&t.capo),
            |this, v| this.settings.transcription.capo = v.into(),
            p,
            cx,
        );
        let tab = self.segmented(
            "tab",
            vec![("Notes and tab", true), ("Chords only", false)],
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
        let updates = self.segmented(
            "updates",
            vec![("At launch", true), ("Only when asked", false)],
            &self.settings.check_updates,
            |this, v| this.settings.check_updates = v,
            p,
            cx,
        );
        let check_now = super::buttons::secondary("check-updates", p, cx)
            .label("Check Now")
            .on_click(cx.listener(|this, _, window, cx| this.check_for_updates(true, window, cx)));
        let library = crate::paths::library_dir();
        let shown = library.clone();

        let section = self.settings_section;
        let content: AnyElement = match section {
            Section::Appearance => group(
                "",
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
            )
            .into_any_element(),
            Section::Transcription => group(
                "",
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
                        "Auto tells 3/4, 4/4, 5/4, 6/8 and 7/4 apart. Or fix it when you know.",
                        meter,
                        p,
                    )
                    .into_any_element(),
                    wide_setting_row(
                        "Tuning",
                        "Auto listens for it, but many songs don't give it away: set it when \
                         you know, and the tab and the shapes will be better.",
                        tuning.flex_wrap().max_w_full(),
                        p,
                    )
                    .into_any_element(),
                    wide_setting_row(
                        "Capo",
                        "The fret it is on, or None. Frets in the tab are counted from it, and Auto \
                         finds the tuning more often when you set it.",
                        capo,
                        p,
                    )
                    .into_any_element(),
                    setting_row(
                        "Sheet",
                        "Every note on a staff with chord names above and its tab below, \
                         or a chart of the chords. The app shows the tab either way.",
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
            )
            .into_any_element(),
            Section::Separation => div()
                .flex()
                .flex_col()
                .gap_6()
                .child(separation_guide(p))
                .child(group(
                    "",
                    SEPARATIONS
                        .iter()
                        .map(|s| self.separation_row(s, p, cx).into_any_element())
                        .collect(),
                    p,
                ))
                .into_any_element(),
            Section::Links => {
                let mut rows = vec![
                    setting_row(
                        "Sign in with",
                        "Instagram often needs you signed in, and YouTube now and then. \
                         Leadsheet can use the sign-in from one of your browsers. It is only \
                         read when a link needs it.",
                        self.browser_choice(p, cx),
                        p,
                    )
                    .into_any_element(),
                ];
                if self.settings.browser.is_some() {
                    rows.extend(self.remember_rows(p, cx));
                }
                group("", rows, p).into_any_element()
            }
            Section::Library => group(
                "",
                vec![
                    setting_row(
                        "Location",
                        &library.display().to_string(),
                        super::buttons::secondary("show-library", p, cx)
                            .label("Show folder")
                            .on_click(move |_, _, cx| cx.open_with_system(&shown)),
                        p,
                    )
                    .into_any_element(),
                ],
                p,
            )
            .into_any_element(),
            Section::Engine => group("", self.engine_rows(p, cx), p).into_any_element(),
            Section::About => group(
                "",
                vec![
                    setting_row(
                        concat!("Leadsheet ", env!("CARGO_PKG_VERSION")),
                        "Demucs and Stem Fission separate the guitar, madmom, Beat This! and lv-chordia hear \
                         beats, chords and key, a guitar network transcribes the notes, and \
                         Leadsheet picks the voicings and the tab from what it heard. LilyPond \
                         engraves the sheet.",
                        div(),
                        p,
                    )
                    .into_any_element(),
                    setting_row(
                        "Check for new versions",
                        "When a new Leadsheet is out, it is offered at launch with what \
                         changed, and installed with one click.",
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(updates)
                            .child(check_now),
                        p,
                    )
                    .into_any_element(),
                ],
                p,
            )
            .into_any_element(),
        };
        div()
            .flex()
            .flex_col()
            .gap_8()
            .child(page_header(section.title(), Some(section.blurb()), p))
            .children(
                self.settings_error
                    .as_ref()
                    .map(|e| error_box("That didn't work", e, p)),
            )
            .child(content)
            .into_any_element()
    }

    /// Whether the browser's sign-in is remembered, and on macOS what its password box is.
    fn remember_rows(&self, p: &Palette, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let remember = self.segmented(
            "remember-sign-in",
            vec![("Off", false), ("On", true)],
            &self.settings.remember_sign_in,
            |this, v| {
                this.settings.remember_sign_in = v;
                if !v {
                    this.forget_sign_in();
                }
            },
            p,
            cx,
        );
        let kept = self.settings.remember_sign_in && crate::paths::sign_in_file().exists();
        let mut rows = vec![
            setting_row(
                "Remember my sign-in",
                "Keeps a copy of your YouTube and Instagram sign-in on this computer, in a \
                 file only your account can open, and reads the browser again only when it has \
                 expired. Whoever gets that file can use those two accounts.",
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .when(kept, |d| {
                        d.child(
                            super::buttons::remove("forget-sign-in", p, cx)
                                .label("Forget")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.forget_sign_in();
                                    cx.notify();
                                })),
                        )
                    })
                    .child(remember),
                p,
            )
            .into_any_element(),
        ];
        // Chrome and Brave lock their cookies with a key in the keychain; the others don't.
        let browser = match self.settings.browser.as_deref() {
            Some("chrome") => "Chrome",
            Some("brave") => "Brave",
            _ => return rows,
        };
        if cfg!(target_os = "macos") {
            rows.push(
                setting_row(
                    "The password box",
                    &format!(
                        "When the sign-in is read, macOS asks for your Mac password to open \
                         \u{201c}{browser} Safe Storage\u{201d}. Leadsheet never sees that password. \
                         Always Allow in that box also stops it from asking, but then other \
                         programs can read {browser}'s cookies without asking too."
                    ),
                    div(),
                    p,
                )
                .into_any_element(),
            );
        }
        rows
    }

    pub(super) fn forget_sign_in(&mut self) {
        self.settings_error = crate::paths::forget_sign_in()
            .err()
            .map(|e| format!("Couldn't delete the remembered sign-in: {e}"));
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
        if !downloading {
            if !chosen && (installed || s.files.is_empty()) {
                buttons.push(
                    super::buttons::secondary(("sep-use", s.id.len()), p, cx)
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
                    super::buttons::main_action(("sep-download", s.id.len()))
                        .icon(gpui_kit::assets::IconName::Download)
                        .label(format!("Download {}", size_label(s.size())))
                        .disabled(busy)
                        .on_click(
                            cx.listener(move |this, _, window, cx| {
                                this.open_details(s, window, cx)
                            }),
                        )
                        .into_any_element(),
                );
            } else if !s.files.is_empty() {
                buttons.push(
                    super::buttons::remove(("sep-remove", s.id.len()), p, cx)
                        .label("Remove")
                        .on_click(
                            cx.listener(move |this, _, window, cx| this.ask_remove(s, window, cx)),
                        )
                        .into_any_element(),
                );
            }
        }
        let problem = (chosen && !installed && !downloading)
            .then_some("Not downloaded yet: it downloads with the next song");
        let hover = p.hover;
        let has_files = !s.files.is_empty();
        let icon = if has_files {
            Kind::Separation
        } else {
            Kind::Reader
        };
        div()
            .flex()
            .items_center()
            .gap_4()
            .px_4()
            .py_3()
            .child(
                div()
                    .flex_none()
                    .size(px(32.))
                    .rounded_md()
                    .bg(p.chip)
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        gpui_kit::component::Icon::new(kind_icon(icon))
                            .size(px(16.))
                            .text_color(p.accent),
                    ),
            )
            .child(
                div()
                    .id(("sep-row", s.id.len()))
                    .flex()
                    .flex_col()
                    .flex_1()
                    .gap_0p5()
                    .min_w_0()
                    .rounded_md()
                    .when(has_files, |d| {
                        d.cursor_pointer().hover(move |d| d.bg(hover)).on_click(
                            cx.listener(move |this, _, window, cx| {
                                this.open_details(s, window, cx)
                            }),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .text_sm()
                            .font_medium()
                            .text_color(p.ink)
                            .child(s.name)
                            .when(
                                s.id == crate::settings::Transcription::default().separation,
                                |d| {
                                    d.child(
                                        div()
                                            .px_1p5()
                                            .rounded_sm()
                                            .bg(p.accent.opacity(0.15))
                                            .text_color(p.accent)
                                            .text_xs()
                                            .font_medium()
                                            .child("Recommended"),
                                    )
                                },
                            )
                            .when(has_files, |d| {
                                d.child(
                                    gpui_kit::component::Icon::new(
                                        gpui_kit::assets::IconName::ChevronRight,
                                    )
                                    .size(px(13.))
                                    .text_color(p.faint),
                                )
                            }),
                    )
                    .child(div().text_xs().text_color(p.muted).child(s.note))
                    .child(
                        div()
                            .flex()
                            .gap_4()
                            .py_0p5()
                            .child(meter("Speed", s.speed, p))
                            .child(meter("Accuracy", s.accuracy, p)),
                    )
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
                    .when(chosen, |d| d.child(super::buttons::in_use(p)))
                    .children(buttons),
            )
    }

    /// Pistachio's model dialog, opened by the row or its buttons: what
    /// exactly is downloaded (each file with its symbol, name, purpose, link
    /// and size), from where, to where, under which license; then Download,
    /// or Use and Remove once it is here.
    fn open_details(
        &mut self,
        s: &'static Separation,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if s.files.is_empty() {
            return;
        }
        let this = cx.entity().downgrade();
        window.open_dialog(cx, move |dialog, _, cx| {
            let p = Palette::current(cx);
            let Some(view) = this.upgrade() else {
                return dialog;
            };
            let state = view.read(cx);
            let installed = s.installed();
            let chosen = state.settings.transcription.separation == s.id;
            let downloading = state.downloading == Some(s.id);
            let busy = state.downloading.is_some() || !state.engine_ready;
            let files = s.files.iter().enumerate().map(|(i, f)| {
                part_row(
                    ("dl-file", i),
                    Kind::Model,
                    f.name,
                    s.page(),
                    &format!("{} · {}", f.note, f.file),
                    size_label(f.size),
                    &p,
                )
            });
            let total = if downloading {
                format!(
                    "{} of {}",
                    size_label(s.downloaded().min(s.size())),
                    size_label(s.size())
                )
            } else {
                format!(
                    "{} · {} on disk",
                    size_label(s.size()),
                    size_label(s.size())
                )
            };
            let mut buttons: Vec<AnyElement> = Vec::new();
            let close = super::buttons::secondary("dialog-close", &p, cx)
                .label(if installed { "Done" } else { "Cancel" })
                .on_click(|_, window, cx| window.close_dialog(cx));
            if installed {
                let this_rm = this.clone();
                buttons.push(
                    Button::new("dialog-remove")
                        .danger()
                        .label(format!("Remove {}", size_label(s.size())))
                        .on_click(move |_, window, cx| {
                            window.close_dialog(cx);
                            let this = this_rm.clone();
                            if let Some(view) = this.upgrade() {
                                view.update(cx, |v, cx| v.ask_remove(s, window, cx));
                            }
                        })
                        .into_any_element(),
                );
                buttons.push(close.into_any_element());
                if !chosen {
                    let this_use = this.clone();
                    buttons.push(
                        Button::new("dialog-use")
                            .primary()
                            .label("Use")
                            .on_click(move |_, window, cx| {
                                window.close_dialog(cx);
                                let _ = this_use.update(cx, |v, cx| {
                                    v.settings.transcription.separation = s.id.into();
                                    v.settings.save();
                                    cx.notify();
                                });
                            })
                            .into_any_element(),
                    );
                }
            } else {
                buttons.push(close.into_any_element());
                let this_dl = this.clone();
                buttons.push(
                    Button::new("dialog-download")
                        .primary()
                        .label(if downloading {
                            "Downloading…".to_string()
                        } else {
                            format!("Download {}", size_label(s.size()))
                        })
                        .disabled(busy)
                        .on_click(move |_, window, cx| {
                            window.close_dialog(cx);
                            let _ = this_dl.update(cx, |v, cx| v.download(s, cx));
                        })
                        .into_any_element(),
                );
            }
            dialog
                .title(if installed {
                    s.name.to_string()
                } else {
                    format!("Download {}?", s.name)
                })
                .w(px(600.))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_3()
                        .child(div().text_sm().text_color(p.muted).child(s.note))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .rounded_lg()
                                .border_1()
                                .border_color(p.border)
                                .child(
                                    div()
                                        .px_3()
                                        .pt_2()
                                        .pb_1()
                                        .text_xs()
                                        .text_color(p.muted)
                                        .child(if installed {
                                            "On this computer"
                                        } else {
                                            "Missing on this computer"
                                        }),
                                )
                                .children(files)
                                .child(
                                    div()
                                        .flex()
                                        .w_full()
                                        .px_3()
                                        .py_2()
                                        .border_t_1()
                                        .border_color(p.border)
                                        .text_sm()
                                        .text_color(p.ink)
                                        .child(div().flex_1().child(if installed {
                                            "Downloaded"
                                        } else {
                                            "Download"
                                        }))
                                        .child(total),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .text_xs()
                                .text_color(p.muted)
                                .child(
                                    div()
                                        .flex()
                                        .gap_x_1p5()
                                        .child(format!("License: {}", s.license))
                                        .child("·")
                                        .child(web_link("dialog-src", s.link, &p)),
                                )
                                .child(div().child(format!(
                                    "Comes from Hugging Face (huggingface.co/adefossez/{}) and \
                                     goes to {}",
                                    s.repo,
                                    short_path(&s.folder())
                                ))),
                        ),
                )
                .footer(
                    div()
                        .flex()
                        .w_full()
                        .justify_end()
                        .gap_2()
                        .children(buttons),
                )
        });
    }

    /// Pistachio's remove dialog: what goes, and how much room it gives back.
    fn ask_remove(&mut self, s: &'static Separation, window: &mut Window, cx: &mut Context<Self>) {
        let this = cx.entity().downgrade();
        let in_use = self.settings.transcription.separation == s.id;
        window.open_dialog(cx, move |dialog, _, cx| {
            let p = Palette::current(cx);
            let this = this.clone();
            let mut text = format!(
                "Deletes its {} in {}. You can download it again here whenever you like.",
                size_label(s.size()),
                short_path(&s.folder())
            );
            if in_use {
                text.push_str(" It is the model in use, so the next song downloads it again.");
            }
            dialog
                .title(format!("Remove {}?", s.name))
                .w(px(460.))
                .child(div().text_sm().text_color(p.muted).child(text))
                .footer(
                    div()
                        .flex()
                        .w_full()
                        .justify_end()
                        .gap_2()
                        .child(
                            super::buttons::secondary("remove-cancel", &p, cx)
                                .label("Cancel")
                                .on_click(|_, window, cx| window.close_dialog(cx)),
                        )
                        .child(
                            Button::new("remove-yes")
                                .danger()
                                .label(format!("Remove {}", size_label(s.size())))
                                .on_click(move |_, window, cx| {
                                    window.close_dialog(cx);
                                    s.remove();
                                    let _ = this.update(cx, |_, cx| cx.notify());
                                }),
                        ),
                )
        });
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
                    super::buttons::secondary("engine-keep", p, cx)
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
                        super::buttons::remove("engine-remove", p, cx)
                            .label("Remove")
                            .disabled(locked)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.removing = Some("engine");
                                cx.notify();
                            })),
                    )
                })
                .child(
                    if self.engine_ready {
                        super::buttons::secondary("reinstall", p, cx)
                    } else {
                        super::buttons::main_action("reinstall")
                    }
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
        "triads",
        "sevenths",
        "full",
        "auto",
        "3/4",
        "4/4",
        "6/8",
        "cpu",
        "gpu",
        "standard",
        "Eb Ab Db Gb Bb Eb",
        "D G C F A D",
        "D A D G B E",
        "C# G# C# F# A# D#",
        "C G C F A D",
        "D A D G A D",
        "D A D F# A D",
        "D G D G B D",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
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
        .on_click(move |_, _, cx| {
            cx.stop_propagation();
            cx.open_url(url);
        })
}

/// The symbol of a kind of part.
pub(super) fn kind_icon(kind: Kind) -> gpui_kit::assets::IconName {
    use gpui_kit::assets::IconName as I;
    match kind {
        Kind::Separation => I::Split,
        Kind::Model => I::BrainCircuit,
        Kind::Rhythm => I::Drum,
        Kind::Notes => I::Guitar,
        Kind::Data => I::ChartColumn,
        Kind::Library => I::Package,
        Kind::Reader => I::AudioWaveform,
        Kind::Program => I::HardDrive,
        Kind::Engraver => I::Music,
    }
}

/// `~/Library/…` for a path in the home folder.
pub(super) fn short_path(path: &std::path::Path) -> String {
    let text = path.display().to_string();
    match std::env::var("HOME") {
        Ok(home) if text.starts_with(&home) => format!("~{}", &text[home.len()..]),
        _ => text,
    }
}

/// One part, as Pistachio lists what it downloads: its symbol, its name
/// (a link to where it comes from), what it is for, and on the right its size.
pub(super) fn part_row(
    id: impl Into<ElementId>,
    kind: Kind,
    name: &str,
    link: String,
    note: &str,
    right: String,
    p: &Palette,
) -> Div {
    let ink = p.ink;
    div()
        .flex()
        .items_start()
        .gap_3()
        .px_3()
        .py_2()
        .child(
            div().pt(px(2.)).flex_none().child(
                gpui_kit::component::Icon::new(kind_icon(kind))
                    .size(px(15.))
                    .text_color(p.accent),
            ),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .id(id.into())
                        .flex()
                        .items_center()
                        .gap_1()
                        .text_sm()
                        .text_color(p.ink)
                        .cursor_pointer()
                        .hover(move |d| d.text_color(ink).underline())
                        .child(name.to_string())
                        .child(
                            gpui_kit::component::Icon::new(
                                gpui_kit::assets::IconName::ExternalLink,
                            )
                            .size(px(11.))
                            .text_color(p.faint),
                        )
                        .on_click(move |_, _, cx| {
                            cx.stop_propagation();
                            cx.open_url(&link);
                        }),
                )
                .child(div().text_xs().text_color(p.muted).child(note.to_string())),
        )
        .child(
            div()
                .flex_none()
                .pt(px(2.))
                .text_xs()
                .text_color(p.muted)
                .child(right),
        )
}

/// The parts of the engine: each with its symbol, what it does, its size,
/// license and a link to where it comes from (Pistachio's download details).
pub(super) fn parts_list(
    id: &'static str,
    parts: &'static [Part],
    title: &'static str,
    p: &Palette,
) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .py_2()
        .child(
            div()
                .px_4()
                .pb_1()
                .text_xs()
                .font_medium()
                .text_color(p.muted)
                .child(title),
        )
        .children(parts.iter().enumerate().map(|(i, part)| {
            let size = part
                .size
                .map(|n| format!("about {}", size_label(n)))
                .unwrap_or_default();
            part_row(
                (id, i),
                part.kind,
                part.name,
                part.link.to_string(),
                &format!("{} · License: {}", part.note, part.license),
                size,
                p,
            )
            .px_4()
        }))
}

/// Which separation to pick, by the recording: measured on the 68-song
/// benchmark and GuitarSet (see benchmark/OVERVIEW.md).
const SEPARATION_GUIDE: [(&str, &str); 3] = [
    (
        "Most recordings",
        "Demucs. It is what Leadsheet is tuned and tested on.",
    ),
    (
        "Only a guitar playing",
        "No separation. Fastest, and there is nothing to take out.",
    ),
    (
        "The others",
        "Worth a try when a song's chords come out wrong. Six stems scores a little lower on average; fine-tuned is four times slower.",
    ),
];

/// The short answer to "which one?", above the models.
fn separation_guide(p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_2()
        .px_4()
        .py_3()
        .rounded_lg()
        .border_1()
        .border_color(p.border)
        .bg(p.surface)
        .child(
            div()
                .text_sm()
                .font_medium()
                .text_color(p.ink)
                .child("Which one?"),
        )
        .children(SEPARATION_GUIDE.iter().map(|(when, what)| {
            div()
                .w_full()
                .flex()
                .gap_3()
                .text_sm()
                .child(div().w(px(170.)).flex_none().text_color(p.ink).child(*when))
                .child(div().flex_1().min_w_0().text_color(p.muted).child(*what))
        }))
}

/// A label and four small bars, `level` of them filled.
fn meter(label: &'static str, level: u8, p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap_1p5()
        .text_xs()
        .text_color(p.faint)
        .child(label)
        .child(div().flex().gap_0p5().children((1..=4u8).map(|i| {
            div()
                .w(px(10.))
                .h(px(4.))
                .rounded_sm()
                .bg(if i <= level { p.accent } else { p.chip })
        })))
}
