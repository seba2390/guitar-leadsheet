//! The new-version dialog, as in Pistachio: shown at launch when GitHub has a
//! newer release (and from Leadsheet ▸ Check for Updates…), with what changed
//! and a Download button that fetches and installs it.

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{Disableable as _, WindowExt as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use super::AppView;
use crate::components::size_label;
use crate::palette::Palette;
use crate::update::{self, Installed, Release};

/// Where an offered update stands.
#[derive(Default)]
pub enum UpdateState {
    #[default]
    None,
    Available(Release),
    Downloading(Release),
    Done(Release, Installed),
    Failed(Release, String),
}

impl UpdateState {
    fn release(&self) -> Option<&Release> {
        match self {
            UpdateState::None => None,
            UpdateState::Available(r)
            | UpdateState::Downloading(r)
            | UpdateState::Done(r, _)
            | UpdateState::Failed(r, _) => Some(r),
        }
    }
}

impl AppView {
    /// Asks GitHub for the newest release. At launch (`asked` false) only a
    /// newer, not skipped version shows; from the menu every answer does.
    pub(super) fn check_for_updates(
        &mut self,
        asked: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if matches!(self.update, UpdateState::Downloading(_)) {
            self.show_update(window, cx);
            return;
        }
        let latest = cx.background_spawn(async { update::latest() });
        cx.spawn_in(window, async move |this, cx| {
            let result = latest.await;
            let _ = this.update_in(cx, |this, window, cx| match result {
                Ok(r) if update::newer(&r.version, &update::current()) => {
                    if !asked && this.settings.skipped_version.as_deref() == Some(&r.version) {
                        return;
                    }
                    this.update = UpdateState::Available(r);
                    this.show_update(window, cx);
                }
                Ok(_) if asked => {
                    let detail = format!("You have the newest version, {}.", update::current());
                    let _answer = window.prompt(
                        PromptLevel::Info,
                        "Leadsheet is up to date",
                        Some(&detail),
                        &["OK"],
                        cx,
                    );
                }
                Err(e) if asked => {
                    let detail = format!("{e:#}");
                    let _answer = window.prompt(
                        PromptLevel::Warning,
                        "Couldn't check for updates",
                        Some(&detail),
                        &["OK"],
                        cx,
                    );
                }
                _ => {}
            });
        })
        .detach();
    }

    /// Downloads the offered release and puts it in place, the dialog showing
    /// how far it has come.
    fn download_update(&mut self, cx: &mut Context<Self>) {
        let release = match std::mem::take(&mut self.update) {
            UpdateState::Available(r) | UpdateState::Failed(r, _) => r,
            other => {
                self.update = other;
                return;
            }
        };
        let Some(asset) = release.asset.clone() else {
            cx.open_url(&release.page);
            self.update = UpdateState::Available(release);
            return;
        };
        self.update = UpdateState::Downloading(release);
        let job = cx.background_spawn(async move { update::install(&asset) });
        self._update_task = Some(cx.spawn(async move |this, cx| {
            let ticker = {
                let this = this.clone();
                let mut cx = cx.clone();
                async move {
                    loop {
                        cx.background_executor()
                            .timer(std::time::Duration::from_millis(250))
                            .await;
                        if this.update(&mut cx, |_, cx| cx.notify()).is_err() {
                            break;
                        }
                    }
                }
            };
            let result = futures_select(job, ticker).await;
            let _ = this.update(cx, |this, cx| {
                let UpdateState::Downloading(release) = std::mem::take(&mut this.update) else {
                    return;
                };
                this.update = match result {
                    Some(Ok(done)) => UpdateState::Done(release, done),
                    Some(Err(e)) => UpdateState::Failed(release, format!("{e:#}")),
                    None => UpdateState::Failed(release, "the download stopped".into()),
                };
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// The dialog itself; it follows `self.update` as it changes.
    pub(super) fn show_update(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.update.release().is_none() {
            return;
        }
        let this = cx.entity().downgrade();
        window.open_dialog(cx, move |dialog, _, cx| {
            let p = Palette::current(cx);
            let Some(view) = this.upgrade() else {
                return dialog;
            };
            let state = view.read(cx);
            let Some(release) = state.update.release().cloned() else {
                return dialog;
            };
            let busy_song = state.job.is_some();
            let v = release.version.clone();
            let size = release.asset.as_ref().map(|a| size_label(a.size));
            let (title, body, buttons): (String, AnyElement, Vec<AnyElement>) = match &state.update
            {
                UpdateState::Available(_) | UpdateState::None => {
                    let skip = {
                        let this = this.clone();
                        let v = v.clone();
                        Button::new("update-skip")
                            .ghost()
                            .label("Skip This Version")
                            .on_click(move |_, window, cx| {
                                window.close_dialog(cx);
                                let _ = this.update(cx, |view, cx| {
                                    view.settings.skipped_version = Some(v.clone());
                                    view.settings.save();
                                    view.update = UpdateState::None;
                                    cx.notify();
                                });
                            })
                    };
                    let later = Button::new("update-later")
                        .outline()
                        .label("Later")
                        .on_click(|_, window, cx| window.close_dialog(cx));
                    let download = {
                        let this = this.clone();
                        Button::new("update-download")
                            .primary()
                            .label(match &size {
                                Some(s) => format!("Download {s}"),
                                None => "Open Download Page".to_string(),
                            })
                            .on_click(move |_, _, cx| {
                                let _ = this.update(cx, |view, cx| view.download_update(cx));
                            })
                    };
                    (
                        format!("Leadsheet {v} is available"),
                        offer_body(&release, &p).into_any_element(),
                        vec![
                            div().flex_1().flex().child(skip).into_any_element(),
                            later.into_any_element(),
                            download.into_any_element(),
                        ],
                    )
                }
                UpdateState::Downloading(_) => {
                    let asset = release.asset.clone();
                    let (got, total) = asset
                        .as_ref()
                        .map(|a| (update::downloaded(a).min(a.size), a.size))
                        .unwrap_or((0, 0));
                    let unpacking = total > 0 && got >= total;
                    let hide = Button::new("update-hide")
                        .outline()
                        .label("Hide")
                        .on_click(|_, window, cx| window.close_dialog(cx));
                    let wait = Button::new("update-wait")
                        .primary()
                        .label(if unpacking {
                            "Installing…"
                        } else {
                            "Downloading…"
                        })
                        .disabled(true);
                    (
                        format!("Downloading Leadsheet {v}"),
                        progress(got, total, unpacking, &p).into_any_element(),
                        vec![hide.into_any_element(), wait.into_any_element()],
                    )
                }
                UpdateState::Done(_, Installed::Replaced(bundle)) => {
                    let bundle = bundle.clone();
                    let later = Button::new("update-later")
                        .outline()
                        .label("Later")
                        .on_click(|_, window, cx| window.close_dialog(cx));
                    let restart = Button::new("update-restart")
                        .primary()
                        .label("Restart Now")
                        .on_click(move |_, _, cx| {
                            update::relaunch(&bundle);
                            cx.quit();
                        });
                    let mut text = format!(
                        "Leadsheet {v} is installed. It opens the next time Leadsheet starts."
                    );
                    if busy_song {
                        text.push_str(" Restarting now stops the song being transcribed.");
                    }
                    (
                        format!("Leadsheet {v} is ready"),
                        note(text, &p).into_any_element(),
                        vec![later.into_any_element(), restart.into_any_element()],
                    )
                }
                UpdateState::Done(_, Installed::Saved(file)) => {
                    let file = file.clone();
                    let name = file
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let how = if cfg!(target_os = "macos") {
                        "Open it and drag Leadsheet into Applications, in place of this one."
                    } else if name.ends_with(".tar.gz") {
                        "Unpack it and run the leadsheet inside, in place of this one."
                    } else {
                        "Open it to install it with your software installer."
                    };
                    let done = Button::new("update-done")
                        .outline()
                        .label("Done")
                        .on_click(|_, window, cx| window.close_dialog(cx));
                    let open = Button::new("update-open").primary().label("Open").on_click(
                        move |_, window, cx| {
                            update::open_saved(&file);
                            window.close_dialog(cx);
                        },
                    );
                    (
                        format!("Leadsheet {v} is downloaded"),
                        note(format!("{name} is in your Downloads folder. {how}"), &p)
                            .into_any_element(),
                        vec![done.into_any_element(), open.into_any_element()],
                    )
                }
                UpdateState::Failed(_, error) => {
                    let page = release.page.clone();
                    let close = Button::new("update-close")
                        .outline()
                        .label("Close")
                        .on_click(|_, window, cx| window.close_dialog(cx));
                    let site = Button::new("update-page")
                        .outline()
                        .label("Open Download Page")
                        .on_click(move |_, _, cx| cx.open_url(&page));
                    let retry = {
                        let this = this.clone();
                        Button::new("update-retry")
                            .primary()
                            .label("Try Again")
                            .on_click(move |_, _, cx| {
                                let _ = this.update(cx, |view, cx| view.download_update(cx));
                            })
                    };
                    (
                        "The update didn't work".to_string(),
                        note(format!("Leadsheet {v} couldn't be installed: {error}."), &p)
                            .into_any_element(),
                        vec![
                            div().flex_1().flex().child(site).into_any_element(),
                            close.into_any_element(),
                            retry.into_any_element(),
                        ],
                    )
                }
            };
            dialog.title(title).w(px(520.)).child(body).footer(
                div()
                    .flex()
                    .w_full()
                    .items_center()
                    .justify_end()
                    .gap_2()
                    .children(buttons),
            )
        });
    }
}

/// The offer: which version this is, the download's size, and what changed.
fn offer_body(release: &Release, p: &Palette) -> impl IntoElement {
    let mut line = format!("You have {}.", update::current());
    if let Some(a) = &release.asset {
        line.push_str(&format!(" The download is {}.", size_label(a.size)));
    }
    div()
        .flex()
        .flex_col()
        .gap_3()
        .child(div().text_sm().text_color(p.muted).child(line))
        .when(!release.notes.is_empty(), |el| {
            el.child(
                div()
                    .id("update-notes")
                    .max_h(px(260.))
                    .overflow_y_scroll()
                    .rounded_lg()
                    .border_1()
                    .border_color(p.border)
                    .bg(p.sunken)
                    .px_4()
                    .py_3()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .text_sm()
                    .text_color(p.ink)
                    .children(release.notes.lines().map(|l| {
                        if l.is_empty() {
                            div().h_1()
                        } else {
                            div().child(l.to_string())
                        }
                    })),
            )
        })
}

fn note(text: String, p: &Palette) -> impl IntoElement {
    div().text_sm().text_color(p.muted).child(text)
}

/// A bar for how much has arrived.
fn progress(got: u64, total: u64, unpacking: bool, p: &Palette) -> impl IntoElement {
    let share = if total > 0 {
        (got as f32 / total as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let label = if unpacking {
        "Putting the new version in place…".to_string()
    } else if total > 0 {
        format!("{} of {}", size_label(got), size_label(total))
    } else {
        "Starting…".to_string()
    };
    div()
        .flex()
        .flex_col()
        .gap_2()
        .child(
            div().h(px(6.)).w_full().rounded_full().bg(p.chip).child(
                div()
                    .h_full()
                    .rounded_full()
                    .bg(p.accent)
                    .w(relative(share)),
            ),
        )
        .child(div().text_sm().text_color(p.muted).child(label))
}

/// Runs `job` while `ticker` keeps the dialog fresh; the job's answer, or
/// `None` when the ticker stops first (the window went away).
async fn futures_select<T>(
    job: impl std::future::Future<Output = T>,
    ticker: impl std::future::Future<Output = ()>,
) -> Option<T> {
    use std::pin::pin;
    use std::task::Poll;
    let mut job = pin!(job);
    let mut ticker = pin!(ticker);
    std::future::poll_fn(|cx| {
        if let Poll::Ready(v) = job.as_mut().poll(cx) {
            return Poll::Ready(Some(v));
        }
        if ticker.as_mut().poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        Poll::Pending
    })
    .await
}
