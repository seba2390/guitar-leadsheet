//! After a crash: at the next launch, what happened and a button that opens
//! it as a GitHub issue, filled in. A song that fails offers the same button.

use gpui_kit::component::WindowExt as _;
use gpui_kit::*;

use super::{AppView, MONO, buttons};
use crate::diagnostics::{self, Report};
use crate::palette::Palette;

impl AppView {
    /// The dialog for the previous run's crash, once the window is up.
    pub fn show_crash(&mut self, report: Report, window: &mut Window, cx: &mut Context<Self>) {
        cx.spawn_in(window, async move |this, cx| {
            let _ = this.update_in(cx, |this, window, cx| {
                this.open_crash_dialog(report, window, cx)
            });
        })
        .detach();
    }

    fn open_crash_dialog(&mut self, report: Report, window: &mut Window, cx: &mut Context<Self>) {
        window.open_dialog(cx, move |dialog, _, cx| {
            let p = Palette::current(cx);
            let report = report.clone();
            let url = diagnostics::issue_url(&report);
            dialog
                .title("Leadsheet quit unexpectedly")
                .w(px(600.))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_3()
                        .child(
                            div()
                                .text_sm()
                                .text_color(p.ink)
                                .child(report.title.clone()),
                        )
                        .child(div().text_sm().text_color(p.muted).child(
                            "Sorry about that. Would you report it? Report on GitHub opens a \
                             new issue in your browser with the report below filled in. You \
                             can read and change it there before you send it; nothing is sent \
                             without you.",
                        ))
                        .child(details_box("crash-details", &report.details, &p)),
                )
                .footer(
                    div()
                        .flex()
                        .w_full()
                        .items_center()
                        .gap_2()
                        .child(
                            div().flex_1().flex().child(
                                buttons::secondary("crash-log", &p, cx)
                                    .label("Show log")
                                    .on_click(|_, _, cx| {
                                        cx.open_with_system(&diagnostics::log_dir())
                                    }),
                            ),
                        )
                        .child(
                            buttons::secondary("crash-later", &p, cx)
                                .label("Not now")
                                .on_click(|_, window, cx| window.close_dialog(cx)),
                        )
                        .child(
                            buttons::main_action("crash-report")
                                .label("Report on GitHub")
                                .on_click(move |_, window, cx| {
                                    diagnostics::info("opened a crash report on GitHub");
                                    cx.open_url(&url);
                                    window.close_dialog(cx);
                                }),
                        ),
                )
        });
    }
}

/// The report itself, scrollable, in the code font.
fn details_box(id: &'static str, text: &str, p: &Palette) -> impl IntoElement {
    div()
        .id(id)
        .max_h(px(240.))
        .overflow_y_scroll()
        .rounded_lg()
        .border_1()
        .border_color(p.border)
        .bg(p.sunken)
        .px_3()
        .py_2()
        .font_family(MONO)
        .text_xs()
        .text_color(p.muted)
        .children(text.lines().map(|l| div().child(l.to_string())))
}

/// "Report on GitHub" under a failure the app caught (a song, the setup).
pub fn report_button(
    id: &'static str,
    title: &str,
    message: &str,
    p: &Palette,
    cx: &App,
) -> impl IntoElement {
    let (title, message) = (title.to_string(), message.to_string());
    div().flex().child(
        buttons::secondary(id, p, cx)
            .label("Report on GitHub")
            .on_click(move |_, _, cx| {
                diagnostics::info("opened a problem report on GitHub");
                let report = diagnostics::problem_report(&title, &message);
                cx.open_url(&diagnostics::issue_url(&report));
            }),
    )
}
