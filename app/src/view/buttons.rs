//! The buttons Settings and its dialogs use, so that each kind looks and
//! answers the pointer the same everywhere: an ordinary action is filled at
//! rest and clearly lighter under the pointer, the one main action of a row is
//! solid green, and Remove is tinted red, more so under the pointer.

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonCustomVariant, ButtonVariants as _};
use gpui_kit::component::{Sizable as _, StyledExt as _};
use gpui_kit::*;

use crate::palette::Palette;

fn dark(p: &Palette) -> bool {
    p.bg.l < 0.5
}

/// An ordinary action (Use, Show folder, Cancel).
pub fn secondary(id: impl Into<ElementId>, p: &Palette, cx: &App) -> Button {
    let d = dark(p);
    // The kit fills a custom button with its color at 20% at rest.
    Button::new(id).small().custom(
        ButtonCustomVariant::new(cx)
            .color(p.ink.opacity(if d { 0.55 } else { 0.35 }))
            .foreground(p.ink)
            .hover(p.ink.opacity(if d { 0.2 } else { 0.13 }))
            .active(p.ink.opacity(if d { 0.27 } else { 0.18 })),
    )
}

/// The main action of a row or dialog (Download, Set up).
pub fn main_action(id: impl Into<ElementId>) -> Button {
    Button::new(id).small().primary()
}

/// Removing something: red text, a red wash under the pointer.
pub fn remove(id: impl Into<ElementId>, p: &Palette, cx: &App) -> Button {
    Button::new(id).small().icon(IconName::Trash).custom(
        ButtonCustomVariant::new(cx)
            .foreground(p.danger)
            .hover(p.danger.opacity(0.16))
            .active(p.danger.opacity(0.26)),
    )
}

/// "In use": a status, not a button.
pub fn in_use(p: &Palette) -> impl IntoElement {
    div()
        .flex()
        .items_center()
        .gap_1()
        .px_2()
        .py_0p5()
        .rounded_full()
        .bg(p.accent.opacity(0.15))
        .text_color(p.accent)
        .text_xs()
        .font_medium()
        .child(
            gpui_kit::component::Icon::new(IconName::Check)
                .size(px(12.))
                .text_color(p.accent),
        )
        .child("In use")
}
