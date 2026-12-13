//! The app's colors: warm paper and ink in light mode, warm charcoal in dark,
//! with an amber accent (think spruce top and rosewood). Applied on top of
//! gpui-component's themes so its buttons and spinners match.

use gpui_kit::component::{ActiveTheme as _, Theme, ThemeMode, ThemeTokens};
use gpui_kit::*;

#[derive(Clone, Copy)]
pub struct Palette {
    pub bg: Hsla,
    pub surface: Hsla,
    pub surface_alt: Hsla,
    pub border: Hsla,
    pub ink: Hsla,
    pub muted: Hsla,
    pub faint: Hsla,
    pub accent: Hsla,
    pub accent_hover: Hsla,
    pub accent_soft: Hsla,
    pub on_accent: Hsla,
    pub success: Hsla,
    pub danger: Hsla,
    pub shadow: Hsla,
}

fn c(hex: u32) -> Hsla {
    rgb(hex).into()
}

impl Palette {
    pub fn light() -> Self {
        let accent = c(0xC2_5E_24);
        Self {
            bg: c(0xF6_F1_E9),
            surface: c(0xFF_FD_F8),
            surface_alt: c(0xEE_E6_D9),
            border: c(0xE2_D7_C6),
            ink: c(0x1F_19_13),
            muted: c(0x76_6A_5C),
            faint: c(0xB3_A6_95),
            accent,
            accent_hover: c(0xAD_50_1A),
            accent_soft: accent.opacity(0.11),
            on_accent: c(0xFF_F8_EF),
            success: c(0x3E_8E_5A),
            danger: c(0xB9_3A_2E),
            shadow: c(0x5A_3E_1E).opacity(0.08),
        }
    }

    pub fn dark() -> Self {
        let accent = c(0xF0_96_4C);
        Self {
            bg: c(0x14_11_0E),
            surface: c(0x1C_18_14),
            surface_alt: c(0x27_21_1B),
            border: c(0x31_2A_22),
            ink: c(0xF3_EC_E2),
            muted: c(0xA6_99_88),
            faint: c(0x6A_5F_52),
            accent,
            accent_hover: c(0xF6_A9_68),
            accent_soft: accent.opacity(0.14),
            on_accent: c(0x1C_12_09),
            success: c(0x6F_C2_8A),
            danger: c(0xEF_7A_6B),
            shadow: c(0x00_00_00).opacity(0.35),
        }
    }

    pub fn current(cx: &App) -> Self {
        if cx.theme().mode.is_dark() { Self::dark() } else { Self::light() }
    }

    /// A soft, low card shadow.
    pub fn card_shadow(&self) -> Vec<BoxShadow> {
        vec![BoxShadow {
            color: self.shadow,
            offset: point(px(0.), px(2.)),
            blur_radius: px(10.),
            spread_radius: px(0.),
            inset: false,
        }]
    }
}

/// Switch light/dark and repaint gpui-component's tokens with our palette.
pub fn apply(dark: bool, window: &mut Window, cx: &mut App) {
    Theme::change(if dark { ThemeMode::Dark } else { ThemeMode::Light }, Some(window), cx);
    let p = if dark { Palette::dark() } else { Palette::light() };
    let t = &mut Theme::global_mut(cx).colors;
    t.background = p.bg;
    t.foreground = p.ink;
    t.border = p.border;
    t.muted = p.surface_alt;
    t.muted_foreground = p.muted;
    t.title_bar = p.bg;
    t.title_bar_border = p.bg;
    t.ring = p.accent;
    t.primary = p.accent;
    t.primary_hover = p.accent_hover;
    t.primary_active = p.accent_hover;
    t.primary_foreground = p.on_accent;
    t.button_primary = p.accent;
    t.button_primary_hover = p.accent_hover;
    t.button_primary_active = p.accent_hover;
    t.button_primary_foreground = p.on_accent;
    t.secondary = p.surface_alt;
    t.secondary_hover = p.border;
    t.secondary_active = p.border;
    t.secondary_foreground = p.ink;
    t.accent = p.surface_alt;
    t.accent_foreground = p.ink;
    t.popover = p.surface;
    t.popover_foreground = p.ink;
    // Buttons read resolved tokens, not the raw colors: rebuild them.
    let theme = Theme::global_mut(cx);
    theme.tokens = ThemeTokens::from(&theme.colors);
    window.refresh();
}
