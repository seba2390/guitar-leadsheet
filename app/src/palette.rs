//! The app's colors: "Sage". Neutral greys carry the interface; the green is
//! kept for the one primary action and the brand mark. Applied on top of
//! gpui-component's themes so its buttons, inputs and spinners match.

use gpui_kit::component::{ActiveTheme as _, Theme, ThemeMode, ThemeTokens};
use gpui_kit::*;

#[derive(Clone, Copy)]
pub struct Palette {
    /// The main area.
    pub bg: Hsla,
    /// The sidebar.
    pub sidebar: Hsla,
    /// Raised things: inputs, the page behind a chord.
    pub surface: Hsla,
    /// Behind the PDF's pages.
    pub sunken: Hsla,
    /// The selected sidebar row; hover.
    pub selected: Hsla,
    pub hover: Hsla,
    /// The chosen option of a segmented control.
    pub chip: Hsla,
    pub border: Hsla,
    pub ink: Hsla,
    pub muted: Hsla,
    pub faint: Hsla,
    pub accent: Hsla,
    pub accent_hover: Hsla,
    pub on_accent: Hsla,
    pub danger: Hsla,
    /// The four roots a song uses most, and all others.
    pub chords: [Hsla; 4],
    pub chord_other: Hsla,
    shadow: Hsla,
}

fn c(hex: u32) -> Hsla {
    rgb(hex).into()
}

#[allow(clippy::mistyped_literal_suffixes)] // 0xRR_GG_BB reads as a colour
impl Palette {
    pub fn light() -> Self {
        Self {
            bg: c(0xF7_F7_F5),
            sidebar: c(0xF0_F0_ED),
            surface: c(0xFF_FF_FF),
            sunken: c(0xEC_EC_E8),
            selected: c(0xE4_E6_E0),
            hover: c(0xE9_EA_E6),
            chip: c(0xFF_FF_FF),
            border: c(0xE3_E3_DE),
            ink: c(0x1B_1C_1A),
            muted: c(0x6E_70_6B),
            faint: c(0xA3_A5_9F),
            accent: c(0x55_70_5C),
            accent_hover: c(0x48_61_4F),
            on_accent: c(0xFF_FF_FF),
            danger: c(0xB0_3A_30),
            chords: [c(0x4F_8B_73), c(0xD0_98_2F), c(0x55_82_BF), c(0xC2_61_57)],
            chord_other: c(0xC3_C7_C4),
            shadow: c(0x1B_1C_1A).opacity(0.10),
        }
    }

    pub fn dark() -> Self {
        Self {
            bg: c(0x16_17_16),
            sidebar: c(0x12_13_12),
            surface: c(0x1D_1E_1C),
            sunken: c(0x0E_0F_0E),
            selected: c(0x25_28_24),
            hover: c(0x1F_21_1E),
            chip: c(0x2D_30_2C),
            border: c(0x2A_2C_29),
            ink: c(0xE9_EA_E6),
            muted: c(0x9C_9E_98),
            faint: c(0x66_69_62),
            accent: c(0x8F_AE_96),
            accent_hover: c(0xA2_BF_A8),
            on_accent: c(0x13_1A_15),
            danger: c(0xE5_80_72),
            chords: [c(0x8F_B8_9A), c(0xE0_B4_65), c(0x86_AE_DE), c(0xD9_8F_86)],
            chord_other: c(0x4D_51_4C),
            shadow: c(0x00_00_00).opacity(0.45),
        }
    }

    pub fn current(cx: &App) -> Self {
        if cx.theme().mode.is_dark() {
            Self::dark()
        } else {
            Self::light()
        }
    }

    /// The shadow of a PDF page.
    pub fn page_shadow(&self) -> Vec<BoxShadow> {
        vec![
            BoxShadow {
                color: self.shadow,
                offset: point(px(0.), px(1.)),
                blur_radius: px(3.),
                spread_radius: px(0.),
                inset: false,
            },
            BoxShadow {
                color: self.shadow.opacity(0.5),
                offset: point(px(0.), px(8.)),
                blur_radius: px(24.),
                spread_radius: px(0.),
                inset: false,
            },
        ]
    }
}

/// Switch light/dark and repaint gpui-component's tokens with our palette.
pub fn apply(dark: bool, window: &mut Window, cx: &mut App) {
    Theme::change(
        if dark {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        },
        Some(window),
        cx,
    );
    let p = if dark {
        Palette::dark()
    } else {
        Palette::light()
    };
    let t = &mut Theme::global_mut(cx).colors;
    t.background = p.bg;
    t.foreground = p.ink;
    t.border = p.border;
    t.input = p.border;
    t.muted = p.hover;
    t.muted_foreground = p.muted;
    t.title_bar = p.bg;
    t.title_bar_border = gpui_kit::transparent_black();
    t.ring = p.accent;
    t.primary = p.accent;
    t.primary_hover = p.accent_hover;
    t.primary_active = p.accent_hover;
    t.primary_foreground = p.on_accent;
    t.button_primary = p.accent;
    t.button_primary_hover = p.accent_hover;
    t.button_primary_active = p.accent_hover;
    t.button_primary_foreground = p.on_accent;
    t.secondary = p.surface;
    t.secondary_hover = p.hover;
    t.secondary_active = p.selected;
    t.secondary_foreground = p.ink;
    t.accent = p.hover;
    t.accent_foreground = p.ink;
    t.popover = p.surface;
    t.popover_foreground = p.ink;
    t.list_active = p.selected;
    t.list_hover = p.hover;
    t.scrollbar = gpui_kit::transparent_black();
    // Buttons read resolved tokens, not the raw colors: rebuild them.
    let theme = Theme::global_mut(cx);
    theme.tokens = ThemeTokens::from(&theme.colors);
    window.refresh();
}
