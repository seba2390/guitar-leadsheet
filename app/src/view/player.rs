//! Playing the song: the bar at the foot of the Song page with its buttons,
//! and under the map a slider with two knobs for the bars to play.

use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui_kit::assets::IconName;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{Icon, StyledExt as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use super::song::{MARGIN, OpenSong};
use super::{AppView, Page};
use crate::palette::Palette;
use crate::player::{Bank, Pcm, Player, Source};
use crate::settings::Guitar;

const KNOB: f32 = 26.;
const RAIL_H: f32 = 32.;
/// In percent.
const SPEEDS: std::ops::RangeInclusive<i32> = 40..=120;
/// How long the sound card stays open after the last sound.
const LINGER: Duration = Duration::from_millis(1500);

/// The state of the player's controls.
#[derive(Default)]
pub(in crate::view) struct Controls {
    drag: Option<Drag>,
    /// The knob the arrow keys move: the one touched last.
    knob: Option<Grip>,
    menu: Option<Menu>,
    /// The guitar that is loaded or loading.
    guitar: Option<Guitar>,
    /// The recording is loaded or loading.
    song: bool,
    trouble: Option<String>,
    /// Where the speed slider was last painted.
    speed: Rc<Cell<Bounds<Pixels>>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Grip {
    First,
    Last,
    /// The line between the knobs moves both.
    Both,
    Speed,
}

struct Drag {
    grip: Grip,
    from: Pixels,
    bars: (i32, i32),
}

#[derive(Clone, Copy, PartialEq)]
enum Menu {
    Speed,
    Guitar,
}

/// Where the bars end up when a knob is dragged by some bars.
fn dragged(grip: Grip, (first, last): (i32, i32), by: i32, all: (i32, i32)) -> (i32, i32) {
    match grip {
        Grip::First => ((first + by).clamp(all.0, last), last),
        Grip::Last => (first, (last + by).clamp(first, all.1)),
        Grip::Both => {
            let by = by.clamp(all.0 - first, all.1 - last);
            (first + by, last + by)
        }
        Grip::Speed => (first, last),
    }
}

/// How far each knob moves outward so that the two never cover each other.
fn apart(gap: f32) -> f32 {
    (KNOB + 10. - gap).max(0.) / 2.
}

fn own_icon(path: &'static str) -> Icon {
    Icon::empty().path(path)
}

impl AppView {
    fn player(&mut self) -> Option<&mut Player> {
        self.open.as_mut()?.player.as_mut()
    }

    // ---------------------------------------------------------------- playing

    pub(super) fn toggle_play(&mut self, cx: &mut Context<Self>) {
        self.load_sound(cx);
        let Some(song) = &mut self.open else { return };
        let Some(player) = &mut song.player else {
            return;
        };
        let playing = player.mixer().playing();
        if playing {
            player.mixer().pause();
        } else {
            song.controls.trouble = None;
            if let Err(e) = player.play() {
                crate::diagnostics::error(format!("sound output: {e:#}"));
                song.controls.trouble = Some(format!("Couldn't play sound: {e}"));
            } else {
                self.follow_song(cx);
            }
        }
        cx.notify();
    }

    /// Moves the page along with the song until it has been quiet for a while.
    fn follow_song(&mut self, cx: &mut Context<Self>) {
        self._playing = Some(cx.spawn(async move |this, cx| {
            let mut quiet = None;
            loop {
                (cx.background_executor())
                    .timer(Duration::from_millis(33))
                    .await;
                let on = this.update(cx, |this, cx| {
                    let here = matches!(this.page, Page::Song(_));
                    let view = this.shown_view();
                    let Some(song) = &mut this.open else {
                        return false;
                    };
                    let Some(player) = &mut song.player else {
                        return false;
                    };
                    if player.lost() || !here {
                        player.close();
                        cx.notify();
                        return false;
                    }
                    if player.mixer().playing() {
                        quiet = None;
                        song.follow(view);
                        cx.notify();
                        return true;
                    }
                    if quiet.is_none() {
                        cx.notify(); // it stopped at the end by itself
                    }
                    if quiet.get_or_insert_with(Instant::now).elapsed() > LINGER {
                        player.close();
                        return false;
                    }
                    true
                });
                if !on.unwrap_or(false) {
                    break;
                }
            }
        }));
    }

    /// Loads what the chosen source plays with, away from the page.
    fn load_sound(&mut self, cx: &mut Context<Self>) {
        let guitar = self.settings.guitar;
        let Some(song) = &mut self.open else { return };
        let Some(player) = &song.player else { return };
        let dir = song.dir.clone();
        if player.mixer().source() == Source::Song {
            let Some(file) = player.recording().map(|p| p.to_path_buf()) else {
                return;
            };
            if std::mem::replace(&mut song.controls.song, true) {
                return;
            }
            let load = cx.background_spawn(async move { Pcm::load(&file) });
            cx.spawn(async move |this, cx| {
                let loaded = load.await;
                let _ = this.update(cx, |this, cx| {
                    let Some(song) = this.open.as_mut().filter(|s| s.dir == dir) else {
                        return;
                    };
                    match (loaded, &song.player) {
                        (Ok(pcm), Some(player)) => player.mixer().song = Some(pcm.into()),
                        (Err(e), Some(player)) => {
                            player.mixer().pause();
                            song.controls.song = false;
                            song.controls.trouble =
                                Some(format!("Couldn't read the recording: {e}"));
                        }
                        _ => {}
                    }
                    cx.notify();
                });
            })
            .detach();
        } else if song.controls.guitar.replace(guitar) != Some(guitar) {
            let load = cx.background_spawn(async move { Bank::load(guitar) });
            cx.spawn(async move |this, cx| {
                let loaded = load.await;
                let _ = this.update(cx, |this, cx| {
                    let Some(song) = this.open.as_mut().filter(|s| s.dir == dir) else {
                        return;
                    };
                    // another guitar may have been chosen since
                    if song.controls.guitar == Some(guitar)
                        && let Some(player) = &song.player
                    {
                        match loaded {
                            Ok(bank) => player.mixer().set_bank(Some(bank.into())),
                            Err(e) => {
                                song.controls.trouble =
                                    Some(format!("Couldn't load the guitar: {e}"));
                            }
                        }
                    }
                    cx.notify();
                });
            })
            .detach();
        }
    }

    /// Goes to a bar; one outside the chosen bars is added to them.
    pub(super) fn play_from(&mut self, bar: i32) {
        let Some(song) = &mut self.open else { return };
        song.controls.knob = None;
        let Some(player) = &mut song.player else {
            return;
        };
        let (first, last) = (*player.bars().start(), *player.bars().end());
        if bar < first || bar > last {
            player.set_bars(first.min(bar), last.max(bar));
            player.apply_bars();
        }
        player.seek_bar(bar);
    }

    /// The next bar, or the start of this one and then the one before.
    fn step(&mut self, by: i32, cx: &mut Context<Self>) {
        let view = self.shown_view();
        if let Some(song) = &mut self.open
            && let Some(player) = &song.player
        {
            let (bar, within) = player.now();
            let to = match by {
                1 => bar + 1,
                _ if within > 0.15 => bar,
                _ => bar - 1,
            };
            player.seek_bar(to.clamp(*player.bars().start(), *player.bars().end()));
            song.follow(view);
        }
        cx.notify();
    }

    fn set_source(&mut self, source: Source, cx: &mut Context<Self>) {
        if let Some(player) = self.player() {
            player.mixer().set_source(source);
        }
        self.load_sound(cx);
        cx.notify();
    }

    fn set_speed(&mut self, percent: i32, cx: &mut Context<Self>) {
        if let Some(player) = self.player() {
            player.mixer().set_speed(f64::from(percent) / 100.);
        }
        cx.notify();
    }

    fn set_guitar(&mut self, guitar: Guitar, cx: &mut Context<Self>) {
        self.settings.guitar = guitar;
        self.settings.save();
        self.load_sound(cx);
        cx.notify();
    }

    fn set_bars(&mut self, (first, last): (i32, i32), cx: &mut Context<Self>) {
        let view = self.shown_view();
        if let Some(song) = &mut self.open
            && let Some(player) = &mut song.player
        {
            player.set_bars(first, last);
            player.apply_bars();
            song.follow(view);
        }
        cx.notify();
    }

    /// Space plays and pauses; the arrows move the knob touched last, or else
    /// go from bar to bar.
    pub(super) fn song_key(&mut self, e: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let m = e.keystroke.modifiers;
        if m.platform || m.control || m.alt {
            return;
        }
        let Some(song) = &mut self.open else { return };
        let Some(player) = &song.player else { return };
        let by = match e.keystroke.key.as_str() {
            "space" if !e.is_held => {
                self.toggle_play(cx);
                return cx.stop_propagation();
            }
            "escape" => {
                song.controls.menu = None;
                song.controls.knob = None;
                cx.notify();
                return;
            }
            "left" => -1,
            "right" => 1,
            _ => return,
        };
        cx.stop_propagation();
        let (bars, all) = (ends(player.bars()), ends(player.all()));
        match song.controls.knob {
            Some(knob) => self.set_bars(dragged(knob, bars, by, all), cx),
            None => self.step(by, cx),
        }
    }

    // --------------------------------------------------------------- dragging

    fn grab(
        &mut self,
        grip: Grip,
        e: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // a knob lies on the line between the two, which must not be grabbed too
        cx.stop_propagation();
        self.song_focus.focus(window, cx);
        if let Some(song) = &mut self.open
            && let Some(player) = &song.player
        {
            song.controls.drag = Some(Drag {
                grip,
                from: e.position.x,
                bars: ends(player.bars()),
            });
            song.controls.knob = Some(grip).filter(|g| matches!(g, Grip::First | Grip::Last));
        }
        self.drag_to(e.position, None, cx);
    }

    /// `bar_w`: how wide a bar is on the slider, when a knob is dragged.
    fn drag_to(&mut self, at: Point<Pixels>, bar_w: Option<f32>, cx: &mut Context<Self>) {
        let Some(song) = &mut self.open else { return };
        let (Some(drag), Some(player)) = (&song.controls.drag, &mut song.player) else {
            return;
        };
        if drag.grip == Grip::Speed {
            let area = song.controls.speed.get();
            let along = ((at.x - area.left()) / area.size.width.max(px(1.))).clamp(0., 1.);
            let (low, high) = ends(&SPEEDS);
            let steps = (along * ((high - low) / 5) as f32).round() as i32;
            self.set_speed(low + steps * 5, cx);
        } else if let Some(bar_w) = bar_w {
            let by = (f32::from(at.x - drag.from) / bar_w).round() as i32;
            let bars = dragged(drag.grip, drag.bars, by, ends(player.all()));
            if bars != ends(player.bars()) {
                player.set_bars(bars.0, bars.1);
                cx.notify();
            }
        }
    }

    fn drop_knob(&mut self, cx: &mut Context<Self>) {
        let Some(song) = &mut self.open else { return };
        let grip = song.controls.drag.take().map(|d| d.grip);
        if let Some(player) = &song.player
            && grip.is_some_and(|g| g != Grip::Speed)
        {
            let bars = ends(player.bars());
            self.set_bars(bars, cx);
        }
    }

    // ------------------------------------------------------------- the slider

    /// Under the map: a knob at the first and at the last bar to play.
    pub(super) fn bar_slider(
        &self,
        song: &OpenSong,
        player: &Player,
        width: f32,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let (all, bars) = (ends(player.all()), ends(player.bars()));
        let bar_w = width / (all.1 - all.0 + 1) as f32;
        let (left, right) = (
            (bars.0 - all.0) as f32 * bar_w,
            (bars.1 + 1 - all.0) as f32 * bar_w,
        );
        let out = apart(right - left);
        let held = |grip| {
            let drags = song.controls.drag.as_ref().is_some_and(|d| d.grip == grip);
            (drags, song.controls.knob == Some(grip))
        };
        let knob = |id: &'static str, grip: Grip, number: i32, x: f32, cx: &mut Context<Self>| {
            let (drags, chosen) = held(grip);
            let bright = p.accent_hover;
            let w = if number.abs() > 99 { 34. } else { KNOB };
            div()
                .id(id)
                .absolute()
                .top(px(3.))
                .left(px(x - w / 2.))
                .w(px(w))
                .h(px(KNOB))
                .rounded_full()
                .flex()
                .items_center()
                .justify_center()
                .bg(if drags { bright } else { p.accent })
                .border_2()
                .border_color(if chosen { p.ink } else { p.bg })
                .text_size(px(11.5))
                .font_semibold()
                .text_color(p.on_accent)
                .cursor(CursorStyle::ResizeLeftRight)
                .hover(move |d| d.bg(bright))
                .child(number.to_string())
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, e, w, cx| this.grab(grip, e, w, cx)),
                )
        };
        let first = knob("first-bar", Grip::First, bars.0, left - out, cx);
        let last = knob("last-bar", Grip::Last, bars.1, right + out, cx);
        let view = cx.entity();
        // the pointer may leave the slider, or the window, with a knob in hand
        let follow = canvas(
            |_, _, _| (),
            move |_, (), window, _| {
                let moving = view.clone();
                window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                    if phase == DispatchPhase::Capture {
                        moving.update(cx, |this, cx| {
                            if e.pressed_button == Some(MouseButton::Left) {
                                this.drag_to(e.position, Some(bar_w), cx);
                            } else {
                                this.drop_knob(cx);
                            }
                        });
                    }
                });
                window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                    if phase == DispatchPhase::Capture {
                        view.update(cx, |this, cx| this.drop_knob(cx));
                    }
                });
            },
        )
        .absolute()
        .size_0();
        let line = |color: Hsla| {
            div()
                .absolute()
                .top(px(3. + KNOB / 2. - 2.))
                .h(px(4.))
                .rounded_full()
                .bg(color)
        };
        div()
            .flex_none()
            .relative()
            .mt_1()
            .w(px(width))
            .h(px(RAIL_H))
            .child(follow)
            .child(line(p.selected).left_0().w_full())
            .child(line(p.accent).left(px(left)).w(px(right - left)))
            .child(
                div()
                    .id("chosen-bars")
                    .absolute()
                    .top(px(6.))
                    .h(px(20.))
                    .left(px(left))
                    .w(px(right - left))
                    .cursor(CursorStyle::OpenHand)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, e, w, cx| this.grab(Grip::Both, e, w, cx)),
                    ),
            )
            .child(first)
            .child(last)
    }

    /// Beside the map's title: the bars to play, and back to all of them.
    pub(super) fn chosen_bars(
        &self,
        player: &Player,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> Option<impl IntoElement + use<>> {
        let (all, bars) = (ends(player.all()), ends(player.bars()));
        let text = match bars {
            (a, b) if a == b => format!("Bar {a}"),
            (a, b) => format!("Bars {a} to {b}"),
        };
        let ink = p.ink;
        (all != bars).then(|| {
            div()
                .flex()
                .gap_2()
                .text_xs()
                .text_color(p.muted)
                .child(text)
                .child(
                    div()
                        .id("whole-song")
                        .cursor_pointer()
                        .text_color(p.accent)
                        .font_medium()
                        .hover(move |d| d.text_color(ink))
                        .child("Whole song")
                        .on_click(cx.listener(move |this, _, _, cx| this.set_bars(all, cx))),
                )
        })
    }

    // ---------------------------------------------------------------- the bar

    pub(super) fn player_bar(
        &self,
        song: &OpenSong,
        player: &Player,
        width: f32,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let (playing, source, speed, metronome, repeat) = {
            let m = player.mixer();
            let speed = (m.speed() * 100.).round() as i32;
            (m.playing(), m.source(), speed, m.metronome, m.repeat)
        };
        let menu = song.controls.menu;
        let (tile_w, tool_w) = match width {
            w if w < 600. => (42., 42.),
            w if w < 780. => (58., 68.),
            _ => (66., 76.),
        };
        let named = tile_w > 50.;
        let hover = p.hover;
        let tile = |id: &'static str, icon: Icon, name: String, w: f32, h: f32| {
            let tip = SharedString::from(name.clone());
            div()
                .id(id)
                .flex()
                .flex_none()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(4.))
                .w(px(w))
                .h(px(h))
                .rounded(px(10.))
                .cursor_pointer()
                .text_size(px(11.5))
                .line_height(px(15.))
                .child(icon.size(px(21.)))
                .when(named, |d| d.child(name))
                .when(!named, |d| {
                    d.tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
                })
        };
        let round = |id: &'static str, icon: &'static str, size: f32| {
            div()
                .id(id)
                .flex()
                .flex_none()
                .items_center()
                .justify_center()
                .size(px(size))
                .rounded_full()
                .cursor_pointer()
                .child(own_icon(icon).size(px(size * 0.45)))
        };
        let skip = |id, icon| {
            let ink = p.ink;
            round(id, icon, 38.)
                .text_color(p.muted)
                .hover(move |d| d.bg(hover).text_color(ink))
        };
        let bright = p.accent_hover;
        let transport = div()
            .flex()
            .flex_none()
            .items_center()
            .gap_1()
            .child(
                skip("previous-bar", "icons/player-previous.svg")
                    .on_click(cx.listener(|this, _, _, cx| this.step(-1, cx))),
            )
            .child(
                round(
                    "play",
                    if playing {
                        "icons/player-pause.svg"
                    } else {
                        "icons/player-play.svg"
                    },
                    48.,
                )
                .bg(p.accent)
                .text_color(p.on_accent)
                .hover(move |d| d.bg(bright))
                .on_click(cx.listener(|this, _, _, cx| this.toggle_play(cx))),
            )
            .child(
                skip("next-bar", "icons/player-next.svg")
                    .on_click(cx.listener(|this, _, _, cx| this.step(1, cx))),
            );

        let sources = [
            (Source::Song, "Song", Icon::new(IconName::AudioLines)),
            (Source::Tab, "Tab", Icon::new(IconName::Guitar)),
            (
                Source::Chords,
                "Chords",
                own_icon("icons/player-chords.svg"),
            ),
        ];
        let sources = sources
            .into_iter()
            .filter(|(s, _, _)| player.offers(*s))
            .map(|(s, name, icon)| {
                let on = s == source;
                let icon = icon.text_color(if on { p.accent } else { p.muted });
                tile(name, icon, name.into(), tile_w, 50.)
                    .map(|d| {
                        if on {
                            d.bg(p.chip).text_color(p.ink)
                        } else {
                            d.text_color(p.muted).hover(move |d| d.bg(hover))
                        }
                    })
                    .on_click(cx.listener(move |this, _, _, cx| this.set_source(s, cx)))
            });
        let sources = div()
            .flex()
            .flex_none()
            .gap(px(2.))
            .p(px(3.))
            .rounded(px(13.))
            .bg(p.sunken)
            .children(sources);

        let tool = |id, icon: Icon, name: String, on: bool| {
            let ink = if on { p.accent } else { p.muted };
            tile(id, icon.text_color(ink), name, tool_w, 56.)
                .text_color(ink)
                .map(|d| {
                    if on {
                        d.bg(p.accent.opacity(0.16))
                    } else {
                        d.hover(move |d| d.bg(hover))
                    }
                })
        };
        // its arm swings with the beat
        let beat = player.now().1 * f64::from(song.a.meta.beats_per_bar);
        let arm = if metronome && playing && beat as i32 % 2 == 1 {
            "icons/metronome-left.svg"
        } else {
            "icons/metronome-right.svg"
        };
        let with_menu =
            |tool: Stateful<Div>, which: Menu, panel: Option<Div>, cx: &mut Context<Self>| {
                let tool = tool.on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(song) = &mut this.open {
                        song.controls.menu = Some(which);
                    }
                    cx.notify();
                }));
                div().relative().flex_none().child(tool).children(
                    panel
                        .filter(|_| menu == Some(which))
                        .map(|panel| deferred(panel).with_priority(2)),
                )
            };
        let guitar = self.settings.guitar;
        let tools = div()
            .flex()
            .flex_none()
            .gap_1()
            .child(
                tool("metronome", own_icon(arm), "Metronome".into(), metronome).on_click(
                    cx.listener(|this, _, _, cx| {
                        if let Some(player) = this.player() {
                            let mut m = player.mixer();
                            m.metronome = !m.metronome;
                        }
                        cx.notify();
                    }),
                ),
            )
            .child(with_menu(
                tool(
                    "speed",
                    Icon::new(IconName::Gauge),
                    format!("{speed}%"),
                    speed != 100,
                ),
                Menu::Speed,
                Some(self.speed_menu(song, speed, p, cx)),
                cx,
            ))
            .child(with_menu(
                tool(
                    "guitar",
                    Icon::new(IconName::SlidersHorizontal),
                    guitar.name().into(),
                    false,
                ),
                Menu::Guitar,
                Some(self.guitar_menu(p, cx)),
                cx,
            ))
            .child(
                tool(
                    "repeat",
                    Icon::new(IconName::Repeat),
                    "Repeat".into(),
                    repeat,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    if let Some(player) = this.player() {
                        let mut m = player.mixer();
                        m.repeat = !m.repeat;
                    }
                    cx.notify();
                })),
            );
        div()
            .border_t_1()
            .border_color(p.border)
            .bg(p.sidebar)
            .children(song.controls.trouble.clone().map(|text| {
                div()
                    .px(px(MARGIN))
                    .pt_2()
                    .text_xs()
                    .text_color(p.danger)
                    .child(text)
            }))
            .child(
                div()
                    .mx_auto()
                    .max_w(px(980.))
                    .px(px(if named { 20. } else { 10. }))
                    .py(px(11.))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(transport)
                    .child(sources)
                    .child(tools),
            )
    }

    /// Behind an open menu: a press anywhere else closes it.
    pub(super) fn menu_backdrop(
        &self,
        song: &OpenSong,
        cx: &mut Context<Self>,
    ) -> Option<impl IntoElement + use<>> {
        song.controls.menu.map(|_| {
            let behind = div()
                .id("menu-backdrop")
                .absolute()
                .top_0()
                .left_0()
                .size_full()
                .occlude()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        if let Some(song) = &mut this.open {
                            song.controls.menu = None;
                        }
                        cx.notify();
                    }),
                );
            deferred(behind).with_priority(1)
        })
    }

    fn speed_menu(&self, song: &OpenSong, speed: i32, p: &Palette, cx: &mut Context<Self>) -> Div {
        const W: f32 = 222.;
        let (low, high) = ends(&SPEEDS);
        let along = (speed - low) as f32 / (high - low) as f32 * W;
        let area = Rc::clone(&song.controls.speed);
        let slider = div()
            .id("speed-slider")
            .relative()
            .w(px(W))
            .h(px(24.))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, e, w, cx| this.grab(Grip::Speed, e, w, cx)),
            )
            .child(
                canvas(move |bounds, _, _| area.set(bounds), |_, (), _, _| ())
                    .absolute()
                    .size_full(),
            )
            .children([(W, p.selected), (along, p.accent)].map(|(w, color)| {
                div()
                    .absolute()
                    .top(px(10.))
                    .h(px(4.))
                    .w(px(w))
                    .rounded_full()
                    .bg(color)
            }))
            .child(
                div()
                    .absolute()
                    .top(px(4.))
                    .left(px(along - 8.))
                    .size(px(16.))
                    .rounded_full()
                    .bg(p.accent),
            );
        let hover = p.hover;
        let quick = [50, 75, 100].map(|percent| {
            let on = percent == speed;
            div()
                .id(("speed", percent as usize))
                .flex_1()
                .h(px(28.))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(7.))
                .cursor_pointer()
                .text_color(if on { p.ink } else { p.muted })
                .bg(if on { p.chip } else { p.sunken })
                .when(!on, |d| d.hover(move |d| d.bg(hover)))
                .child(format!("{percent}%"))
                .on_click(cx.listener(move |this, _, _, cx| this.set_speed(percent, cx)))
        });
        let bpm = song.a.meta.bpm * f64::from(speed) / 100.;
        menu_panel(p)
            .p(px(14.))
            .child(
                div()
                    .flex()
                    .items_baseline()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(19.))
                            .font_semibold()
                            .child(format!("{speed}%")),
                    )
                    .child(div().text_color(p.muted).child(format!("{bpm:.0} BPM"))),
            )
            .child(div().py_2().child(slider))
            .child(div().flex().gap_1().w(px(W)).children(quick))
    }

    fn guitar_menu(&self, p: &Palette, cx: &mut Context<Self>) -> Div {
        let hover = p.hover;
        let rows = Guitar::ALL.into_iter().enumerate().map(|(i, guitar)| {
            let on = guitar == self.settings.guitar;
            div()
                .id(("guitar", i))
                .w(px(170.))
                .h(px(32.))
                .px_2p5()
                .flex()
                .items_center()
                .justify_between()
                .rounded(px(7.))
                .cursor_pointer()
                .text_color(if on { p.ink } else { p.muted })
                .hover(move |d| d.bg(hover))
                .child(guitar.name())
                .when(on, |d| {
                    d.child(
                        Icon::new(IconName::Check)
                            .size(px(15.))
                            .text_color(p.accent),
                    )
                })
                .on_click(cx.listener(move |this, _, _, cx| this.set_guitar(guitar, cx)))
        });
        menu_panel(p)
            .p(px(6.))
            .child(
                div()
                    .px_2p5()
                    .py_1()
                    .text_xs()
                    .text_color(p.muted)
                    .child("Guitar sound"),
            )
            .children(rows)
    }
}

/// A panel over the button it belongs to.
fn menu_panel(p: &Palette) -> Div {
    div()
        .absolute()
        .bottom(px(66.))
        .right_0()
        .occlude()
        .rounded(px(12.))
        .bg(p.surface)
        .border_1()
        .border_color(p.border)
        .shadow_lg()
        .text_size(px(13.))
        .text_color(p.ink)
}

fn ends(bars: &std::ops::RangeInclusive<i32>) -> (i32, i32) {
    (*bars.start(), *bars.end())
}

#[cfg(test)]
mod tests {
    use super::{Grip, KNOB, apart, dragged};

    #[test]
    fn knobs_stay_in_the_song_and_do_not_pass_each_other() {
        let all = (0, 99);
        assert_eq!(dragged(Grip::First, (5, 12), 3, all), (8, 12));
        assert_eq!(dragged(Grip::First, (5, 12), 30, all), (12, 12));
        assert_eq!(dragged(Grip::First, (5, 12), -30, all), (0, 12));
        assert_eq!(dragged(Grip::Last, (5, 12), -30, all), (5, 5));
        assert_eq!(dragged(Grip::Last, (5, 12), 300, all), (5, 99));
        assert_eq!(dragged(Grip::Both, (5, 12), -30, all), (0, 7));
        assert_eq!(dragged(Grip::Both, (5, 12), 300, all), (92, 99));
    }

    #[test]
    fn knobs_of_one_bar_stand_side_by_side() {
        assert!(7. + 2. * apart(7.) >= KNOB);
        assert_eq!(apart(100.), 0.);
    }
}
