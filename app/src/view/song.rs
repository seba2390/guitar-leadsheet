//! The Song page: a header with the song's facts and a map of every bar, then
//! the chords or the tab, with a panel for the details beside them.
//!
//! The map colors each bar by its chord; the bars that are not to be played are
//! dimmed, and a click plays from there. Chart and tab are lists that build only the rows on screen, as
//! GPUI draws the page anew on every frame of a scroll.

use std::cell::Cell;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use gpui_kit::assets::IconName;
use gpui_kit::component::StyledExt as _;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use super::{AppView, Page, SongView, tab, tab_view};
use crate::chord_name::{chord_symbol, fitting_size, painted_symbol, pretty, root};
use crate::diagram::{chord_diagram, fingering};
use crate::model::{Analysis, Bar, Pattern, Shape};
use crate::palette::Palette;
use crate::player::Player;

pub(super) const MARGIN: f32 = 32.;
const PANEL_W: f32 = 280.;
const PANEL_GAP: f32 = 24.;
/// Narrower than this, the chart or tab takes the panel's room as well.
const MIN_MAIN_W: f32 = 440.;
const BARS_PER_LINE: usize = 4;
/// Around the list, for the highlight of a chord at its edge.
const BLEED: f32 = 8.;
const CHART_ROW_H: f32 = 58.;
/// The height of a chord's name over the tab and in the chart.
const NAME_H: f32 = 23.;
const MAP_H: f32 = 30.;
/// The most chords the overview shows until asked for all.
const MAIN_CHORDS: usize = 12;

/// How the bars of a song fall into lines. In the tab bar 1 starts the first,
/// with a short pickup bar ahead of it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Lines {
    /// The first bar's number.
    pub first: i32,
    pub bars: usize,
    pub per_line: usize,
    /// Pickup bars the first line holds on top of its own.
    pub lead: usize,
    /// The first bar of each line, counted from the song's first.
    starts: Rc<[usize]>,
}

impl Lines {
    /// Lines that begin at bar 1, 5, 9 and so on.
    pub fn from_bar_one(first: i32, bars: usize, per_line: usize) -> Self {
        Self::even(first, bars, per_line, usize::from(first < 1 && bars > 1))
    }

    fn even(first: i32, bars: usize, per_line: usize, lead: usize) -> Self {
        let rest = (lead + per_line..bars).step_by(per_line);
        Self {
            first,
            bars,
            per_line,
            lead,
            starts: std::iter::once(0).chain(rest).collect(),
        }
    }

    /// Halves each line whose bars don't fit, until they do. The lines after it
    /// begin at the same bars as before.
    pub fn split(mut self, fits: impl Fn(Range<usize>) -> bool) -> Self {
        let mut starts = Vec::new();
        let mut todo: Vec<_> = (0..self.count()).rev().map(|l| self.line(l)).collect();
        while let Some(line) = todo.pop() {
            if line.len() < 2 || fits(line.clone()) {
                starts.push(line.start);
            } else {
                let middle = line.start + line.len().div_ceil(2);
                todo.push(middle..line.end);
                todo.push(line.start..middle);
            }
        }
        self.starts = starts.into();
        self
    }

    pub fn count(&self) -> usize {
        self.starts.len()
    }

    /// The bars of a line, counted from the first.
    pub fn line(&self, line: usize) -> Range<usize> {
        let start = |line: usize| self.starts.get(line).map_or(self.bars, |s| *s);
        start(line)..start(line + 1)
    }

    pub fn line_of(&self, number: i32) -> usize {
        let i = (number - self.first).max(0) as usize;
        self.starts.partition_point(|s| *s <= i).max(1) - 1
    }

    fn numbers(&self, lines: Range<usize>) -> Range<i32> {
        let end = self.line(lines.end.max(lines.start + 1) - 1).end;
        self.first + self.line(lines.start).start as i32..self.first + end as i32
    }
}

/// What the user pointed out: a chord, and the bar when they chose one.
#[derive(Clone, PartialEq)]
pub(super) struct Pick {
    pub chord: Option<String>,
    pub bar: Option<i32>,
}

/// The song on the Song page, and where the user is in it.
pub(super) struct OpenSong {
    pub dir: PathBuf,
    pub a: Arc<Analysis>,
    bars: Vec<Bar>,
    /// The roots played most often, which have a color of their own.
    roots: Vec<String>,
    /// The bars of the map.
    span: Range<i32>,
    chart_list: ListState,
    tab_list: ListState,
    /// How the tab falls into lines at the current width.
    tab_lines: Option<Lines>,
    /// The width they were made for.
    tab_width: f32,
    all_chords: bool,
    pick: Pick,
    /// Where the map was last painted.
    map: Rc<Cell<Bounds<Pixels>>>,
    /// None when nothing says when the bars are played.
    pub player: Option<Player>,
    pub controls: super::player::Controls,
}

impl OpenSong {
    pub fn new(dir: PathBuf, a: Analysis) -> Self {
        let bars = a.bars();
        let chart = chart_lines(&bars);
        let tab_lines = a
            .tab_data
            .as_ref()
            .map(|t| Lines::from_bar_one(t.first_bar, t.bars.len(), BARS_PER_LINE));
        let mut span = chart.first..chart.first + chart.bars as i32;
        if let Some(t) = &tab_lines {
            span = span.start.min(t.first)..span.end.max(t.first + t.bars as i32);
        }
        let overdraw = px(60.);
        Self {
            roots: main_roots(&a),
            chart_list: ListState::new(1 + chart.count(), ListAlignment::Top, overdraw),
            tab_list: ListState::new(
                tab_lines.as_ref().map_or(0, Lines::count),
                ListAlignment::Top,
                overdraw,
            ),
            tab_lines,
            tab_width: 0.,
            all_chords: false,
            pick: Pick {
                chord: None,
                bar: None,
            },
            map: Rc::default(),
            player: Player::new(&a, &dir, span.clone()),
            controls: Default::default(),
            span,
            bars,
            a: Arc::new(a),
            dir,
        }
    }

    pub fn color(&self, chord: &str, p: &Palette) -> Hsla {
        root_color(&self.roots, chord, p)
    }

    /// The list on screen: its lines, the items ahead of them, a line's height.
    fn list(&self, view: SongView) -> Option<(&ListState, Lines, usize, f32)> {
        match view {
            SongView::Chords => Some((&self.chart_list, chart_lines(&self.bars), 1, CHART_ROW_H)),
            SongView::Tab => Some((&self.tab_list, self.tab_lines.clone()?, 0, tab::LINE_H)),
        }
    }

    /// The numbers of the bars on screen.
    fn visible(&self, view: SongView) -> Option<Range<i32>> {
        let (list, lines, head, line_h) = self.list(view)?;
        Some(visible_bars(list, lines, head, line_h))
    }

    /// Scrolls to a bar, so that it stands in the middle.
    fn show_bar(&self, view: SongView, number: i32) {
        let Some((list, lines, head, line_h)) = self.list(view) else {
            return;
        };
        let line = lines.line_of(number);
        let above = (f32::from(viewport_height(list)) / line_h / 2.) as usize;
        list.scroll_to(ListOffset {
            item_ix: if line == 0 {
                0
            } else {
                head + line.saturating_sub(above)
            },
            offset_in_item: px(0.),
        });
    }

    /// Points out the chord and bar being played.
    pub fn mark(&mut self) {
        let Some((bar, within)) = self.player.as_ref().map(Player::now) else {
            return;
        };
        let beat = (within * f64::from(self.a.meta.beats_per_bar) + 0.02) as i32 + 1;
        let chord = (self.a.segments.iter())
            .take_while(|s| (s.bar, s.beat_in_bar) <= (bar, beat))
            .last()
            .map(|s| s.chord.clone());
        self.pick = Pick {
            chord,
            bar: Some(bar),
        };
    }

    /// Marks what is being played and turns the page for it.
    pub fn follow(&mut self, view: SongView) {
        let before = self.pick.bar;
        self.mark();
        if let Some(bar) = self.pick.bar.filter(|bar| before != Some(*bar))
            && let Some((list, lines, head, _)) = self.list(view)
        {
            let line = lines.line_of(bar);
            let turned = before.is_none_or(|b| lines.line_of(b) != line);
            let seen = list.bounds_for_item(head + line).is_some_and(|b| {
                let all = list.viewport_bounds();
                b.top() >= all.top() - px(1.) && b.bottom() <= all.bottom() + px(1.)
            });
            if turned && !seen {
                list.scroll_to(ListOffset {
                    item_ix: head + line,
                    offset_in_item: px(0.),
                });
            }
        }
    }

    /// How a chord is played in a bar, or else usually.
    fn shape(&self, chord: &str, bar: Option<i32>) -> Option<Shape> {
        let there = self
            .a
            .segments
            .iter()
            .find(|s| Some(s.bar) == bar && s.chord == chord && !s.shape.is_empty())
            .map(|s| &s.shape);
        there
            .or_else(|| {
                let usual = self.a.vocab.iter().find(|c| c.chord == chord);
                usual.map(|c| &c.shape)
            })
            .cloned()
    }

    /// The chord the panel is about: the picked one, or the most played.
    fn focus(&self) -> Option<&str> {
        let picked = self.pick.chord.as_deref();
        picked.or_else(|| self.a.vocab.first().map(|c| c.chord.as_str()))
    }

    /// Fits the tab to the width at hand, staying at the same bar.
    pub fn fit(&mut self, width: f32) {
        if width == self.tab_width {
            return;
        }
        self.tab_width = width;
        let Some(t) = &self.a.tab_data else {
            return;
        };
        let new = tab::lines(t, width);
        if self.tab_lines.as_ref() != Some(&new) {
            let at = self.visible(SongView::Tab).map(|v| v.start);
            self.tab_list.reset(new.count());
            if let Some(at) = at {
                self.tab_list.scroll_to(ListOffset {
                    item_ix: new.line_of(at),
                    offset_in_item: px(0.),
                });
            }
            self.tab_lines = Some(new);
        }
    }
}

/// The chart's lines: bars of one width, a pickup like any other.
fn chart_lines(bars: &[Bar]) -> Lines {
    let first = bars.first().map_or(1, |b| b.number);
    Lines::even(first, bars.len(), BARS_PER_LINE, 0)
}

fn viewport_height(list: &ListState) -> Pixels {
    let h = list.viewport_bounds().size.height;
    // not laid out yet: about what the first window has
    if h > px(1.) { h } else { px(500.) }
}

/// The bars of the lines at least half on screen; none when the chords above
/// them fill it.
fn visible_bars(list: &ListState, lines: Lines, head: usize, line_h: f32) -> Range<i32> {
    let top = list.logical_scroll_top();
    let height = f32::from(viewport_height(list));
    let mut y = -f32::from(top.offset_in_item);
    if top.item_ix < head {
        let head_h = list.bounds_for_item(0).map_or(px(200.), |b| b.size.height);
        y += f32::from(head_h);
    }
    let start = top.item_ix.saturating_sub(head).min(lines.count() - 1);
    let hidden = ((-y / line_h) + 0.5).floor().max(0.) as usize;
    let from = (start + hidden).min(lines.count() - 1);
    let shown = ((height - y) / line_h + 0.5).floor().max(0.) as usize;
    if start + shown == 0 {
        return lines.first..lines.first;
    }
    lines.numbers(from..(start + shown).clamp(from + 1, lines.count()))
}

/// The four roots played most often, the first one first.
fn main_roots(a: &Analysis) -> Vec<String> {
    let mut times: HashMap<&str, usize> = HashMap::new();
    for s in &a.segments {
        *times.entry(root(&s.chord)).or_default() += 1;
    }
    let mut roots: Vec<_> = times.into_iter().collect();
    roots.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    roots.truncate(4);
    roots.into_iter().map(|(r, _)| r.to_string()).collect()
}

fn root_color(roots: &[String], chord: &str, p: &Palette) -> Hsla {
    let rank = roots.iter().position(|r| r == root(chord));
    rank.map_or(p.chord_other, |i| p.chords[i])
}

fn heading(text: impl Into<SharedString>, p: &Palette) -> Div {
    div()
        .text_size(px(13.))
        .font_semibold()
        .text_color(p.ink)
        .child(text.into())
}

/// The room of the chart or tab, and whether the panel fits beside it.
fn columns(width: f32) -> (f32, bool) {
    let inner = width - 2. * MARGIN;
    let beside = inner - PANEL_W - PANEL_GAP;
    if beside >= MIN_MAIN_W {
        (beside, true)
    } else {
        (inner, false)
    }
}

impl AppView {
    /// The tab, or the chords of a song without one.
    pub(super) fn shown_view(&self) -> SongView {
        match &self.open {
            Some(song) if song.a.tab.is_none() => SongView::Chords,
            _ => self.song_view,
        }
    }

    /// Picks a chord, a bar or both, and scrolls to the bar if it is off screen.
    fn pick(&mut self, chord: Option<String>, bar: Option<i32>, cx: &mut Context<Self>) {
        let view = self.shown_view();
        if let Some(song) = &mut self.open {
            song.pick = Pick { chord, bar };
            if let Some(bar) = bar
                && song.visible(view).is_some_and(|v| !v.contains(&bar))
            {
                song.show_bar(view, bar);
            }
        }
        if let Some(bar) = bar {
            self.play_from(bar);
        }
        cx.notify();
    }

    /// Chords or tab, at the same place in the song.
    fn show_song_view(&mut self, view: SongView, cx: &mut Context<Self>) {
        if let Some(song) = &self.open
            && view != self.shown_view()
            && let Some(at) = song.visible(self.shown_view())
            && let Some((list, lines, head, _)) = song.list(view)
        {
            let line = lines.line_of(at.start);
            list.scroll_to(ListOffset {
                item_ix: if line == 0 { 0 } else { head + line },
                offset_in_item: px(0.),
            });
        }
        self.song_view = view;
        cx.notify();
    }

    /// The bar of the map under the pointer.
    fn map_jump(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        let view = self.shown_view();
        if let Some(song) = &self.open {
            let area = song.map.get();
            let bars = (song.span.end - song.span.start) as f32;
            let along = ((at.x - area.left()) / area.size.width.max(px(1.))).clamp(0., 0.9999);
            let bar = song.span.start + (along * bars) as i32;
            song.show_bar(view, bar);
            self.play_from(bar);
            if let Some(song) = &mut self.open {
                song.mark();
            }
            cx.notify();
        }
    }

    pub(super) fn song_page(
        &mut self,
        width: f32,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (main_w, panel) = columns(width);
        let Some(song) = &mut self.open else {
            return div().into_any_element();
        };
        song.fit(main_w);
        let a = Arc::clone(&song.a);
        let Some(song) = &self.open else {
            return div().into_any_element();
        };
        let view = self.shown_view();
        let q = *p;
        let main = match view {
            SongView::Chords => list(
                song.chart_list.clone(),
                cx.processor(move |this, ix, _, cx| this.chart_item(ix, main_w, &q, cx)),
            )
            .size_full()
            .into_any_element(),
            SongView::Tab if song.tab_lines.is_some() => list(
                song.tab_list.clone(),
                cx.processor(move |this, ix, _, cx| this.tab_item(ix, main_w, &q, cx)),
            )
            .size_full()
            .into_any_element(),
            SongView::Tab => div()
                .id("plain-tab")
                .size_full()
                .overflow_y_scroll()
                .px(px(BLEED))
                .child(tab_view(a.tab.as_deref().unwrap_or_default(), p))
                .into_any_element(),
        };
        let panel = panel.then(|| match view {
            SongView::Chords => self.chord_panel(song, p, cx),
            SongView::Tab => self.shapes_panel(song, p, cx),
        });
        let player = song.player.as_ref();
        div()
            .size_full()
            .relative()
            .flex()
            .flex_col()
            .px(px(MARGIN))
            .track_focus(&self.song_focus)
            .on_key_down(cx.listener(Self::song_key))
            .child(self.song_header(song, width - 2. * MARGIN, p, cx))
            .child(self.song_map(song, p, cx))
            .children(
                player.map(|player| self.bar_slider(song, player, width - 2. * MARGIN, p, cx)),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .gap(px(PANEL_GAP))
                    .mt_3()
                    .child(
                        div()
                            .w(px(main_w + 2. * BLEED))
                            .mx(px(-BLEED))
                            .flex_none()
                            .h_full()
                            .child(main),
                    )
                    .children(panel.flatten()),
            )
            .children(player.map(|player| {
                let bar = self.player_bar(song, player, width, p, cx);
                div().flex_none().mx(px(-MARGIN)).child(bar)
            }))
            .children(self.menu_backdrop(song, cx))
            .into_any_element()
    }

    fn song_header(
        &self,
        song: &OpenSong,
        width: f32,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let a = &song.a;
        let (title, artist) = a.meta.heading();
        let buttons = div()
            .flex()
            .flex_none()
            .gap_2()
            .child(
                Button::new("export")
                    .outline()
                    .icon(IconName::Download)
                    .label("Export PDF")
                    .on_click({
                        let (dir, title) = (song.dir.clone(), a.meta.title.clone());
                        cx.listener(move |this, _, _, cx| this.export(&dir, &title, cx))
                    }),
            )
            .child(
                Button::new("view")
                    .primary()
                    .icon(IconName::FileText)
                    .label("View sheet")
                    .on_click({
                        let dir = song.dir.clone();
                        cx.listener(move |this, _, window, cx| {
                            this.go(Page::Sheet(dir.clone()), window, cx)
                        })
                    }),
            );
        let names = div()
            .flex()
            .flex_col()
            .min_w_0()
            .child(
                div()
                    .text_size(px(26.))
                    .line_height(px(32.))
                    .line_clamp(2)
                    .font_semibold()
                    .text_color(p.ink)
                    .child(title),
            )
            .children(artist.map(|artist| {
                div()
                    .truncate()
                    .text_size(px(14.))
                    .text_color(p.muted)
                    .child(artist)
            }));

        let mut tempo = format!("{:.0} BPM", a.meta.bpm);
        if let Some(other) = a.meta.close_tempo() {
            tempo += &format!(" or {other:.0}");
        }
        let mut length = format!("{} bars", song.bars.len());
        if let Some(s) = a.meta.duration.filter(|s| *s >= 1.) {
            let s = s as u32;
            length += &format!(", {}:{:02}", s / 60, s % 60);
        }
        let facts = [
            ("Key", a.meta.key_label()),
            ("Tempo", tempo),
            ("Meter", a.meta.meter_label()),
            ("Tuning", a.meta.tuning_label()),
            ("Length", length),
        ];
        let facts = facts
            .into_iter()
            .filter(|(name, _)| width > 640. || *name != "Tuning")
            .map(|(name, value)| {
                div()
                    .flex()
                    .flex_col()
                    .flex_none()
                    .line_height(px(18.))
                    .child(div().text_xs().text_color(p.muted).child(name))
                    .child(
                        div()
                            .text_size(px(14.))
                            .font_semibold()
                            .text_color(p.ink)
                            .child(value),
                    )
            });
        let tabs: &[_] = if a.tab.is_some() {
            &[("Tablature", SongView::Tab), ("Chords", SongView::Chords)]
        } else {
            &[("Chords", SongView::Chords)]
        };
        let tabs = tabs.iter().enumerate().map(|(i, &(name, view))| {
            let on = self.shown_view() == view;
            let ink = p.ink;
            div()
                .id(("song-view", i))
                .h(px(40.))
                .flex()
                .items_center()
                .text_size(px(14.))
                .cursor_pointer()
                .border_b_2()
                .map(|d| {
                    if on {
                        d.border_color(p.accent).text_color(p.ink).font_semibold()
                    } else {
                        d.border_color(transparent_black())
                            .text_color(p.muted)
                            .font_medium()
                            .hover(move |d| d.text_color(ink))
                    }
                })
                .child(name)
                .on_click(cx.listener(move |this, _, _, cx| this.show_song_view(view, cx)))
        });
        div()
            .flex()
            .flex_col()
            .flex_none()
            .child(
                div()
                    .flex()
                    .items_start()
                    .justify_between()
                    .gap_6()
                    .child(names)
                    .child(buttons),
            )
            .child(
                div()
                    .mt_3()
                    .flex()
                    .items_end()
                    .justify_between()
                    .gap_6()
                    .border_b_1()
                    .border_color(p.border)
                    .child(div().flex().gap_6().children(tabs))
                    .child(
                        div()
                            .flex()
                            .gap(px(if width > 800. { 28. } else { 18. }))
                            .pb_2()
                            .children(facts),
                    ),
            )
    }

    /// Every bar in the color of its chord, dimmed where it is not to be played.
    fn song_map(&self, song: &OpenSong, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let swatch = |color: Hsla, text: String| {
            div()
                .flex()
                .items_center()
                .gap_1p5()
                .child(div().size(px(10.)).rounded(px(3.)).bg(color))
                .child(text)
        };
        // one row high: what does not fit beside the title is left out
        let legend = div()
            .flex()
            .flex_1()
            .min_w_0()
            .flex_wrap()
            .justify_end()
            .h(px(16.))
            .overflow_hidden()
            .gap_4()
            .text_xs()
            .text_color(p.muted)
            .children(
                song.roots
                    .iter()
                    .zip(p.chords)
                    .map(|(r, color)| swatch(color, format!("{} chords", pretty(r)))),
            )
            .child(swatch(p.chord_other, "Other".into()));

        let (a, roots, span, area) = (
            Arc::clone(&song.a),
            song.roots.clone(),
            song.span.clone(),
            Rc::clone(&song.map),
        );
        let playing = (song.player.as_ref()).map(|player| {
            (
                *player.bars().start()..*player.bars().end() + 1,
                player.now(),
            )
        });
        let q = *p;
        let painted = canvas(
            move |bounds, _, _| area.set(bounds),
            move |bounds, (), window, _| {
                // one layer: its parts need no sorting among each other
                window.paint_layer(|window| {
                    paint_map(&a, &roots, span, playing.as_ref(), bounds, &q, window);
                });
            },
        )
        .size_full();
        div()
            .flex_none()
            .mt_3()
            .child(
                div()
                    .flex()
                    .gap_4()
                    .items_center()
                    .child(
                        div()
                            .flex()
                            .flex_none()
                            .items_baseline()
                            .gap_3()
                            .child(heading("Song map", p))
                            .children(
                                (song.player.as_ref()).and_then(|pl| self.chosen_bars(pl, p, cx)),
                            ),
                    )
                    .child(legend),
            )
            .child(
                div()
                    .id("song-map")
                    .mt_1p5()
                    .h(px(MAP_H))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, e: &MouseDownEvent, _, cx| {
                            this.map_jump(e.position, cx)
                        }),
                    )
                    .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                        if e.pressed_button == Some(MouseButton::Left) {
                            this.map_jump(e.position, cx);
                        }
                    }))
                    .child(painted),
            )
    }

    // ------------------------------------------------------------------ chords

    /// The Chords list: the main chords, then the progression line by line.
    fn chart_item(
        &mut self,
        ix: usize,
        width: f32,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(song) = &self.open else {
            return div().into_any_element();
        };
        if ix == 0 {
            return self.main_chords(song, width, p, cx).into_any_element();
        }
        let lines = chart_lines(&song.bars);
        let line = ix - 1;
        let range = lines.line(line);
        let last = line + 1 == lines.count();
        let bar_w = (width - 1.) / BARS_PER_LINE as f32;
        let cells: Vec<_> = range
            .map(|i| self.chart_bar(song, i, bar_w, p, cx))
            .collect();
        div()
            .px(px(BLEED))
            .when(last, |d| d.pb_8())
            .child(
                div()
                    .flex()
                    .h(px(CHART_ROW_H))
                    .border_b_1()
                    .when(line == 0, |d| d.border_t_1())
                    .border_color(p.border)
                    .children(cells)
                    .child(div().w(px(1.)).h_full().bg(p.border)),
            )
            .into_any_element()
    }

    fn chart_bar(
        &self,
        song: &OpenSong,
        i: usize,
        width: f32,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let bar = &song.bars[i];
        let number = bar.number;
        let picked = song.pick.bar == Some(number);
        // the chord before still sounds until the first new one
        let held = bar.chords.first().is_none_or(|c| c.0 > 1 && i > 0);
        let parts = bar.chords.len() + usize::from(held);
        let room = (width - 12.) / parts as f32 - 8.;
        let names = bar.chords.iter().enumerate().map(|(k, (_, name, unsure))| {
            let size = fitting_size(name, 17., room);
            let ink = if *unsure { p.muted } else { p.ink };
            chord_button(
                ("chart-chord", i * 8 + k),
                name,
                song.shape(name, Some(number)),
                painted_symbol(name, size, ink).w_full().h(px(NAME_H)),
                song.color(name, p),
                p,
            )
            .flex_1()
            .min_w_0()
            .on_click({
                let name = name.clone();
                cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.pick(Some(name.clone()), Some(number), cx);
                })
            })
        });
        let hover = p.hover;
        let first = bar.chords.first().map(|c| c.1.clone());
        div()
            .id(("chart-bar", i))
            .w(px(width))
            .flex_none()
            .h_full()
            .pl(px(10.))
            .border_l_1()
            .border_color(p.border)
            .map(|d| {
                if picked {
                    d.bg(p.selected)
                } else {
                    d.hover(move |d| d.bg(hover))
                }
            })
            .child(
                div()
                    .pt(px(5.))
                    .text_size(px(11.))
                    .line_height(px(14.))
                    .text_color(p.muted)
                    .child(number.to_string()),
            )
            .child(
                div()
                    .mt(px(2.))
                    .flex()
                    .gap_2()
                    .pr_2()
                    .when(held, |d| {
                        d.child(
                            div()
                                .flex_1()
                                .text_size(px(17.))
                                .line_height(px(23.))
                                .text_color(p.faint)
                                .child("%"),
                        )
                    })
                    .children(names),
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                this.pick(first.clone(), Some(number), cx);
            }))
    }

    fn main_chords(
        &self,
        song: &OpenSong,
        width: f32,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let vocab = &song.a.vocab;
        let per_row = ((width / 100.) as usize).clamp(1, 8);
        // one full row, or two where they are short
        let few = if per_row >= 8 { 8 } else { per_row * 2 }.min(MAIN_CHORDS);
        let shown = if song.all_chords { vocab.len() } else { few };
        let focus = song.focus();
        let cards = vocab.iter().take(shown).enumerate().map(|(i, c)| {
            let name = c.chord.clone();
            chord_card(
                ("main-chord", i),
                &c.chord,
                &c.shape,
                11.,
                focus == Some(&c.chord),
                p,
            )
            .w(px((width + 2. * BLEED) / per_row as f32))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.pick(Some(name.clone()), None, cx);
            }))
        });
        let more = (vocab.len() > few).then(|| {
            let text = if song.all_chords {
                "Show fewer".to_string()
            } else {
                format!("Show all {}", vocab.len())
            };
            let hover = p.accent_hover;
            div()
                .id("all-chords")
                .cursor_pointer()
                .text_size(px(13.))
                .font_medium()
                .text_color(p.accent)
                .hover(move |d| d.text_color(hover))
                .child(text)
                .on_click(cx.listener(|this, _, _, cx| {
                    if let Some(song) = &mut this.open {
                        song.all_chords = !song.all_chords;
                        song.chart_list.remeasure_items(0..1);
                    }
                    cx.notify();
                }))
        });
        div()
            .pt_2()
            .child(
                div()
                    .px(px(BLEED))
                    .flex()
                    .justify_between()
                    .items_baseline()
                    .child(heading("Main chords", p))
                    .children(more),
            )
            .child(div().mt_1().flex().flex_wrap().gap_y_1().children(cards))
            .child(
                div()
                    .px(px(BLEED))
                    .mt_3()
                    .mb_2()
                    .flex()
                    .justify_between()
                    .items_baseline()
                    .child(heading("Progression", p))
                    .children(song.a.segments.iter().any(|s| s.uncertain).then(|| {
                        div()
                            .text_xs()
                            .text_color(p.muted)
                            .child("Greyed names are less certain")
                    })),
            )
    }

    /// One chord close up: its shape, where it is played, and its relatives.
    fn chord_panel(
        &self,
        song: &OpenSong,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let name = song.focus()?;
        let bar = song.pick.bar;
        let shape = song.shape(name, bar)?;
        let count = song
            .a
            .vocab
            .iter()
            .find(|c| c.chord == name)
            .map_or(0, |c| c.count);
        let mut bars: Vec<i32> = song
            .a
            .segments
            .iter()
            .filter(|s| s.chord == name)
            .map(|s| s.bar)
            .collect();
        bars.dedup();
        let there = bar.filter(|b| bars.contains(b));
        let chips = bars.iter().map(|&number| {
            let on = there == Some(number);
            let (name, hover) = (name.to_string(), p.hover);
            div()
                .id(("chip", number.unsigned_abs() as usize))
                .min_w(px(34.))
                .h(px(28.))
                .px(px(7.))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(7.))
                .border_1()
                .text_size(px(13.))
                .font_medium()
                .cursor_pointer()
                .map(|d| {
                    if on {
                        d.bg(p.accent)
                            .border_color(p.accent)
                            .text_color(p.on_accent)
                    } else {
                        d.border_color(p.border)
                            .text_color(p.ink)
                            .hover(move |d| d.bg(hover))
                    }
                })
                .child(number.to_string())
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.pick(Some(name.clone()), Some(number), cx);
                }))
        });
        let related: Vec<_> = song
            .a
            .vocab
            .iter()
            .filter(|c| c.chord != name && root(&c.chord) == root(name))
            .take(2)
            .enumerate()
            .map(|(i, c)| {
                let name = c.chord.clone();
                chord_card(("related", i), &c.chord, &c.shape, 9., false, p)
                    .flex_1()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.pick(Some(name.clone()), None, cx);
                    }))
            })
            .collect();
        let line = |text: String| div().text_size(px(13.)).text_color(p.muted).child(text);
        let top = div()
            .flex()
            .items_center()
            .gap_3()
            .ml(px(-10.))
            .child(chord_diagram(&shape, 16., p))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .min_w_0()
                    .child(
                        chord_symbol(name, fitting_size(name, 26., 108.))
                            .font_semibold()
                            .text_color(p.ink),
                    )
                    .child(line(fingering(&shape)).mt_2().whitespace_nowrap())
                    .child(line(match count {
                        1 => "Played once".into(),
                        n => format!("Played {n} times"),
                    }))
                    .children(there.map(|b| line(format!("As in bar {b}")))),
            );
        let panel = panel_frame("chord-panel", p)
            .px_5()
            .py(px(18.))
            .child(top)
            .child(heading("In these bars", p).mt_4().mb_2())
            .child(div().flex().flex_wrap().gap_1p5().children(chips))
            .when(!related.is_empty(), |d| {
                d.child(
                    heading(
                        format!("Other {} shapes in the song", pretty(root(name))),
                        p,
                    )
                    .mt_4()
                    .mb_1(),
                )
                .child(div().flex().children(related))
            })
            .children(song.a.pattern.as_ref().map(|pat| {
                div()
                    .mt_4()
                    .child(heading("Strumming pattern", p))
                    .child(strumming(pat, p).mt_2())
                    .child(
                        div()
                            .mt_1p5()
                            .text_xs()
                            .text_color(p.muted)
                            .child("Fingers above, thumb below"),
                    )
            }));
        Some(panel.into_any_element())
    }

    // --------------------------------------------------------------------- tab

    fn tab_item(
        &mut self,
        ix: usize,
        width: f32,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(song) = &self.open else {
            return div().into_any_element();
        };
        let (Some(t), Some(lines)) = (&song.a.tab_data, &song.tab_lines) else {
            return div().into_any_element();
        };
        let slots = tab::slots(t, lines, ix, width);
        let now = song.player.as_ref().map(Player::now);
        let staff = tab::staff(&song.a, slots.clone(), width, song.pick.bar, now, p);
        let mut bars = Vec::new();
        let mut names = Vec::new();
        for slot in &slots {
            let bar = &t.bars[slot.bar];
            let number = t.first_bar + slot.bar as i32;
            let first = bar.chords.first().map(|c| c.1.clone());
            bars.push(
                div()
                    .id(("tab-bar", slot.bar))
                    .absolute()
                    .left(px(slot.x))
                    .w(px(slot.w))
                    .top_0()
                    .h(px(tab::HEAD + tab::STAFF_H))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.pick(first.clone(), Some(number), cx);
                    })),
            );
            for (k, (col, name)) in bar.chords.iter().enumerate() {
                let x = slot.column(*col);
                let end = match bar.chords.get(k + 1) {
                    Some((next, _)) => slot.column(*next),
                    None => slot.x + slot.w,
                };
                let chosen = name.clone();
                names.push(
                    chord_button(
                        ("tab-chord", slot.bar * 32 + k),
                        name,
                        bar.shapes.get(k).cloned().flatten(),
                        named(name, fitting_size(name, 15., end - x - 6.), p.ink),
                        song.color(name, p),
                        p,
                    )
                    .absolute()
                    .left(px(x))
                    .bottom(px(tab::STAFF_H + tab::LINE_GAP + 6.))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        this.pick(Some(chosen.clone()), Some(number), cx);
                    })),
                );
            }
        }
        div()
            .relative()
            .ml(px(BLEED))
            .w(px(width))
            .h(px(tab::LINE_H))
            .child(staff)
            .children(bars)
            .children(names)
            .into_any_element()
    }

    /// The shapes of the chords in the bars on screen.
    fn shapes_panel(
        &self,
        song: &OpenSong,
        p: &Palette,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let t = song.a.tab_data.as_ref()?;
        let on_screen = song.visible(SongView::Tab)?;
        let mut seen: Vec<(&str, &Shape, i32)> = Vec::new();
        for number in on_screen {
            let Some(bar) = t.bars.get((number - t.first_bar) as usize) else {
                continue;
            };
            for ((_, name), shape) in bar.chords.iter().zip(&bar.shapes) {
                if let Some(shape) = shape
                    && !seen.iter().any(|s| s.0 == name)
                {
                    seen.push((name, shape, number));
                }
            }
        }
        let cards = seen
            .into_iter()
            .enumerate()
            .map(|(i, (name, shape, number))| {
                let on = song.pick.chord.as_deref() == Some(name);
                let chosen = name.to_string();
                chord_card(("on-screen", i), name, shape, 10., on, p)
                    .w(px((PANEL_W - 24.) / 3. - 1.))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.pick(Some(chosen.clone()), Some(number), cx);
                    }))
            });
        Some(
            panel_frame("shapes-panel", p)
                .px(px(11.))
                .py_4()
                .child(heading("Chords on screen", p).mx_2().mb_1p5())
                .child(div().flex().flex_wrap().gap_y_1().children(cards))
                .into_any_element(),
        )
    }
}

fn panel_frame(id: &'static str, p: &Palette) -> Stateful<Div> {
    div()
        .id(id)
        .w(px(PANEL_W))
        .flex_none()
        .self_start()
        .mt_2()
        .mb_6()
        .max_h(relative(0.96))
        .overflow_y_scroll()
        .bg(p.sidebar)
        .border_1()
        .border_color(p.border)
        .rounded(px(12.))
}

/// A chord to choose: its name over its diagram.
fn chord_card(
    id: impl Into<ElementId>,
    name: &str,
    shape: &Shape,
    gap: f32,
    on: bool,
    p: &Palette,
) -> Stateful<Div> {
    let hover = p.hover;
    let size = if gap >= 11. { 15. } else { 13. };
    div()
        .id(id)
        .flex()
        .flex_col()
        .items_center()
        .gap_1p5()
        .pt_2()
        .pb_1p5()
        .rounded(px(10.))
        .cursor_pointer()
        .map(|d| {
            if on {
                d.bg(p.selected)
            } else {
                d.hover(move |d| d.bg(hover))
            }
        })
        .child(
            chord_symbol(name, fitting_size(name, size, gap * 7.4))
                .font_semibold()
                .text_color(p.ink),
        )
        .child(chord_diagram(shape, gap, p))
}

/// A chord's name at the bottom of a line `NAME_H` high, so that smaller names
/// stand as low as the others.
fn named(name: &str, size: f32, ink: Hsla) -> Div {
    chord_symbol(name, size)
        .h(px(NAME_H))
        .pt(px(NAME_H - (size * 1.3).round()))
        .font_semibold()
        .text_color(ink)
}

/// A chord's name underlined in its color; pointing at it shows how it is
/// played there.
fn chord_button(
    id: impl Into<ElementId>,
    name: &str,
    shape: Option<Shape>,
    label: impl IntoElement,
    color: Hsla,
    p: &Palette,
) -> Stateful<Div> {
    let button = div()
        .id(id)
        .flex()
        .pb(px(3.))
        .border_b(px(3.))
        .border_color(color)
        .cursor_pointer()
        .child(label);
    let Some(shape) = shape else { return button };
    let (name, p) = (name.to_string(), *p);
    button
        .tooltip_show_delay(Duration::from_millis(60))
        .tooltip(move |_, cx| {
            let (name, shape) = (name.clone(), shape.clone());
            cx.new(|_| ChordCard { name, shape, p }).into()
        })
}

/// What pointing at a chord shows: its name, diagram and frets.
struct ChordCard {
    name: String,
    shape: Shape,
    p: Palette,
}

impl Render for ChordCard {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let p = &self.p;
        // clear of the pointer
        div().pt_3().pl_2().child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap_1p5()
                .px_2()
                .py_2p5()
                .rounded(px(10.))
                .bg(p.surface)
                .border_1()
                .border_color(p.border)
                .shadow_md()
                .child(
                    chord_symbol(&self.name, 17.)
                        .font_semibold()
                        .text_color(p.ink),
                )
                .child(chord_diagram(&self.shape, 14., p))
                .child(
                    div()
                        .text_xs()
                        .text_color(p.muted)
                        .child(fingering(&self.shape)),
                ),
        )
    }
}

/// The most common bar of the right hand, slot by slot.
fn strumming(pattern: &Pattern, p: &Palette) -> Canvas<()> {
    const SLOT_H: f32 = 14.;
    const ROW: f32 = 20.;
    let sub = pattern.subdiv.max(1);
    let rows = [
        (pattern.treble.clone(), p.ink),
        (pattern.bass.clone(), p.accent),
    ];
    let slots = rows[0].0.len().max(rows[1].0.len()).max(1);
    let rest = p.selected;
    canvas(
        |_, _, _| (),
        move |bounds, (), window, _| {
            window.paint_layer(|window| {
                // a little more room between the beats
                let gaps = (slots.div_ceil(sub) - 1) as f32 * 7.;
                let step = (bounds.size.width + px(3. - gaps)) / slots as f32;
                for (y, (hits, color)) in rows.iter().enumerate() {
                    for k in 0..slots {
                        let x = step * k as f32 + px((k / sub) as f32 * 7.);
                        let at = bounds.origin + point(x, px(y as f32 * ROW));
                        let hit = hits.get(k).copied().unwrap_or(false);
                        let slot = Bounds::new(at, size(step - px(3.), px(SLOT_H)));
                        let color = if hit { *color } else { rest };
                        window.paint_quad(fill(slot, color).corner_radii(px(2.5)));
                    }
                }
            });
        },
    )
    .w_full()
    .h(px(ROW + SLOT_H))
}

/// `playing`: the bars chosen, and the one being played with how far into it.
fn paint_map(
    a: &Analysis,
    roots: &[String],
    span: Range<i32>,
    playing: Option<&(Range<i32>, (i32, f64))>,
    bounds: Bounds<Pixels>,
    p: &Palette,
    window: &mut Window,
) {
    let beats = a.meta.beats_per_bar.max(1) as f32;
    let bars = (span.end - span.start).max(1) as f32;
    let bar_w = bounds.size.width / bars;
    let x = |bar: f32| bounds.left() + bar_w * (bar - span.start as f32);
    let top = bounds.top();
    let band = |from: Pixels, to: Pixels, color: Hsla, window: &mut Window| {
        let area = Bounds::from_corners(point(from, top), point(to, top + px(MAP_H)));
        window.paint_quad(fill(area, color));
    };
    let start = |s: &crate::model::Segment| s.bar as f32 + (s.beat_in_bar - 1) as f32 / beats;
    band(bounds.left(), bounds.right(), p.chord_other, window);
    for (i, s) in a.segments.iter().enumerate() {
        // a chord sounds until the next one
        let end = a.segments.get(i + 1).map_or(span.end as f32, start);
        band(x(start(s)), x(end), root_color(roots, &s.chord, p), window);
    }
    for number in (span.start..span.end).filter(|n| n % 4 == 1 && *n > 1) {
        let w = px(if number % 8 == 1 { 2. } else { 1. });
        let at = x(number as f32);
        band(at, at + w, p.bg, window);
    }
    if let Some((chosen, (bar, within))) = playing {
        let veil = p.bg.opacity(0.78);
        band(bounds.left(), x(chosen.start as f32), veil, window);
        band(x(chosen.end as f32), bounds.right(), veil, window);
        let at = x(*bar as f32 + *within as f32).min(bounds.right() - px(2.));
        band(at, at + px(2.), p.ink, window);
    }
}

/// Opens a song's analysis for the page.
pub(super) fn open(dir: &Path) -> anyhow::Result<OpenSong> {
    Ok(OpenSong::new(
        dir.to_path_buf(),
        Analysis::load(&dir.join("analysis.json"))?,
    ))
}

#[cfg(test)]
mod tests {
    use super::Lines;

    #[test]
    fn a_pickup_stands_before_bar_one() {
        let lines = Lines::from_bar_one(0, 100, 4);
        assert_eq!(lines.count(), 25);
        assert_eq!(lines.line(0), 0..5);
        assert_eq!(lines.line(1), 5..9);
        assert_eq!(lines.line(24), 97..100);
        assert_eq!(
            [0, 1, 4, 5, 99, 500].map(|n| lines.line_of(n)),
            [0, 0, 0, 1, 24, 24]
        );
        assert_eq!(lines.numbers(0..2), 0..9);
        let single = Lines::from_bar_one(0, 1, 4);
        assert_eq!((single.count(), single.line(0)), (1, 0..1));
    }

    #[test]
    fn without_a_pickup_lines_are_even() {
        let lines = Lines::from_bar_one(1, 9, 4);
        assert_eq!(lines.count(), 3);
        assert_eq!(lines.line(0), 0..4);
        assert_eq!(lines.line(2), 8..9);
        assert_eq!([1, 4, 5, 9].map(|n| lines.line_of(n)), [0, 0, 1, 2]);
    }

    #[test]
    fn the_chart_counts_a_pickup_like_any_bar() {
        let lines = Lines::even(0, 100, 4, 0);
        assert_eq!((lines.count(), lines.line(0)), (25, 0..4));
        assert_eq!([0, 3, 4].map(|n| lines.line_of(n)), [0, 0, 1]);
    }

    #[test]
    fn a_line_that_does_not_fit_is_halved() {
        // bar 6 needs a line of its own, bars 9 to 12 fit in twos
        let lines = Lines::from_bar_one(1, 14, 4)
            .split(|l| l.len() == 1 || !l.contains(&5) && (l.len() < 3 || !l.contains(&8)));
        let all: Vec<_> = (0..lines.count()).map(|l| lines.line(l)).collect();
        assert_eq!(all, [0..4, 4..5, 5..6, 6..8, 8..10, 10..12, 12..14]);
        assert_eq!([1, 6, 7, 13, 99].map(|n| lines.line_of(n)), [0, 2, 3, 6, 6]);
    }
}
