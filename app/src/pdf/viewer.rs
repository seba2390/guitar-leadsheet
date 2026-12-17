//! The viewer's view: a toolbar and the pages, drawn as they come into view.
//! Ported from Pistachio's `PdfViewer`, shown inside the window instead of in a
//! dialog, without links (engraved sheets have none).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::scroll::Scrollbar;
use gpui_kit::component::spinner::Spinner;
use gpui_kit::component::{Disableable as _, Sizable as _, StyledExt as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use super::layout::{self, Frame, Layout, Place};
use super::{DARK_PAGE, Document, PageSize};
use crate::palette::Palette;

/// Around the visible pages, so many more are drawn.
const AHEAD: usize = 1;
/// And so many are kept.
const KEPT: usize = 3;
/// How far the arrow keys scroll.
const LINE: f32 = 60.;
pub const TOOLBAR: f32 = 48.;

/// The viewer asks to be closed.
pub struct Close;

enum State {
    Opening,
    Failed(SharedString),
    Open { doc: Document, sizes: Vec<PageSize> },
}

/// How a page is drawn.
#[derive(Clone, Copy, PartialEq)]
struct Look {
    scale: f32,
    dark: bool,
}

struct Page {
    look: Look,
    image: Arc<RenderImage>,
}

pub struct PdfViewer {
    title: SharedString,
    focus: FocusHandle,
    scroll: ScrollHandle,
    state: State,
    /// `None` fills the width.
    zoom: Option<f32>,
    layout: Option<Layout>,
    /// What stays where it is when the zoom changes, from the top of the view.
    anchor: f32,
    pages: HashMap<usize, Page>,
    broken: HashSet<usize>,
    drawing: Option<Task<()>>,
    /// Pages drawn dark; `None` follows the app.
    dark_pages: Option<bool>,
    /// The room the pages get: the window minus what is around the viewer.
    pub chrome: Size<Pixels>,
    _opening: Task<()>,
    _release: Subscription,
}

impl EventEmitter<Close> for PdfViewer {}

impl PdfViewer {
    pub fn new(path: PathBuf, title: SharedString, cx: &mut Context<Self>) -> Self {
        let opened = cx
            .background_executor()
            .spawn(async move { Document::open(&path) });
        let opening = cx.spawn(async move |this, cx| {
            let opened = opened.await;
            let _ = this.update(cx, |this, cx| {
                this.state = match opened {
                    Ok((doc, sizes)) => State::Open { doc, sizes },
                    Err(error) => {
                        State::Failed(format!("The sheet can't be shown: {error}.").into())
                    }
                };
                cx.notify();
            });
        });
        let release = cx.on_release(|this, cx| {
            for (_, page) in this.pages.drain() {
                cx.drop_image(page.image, None);
            }
        });
        Self {
            title,
            focus: cx.focus_handle(),
            scroll: ScrollHandle::new(),
            state: State::Opening,
            zoom: None,
            layout: None,
            anchor: 0.,
            pages: HashMap::new(),
            broken: HashSet::new(),
            drawing: None,
            dark_pages: None,
            chrome: size(px(0.), px(0.)),
            _opening: opening,
            _release: release,
        }
    }

    pub fn focus_handle(&self) -> FocusHandle {
        self.focus.clone()
    }

    fn is_dark(&self, cx: &App) -> bool {
        self.dark_pages
            .unwrap_or_else(|| gpui_kit::component::ActiveTheme::theme(cx).mode.is_dark())
    }

    fn top(&self) -> f32 {
        -self.scroll.offset().y.as_f32()
    }

    fn scroll_to(&self, top: f32) {
        let x = self.scroll.offset().x;
        let top = match &self.layout {
            Some(layout) => top.min(layout.height - self.scroll.bounds().size.height.as_f32()),
            None => top,
        };
        self.scroll.set_offset(point(x, px(-top.max(0.))));
    }

    fn go(&mut self, place: Place, cx: &mut Context<Self>) {
        if let Some(layout) = &self.layout {
            self.scroll_to(layout.y(place) - layout::GAP);
            cx.notify();
        }
    }

    /// Zooms to `zoom`, with what is at `anchor` in the view staying there.
    fn zoom_to(&mut self, zoom: Option<f32>, anchor: f32, cx: &mut Context<Self>) {
        self.zoom = zoom.map(|zoom| zoom.clamp(layout::MIN_SCALE, layout::MAX_SCALE));
        self.anchor = anchor;
        cx.notify();
    }

    fn zoom_step(&mut self, zoom_in: bool, cx: &mut Context<Self>) {
        if let Some(layout) = &self.layout {
            let zoom = layout::step(layout.scale(), zoom_in);
            let middle = self.scroll.bounds().size.height.as_f32() / 2.;
            self.zoom_to(Some(zoom), middle, cx);
        }
    }

    fn zoom_by(&mut self, factor: f32, at: Point<Pixels>, cx: &mut Context<Self>) {
        if let Some(layout) = &self.layout {
            let zoom = layout.scale() * factor;
            let anchor = (at.y - self.scroll.bounds().top()).as_f32();
            self.zoom_to(Some(zoom), anchor, cx);
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let Some(layout) = &self.layout else { return };
        let view = self.scroll.bounds().size.height.as_f32();
        let (top, height) = (self.top(), layout.height);
        let key = &event.keystroke;
        if key.modifiers.secondary(cx) {
            match key.key.as_str() {
                "=" | "+" => self.zoom_step(true, cx),
                "-" => self.zoom_step(false, cx),
                "0" => self.zoom_to(None, 0., cx),
                "up" => self.scroll_to(0.),
                "down" => self.scroll_to(height),
                _ => return,
            }
        } else if key.modifiers.alt || key.modifiers.control {
            return;
        } else {
            let page = layout.page_at(top + layout::GAP + 1.);
            match key.key.as_str() {
                "escape" => cx.emit(Close),
                "up" => self.scroll_to(top - LINE),
                "down" => self.scroll_to(top + LINE),
                "space" if key.modifiers.shift => self.scroll_to(top - view * 0.9),
                "pageup" => self.scroll_to(top - view * 0.9),
                "space" | "pagedown" => self.scroll_to(top + view * 0.9),
                "home" => self.scroll_to(0.),
                "end" => self.scroll_to(height),
                "left" => self.go(
                    Place {
                        page: page.saturating_sub(1),
                        y: 0.,
                    },
                    cx,
                ),
                "right" => self.go(
                    Place {
                        page: page + 1,
                        y: 0.,
                    },
                    cx,
                ),
                _ => return,
            }
        }
        cx.stop_propagation();
        cx.notify();
    }

    /// The layout in a view `width` wide, scrolled to where it was before it changed.
    fn lay_out(&mut self, width: f32) -> Option<Layout> {
        let State::Open { sizes, .. } = &self.state else {
            return None;
        };
        let scale = self.zoom.unwrap_or_else(|| layout::fit(sizes, width));
        let new = Layout::new(sizes, scale, width);
        if let Some(old) = self.layout.take()
            && old != new
        {
            let anchor = std::mem::take(&mut self.anchor);
            let place = old.place(self.top() + anchor);
            let middle = (-self.scroll.offset().x.as_f32() + width / 2.) / old.width;
            let left = (middle * new.width - width / 2.).max(0.);
            let top = (new.y(place) - anchor).max(0.);
            self.scroll.set_offset(point(px(-left), px(-top)));
        }
        self.layout = Some(new.clone());
        Some(new)
    }

    /// Starts drawing the first of `wanted` that does not look like `look`.
    fn draw(
        &mut self,
        wanted: impl IntoIterator<Item = usize>,
        look: Look,
        cx: &mut Context<Self>,
    ) {
        let State::Open { doc, .. } = &self.state else {
            return;
        };
        let next = wanted.into_iter().find(|page| {
            !self.broken.contains(page) && self.pages.get(page).is_none_or(|p| p.look != look)
        });
        let Some(page) = next.filter(|_| self.drawing.is_none()) else {
            return;
        };
        let doc = doc.clone();
        let drawn = cx.background_executor().spawn(async move {
            let picture = doc.draw(page, look.scale, look.dark)?;
            let buffer = image::RgbaImage::from_raw(picture.width, picture.height, picture.pixels)
                .ok_or("its picture has another size")?;
            Ok::<_, String>(Arc::new(RenderImage::new(smallvec::smallvec![
                image::Frame::new(buffer)
            ])))
        });
        self.drawing = Some(cx.spawn(async move |this, cx| {
            let drawn = drawn.await;
            let _ = this.update(cx, |this, cx| {
                this.drawing = None;
                match drawn {
                    Ok(image) => {
                        if let Some(old) = this.pages.insert(page, Page { look, image }) {
                            cx.drop_image(old.image, None);
                        }
                    }
                    Err(error) => {
                        eprintln!("page {}: {error}", page + 1);
                        this.broken.insert(page);
                    }
                }
                cx.notify();
            });
        }));
    }

    fn render_pages(
        &mut self,
        view: Size<Pixels>,
        p: &Palette,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(layout) = self.lay_out(view.width.as_f32()) else {
            return self.render_message(p).into_any_element();
        };
        let visible = layout.visible(self.top(), view.height.as_f32());
        let count = layout.count();
        let look = Look {
            scale: layout.scale() * window.scale_factor(),
            dark: self.is_dark(cx),
        };
        let around = |range: &std::ops::Range<usize>, by: usize| {
            range.start.saturating_sub(by)..(range.end + by).min(count)
        };
        let kept = around(&visible, KEPT);
        let gone: Vec<usize> = self
            .pages
            .keys()
            .copied()
            .filter(|page| !kept.contains(page))
            .collect();
        for page in gone {
            if let Some(page) = self.pages.remove(&page) {
                cx.drop_image(page.image, Some(window));
            }
        }
        let wanted = visible.clone().chain(around(&visible, AHEAD));
        self.draw(wanted, look, cx);
        let pages: Vec<_> = visible
            .map(|page| self.render_page(page, layout.frame(page), look.dark, p))
            .collect();
        div()
            .relative()
            .flex_1()
            .min_h_0()
            .bg(p.sunken)
            .child(
                div()
                    .id("pdf-pages")
                    .size_full()
                    .overflow_scroll()
                    .track_scroll(&self.scroll)
                    .on_pinch(cx.listener(|this, event: &PinchEvent, _, cx| {
                        this.zoom_by(1. + event.delta, event.position, cx);
                    }))
                    .child(
                        div()
                            .relative()
                            .flex_none()
                            .w(px(layout.width))
                            .h(px(layout.height))
                            .children(pages),
                    ),
            )
            .child(Scrollbar::vertical(&self.scroll))
            .into_any_element()
    }

    fn render_page(&self, page: usize, frame: Frame, dark: bool, p: &Palette) -> AnyElement {
        let drawn = self.pages.get(&page);
        div()
            .id(("pdf-page", page))
            .absolute()
            .left(px(frame.x))
            .top(px(frame.y))
            .w(px(frame.width))
            .h(px(frame.height))
            .shadow(p.page_shadow())
            .bg(if dark { rgb(DARK_PAGE).into() } else { white() })
            .when_some(drawn, |this, page| {
                this.child(
                    img(page.image.clone())
                        .size_full()
                        .object_fit(ObjectFit::Fill),
                )
            })
            .when(self.broken.contains(&page), |this| {
                this.child(
                    div()
                        .absolute()
                        .inset_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_sm()
                        .text_color(p.muted)
                        .child("This page can't be shown"),
                )
            })
            .into_any_element()
    }

    fn render_message(&self, p: &Palette) -> impl IntoElement {
        let body: AnyElement = match &self.state {
            State::Failed(error) => div()
                .text_sm()
                .text_color(p.muted)
                .child(error.clone())
                .into_any_element(),
            _ => Spinner::new().color(p.muted).into_any_element(),
        };
        div()
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .bg(p.sunken)
            .child(body)
    }

    fn render_toolbar(&self, p: &Palette, cx: &mut Context<Self>) -> impl IntoElement {
        let dark = self.is_dark(cx);
        let open = self.layout.as_ref().map(|layout| {
            let page = layout.page_at(self.top() + self.scroll.bounds().size.height.as_f32() / 3.);
            (page + 1, layout.count(), layout.scale())
        });
        let icon = |id: &'static str, icon: IconName, tip: &'static str| {
            Button::new(id).ghost().small().icon(icon).tooltip(tip)
        };
        div()
            .flex()
            .flex_none()
            .items_center()
            .gap_1()
            .h(px(TOOLBAR))
            .px_3()
            .border_b_1()
            .border_color(p.border)
            .bg(p.bg)
            .child(
                Button::new("pdf-back")
                    .ghost()
                    .small()
                    .icon(IconName::ArrowLeft)
                    .label("Back")
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(Close))),
            )
            .child(div().w(px(1.)).h(px(18.)).mx_2().bg(p.border))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_sm()
                    .font_medium()
                    .text_color(p.ink)
                    .truncate()
                    .child(self.title.clone()),
            )
            .when_some(open, |this, (page, count, scale)| {
                this.child(
                    div()
                        .px_2()
                        .text_xs()
                        .text_color(p.muted)
                        .child(format!("Page {page} of {count}")),
                )
                .child(div().w(px(1.)).h(px(18.)).mx_1().bg(p.border))
                .child(
                    icon("pdf-zoom-out", IconName::Minus, "Zoom out")
                        .disabled(scale <= layout::MIN_SCALE)
                        .on_click(cx.listener(|this, _, _, cx| this.zoom_step(false, cx))),
                )
                .child(
                    Button::new("pdf-fit")
                        .ghost()
                        .small()
                        .w(px(56.))
                        .label(format!("{:.0}%", scale * 100.))
                        .tooltip("Fit to width")
                        .on_click(cx.listener(|this, _, _, cx| this.zoom_to(None, 0., cx))),
                )
                .child(
                    icon("pdf-zoom-in", IconName::Plus, "Zoom in")
                        .disabled(scale >= layout::MAX_SCALE)
                        .on_click(cx.listener(|this, _, _, cx| this.zoom_step(true, cx))),
                )
                .child(div().w(px(1.)).h(px(18.)).mx_1().bg(p.border))
                .child(
                    if dark {
                        icon("pdf-dark", IconName::Sun, "Light pages")
                    } else {
                        icon("pdf-dark", IconName::Moon, "Dark pages")
                    }
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.dark_pages = Some(!dark);
                        cx.notify();
                    })),
                )
            })
    }
}

impl Render for PdfViewer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = Palette::current(cx);
        let area = window.viewport_size();
        let view = size(
            (area.width - self.chrome.width).max(px(1.)),
            (area.height - self.chrome.height - px(TOOLBAR)).max(px(1.)),
        );
        let pages = self.render_pages(view, &p, window, cx);
        div()
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::on_key_down))
            .size_full()
            .flex()
            .flex_col()
            .child(self.render_toolbar(&p, cx))
            .child(pages)
    }
}
