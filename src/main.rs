mod button;
mod read_pdf;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use button::Button;
use gpui::{
    App, Bounds, Context, ExternalPaths, FocusHandle, Focusable, KeyBinding, KeyDownEvent,
    PinchEvent, Point, RenderImage, ScrollDelta, ScrollEvent, ScrollHandle, Task, Window,
    WindowBounds, WindowOptions, actions, div, prelude::*, px, rgb, size,
};
use gpui_platform::application;
use read_pdf::{PdfWorker, RenderKey, RenderMode, RenderedPage, WorkerEvent};

const MIN_ZOOM: f32 = 0.25;
const MAX_ZOOM: f32 = 5.0;
const ZOOM_STEP: f32 = 1.25;
const TOOLBAR_HEIGHT: f32 = 52.0;
const VIEWPORT_PADDING: f32 = 24.0;
const PAGE_CACHE_CAPACITY: usize = 6;

actions!(
    pdf_viewer,
    [
        OpenFile,
        PrevPage,
        NextPage,
        FirstPage,
        LastPage,
        ZoomIn,
        ZoomOut,
        ZoomReset,
        ZoomFit,
        ToggleRenderMode,
        Quit,
    ]
);

#[derive(Clone, Copy, Debug, PartialEq)]
enum ZoomMode {
    Fit,
    Custom(f32),
}

struct DocumentState {
    id: u64,
    path: PathBuf,
    page_sizes: Vec<(f32, f32)>,
}

impl DocumentState {
    fn page_count(&self) -> usize {
        self.page_sizes.len()
    }

    fn page_size(&self, index: usize) -> Option<(f32, f32)> {
        self.page_sizes.get(index).copied()
    }

    fn file_name(&self) -> String {
        self.path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.display().to_string())
    }
}

/// Small bounded LRU cache of rendered pages. Returns evicted GPU images so the caller
/// can drop them via `window.drop_image(...)`.
struct PageCache {
    entries: VecDeque<(RenderKey, RenderedPage)>,
    capacity: usize,
}

impl PageCache {
    fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn get(&mut self, key: RenderKey) -> Option<RenderedPage> {
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        let entry = self.entries.remove(pos)?;
        let page = entry.1.clone();
        self.entries.push_back(entry);
        Some(page)
    }

    fn contains(&self, key: RenderKey) -> bool {
        self.entries.iter().any(|(k, _)| *k == key)
    }

    fn insert(&mut self, key: RenderKey, page: RenderedPage) -> Vec<Arc<RenderImage>> {
        let mut evicted = Vec::new();
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key)
            && let Some((_, old)) = self.entries.remove(pos)
            && let Some(img) = old.into_render_image()
        {
            evicted.push(img);
        }
        self.entries.push_back((key, page));
        while self.entries.len() > self.capacity {
            if let Some((_, old)) = self.entries.pop_front()
                && let Some(img) = old.into_render_image()
            {
                evicted.push(img);
            }
        }
        evicted
    }

    fn clear(&mut self) -> Vec<Arc<RenderImage>> {
        self.entries
            .drain(..)
            .filter_map(|(_, page)| page.into_render_image())
            .collect()
    }
}

struct PdfRenderer {
    focus_handle: FocusHandle,
    scroll_handle: ScrollHandle,
    worker: PdfWorker,
    _worker_task: Task<()>,
    next_doc_id: u64,
    active_doc_id: u64,
    doc: Option<DocumentState>,
    page_index: usize,
    zoom_mode: ZoomMode,
    render_mode: RenderMode,
    page_cache: PageCache,
    displayed: Option<(RenderKey, RenderedPage)>,
    last_requested_key: Option<RenderKey>,
    is_loading: bool,
    error: Option<String>,
    page_input: Option<String>,
}

impl Focusable for PdfRenderer {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl PdfRenderer {
    fn new(initial_file: Option<PathBuf>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        window.set_window_title("gpui-hayro");

        let (worker, rx) = PdfWorker::spawn();
        let worker_task = cx.spawn_in(window, async move |this, cx| {
            while let Some(event) = rx.recv().await {
                let updated = this.update_in(cx, |this, window, cx| {
                    this.handle_worker_event(event, window, cx);
                });
                if updated.is_err() {
                    break;
                }
            }
        });

        let mut renderer = Self {
            focus_handle,
            scroll_handle: ScrollHandle::new(),
            worker,
            _worker_task: worker_task,
            next_doc_id: 1,
            active_doc_id: 0,
            doc: None,
            page_index: 0,
            zoom_mode: ZoomMode::Fit,
            render_mode: RenderMode::Raster,
            page_cache: PageCache::new(PAGE_CACHE_CAPACITY),
            displayed: None,
            last_requested_key: None,
            is_loading: false,
            error: None,
            page_input: None,
        };

        if let Some(path) = initial_file {
            renderer.open_path(path, window, cx);
        }

        renderer
    }

    fn open_path(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let doc_id = self.next_doc_id;
        self.next_doc_id += 1;
        self.active_doc_id = doc_id;
        self.is_loading = true;
        self.error = None;
        self.page_input = None;
        self.last_requested_key = None;

        if let Some(name) = path.file_name() {
            window.set_window_title(&format!("{} — gpui-hayro", name.to_string_lossy()));
        }

        self.worker.load(doc_id, path);
        cx.notify();
    }

    fn open_file_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        cx.spawn_in(window, async move |this, cx| {
            if let Some(path) = prompt_for_file().await {
                let _ = this.update_in(cx, |this, window, cx| {
                    this.open_path(path, window, cx);
                });
            }
        })
        .detach();
    }

    fn handle_worker_event(
        &mut self,
        event: WorkerEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match event {
            WorkerEvent::Loaded {
                doc_id,
                path,
                page_sizes,
            } => {
                if doc_id != self.active_doc_id {
                    return;
                }
                self.clear_all_cached_images(window);
                self.is_loading = false;
                self.page_index = 0;
                self.page_input = None;
                self.scroll_handle.set_offset(Point::default());

                if page_sizes.is_empty() {
                    self.doc = None;
                    self.error = Some(format!("{} contains no pages.", path.display()));
                    window.set_window_title("gpui-hayro");
                    cx.notify();
                    return;
                }

                let doc = DocumentState {
                    id: doc_id,
                    path,
                    page_sizes,
                };
                window.set_window_title(&format!("{} — gpui-hayro", doc.file_name()));
                self.doc = Some(doc);
                self.error = None;
                self.ensure_current_page_rendered(window);
                cx.notify();
            }
            WorkerEvent::LoadFailed {
                doc_id,
                path,
                error,
            } => {
                if doc_id != self.active_doc_id {
                    return;
                }
                log::error!("Failed to open {}: {error}", path.display());
                self.is_loading = false;
                self.error = Some(error);
                if let Some(doc) = &self.doc {
                    window.set_window_title(&format!("{} — gpui-hayro", doc.file_name()));
                } else {
                    window.set_window_title("gpui-hayro");
                }
                cx.notify();
            }
            WorkerEvent::Rendered { doc_id, key, page } => {
                if doc_id != self.active_doc_id {
                    if let Some(img) = page.into_render_image() {
                        let _ = window.drop_image(img);
                    }
                    return;
                }

                let evicted = self.page_cache.insert(key, page.clone());
                self.drop_unused_images(evicted, window);

                let desired = self.desired_render_key(window);
                if Some(key) == desired
                    || (key.page_index == self.page_index && self.displayed.is_none())
                {
                    self.set_displayed(key, page, window);
                    self.error = None;
                    cx.notify();
                }
            }
            WorkerEvent::RenderFailed { doc_id, key, error } => {
                if doc_id != self.active_doc_id {
                    return;
                }
                log::error!("Failed to render page {}: {error}", key.page_index + 1);
                if key.page_index == self.page_index {
                    self.error = Some(format!(
                        "Failed to render page {}: {error}",
                        key.page_index + 1
                    ));
                    cx.notify();
                }
            }
        }
    }

    fn set_displayed(&mut self, key: RenderKey, page: RenderedPage, window: &mut Window) {
        let old = self.displayed.replace((key, page));
        if let Some((old_key, old_page)) = old
            && !self.page_cache.contains(old_key)
            && let Some(img) = old_page.into_render_image()
        {
            let _ = window.drop_image(img);
        }
    }

    fn drop_unused_images(&self, images: Vec<Arc<RenderImage>>, window: &mut Window) {
        let displayed_id = self.displayed.as_ref().and_then(|(_, page)| match page {
            RenderedPage::Raster(img) => Some(img.id),
            RenderedPage::Svg(_) => None,
        });
        for img in images {
            if Some(img.id) != displayed_id {
                let _ = window.drop_image(img);
            }
        }
    }

    fn clear_all_cached_images(&mut self, window: &mut Window) {
        let mut to_drop = self.page_cache.clear();
        if let Some((_, page)) = self.displayed.take()
            && let Some(img) = page.into_render_image()
            && !to_drop.iter().any(|existing| existing.id == img.id)
        {
            to_drop.push(img);
        }
        for img in to_drop {
            let _ = window.drop_image(img);
        }
    }

    fn available_viewport(&self, window: &Window) -> (f32, f32) {
        let vp = window.viewport_size();
        let w = (f32::from(vp.width) - VIEWPORT_PADDING).max(64.0);
        let h = (f32::from(vp.height) - TOOLBAR_HEIGHT - VIEWPORT_PADDING).max(64.0);
        (w, h)
    }

    fn effective_zoom(&self, window: &Window) -> f32 {
        match self.zoom_mode {
            ZoomMode::Custom(zoom) => clamp_zoom(zoom),
            ZoomMode::Fit => {
                let Some(doc) = &self.doc else {
                    return 1.0;
                };
                let Some((page_w, page_h)) = doc.page_size(self.page_index) else {
                    return 1.0;
                };
                let (avail_w, avail_h) = self.available_viewport(window);
                compute_fit_zoom(page_w, page_h, avail_w, avail_h)
            }
        }
    }

    fn desired_render_key(&self, window: &Window) -> Option<RenderKey> {
        self.doc.as_ref()?;
        let zoom = self.effective_zoom(window);
        let raster_scale = quantize_scale(zoom * window.scale_factor());
        Some(RenderKey::new(
            self.page_index,
            raster_scale,
            self.render_mode,
        ))
    }

    fn prefetch_keys(&self, current_key: RenderKey) -> Vec<RenderKey> {
        let Some(doc) = &self.doc else {
            return Vec::new();
        };
        let count = doc.page_count();
        let mut keys = Vec::with_capacity(2);
        if self.page_index + 1 < count {
            let next = RenderKey {
                page_index: self.page_index + 1,
                ..current_key
            };
            if !self.page_cache.contains(next) {
                keys.push(next);
            }
        }
        if self.page_index > 0 {
            let prev = RenderKey {
                page_index: self.page_index - 1,
                ..current_key
            };
            if !self.page_cache.contains(prev) {
                keys.push(prev);
            }
        }
        keys
    }

    fn ensure_current_page_rendered(&mut self, window: &mut Window) {
        let Some(doc_id) = self.doc.as_ref().map(|d| d.id) else {
            return;
        };
        let Some(key) = self.desired_render_key(window) else {
            return;
        };

        if let Some(cached) = self.page_cache.get(key) {
            self.last_requested_key = Some(key);
            let needs_swap = self
                .displayed
                .as_ref()
                .is_none_or(|(disp_key, _)| *disp_key != key);
            if needs_swap {
                self.set_displayed(key, cached, window);
            }
            let prefetch = self.prefetch_keys(key);
            if !prefetch.is_empty() {
                self.worker.queue_prefetch(doc_id, prefetch);
            }
            return;
        }

        if self.last_requested_key == Some(key) {
            return;
        }
        self.last_requested_key = Some(key);
        let prefetch = self.prefetch_keys(key);
        self.worker.request_render(doc_id, key, prefetch);
    }

    fn go_to_page(&mut self, target_index: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(count) = self.doc.as_ref().map(DocumentState::page_count) else {
            return;
        };
        if count == 0 {
            return;
        }
        let clamped = target_index.min(count - 1);
        if clamped == self.page_index {
            return;
        }
        self.page_index = clamped;
        self.page_input = None;
        self.scroll_handle.set_offset(Point::default());
        self.ensure_current_page_rendered(window);
        cx.notify();
    }

    fn prev_page(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.page_index > 0 {
            self.go_to_page(self.page_index - 1, window, cx);
        }
    }

    fn next_page(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(doc) = &self.doc
            && self.page_index + 1 < doc.page_count()
        {
            self.go_to_page(self.page_index + 1, window, cx);
        }
    }

    fn first_page(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.go_to_page(0, window, cx);
    }

    fn last_page(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(doc) = &self.doc
            && doc.page_count() > 0
        {
            self.go_to_page(doc.page_count() - 1, window, cx);
        }
    }

    fn set_zoom(&mut self, new_zoom: f32, window: &mut Window, cx: &mut Context<Self>) {
        if self.doc.is_none() {
            return;
        }
        self.zoom_mode = ZoomMode::Custom(clamp_zoom(new_zoom));
        self.ensure_current_page_rendered(window);
        cx.notify();
    }

    fn zoom_in(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let current = self.effective_zoom(window);
        self.set_zoom(current * ZOOM_STEP, window, cx);
    }

    fn zoom_out(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let current = self.effective_zoom(window);
        self.set_zoom(current / ZOOM_STEP, window, cx);
    }

    fn zoom_reset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_zoom(1.0, window, cx);
    }

    fn zoom_fit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.doc.is_none() {
            return;
        }
        self.zoom_mode = ZoomMode::Fit;
        self.scroll_handle.set_offset(Point::default());
        self.ensure_current_page_rendered(window);
        cx.notify();
    }

    fn toggle_render_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.render_mode = self.render_mode.toggled();
        self.last_requested_key = None;
        self.ensure_current_page_rendered(window);
        cx.notify();
    }

    fn handle_drop(&mut self, paths: &ExternalPaths, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = paths
            .paths()
            .iter()
            .find(|p| is_pdf_path(p))
            .or_else(|| paths.paths().first())
            .cloned();
        if let Some(path) = chosen {
            self.open_path(path, window, cx);
        }
    }

    fn handle_pinch(&mut self, event: &PinchEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.doc.is_none() {
            return;
        }
        let factor = (1.0 + event.delta).clamp(0.5, 2.0);
        let current = self.effective_zoom(window);
        self.set_zoom(current * factor, window, cx);
    }

    fn handle_scroll(&mut self, event: &ScrollEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.doc.is_none() || !(event.modifiers.platform || event.modifiers.control) {
            return;
        }
        let dy = match event.delta {
            ScrollDelta::Pixels(pt) => f32::from(pt.y),
            ScrollDelta::Lines(pt) => pt.y * 20.0,
        };
        if dy.abs() < f32::EPSILON {
            return;
        }
        cx.stop_propagation();
        let factor = (1.0 + dy * 0.005).clamp(0.8, 1.25);
        let current = self.effective_zoom(window);
        self.set_zoom(current * factor, window, cx);
    }

    fn start_page_input(&mut self, cx: &mut Context<Self>) {
        if self.doc.is_none() {
            return;
        }
        self.page_input = Some(String::new());
        cx.notify();
    }

    fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(buf) = self.page_input.as_mut() else {
            return;
        };

        match event.keystroke.key.as_str() {
            "escape" => {
                self.page_input = None;
                cx.notify();
            }
            "enter" => {
                let parsed = buf.parse::<usize>().ok();
                self.page_input = None;
                if let Some(one_based) = parsed
                    && one_based >= 1
                {
                    self.go_to_page(one_based - 1, window, cx);
                } else {
                    cx.notify();
                }
            }
            "backspace" => {
                buf.pop();
                cx.notify();
            }
            key if key.len() == 1 && key.bytes().all(|b| b.is_ascii_digit()) && buf.len() < 6 => {
                buf.push_str(key);
                cx.notify();
            }
            _ => {}
        }
    }
}

impl Render for PdfRenderer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Keep raster resolution synchronized with window resizes or DPI changes.
        self.ensure_current_page_rendered(window);

        let has_doc = self.doc.is_some();
        let page_count = self.doc.as_ref().map_or(0, DocumentState::page_count);
        let current_page_display = if has_doc { self.page_index + 1 } else { 0 };
        let effective_zoom = self.effective_zoom(window);
        let zoom_percent = (effective_zoom * 100.0).round() as u32;
        let is_fit = matches!(self.zoom_mode, ZoomMode::Fit);
        let can_prev = has_doc && self.page_index > 0;
        let can_next = has_doc && self.page_index + 1 < page_count;
        let can_zoom_out = has_doc && effective_zoom > MIN_ZOOM + 0.001;
        let can_zoom_in = has_doc && effective_zoom < MAX_ZOOM - 0.001;
        let is_svg = self.render_mode == RenderMode::Svg;

        let desired_key = self.desired_render_key(window);
        let is_rendering_page = has_doc
            && desired_key.is_some()
            && self
                .displayed
                .as_ref()
                .is_none_or(|(key, _)| Some(*key) != desired_key);

        let page_size = self
            .doc
            .as_ref()
            .and_then(|d| d.page_size(self.page_index))
            .map(|(w, h)| (w * effective_zoom, h * effective_zoom));
        let (avail_w, avail_h) = self.available_viewport(window);

        let key_ctx = if self.page_input.is_some() {
            "PageInput"
        } else {
            "PdfViewer"
        };

        let page_indicator_label = if let Some(buf) = &self.page_input {
            format!("[{}|] / {}", buf, page_count)
        } else {
            format!("{} / {}", current_page_display, page_count)
        };

        div()
            .id("pdf-root")
            .key_context(key_ctx)
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .on_action(cx.listener(|this, _: &OpenFile, window, cx| {
                this.open_file_dialog(window, cx);
            }))
            .on_action(cx.listener(|this, _: &PrevPage, window, cx| {
                this.prev_page(window, cx);
            }))
            .on_action(cx.listener(|this, _: &NextPage, window, cx| {
                this.next_page(window, cx);
            }))
            .on_action(cx.listener(|this, _: &FirstPage, window, cx| {
                this.first_page(window, cx);
            }))
            .on_action(cx.listener(|this, _: &LastPage, window, cx| {
                this.last_page(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomIn, window, cx| {
                this.zoom_in(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomOut, window, cx| {
                this.zoom_out(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomReset, window, cx| {
                this.zoom_reset(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomFit, window, cx| {
                this.zoom_fit(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleRenderMode, window, cx| {
                this.toggle_render_mode(window, cx);
            }))
            .on_drop(cx.listener(Self::handle_drop))
            .flex()
            .flex_col()
            .bg(rgb(0x2b2b30))
            .size_full()
            .text_color(rgb(0xf4f4f5))
            // Toolbar
            .child(
                div()
                    .w_full()
                    .h(px(TOOLBAR_HEIGHT))
                    .flex_none()
                    .px_3()
                    .bg(rgb(0x18181b))
                    .border_b_1()
                    .border_color(rgb(0x3f3f46))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div().flex().items_center().gap_2().child(
                            Button::new("open-file-button", "Open")
                                .on_click(cx.listener(|this, _, win, cx| {
                                    this.open_file_dialog(win, cx);
                                })),
                        ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                Button::new("prev", "<")
                                    .disabled(!can_prev)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.prev_page(win, cx);
                                    })),
                            )
                            .child(
                                div()
                                    .id("page-indicator")
                                    .px_2()
                                    .py_1()
                                    .rounded_md()
                                    .text_sm()
                                    .bg(if self.page_input.is_some() {
                                        rgb(0x27272a)
                                    } else {
                                        rgb(0x18181b)
                                    })
                                    .border_1()
                                    .border_color(if self.page_input.is_some() {
                                        rgb(0x60a5fa)
                                    } else {
                                        rgb(0x27272a)
                                    })
                                    .when(has_doc, |this| {
                                        this.cursor_pointer()
                                            .hover(|style| style.border_color(rgb(0x52525b)))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.start_page_input(cx);
                                            }))
                                    })
                                    .child(page_indicator_label),
                            )
                            .child(
                                Button::new("next", ">")
                                    .disabled(!can_next)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.next_page(win, cx);
                                    })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                Button::new("zoom-minus", "-")
                                    .disabled(!can_zoom_out)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.zoom_out(win, cx);
                                    })),
                            )
                            .child(
                                Button::new("zoom-reset", format!("{zoom_percent}%"))
                                    .disabled(!has_doc)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.zoom_reset(win, cx);
                                    })),
                            )
                            .child(
                                Button::new("zoom-plus", "+")
                                    .disabled(!can_zoom_in)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.zoom_in(win, cx);
                                    })),
                            )
                            .child(
                                Button::new("zoom-fit", "Fit")
                                    .disabled(!has_doc)
                                    .active(has_doc && is_fit)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.zoom_fit(win, cx);
                                    })),
                            )
                            .child(
                                Button::new("render-mode", self.render_mode.label())
                                    .disabled(!has_doc)
                                    .active(has_doc && is_svg)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.toggle_render_mode(win, cx);
                                    })),
                            ),
                    ),
            )
            // Optional error banner
            .when_some(self.error.clone(), |this, err| {
                this.child(
                    div()
                        .w_full()
                        .flex_none()
                        .px_4()
                        .py_2()
                        .bg(rgb(0x7f1d1d))
                        .text_sm()
                        .text_color(rgb(0xfecaca))
                        .child(err),
                )
            })
            // Main scrollable viewport
            .child(
                div()
                    .id("pdf-viewport")
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .overflow_scroll()
                    .track_scroll(&self.scroll_handle)
                    .on_pinch(cx.listener(Self::handle_pinch))
                    .on_scroll(cx.listener(Self::handle_scroll))
                    .child(match (page_size, self.displayed.as_ref()) {
                        (Some((display_w, display_h)), Some((_, rendered))) => {
                            let fits_x = display_w <= avail_w;
                            let fits_y = display_h <= avail_h;
                            div()
                                .min_w_full()
                                .min_h_full()
                                .flex()
                                .when(fits_x, |d| d.justify_center())
                                .when(fits_y, |d| d.items_center())
                                .p(px(VIEWPORT_PADDING / 2.0))
                                .child(
                                    div()
                                        .w(px(display_w))
                                        .h(px(display_h))
                                        .flex_none()
                                        .bg(rgb(0xffffff))
                                        .shadow_lg()
                                        .child(
                                            gpui::img(rendered.as_image_source()).size_full(),
                                        ),
                                )
                        }
                        _ => div()
                            .size_full()
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_center()
                            .gap_2()
                            .text_color(rgb(0xa1a1aa))
                            .child(if self.is_loading {
                                "Loading PDF…"
                            } else if is_rendering_page {
                                "Rendering page…"
                            } else {
                                "Open a PDF or drop a file here"
                            })
                            .when(!has_doc && !self.is_loading, |d| {
                                d.child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0x71717a))
                                        .child("Shortcuts: Arrows / J / K to navigate · + / - / 0 / F to zoom · Click page number to jump"),
                                )
                            }),
                    }),
            )
    }
}

async fn prompt_for_file() -> Option<PathBuf> {
    let file = rfd::AsyncFileDialog::new()
        .set_title("Select a PDF file to open")
        .add_filter("PDF Files", &["pdf"])
        .add_filter("All Files", &["*"])
        .pick_file()
        .await;

    file.map(|handle| handle.path().to_path_buf())
}

fn clamp_zoom(zoom: f32) -> f32 {
    if zoom.is_finite() {
        zoom.clamp(MIN_ZOOM, MAX_ZOOM)
    } else {
        1.0
    }
}

fn compute_fit_zoom(page_w: f32, page_h: f32, avail_w: f32, avail_h: f32) -> f32 {
    if page_w <= 0.0 || page_h <= 0.0 {
        return 1.0;
    }
    clamp_zoom((avail_w / page_w).min(avail_h / page_h))
}

/// Quantizes raster scale to 0.05 increments so minor resizes or pinch jitter do not thrash
/// the background rasterizer or fragment the page cache.
fn quantize_scale(scale: f32) -> f32 {
    ((scale * 20.0).round() / 20.0).max(0.05)
}

fn is_pdf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
}

fn register_keybindings(cx: &mut App) {
    #[cfg(target_os = "macos")]
    let (
        open_key,
        zoom_in_key,
        zoom_in_shift_key,
        zoom_out_key,
        zoom_reset_key,
        zoom_fit_key,
        quit_key,
    ) = (
        "cmd-o", "cmd-=", "cmd-+", "cmd--", "cmd-0", "cmd-9", "cmd-q",
    );
    #[cfg(not(target_os = "macos"))]
    let (
        open_key,
        zoom_in_key,
        zoom_in_shift_key,
        zoom_out_key,
        zoom_reset_key,
        zoom_fit_key,
        quit_key,
    ) = (
        "ctrl-o", "ctrl-=", "ctrl-+", "ctrl--", "ctrl-0", "ctrl-9", "ctrl-q",
    );

    cx.bind_keys([
        KeyBinding::new(quit_key, Quit, None),
        KeyBinding::new(open_key, OpenFile, None),
        KeyBinding::new("left", PrevPage, Some("PdfViewer")),
        KeyBinding::new("pageup", PrevPage, Some("PdfViewer")),
        KeyBinding::new("k", PrevPage, Some("PdfViewer")),
        KeyBinding::new("right", NextPage, Some("PdfViewer")),
        KeyBinding::new("pagedown", NextPage, Some("PdfViewer")),
        KeyBinding::new("j", NextPage, Some("PdfViewer")),
        KeyBinding::new("space", NextPage, Some("PdfViewer")),
        KeyBinding::new("home", FirstPage, Some("PdfViewer")),
        KeyBinding::new("end", LastPage, Some("PdfViewer")),
        KeyBinding::new(zoom_in_key, ZoomIn, Some("PdfViewer")),
        KeyBinding::new(zoom_in_shift_key, ZoomIn, Some("PdfViewer")),
        KeyBinding::new("=", ZoomIn, Some("PdfViewer")),
        KeyBinding::new("+", ZoomIn, Some("PdfViewer")),
        KeyBinding::new(zoom_out_key, ZoomOut, Some("PdfViewer")),
        KeyBinding::new("-", ZoomOut, Some("PdfViewer")),
        KeyBinding::new(zoom_reset_key, ZoomReset, Some("PdfViewer")),
        KeyBinding::new("0", ZoomReset, Some("PdfViewer")),
        KeyBinding::new(zoom_fit_key, ZoomFit, Some("PdfViewer")),
        KeyBinding::new("f", ZoomFit, Some("PdfViewer")),
        KeyBinding::new("m", ToggleRenderMode, Some("PdfViewer")),
    ]);
}

struct StderrLogger {
    max_level: log::LevelFilter,
}

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= self.max_level
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!(
                "[{}] {}: {}",
                record.level(),
                record.target(),
                record.args()
            );
        }
    }

    fn flush(&self) {}
}

fn init_logger() {
    let level = std::env::var("RUST_LOG")
        .ok()
        .and_then(|val| val.parse::<log::LevelFilter>().ok())
        .unwrap_or(log::LevelFilter::Warn);
    let logger = Box::leak(Box::new(StderrLogger { max_level: level }));
    if log::set_logger(logger).is_ok() {
        log::set_max_level(level);
    }
}

fn main() -> anyhow::Result<()> {
    init_logger();
    let initial_file = std::env::args_os().nth(1).map(PathBuf::from);

    application().run(move |cx: &mut App| {
        register_keybindings(cx);
        cx.on_action(|_: &Quit, cx| cx.quit());

        let bounds = Bounds::centered(None, size(px(900.), px(1200.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            move |window, cx| cx.new(|cx| PdfRenderer::new(initial_file, window, cx)),
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_zoom_bounds_and_non_finite() {
        assert_eq!(clamp_zoom(-1.0), MIN_ZOOM);
        assert_eq!(clamp_zoom(0.0), MIN_ZOOM);
        assert_eq!(clamp_zoom(100.0), MAX_ZOOM);
        assert_eq!(clamp_zoom(f32::NAN), 1.0);
        assert_eq!(clamp_zoom(f32::INFINITY), 1.0);
        assert_eq!(clamp_zoom(1.5), 1.5);
    }

    #[test]
    fn computes_fit_zoom_preserving_aspect_ratio() {
        // 600x800 page inside 900x800 viewport -> constrained by height (1.0)
        assert!((compute_fit_zoom(600.0, 800.0, 900.0, 800.0) - 1.0).abs() < 1e-5);
        // 600x800 page inside 300x800 viewport -> constrained by width (0.5)
        assert!((compute_fit_zoom(600.0, 800.0, 300.0, 800.0) - 0.5).abs() < 1e-5);
        // Invalid dimensions fall back to 1.0
        assert_eq!(compute_fit_zoom(0.0, 800.0, 900.0, 800.0), 1.0);
    }

    #[test]
    fn quantizes_scale_to_five_hundredths() {
        assert!((quantize_scale(1.98) - 2.0).abs() < 1e-5);
        assert!((quantize_scale(1.96) - 1.95).abs() < 1e-5);
        assert_eq!(quantize_scale(-1.0), 0.05);
    }

    #[test]
    fn detects_pdf_extension_case_insensitively() {
        assert!(is_pdf_path(Path::new("/tmp/test.pdf")));
        assert!(is_pdf_path(Path::new("REPORT.PDF")));
        assert!(!is_pdf_path(Path::new("notes.txt")));
        assert!(!is_pdf_path(Path::new("no_extension")));
    }

    #[test]
    fn page_cache_evicts_lru_entry() {
        let mut cache = PageCache::new(2);
        let k1 = RenderKey::new(0, 1.0, RenderMode::Svg);
        let k2 = RenderKey::new(1, 1.0, RenderMode::Svg);
        let k3 = RenderKey::new(2, 1.0, RenderMode::Svg);
        let dummy = || {
            RenderedPage::Svg(Arc::new(gpui::Image::from_bytes(
                gpui::ImageFormat::Svg,
                Vec::new(),
            )))
        };

        cache.insert(k1, dummy());
        cache.insert(k2, dummy());
        // Touch k1 so k2 becomes least recently used.
        assert!(cache.get(k1).is_some());
        cache.insert(k3, dummy());

        assert!(cache.contains(k1));
        assert!(!cache.contains(k2));
        assert!(cache.contains(k3));
    }
}
