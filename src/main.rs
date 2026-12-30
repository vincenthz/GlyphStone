mod button;
mod pdf_meta;
mod pdf_text;
mod read_pdf;
mod session;
mod tab;

use std::path::{Path, PathBuf};
use std::time::Duration;

use button::Button;
use gpui::{
    App, Bounds, ClipboardItem, Context, ExternalPaths, FocusHandle, Focusable, KeyBinding,
    KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PinchEvent, Pixels,
    Point, ScrollDelta, ScrollEvent, Task, Window, WindowBounds, WindowOptions, actions, canvas,
    div, point, prelude::*, px, rgb, rgba, size,
};
use gpui_platform::application;
use pdf_meta::{LinkTarget, OutlineItem, format_file_size};
use read_pdf::{
    ExportFormat, ExportRequest, PdfWorker, ReadingTheme, RenderMode, RenderedPage, WorkerEvent,
};
use session::{AppSession, LayoutMode, ZoomMode};
use tab::{
    DocumentState, FileStamp, MAX_ZOOM, MIN_ZOOM, PAGE_GAP, PasswordPromptState, SidebarTab,
    TabState, TextSelection, VIEWPORT_PADDING, ZOOM_STEP, clamp_zoom, spread_pages,
};

const TAB_BAR_HEIGHT: f32 = 34.0;
const TOOLBAR_HEIGHT: f32 = 44.0;
const FIND_BAR_HEIGHT: f32 = 38.0;
const STATUS_BAR_HEIGHT: f32 = 24.0;
const SIDEBAR_WIDTH: f32 = 260.0;

actions!(
    pdf_viewer,
    [
        OpenFile,
        NewTab,
        CloseTab,
        NextTab,
        PrevTab,
        PrevPage,
        NextPage,
        FirstPage,
        LastPage,
        NavBack,
        NavForward,
        ZoomIn,
        ZoomOut,
        ZoomReset,
        ZoomFitPage,
        ZoomFitWidth,
        RotateCw,
        RotateCcw,
        CycleTheme,
        CycleLayout,
        ToggleSidebar,
        ToggleSearch,
        ToggleInfo,
        TogglePresentation,
        ToggleRenderMode,
        ToggleAutoReload,
        ExportPng,
        ExportSvg,
        CopySelection,
        CopyPageText,
        Quit,
    ]
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveInput {
    None,
    PageJump,
    Search,
    Password,
}

struct PdfViewerApp {
    focus_handle: FocusHandle,
    tabs: Vec<TabState>,
    active_tab: usize,
    next_tab_id: u64,
    session: AppSession,
    layout_mode: LayoutMode,
    theme: ReadingTheme,
    auto_reload: bool,
    two_page_cover: bool,
    sidebar_open: bool,
    sidebar_tab: SidebarTab,
    find_bar_open: bool,
    search_query: String,
    search_case_sensitive: bool,
    page_input: Option<String>,
    show_info_modal: bool,
    show_recent_menu: bool,
    show_export_menu: bool,
    presentation_mode: bool,
    status_toast: Option<String>,
    _reload_task: Task<()>,
}

impl Focusable for PdfViewerApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl PdfViewerApp {
    fn new(cli_files: Vec<PathBuf>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        window.set_window_title("gpui-hayro");

        let session = AppSession::load();
        let layout_mode = session.layout_mode;
        let theme = session.theme;
        let auto_reload = session.auto_reload;
        let two_page_cover = session.two_page_cover;

        let reload_task = cx.spawn_in(window, async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(800))
                    .await;
                let ok = this.update_in(cx, |this, window, cx| {
                    this.poll_auto_reload(window, cx);
                });
                if ok.is_err() {
                    break;
                }
            }
        });

        let mut app = Self {
            focus_handle,
            tabs: Vec::new(),
            active_tab: 0,
            next_tab_id: 1,
            session,
            layout_mode,
            theme,
            auto_reload,
            two_page_cover,
            sidebar_open: false,
            sidebar_tab: SidebarTab::Contents,
            find_bar_open: false,
            search_query: String::new(),
            search_case_sensitive: false,
            page_input: None,
            show_info_modal: false,
            show_recent_menu: false,
            show_export_menu: false,
            presentation_mode: false,
            status_toast: None,
            _reload_task: reload_task,
        };

        if !cli_files.is_empty() {
            for path in cli_files {
                let idx = app.create_tab(window, cx);
                app.active_tab = idx;
                app.open_path_in_tab(idx, path, None, false, None, window, cx);
            }
            app.active_tab = 0;
        } else {
            let saved_tabs = app.session.tabs.clone();
            let saved_active = app.session.active_tab;
            let mut restored_any = false;
            for saved in saved_tabs {
                if saved.path.exists() {
                    let idx = app.create_tab(window, cx);
                    app.tabs[idx].zoom_mode = saved.zoom_mode;
                    app.tabs[idx].rotation = saved.rotation;
                    app.open_path_in_tab(
                        idx,
                        saved.path,
                        None,
                        false,
                        Some(saved.page_index),
                        window,
                        cx,
                    );
                    restored_any = true;
                }
            }
            if restored_any {
                app.active_tab = saved_active.min(app.tabs.len().saturating_sub(1));
            } else {
                app.create_tab(window, cx);
            }
        }

        app.update_window_title(window);
        app
    }

    fn active_input(&self) -> ActiveInput {
        if self.current_tab().password_prompt.is_some() {
            ActiveInput::Password
        } else if self.page_input.is_some() {
            ActiveInput::PageJump
        } else if self.find_bar_open {
            ActiveInput::Search
        } else {
            ActiveInput::None
        }
    }

    fn current_tab(&self) -> &TabState {
        &self.tabs[self.active_tab]
    }

    fn current_tab_mut(&mut self) -> &mut TabState {
        &mut self.tabs[self.active_tab]
    }

    fn create_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) -> usize {
        let tab_id = self.next_tab_id;
        self.next_tab_id += 1;

        let (worker, rx) = PdfWorker::spawn();
        let worker_task = cx.spawn_in(window, async move |this, cx| {
            while let Some(event) = rx.recv().await {
                let updated = this.update_in(cx, |this, window, cx| {
                    this.handle_worker_event(tab_id, event, window, cx);
                });
                if updated.is_err() {
                    break;
                }
            }
        });

        self.tabs.push(TabState::new(tab_id, worker, worker_task));
        self.tabs.len() - 1
    }

    fn new_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let idx = self.create_tab(window, cx);
        self.active_tab = idx;
        self.page_input = None;
        self.show_info_modal = false;
        self.update_window_title(window);
        cx.notify();
    }

    fn close_tab(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx >= self.tabs.len() {
            return;
        }
        self.tabs[idx].clear_all_images(window);
        self.tabs[idx].clear_thumbnails(window);
        self.tabs.remove(idx);
        if self.tabs.is_empty() {
            self.create_tab(window, cx);
            self.active_tab = 0;
        } else if self.active_tab >= self.tabs.len() {
            self.active_tab = self.tabs.len() - 1;
        }
        self.page_input = None;
        self.persist_session();
        self.update_window_title(window);
        cx.notify();
    }

    fn select_tab(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx >= self.tabs.len() || idx == self.active_tab {
            return;
        }
        self.active_tab = idx;
        self.page_input = None;
        self.show_recent_menu = false;
        self.show_export_menu = false;
        if self.find_bar_open && !self.search_query.is_empty() {
            let query = self.search_query.clone();
            let cs = self.search_case_sensitive;
            let tab = self.current_tab_mut();
            tab.ensure_text_extraction_requested();
            tab.recompute_search(&query, cs);
        }
        self.persist_session();
        self.update_window_title(window);
        cx.notify();
    }

    fn next_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.tabs.len() > 1 {
            let next = (self.active_tab + 1) % self.tabs.len();
            self.select_tab(next, window, cx);
        }
    }

    fn prev_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.tabs.len() > 1 {
            let prev = (self.active_tab + self.tabs.len() - 1) % self.tabs.len();
            self.select_tab(prev, window, cx);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn open_path_in_tab(
        &mut self,
        tab_idx: usize,
        path: PathBuf,
        password: Option<String>,
        keep_state: bool,
        restore_page: Option<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_recent_menu = false;
        self.show_export_menu = false;
        self.page_input = None;
        self.tabs[tab_idx].start_load(path, password, keep_state, restore_page);
        if tab_idx == self.active_tab {
            self.update_window_title(window);
        }
        cx.notify();
    }

    fn open_path_smart(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        // If already open in a tab, switch to it instead of duplicating.
        if let Some(existing) = self
            .tabs
            .iter()
            .position(|t| t.doc.as_ref().is_some_and(|d| d.path == path))
        {
            self.select_tab(existing, window, cx);
            return;
        }
        // Reuse current tab if empty; otherwise open a fresh tab.
        let target_idx =
            if self.current_tab().doc.is_none() && self.current_tab().pending_path.is_none() {
                self.active_tab
            } else {
                let idx = self.create_tab(window, cx);
                self.active_tab = idx;
                idx
            };
        self.open_path_in_tab(target_idx, path, None, false, None, window, cx);
    }

    fn open_file_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.show_recent_menu = false;
        self.show_export_menu = false;
        cx.spawn_in(window, async move |this, cx| {
            if let Some(path) = prompt_for_file().await {
                let _ = this.update_in(cx, |this, window, cx| {
                    this.open_path_smart(path, window, cx);
                });
            }
        })
        .detach();
    }

    fn export_current_page(
        &mut self,
        format: ExportFormat,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_export_menu = false;
        let tab = self.current_tab();
        let Some(doc) = &tab.doc else {
            return;
        };
        let doc_id = doc.id;
        let tab_id = tab.id;
        let page_index = tab.page_index;
        let rotation = tab.rotation;
        let theme = self.theme;
        let stem = doc
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "page".into());
        let ext = match format {
            ExportFormat::Png => "png",
            ExportFormat::Svg => "svg",
        };
        let default_name = format!("{stem}-page-{}.{ext}", page_index + 1);

        cx.spawn_in(window, async move |this, cx| {
            let filter_name = match format {
                ExportFormat::Png => "PNG Image",
                ExportFormat::Svg => "SVG Vector",
            };
            let handle = rfd::AsyncFileDialog::new()
                .set_title("Export Current Page")
                .set_file_name(&default_name)
                .add_filter(filter_name, &[ext])
                .save_file()
                .await;
            if let Some(file) = handle {
                let out_path = file.path().to_path_buf();
                let _ = this.update_in(cx, |this, _window, cx| {
                    if let Some(tab) = this.tabs.iter().find(|t| t.id == tab_id) {
                        tab.worker.export_page(ExportRequest {
                            doc_id,
                            page_index,
                            rotation,
                            theme,
                            format,
                            scale: 2.0,
                            output_path: out_path,
                        });
                        this.status_toast = Some("Exporting page…".into());
                        cx.notify();
                    }
                });
            }
        })
        .detach();
    }

    fn poll_auto_reload(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.auto_reload {
            return;
        }
        let mut to_reload = Vec::new();
        for (idx, tab) in self.tabs.iter().enumerate() {
            if tab.is_loading || tab.password_prompt.is_some() {
                continue;
            }
            if let Some(doc) = &tab.doc
                && let Some(new_stamp) = FileStamp::read(&doc.path)
                && Some(new_stamp) != doc.file_stamp
            {
                to_reload.push((idx, doc.path.clone(), doc.password.clone()));
            }
        }
        for (idx, path, password) in to_reload {
            log::info!("Auto-reloading modified PDF: {}", path.display());
            self.status_toast = Some(format!(
                "Reloaded {}",
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            ));
            self.open_path_in_tab(idx, path, password, true, None, window, cx);
        }
    }

    fn handle_worker_event(
        &mut self,
        tab_id: u64,
        event: WorkerEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(tab_idx) = self.tabs.iter().position(|t| t.id == tab_id) else {
            return;
        };

        match event {
            WorkerEvent::Loaded {
                doc_id,
                path,
                page_sizes,
                metadata,
                outline,
                links,
                keep_state,
            } => {
                if self.tabs[tab_idx].active_doc_id != doc_id {
                    return;
                }
                let prev_password = self.tabs[tab_idx]
                    .password_prompt
                    .as_ref()
                    .map(|p| p.input.clone())
                    .or_else(|| {
                        self.tabs[tab_idx]
                            .doc
                            .as_ref()
                            .and_then(|d| d.password.clone())
                    });
                let restore_page = self.tabs[tab_idx].pending_restore_page.take();
                let prev_page = self.tabs[tab_idx].page_index;

                self.tabs[tab_idx].clear_all_images(window);
                self.tabs[tab_idx].clear_thumbnails(window);
                self.tabs[tab_idx].is_loading = false;
                self.tabs[tab_idx].pending_path = None;
                self.tabs[tab_idx].password_prompt = None;
                self.tabs[tab_idx].text_extraction_requested = false;
                self.tabs[tab_idx].selection = None;
                self.tabs[tab_idx].hovered_link = None;

                if page_sizes.is_empty() {
                    self.tabs[tab_idx].doc = None;
                    self.tabs[tab_idx].error =
                        Some(format!("{} contains no pages.", path.display()));
                    if tab_idx == self.active_tab {
                        self.update_window_title(window);
                    }
                    cx.notify();
                    return;
                }

                let page_count = page_sizes.len();
                let target_page = if keep_state {
                    prev_page.min(page_count - 1)
                } else if let Some(restored) = restore_page {
                    restored.min(page_count - 1)
                } else {
                    0
                };

                self.tabs[tab_idx].page_index = target_page;
                if !keep_state {
                    self.tabs[tab_idx].nav_history.clear();
                    self.tabs[tab_idx]
                        .scroll_handle
                        .set_offset(Point::default());
                    self.tabs[tab_idx].collapsed_outlines.clear();
                }

                let stamp = FileStamp::read(&path);
                self.session.record_recent(&path);
                self.tabs[tab_idx].doc = Some(DocumentState {
                    id: doc_id,
                    path,
                    page_sizes,
                    metadata: *metadata,
                    outline,
                    links,
                    text_pages: vec![None; page_count],
                    text_indexed_count: 0,
                    file_stamp: stamp,
                    password: prev_password,
                });
                self.tabs[tab_idx].error = None;
                self.tabs[tab_idx].ensure_text_extraction_requested();
                if self.sidebar_open && self.sidebar_tab == SidebarTab::Thumbnails {
                    self.tabs[tab_idx].ensure_thumbnails_requested();
                }

                if tab_idx == self.active_tab {
                    self.update_window_title(window);
                    let (avail_w, avail_h) = self.available_viewport(window);
                    let layout = self.layout_mode;
                    let theme = self.theme;
                    let cover = self.two_page_cover;
                    self.tabs[tab_idx].sync_renders(window, avail_w, avail_h, layout, theme, cover);
                }
                self.persist_session();
                cx.notify();
            }
            WorkerEvent::PasswordRequired {
                doc_id,
                path,
                wrong_password,
            } => {
                if self.tabs[tab_idx].active_doc_id != doc_id {
                    return;
                }
                self.tabs[tab_idx].is_loading = false;
                self.tabs[tab_idx].error = None;
                self.tabs[tab_idx].password_prompt = Some(PasswordPromptState {
                    path,
                    input: String::new(),
                    wrong_password,
                });
                cx.notify();
            }
            WorkerEvent::LoadFailed {
                doc_id,
                path,
                error,
            } => {
                if self.tabs[tab_idx].active_doc_id != doc_id {
                    return;
                }
                log::error!("Failed to open {}: {error}", path.display());
                self.tabs[tab_idx].is_loading = false;
                self.tabs[tab_idx].pending_path = None;
                self.tabs[tab_idx].error = Some(error);
                if tab_idx == self.active_tab {
                    self.update_window_title(window);
                }
                cx.notify();
            }
            WorkerEvent::Rendered { doc_id, key, page } => {
                if self.tabs[tab_idx].active_doc_id != doc_id {
                    if let Some(img) = page.into_render_image() {
                        let _ = window.drop_image(img);
                    }
                    return;
                }
                let evicted = self.tabs[tab_idx].page_cache.insert(key, page.clone());
                self.tabs[tab_idx].drop_evicted_images(evicted, window);
                self.tabs[tab_idx].set_displayed_page(key, page, window);
                if tab_idx == self.active_tab {
                    cx.notify();
                }
            }
            WorkerEvent::RenderFailed { doc_id, key, error } => {
                if self.tabs[tab_idx].active_doc_id != doc_id {
                    return;
                }
                log::error!("Failed to render page {}: {error}", key.page_index + 1);
                if key.page_index == self.tabs[tab_idx].page_index {
                    self.tabs[tab_idx].error = Some(format!(
                        "Failed to render page {}: {error}",
                        key.page_index + 1
                    ));
                    cx.notify();
                }
            }
            WorkerEvent::ThumbnailRendered {
                doc_id,
                page_index,
                image,
            } => {
                if self.tabs[tab_idx].active_doc_id != doc_id {
                    let _ = window.drop_image(image);
                    return;
                }
                if let Some(old) = self.tabs[tab_idx].thumbnails.insert(page_index, image) {
                    let _ = window.drop_image(old);
                }
                if tab_idx == self.active_tab
                    && self.sidebar_open
                    && self.sidebar_tab == SidebarTab::Thumbnails
                {
                    cx.notify();
                }
            }
            WorkerEvent::PageTextExtracted {
                doc_id,
                page_index,
                text,
            } => {
                if self.tabs[tab_idx].active_doc_id != doc_id {
                    return;
                }
                if let Some(doc) = &mut self.tabs[tab_idx].doc
                    && page_index < doc.text_pages.len()
                {
                    if doc.text_pages[page_index].is_none() {
                        doc.text_indexed_count += 1;
                    }
                    doc.text_pages[page_index] = Some(text);
                }
                if !self.search_query.is_empty() {
                    let q = self.search_query.clone();
                    let cs = self.search_case_sensitive;
                    self.tabs[tab_idx].recompute_search(&q, cs);
                    if tab_idx == self.active_tab {
                        cx.notify();
                    }
                }
            }
            WorkerEvent::Exported { path } => {
                self.status_toast = Some(format!(
                    "Exported {}",
                    path.file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.display().to_string())
                ));
                cx.notify();
            }
            WorkerEvent::ExportFailed { error } => {
                log::error!("Export failed: {error}");
                self.status_toast = Some(format!("Export failed: {error}"));
                cx.notify();
            }
        }
    }

    fn persist_session(&mut self) {
        self.session.tabs = self
            .tabs
            .iter()
            .filter_map(TabState::to_saved_tab)
            .collect();
        self.session.active_tab = self.active_tab;
        self.session.theme = self.theme;
        self.session.layout_mode = self.layout_mode;
        self.session.auto_reload = self.auto_reload;
        self.session.two_page_cover = self.two_page_cover;
        self.session.save();
    }

    fn update_window_title(&self, window: &mut Window) {
        let tab = self.current_tab();
        if let Some(doc) = &tab.doc {
            window.set_window_title(&format!("{} — gpui-hayro", doc.file_name()));
        } else {
            window.set_window_title("gpui-hayro");
        }
    }

    fn available_viewport(&self, window: &Window) -> (f32, f32) {
        let vp = window.viewport_size();
        let sidebar_w = if self.sidebar_open && !self.presentation_mode {
            SIDEBAR_WIDTH
        } else {
            0.0
        };
        let chrome_h = if self.presentation_mode {
            0.0
        } else {
            TAB_BAR_HEIGHT
                + TOOLBAR_HEIGHT
                + STATUS_BAR_HEIGHT
                + if self.find_bar_open {
                    FIND_BAR_HEIGHT
                } else {
                    0.0
                }
        };
        let w = (f32::from(vp.width) - sidebar_w - VIEWPORT_PADDING).max(64.0);
        let h = (f32::from(vp.height) - chrome_h - VIEWPORT_PADDING).max(64.0);
        (w, h)
    }

    fn jump_to_page(
        &mut self,
        target_index: usize,
        record_history: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (avail_w, avail_h) = self.available_viewport(window);
        let layout = self.layout_mode;
        self.page_input = None;
        let tab = self.current_tab_mut();
        let Some(count) = tab.doc.as_ref().map(DocumentState::page_count) else {
            return;
        };
        if count == 0 {
            return;
        }
        let clamped = target_index.min(count - 1);
        if record_history && clamped != tab.page_index {
            tab.nav_history.push(tab.page_index);
        }
        tab.page_index = clamped;
        tab.selection = None;

        if layout == LayoutMode::Continuous {
            let positions = tab.continuous_page_positions(avail_w, avail_h);
            if let Some(&(top_y, _, _, _)) = positions.get(clamped) {
                tab.scroll_handle.set_offset(point(
                    px(0.0),
                    px(-(top_y - VIEWPORT_PADDING * 0.5).max(0.0)),
                ));
            }
        } else {
            tab.scroll_handle.set_offset(Point::default());
        }

        self.persist_session();
        cx.notify();
    }

    fn prev_page(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let tab = self.current_tab();
        let Some(count) = tab.doc.as_ref().map(DocumentState::page_count) else {
            return;
        };
        let target = if self.layout_mode == LayoutMode::TwoPage {
            let spread = spread_pages(tab.page_index, count, self.two_page_cover);
            let first = spread.first().copied().unwrap_or(0);
            if first == 0 {
                return;
            }
            first - 1
        } else if tab.page_index > 0 {
            tab.page_index - 1
        } else {
            return;
        };
        self.jump_to_page(target, false, window, cx);
    }

    fn next_page(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let tab = self.current_tab();
        let Some(count) = tab.doc.as_ref().map(DocumentState::page_count) else {
            return;
        };
        let target = if self.layout_mode == LayoutMode::TwoPage {
            let spread = spread_pages(tab.page_index, count, self.two_page_cover);
            let last = spread.last().copied().unwrap_or(0);
            if last + 1 >= count {
                return;
            }
            last + 1
        } else if tab.page_index + 1 < count {
            tab.page_index + 1
        } else {
            return;
        };
        self.jump_to_page(target, false, window, cx);
    }

    fn nav_back(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let current = self.current_tab().page_index;
        if let Some(target) = self.current_tab_mut().nav_history.go_back(current) {
            self.jump_to_page(target, false, window, cx);
        }
    }

    fn nav_forward(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let current = self.current_tab().page_index;
        if let Some(target) = self.current_tab_mut().nav_history.go_forward(current) {
            self.jump_to_page(target, false, window, cx);
        }
    }

    fn set_zoom_with_anchor(
        &mut self,
        new_zoom: f32,
        cursor_window_pos: Option<Point<Pixels>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (avail_w, avail_h) = self.available_viewport(window);
        let layout = self.layout_mode;
        let cover = self.two_page_cover;
        let tab = self.current_tab_mut();
        if tab.doc.is_none() {
            return;
        }
        let old_zoom = tab.effective_zoom(tab.page_index, avail_w, avail_h, layout, cover);
        let clamped = clamp_zoom(new_zoom);
        tab.zoom_mode = ZoomMode::Custom(clamped);

        if let Some(cursor) = cursor_window_pos
            && old_zoom > 0.0
        {
            let ratio = clamped / old_zoom;
            let vp_bounds = tab.scroll_handle.bounds();
            let vx = (f32::from(cursor.x) - f32::from(vp_bounds.origin.x)).max(0.0);
            let vy = (f32::from(cursor.y) - f32::from(vp_bounds.origin.y)).max(0.0);
            let offset = tab.scroll_handle.offset();
            let old_scroll_x = (-f32::from(offset.x)).max(0.0);
            let old_scroll_y = (-f32::from(offset.y)).max(0.0);
            let new_scroll_x = ((old_scroll_x + vx) * ratio - vx).max(0.0);
            let new_scroll_y = ((old_scroll_y + vy) * ratio - vy).max(0.0);
            tab.scroll_handle
                .set_offset(point(px(-new_scroll_x), px(-new_scroll_y)));
        }
        self.persist_session();
        cx.notify();
    }

    fn zoom_in(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (avail_w, avail_h) = self.available_viewport(window);
        let cur = self.current_tab().effective_zoom(
            self.current_tab().page_index,
            avail_w,
            avail_h,
            self.layout_mode,
            self.two_page_cover,
        );
        self.set_zoom_with_anchor(cur * ZOOM_STEP, None, window, cx);
    }

    fn zoom_out(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (avail_w, avail_h) = self.available_viewport(window);
        let cur = self.current_tab().effective_zoom(
            self.current_tab().page_index,
            avail_w,
            avail_h,
            self.layout_mode,
            self.two_page_cover,
        );
        self.set_zoom_with_anchor(cur / ZOOM_STEP, None, window, cx);
    }

    fn set_zoom_mode(&mut self, mode: ZoomMode, window: &mut Window, cx: &mut Context<Self>) {
        if self.current_tab().doc.is_none() {
            return;
        }
        let page = self.current_tab().page_index;
        self.current_tab_mut().zoom_mode = mode;
        if self.layout_mode != LayoutMode::Continuous {
            self.current_tab_mut()
                .scroll_handle
                .set_offset(Point::default());
        } else {
            self.jump_to_page(page, false, window, cx);
            return;
        }
        self.persist_session();
        cx.notify();
    }

    fn rotate(&mut self, cw: bool, cx: &mut Context<Self>) {
        if self.current_tab().doc.is_none() {
            return;
        }
        let tab = self.current_tab_mut();
        tab.rotation = if cw {
            tab.rotation.cw()
        } else {
            tab.rotation.ccw()
        };
        tab.selection = None;
        tab.last_requested_keys.clear();
        self.persist_session();
        cx.notify();
    }

    fn cycle_theme(&mut self, cx: &mut Context<Self>) {
        self.theme = self.theme.next();
        for tab in &mut self.tabs {
            tab.last_requested_keys.clear();
        }
        self.persist_session();
        cx.notify();
    }

    fn cycle_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.layout_mode = self.layout_mode.next();
        let page = self.current_tab().page_index;
        for tab in &mut self.tabs {
            tab.last_requested_keys.clear();
        }
        self.jump_to_page(page, false, window, cx);
    }

    fn toggle_sidebar(&mut self, cx: &mut Context<Self>) {
        self.sidebar_open = !self.sidebar_open;
        if self.sidebar_open && self.sidebar_tab == SidebarTab::Thumbnails {
            self.current_tab_mut().ensure_thumbnails_requested();
        }
        cx.notify();
    }

    fn select_sidebar_tab(&mut self, tab: SidebarTab, cx: &mut Context<Self>) {
        self.sidebar_tab = tab;
        self.sidebar_open = true;
        if tab == SidebarTab::Thumbnails {
            self.current_tab_mut().ensure_thumbnails_requested();
        } else if tab == SidebarTab::Search {
            self.find_bar_open = true;
            self.current_tab_mut().ensure_text_extraction_requested();
        }
        cx.notify();
    }

    fn toggle_search(&mut self, cx: &mut Context<Self>) {
        self.find_bar_open = !self.find_bar_open;
        if self.find_bar_open {
            self.page_input = None;
            let q = self.search_query.clone();
            let cs = self.search_case_sensitive;
            let tab = self.current_tab_mut();
            tab.ensure_text_extraction_requested();
            tab.recompute_search(&q, cs);
        }
        cx.notify();
    }

    fn step_search_match(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        let len = self.current_tab().search_matches.len();
        if len == 0 {
            return;
        }
        let next = if forward {
            (self.current_tab().active_match + 1) % len
        } else {
            (self.current_tab().active_match + len - 1) % len
        };
        self.current_tab_mut().active_match = next;
        let target_page = self.current_tab().search_matches[next].page_index;
        self.jump_to_page(target_page, true, window, cx);
    }

    fn toggle_presentation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.presentation_mode = !self.presentation_mode;
        if self.presentation_mode {
            self.show_info_modal = false;
            self.show_recent_menu = false;
            self.show_export_menu = false;
            self.find_bar_open = false;
            self.page_input = None;
        }
        window.toggle_fullscreen();
        cx.notify();
    }

    fn copy_selection(&mut self, cx: &mut Context<Self>) {
        if let Some(text) = self.current_tab().selected_text() {
            let count = text.chars().count();
            cx.write_to_clipboard(ClipboardItem::new_string(text));
            self.status_toast = Some(format!("Copied {count} chars"));
            cx.notify();
        }
    }

    fn copy_page_text(&mut self, cx: &mut Context<Self>) {
        let tab = self.current_tab();
        let Some(doc) = &tab.doc else {
            return;
        };
        if let Some(Some(pt)) = doc.text_pages.get(tab.page_index)
            && !pt.text.is_empty()
        {
            let count = pt.text.chars().count();
            cx.write_to_clipboard(ClipboardItem::new_string(pt.text.clone()));
            self.status_toast = Some(format!(
                "Copied page {} text ({count} chars)",
                tab.page_index + 1
            ));
            cx.notify();
        }
    }

    /// Maps window logical coords to `(page_index, unrotated_x, unrotated_y)` if inside a page.
    fn hit_test_page_point(&self, pos: Point<Pixels>) -> Option<(usize, f32, f32)> {
        let tab = self.current_tab();
        let doc = tab.doc.as_ref()?;
        let bounds_map = tab.page_bounds.borrow();
        for (&page_idx, bounds) in bounds_map.iter() {
            let x0 = f32::from(bounds.origin.x);
            let y0 = f32::from(bounds.origin.y);
            let bw = f32::from(bounds.size.width);
            let bh = f32::from(bounds.size.height);
            let px = f32::from(pos.x);
            let py = f32::from(pos.y);
            if bw <= 0.0 || bh <= 0.0 {
                continue;
            }
            if px >= x0 && px <= x0 + bw && py >= y0 && py <= y0 + bh {
                let (raw_w, raw_h) = doc.raw_page_size(page_idx)?;
                let (rot_w, rot_h) = tab.rotation.rotated_size(raw_w, raw_h);
                let rx = ((px - x0) / bw) * rot_w;
                let ry = ((py - y0) / bh) * rot_h;
                let (ux, uy) = tab.rotation.untransform_point(rx, ry, raw_w, raw_h);
                return Some((page_idx, ux, uy));
            }
        }
        None
    }

    fn handle_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if event.button != MouseButton::Left {
            return;
        }
        self.show_recent_menu = false;
        self.show_export_menu = false;
        window.focus(&self.focus_handle, cx);

        let Some((page_idx, ux, uy)) = self.hit_test_page_point(event.position) else {
            if self.current_tab().selection.is_some() {
                self.current_tab_mut().selection = None;
                cx.notify();
            }
            return;
        };

        // Single-click on a PDF link takes priority over text selection.
        if event.click_count == 1
            && let Some(target) = self
                .current_tab()
                .doc
                .as_ref()
                .and_then(|d| d.links.get(page_idx))
                .and_then(|links| links.iter().find(|l| l.contains(ux, uy)))
                .map(|l| l.target.clone())
        {
            match target {
                LinkTarget::Page(dest_page) => {
                    self.jump_to_page(dest_page, true, window, cx);
                }
                LinkTarget::Uri(uri) => {
                    open_external_uri(&uri);
                    self.status_toast = Some(format!("Opened {uri}"));
                    cx.notify();
                }
            }
            return;
        }

        // Text selection: single click starts drag, double selects word, triple selects line.
        let hit = self
            .current_tab()
            .doc
            .as_ref()
            .and_then(|d| d.text_pages.get(page_idx))
            .and_then(|p| p.as_ref())
            .and_then(|pt| {
                let idx = pt.hit_test(ux, uy)?;
                match event.click_count {
                    2 => pt.word_bounds(idx),
                    3.. => pt.line_bounds(idx),
                    _ => Some((idx, idx)),
                }
            });

        let tab = self.current_tab_mut();
        if let Some((start, end)) = hit {
            tab.selection = Some(TextSelection {
                page_index: page_idx,
                anchor: start,
                head: end,
            });
            tab.dragging_selection = event.click_count == 1;
        } else {
            tab.selection = None;
            tab.dragging_selection = false;
        }
        cx.notify();
    }

    fn handle_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.current_tab().dragging_selection {
            if let Some((page_idx, ux, uy)) = self.hit_test_page_point(event.position)
                && let Some(sel) = self.current_tab().selection
                && sel.page_index == page_idx
                && let Some(head) = self
                    .current_tab()
                    .doc
                    .as_ref()
                    .and_then(|d| d.text_pages.get(page_idx))
                    .and_then(|p| p.as_ref())
                    .and_then(|pt| pt.hit_test(ux, uy))
                && sel.head != head
            {
                if let Some(s) = &mut self.current_tab_mut().selection {
                    s.head = head;
                }
                cx.notify();
            }
            return;
        }

        // Link hover preview in bottom status bar.
        let hovered = self
            .hit_test_page_point(event.position)
            .and_then(|(p, ux, uy)| {
                self.current_tab()
                    .doc
                    .as_ref()
                    .and_then(|d| d.links.get(p))
                    .and_then(|links| links.iter().find(|l| l.contains(ux, uy)))
                    .map(|l| l.display_label())
            });
        if self.current_tab().hovered_link != hovered {
            self.current_tab_mut().hovered_link = hovered;
            cx.notify();
        }
    }

    fn handle_mouse_up(
        &mut self,
        _event: &MouseUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.current_tab().dragging_selection {
            self.current_tab_mut().dragging_selection = false;
            cx.notify();
        }
    }

    fn handle_pinch(&mut self, event: &PinchEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.current_tab().doc.is_none() {
            return;
        }
        let (avail_w, avail_h) = self.available_viewport(window);
        let current = self.current_tab().effective_zoom(
            self.current_tab().page_index,
            avail_w,
            avail_h,
            self.layout_mode,
            self.two_page_cover,
        );
        let factor = (1.0 + event.delta).clamp(0.5, 2.0);
        self.set_zoom_with_anchor(current * factor, Some(event.position), window, cx);
    }

    fn handle_scroll(&mut self, event: &ScrollEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.current_tab().doc.is_none() {
            return;
        }
        if event.modifiers.platform || event.modifiers.control {
            let dy = match event.delta {
                ScrollDelta::Pixels(pt) => f32::from(pt.y),
                ScrollDelta::Lines(pt) => pt.y * 20.0,
            };
            if dy.abs() >= f32::EPSILON {
                cx.stop_propagation();
                let (avail_w, avail_h) = self.available_viewport(window);
                let current = self.current_tab().effective_zoom(
                    self.current_tab().page_index,
                    avail_w,
                    avail_h,
                    self.layout_mode,
                    self.two_page_cover,
                );
                let factor = (1.0 + dy * 0.005).clamp(0.8, 1.25);
                self.set_zoom_with_anchor(current * factor, Some(event.position), window, cx);
            }
            return;
        }
        // Trigger a re-render on normal scroll so continuous virtualization & high-zoom tiling update.
        cx.notify();
    }

    fn handle_drop(&mut self, paths: &ExternalPaths, window: &mut Window, cx: &mut Context<Self>) {
        let pdfs: Vec<PathBuf> = paths
            .paths()
            .iter()
            .filter(|p| is_pdf_path(p))
            .cloned()
            .collect();
        let chosen = if pdfs.is_empty() {
            paths.paths().first().cloned().into_iter().collect()
        } else {
            pdfs
        };
        for path in chosen {
            self.open_path_smart(path, window, cx);
        }
    }

    fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        let mods = &event.keystroke.modifiers;

        // Escape exits modals, presentation mode, or active text inputs cleanly.
        if key == "escape" {
            if self.current_tab().password_prompt.is_some() {
                self.current_tab_mut().password_prompt = None;
                cx.notify();
                return;
            }
            if self.show_info_modal || self.show_recent_menu || self.show_export_menu {
                self.show_info_modal = false;
                self.show_recent_menu = false;
                self.show_export_menu = false;
                cx.notify();
                return;
            }
            if self.page_input.is_some() {
                self.page_input = None;
                cx.notify();
                return;
            }
            if self.find_bar_open {
                self.find_bar_open = false;
                cx.notify();
                return;
            }
            if self.presentation_mode {
                self.toggle_presentation(window, cx);
                return;
            }
            if self.current_tab().selection.is_some() {
                self.current_tab_mut().selection = None;
                cx.notify();
                return;
            }
        }

        // Handle active text input modes (Password, PageJump, Search).
        match self.active_input() {
            ActiveInput::Password => {
                if key == "enter" {
                    if let Some(prompt) = self.current_tab().password_prompt.clone() {
                        let tab_idx = self.active_tab;
                        self.open_path_in_tab(
                            tab_idx,
                            prompt.path,
                            Some(prompt.input),
                            false,
                            None,
                            window,
                            cx,
                        );
                    }
                    return;
                }
                if key == "backspace" {
                    if let Some(p) = &mut self.current_tab_mut().password_prompt {
                        p.input.pop();
                    }
                    cx.notify();
                    return;
                }
                if (mods.platform || mods.control) && key == "v" {
                    if let Some(clip) = cx.read_from_clipboard().and_then(|c| c.text())
                        && let Some(p) = &mut self.current_tab_mut().password_prompt
                    {
                        p.input.push_str(clip.trim_end_matches(['\r', '\n']));
                    }
                    cx.notify();
                    return;
                }
                if !mods.control
                    && !mods.platform
                    && !mods.alt
                    && let Some(ch) = &event.keystroke.key_char
                    && !ch.chars().any(char::is_control)
                {
                    if let Some(p) = &mut self.current_tab_mut().password_prompt {
                        p.input.push_str(ch);
                    }
                    cx.notify();
                }
            }
            ActiveInput::PageJump => {
                if key == "enter" {
                    let parsed = self
                        .page_input
                        .as_deref()
                        .and_then(|s| s.parse::<usize>().ok());
                    self.page_input = None;
                    if let Some(one_based) = parsed
                        && one_based >= 1
                    {
                        self.jump_to_page(one_based - 1, true, window, cx);
                    } else {
                        cx.notify();
                    }
                    return;
                }
                if key == "backspace" {
                    if let Some(buf) = &mut self.page_input {
                        buf.pop();
                    }
                    cx.notify();
                    return;
                }
                if key.len() == 1
                    && key.bytes().all(|b| b.is_ascii_digit())
                    && let Some(buf) = &mut self.page_input
                    && buf.len() < 6
                {
                    buf.push_str(key);
                    cx.notify();
                }
            }
            ActiveInput::Search => {
                if key == "enter" {
                    self.step_search_match(!mods.shift, window, cx);
                    return;
                }
                if key == "backspace" {
                    self.search_query.pop();
                    let q = self.search_query.clone();
                    let cs = self.search_case_sensitive;
                    self.current_tab_mut().recompute_search(&q, cs);
                    cx.notify();
                    return;
                }
                if (mods.platform || mods.control) && key == "v" {
                    if let Some(clip) = cx.read_from_clipboard().and_then(|c| c.text()) {
                        self.search_query
                            .push_str(clip.trim_end_matches(['\r', '\n']));
                        let q = self.search_query.clone();
                        let cs = self.search_case_sensitive;
                        self.current_tab_mut().recompute_search(&q, cs);
                        cx.notify();
                    }
                    return;
                }
                if !mods.control
                    && !mods.platform
                    && !mods.alt
                    && let Some(ch) = &event.keystroke.key_char
                    && !ch.chars().any(char::is_control)
                {
                    self.search_query.push_str(ch);
                    let q = self.search_query.clone();
                    let cs = self.search_case_sensitive;
                    let tab = self.current_tab_mut();
                    tab.recompute_search(&q, cs);
                    if let Some(first_hit) = tab.search_matches.first().map(|m| m.page_index) {
                        self.current_tab_mut().active_match = 0;
                        self.jump_to_page(first_hit, false, window, cx);
                    } else {
                        cx.notify();
                    }
                }
            }
            ActiveInput::None => {}
        }
    }

    fn render_page_box(
        &self,
        page_index: usize,
        display_w: f32,
        display_h: f32,
        zoom: f32,
        scale_factor: f32,
    ) -> impl IntoElement {
        let tab = self.current_tab();
        let doc = tab.doc.as_ref().expect("doc present");
        let (raw_w, raw_h) = doc.raw_page_size(page_index).unwrap_or((612.0, 792.0));
        let rotation = tab.rotation;

        let desired_full =
            tab.desired_key_for_page(page_index, zoom, scale_factor, self.theme, None);
        let full_image: Option<RenderedPage> = tab
            .page_cache
            .peek(desired_full)
            .cloned()
            .or_else(|| {
                tab.displayed_full
                    .get(&page_index)
                    .map(|(_, page)| page.clone())
            })
            .or_else(|| {
                tab.page_cache
                    .fallback_full_page(page_index)
                    .map(|(_, page)| page)
            });

        let active_tile = tab.displayed_tile.as_ref().and_then(|(key, page)| {
            if key.page_index == page_index
                && key.rotation == rotation
                && key.theme == self.theme
                && let Some(tile) = key.tile
            {
                Some((tile, page.clone()))
            } else {
                None
            }
        });

        let page_bg = match self.theme {
            ReadingTheme::Light => rgb(0xffffff),
            ReadingTheme::Sepia => rgb(0xf6ecd4),
            ReadingTheme::Dark => rgb(0x1c1c20),
        };

        // Search highlight rects on this page
        let search_overlays: Vec<([f32; 4], bool)> = if !self.search_query.is_empty() {
            tab.search_matches
                .iter()
                .enumerate()
                .filter(|(_, m)| m.page_index == page_index)
                .flat_map(|(m_idx, m)| {
                    let is_active = m_idx == tab.active_match;
                    m.rects.iter().map(move |&r| {
                        let rr = rotation.transform_rect(r, raw_w, raw_h);
                        (
                            [rr[0] * zoom, rr[1] * zoom, rr[2] * zoom, rr[3] * zoom],
                            is_active,
                        )
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        // Selection highlight rects on this page
        let selection_overlays: Vec<[f32; 4]> = match tab.selection {
            Some(sel) if sel.page_index == page_index => doc
                .text_pages
                .get(page_index)
                .and_then(|p| p.as_ref())
                .map(|pt| {
                    let (_, rects) = pt.selection_slice(sel.anchor, sel.head);
                    rects
                        .into_iter()
                        .map(|r| {
                            let rr = rotation.transform_rect(r, raw_w, raw_h);
                            [rr[0] * zoom, rr[1] * zoom, rr[2] * zoom, rr[3] * zoom]
                        })
                        .collect()
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        };

        // Subtle clickable link underline/hover boxes
        let link_overlays: Vec<[f32; 4]> = doc
            .links
            .get(page_index)
            .map(|links| {
                links
                    .iter()
                    .map(|l| {
                        let rr = rotation.transform_rect(l.rect, raw_w, raw_h);
                        [rr[0] * zoom, rr[1] * zoom, rr[2] * zoom, rr[3] * zoom]
                    })
                    .collect()
            })
            .unwrap_or_default();

        let bounds_rc = tab.page_bounds.clone();
        let bounds_tracker = canvas(
            move |bounds, _, _| {
                bounds_rc.borrow_mut().insert(page_index, bounds);
            },
            |_, _, _, _| {},
        )
        .size_full();

        div()
            .relative()
            .w(px(display_w))
            .h(px(display_h))
            .flex_none()
            .bg(page_bg)
            .shadow_lg()
            .overflow_hidden()
            // Invisible bounds tracker for accurate mouse hit-testing
            .child(div().absolute().inset_0().child(bounds_tracker))
            // Full-page image (or base fallback under high-zoom tile)
            .when_some(full_image, |this, page| {
                this.child(
                    div()
                        .absolute()
                        .inset_0()
                        .child(gpui::img(page.as_image_source()).size_full()),
                )
            })
            // Crisp high-zoom viewport tile overlay
            .when_some(active_tile, |this, (tile, page)| {
                let left = tile.x as f32 / scale_factor;
                let top = tile.y as f32 / scale_factor;
                let w = tile.width as f32 / scale_factor;
                let h = tile.height as f32 / scale_factor;
                this.child(
                    div()
                        .absolute()
                        .left(px(left))
                        .top(px(top))
                        .w(px(w))
                        .h(px(h))
                        .child(gpui::img(page.as_image_source()).size_full()),
                )
            })
            // Clickable link hover borders
            .children(link_overlays.into_iter().map(|r| {
                div()
                    .absolute()
                    .left(px(r[0]))
                    .top(px(r[1]))
                    .w(px((r[2] - r[0]).max(2.0)))
                    .h(px((r[3] - r[1]).max(2.0)))
                    .cursor_pointer()
                    .hover(|s| {
                        s.bg(rgba(0x3b82f628))
                            .border_b_1()
                            .border_color(rgb(0x3b82f6))
                    })
            }))
            // Search highlights
            .children(search_overlays.into_iter().map(|(r, active)| {
                div()
                    .absolute()
                    .left(px(r[0]))
                    .top(px(r[1]))
                    .w(px((r[2] - r[0]).max(2.0)))
                    .h(px((r[3] - r[1]).max(2.0)))
                    .rounded_sm()
                    .bg(if active {
                        rgba(0xf9731688)
                    } else {
                        rgba(0xfacc1566)
                    })
            }))
            // Text selection highlights
            .children(selection_overlays.into_iter().map(|r| {
                div()
                    .absolute()
                    .left(px(r[0]))
                    .top(px(r[1]))
                    .w(px((r[2] - r[0]).max(2.0)))
                    .h(px((r[3] - r[1]).max(2.0)))
                    .bg(rgba(0x3b82f655))
            }))
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tab = self.current_tab();
        let active_tab = self.sidebar_tab;
        let current_page = tab.page_index;

        div()
            .w(px(SIDEBAR_WIDTH))
            .h_full()
            .flex_none()
            .flex()
            .flex_col()
            .bg(rgb(0x1b1b1f))
            .border_r_1()
            .border_color(rgb(0x33333c))
            // Sidebar tab selector
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .p_2()
                    .border_b_1()
                    .border_color(rgb(0x2c2c34))
                    .child(
                        Button::new("sb-toc", "Contents")
                            .compact(true)
                            .active(active_tab == SidebarTab::Contents)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.select_sidebar_tab(SidebarTab::Contents, cx);
                            })),
                    )
                    .child(
                        Button::new("sb-thumbs", "Pages")
                            .compact(true)
                            .active(active_tab == SidebarTab::Thumbnails)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.select_sidebar_tab(SidebarTab::Thumbnails, cx);
                            })),
                    )
                    .child(
                        Button::new("sb-search", "Search")
                            .compact(true)
                            .active(active_tab == SidebarTab::Search)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.select_sidebar_tab(SidebarTab::Search, cx);
                            })),
                    ),
            )
            // Sidebar body
            .child(
                div()
                    .id("sidebar-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p_2()
                    .child(match active_tab {
                        SidebarTab::Contents => {
                            let outline = tab
                                .doc
                                .as_ref()
                                .map(|d| d.outline.as_slice())
                                .unwrap_or(&[]);
                            if outline.is_empty() {
                                div()
                                    .p_3()
                                    .text_xs()
                                    .text_color(rgb(0x888894))
                                    .child("No table of contents in this PDF.")
                            } else {
                                let mut rows = Vec::new();
                                collect_outline_rows(
                                    outline,
                                    "",
                                    0,
                                    &tab.collapsed_outlines,
                                    &mut rows,
                                );
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_0p5()
                                    .children(rows.into_iter().map(|row| {
                                        let key_for_toggle = row.key.clone();
                                        let target_page = row.page_index;
                                        let is_current = target_page == Some(current_page);
                                        div()
                                            .id(("toc", row.id))
                                            .flex()
                                            .items_center()
                                            .gap_1()
                                            .pl(px(row.depth as f32 * 12.0 + 4.0))
                                            .pr_2()
                                            .py_1()
                                            .rounded_sm()
                                            .text_xs()
                                            .bg(if is_current {
                                                rgb(0x27344f)
                                            } else {
                                                rgb(0x1b1b1f)
                                            })
                                            .hover(|s| s.bg(rgb(0x2a2a33)))
                                            .when(row.has_children, |d| {
                                                d.child(
                                                    div()
                                                        .id(("toc-exp", row.id))
                                                        .w(px(14.0))
                                                        .cursor_pointer()
                                                        .text_color(rgb(0xa1a1aa))
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                let set = &mut this
                                                                    .current_tab_mut()
                                                                    .collapsed_outlines;
                                                                if !set.remove(&key_for_toggle) {
                                                                    set.insert(
                                                                        key_for_toggle.clone(),
                                                                    );
                                                                }
                                                                cx.notify();
                                                            },
                                                        ))
                                                        .child(if row.collapsed {
                                                            "▸"
                                                        } else {
                                                            "▾"
                                                        }),
                                                )
                                            })
                                            .child(
                                                div()
                                                    .id(("toc-lbl", row.id))
                                                    .flex_1()
                                                    .min_w_0()
                                                    .overflow_hidden()
                                                    .when_some(target_page, |d, p| {
                                                        d.cursor_pointer().on_click(cx.listener(
                                                            move |this, _, win, cx| {
                                                                this.jump_to_page(p, true, win, cx);
                                                            },
                                                        ))
                                                    })
                                                    .child(row.title),
                                            )
                                            .when_some(target_page, |d, p| {
                                                d.child(
                                                    div()
                                                        .flex_none()
                                                        .text_color(rgb(0x71717a))
                                                        .child(format!("{}", p + 1)),
                                                )
                                            })
                                    }))
                            }
                        }
                        SidebarTab::Thumbnails => {
                            let count = tab.doc.as_ref().map_or(0, DocumentState::page_count);
                            if count == 0 {
                                div()
                                    .p_3()
                                    .text_xs()
                                    .text_color(rgb(0x888894))
                                    .child("Open a PDF to view thumbnails.")
                            } else {
                                div().flex().flex_col().items_center().gap_3().children(
                                    (0..count).map(|idx| {
                                        let is_cur = idx == current_page;
                                        let (pw, ph) = tab
                                            .doc
                                            .as_ref()
                                            .and_then(|d| d.raw_page_size(idx))
                                            .unwrap_or((612.0, 792.0));
                                        let thumb_w = 160.0_f32;
                                        let thumb_h =
                                            (thumb_w * (ph / pw.max(1.0))).clamp(60.0, 260.0);
                                        let thumb = tab.thumbnails.get(&idx).cloned();

                                        div()
                                            .id(("thumb", idx))
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .gap_1()
                                            .p_1()
                                            .rounded_md()
                                            .cursor_pointer()
                                            .border_2()
                                            .border_color(if is_cur {
                                                rgb(0x3b82f6)
                                            } else {
                                                rgb(0x27272e)
                                            })
                                            .hover(|s| s.border_color(rgb(0x60a5fa)))
                                            .on_click(cx.listener(move |this, _, win, cx| {
                                                this.jump_to_page(idx, true, win, cx);
                                            }))
                                            .child(
                                                div()
                                                    .w(px(thumb_w))
                                                    .h(px(thumb_h))
                                                    .bg(rgb(0xffffff))
                                                    .overflow_hidden()
                                                    .when_some(thumb, |d, img| {
                                                        d.child(
                                                            gpui::img(gpui::ImageSource::Render(
                                                                img,
                                                            ))
                                                            .size_full(),
                                                        )
                                                    }),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(if is_cur {
                                                        rgb(0x93c5fd)
                                                    } else {
                                                        rgb(0xa1a1aa)
                                                    })
                                                    .child(format!("{}", idx + 1)),
                                            )
                                    }),
                                )
                            }
                        }
                        SidebarTab::Search => {
                            if self.search_query.trim().is_empty() {
                                div()
                                    .p_3()
                                    .text_xs()
                                    .text_color(rgb(0x888894))
                                    .child("Press Cmd/Ctrl+F and type to search across all pages.")
                            } else if tab.search_matches.is_empty() {
                                div()
                                    .p_3()
                                    .text_xs()
                                    .text_color(rgb(0x888894))
                                    .child("No matches found.")
                            } else {
                                div().flex().flex_col().gap_1().children(
                                    tab.search_matches.iter().enumerate().take(200).map(
                                        |(m_idx, m)| {
                                            let is_cur = m_idx == tab.active_match;
                                            let page = m.page_index;
                                            div()
                                                .id(("sres", m_idx))
                                                .flex()
                                                .flex_col()
                                                .gap_0p5()
                                                .p_2()
                                                .rounded_sm()
                                                .cursor_pointer()
                                                .bg(if is_cur {
                                                    rgb(0x27344f)
                                                } else {
                                                    rgb(0x222228)
                                                })
                                                .hover(|s| s.bg(rgb(0x2e2e38)))
                                                .on_click(cx.listener(move |this, _, win, cx| {
                                                    this.current_tab_mut().active_match = m_idx;
                                                    this.jump_to_page(page, true, win, cx);
                                                }))
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(rgb(0x93c5fd))
                                                        .child(format!("Page {}", page + 1)),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(rgb(0xd4d4d8))
                                                        .child(m.snippet.clone()),
                                                )
                                        },
                                    ),
                                )
                            }
                        }
                    }),
            )
    }

    fn render_info_modal(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(doc) = &self.current_tab().doc else {
            return div().id("info-empty");
        };
        let meta = &doc.metadata;
        let cur_size = doc
            .raw_page_size(self.current_tab().page_index)
            .map(|(w, h)| format!("{w:.0} × {h:.0} pt ({:.1} × {:.1} in)", w / 72.0, h / 72.0))
            .unwrap_or_else(|| "—".into());
        let rows: Vec<(&str, String)> = vec![
            ("File", doc.path.display().to_string()),
            ("Title", meta.title.clone().unwrap_or_else(|| "—".into())),
            ("Author", meta.author.clone().unwrap_or_else(|| "—".into())),
            (
                "Subject",
                meta.subject.clone().unwrap_or_else(|| "—".into()),
            ),
            (
                "Keywords",
                meta.keywords.clone().unwrap_or_else(|| "—".into()),
            ),
            (
                "Creator",
                meta.creator.clone().unwrap_or_else(|| "—".into()),
            ),
            (
                "Producer",
                meta.producer.clone().unwrap_or_else(|| "—".into()),
            ),
            ("PDF Version", meta.pdf_version.clone()),
            ("Pages", meta.page_count.to_string()),
            ("Current Page Size", cur_size),
            ("File Size", format_file_size(meta.file_size_bytes)),
            (
                "Text Indexed",
                format!("{} / {} pages", doc.text_indexed_count, doc.page_count()),
            ),
        ];

        div()
            .id("info-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x00000088))
            .flex()
            .items_center()
            .justify_center()
            .on_click(cx.listener(|this, _, _, cx| {
                this.show_info_modal = false;
                cx.notify();
            }))
            .child(
                div()
                    .id("info-card")
                    .w(px(500.0))
                    .p_4()
                    .rounded_lg()
                    .bg(rgb(0x1f1f24))
                    .border_1()
                    .border_color(rgb(0x3f3f46))
                    .shadow_lg()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .pb_2()
                            .border_b_1()
                            .border_color(rgb(0x33333c))
                            .child(div().text_base().child("Document Information"))
                            .child(Button::new("close-info", "×").compact(true).on_click(
                                cx.listener(|this, _, _, cx| {
                                    this.show_info_modal = false;
                                    cx.notify();
                                }),
                            )),
                    )
                    .children(rows.into_iter().map(|(label, val)| {
                        div()
                            .flex()
                            .gap_3()
                            .text_xs()
                            .child(
                                div()
                                    .w(px(120.0))
                                    .flex_none()
                                    .text_color(rgb(0x9ca3af))
                                    .child(label),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_color(rgb(0xf4f4f5))
                                    .child(val),
                            )
                    })),
            )
    }

    fn render_password_modal(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(prompt) = &self.current_tab().password_prompt else {
            return div().id("pw-empty");
        };
        let masked: String = "•".repeat(prompt.input.chars().count());
        let file_name = prompt
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| prompt.path.display().to_string());

        div()
            .id("pw-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x00000099))
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .w(px(400.0))
                    .p_4()
                    .rounded_lg()
                    .bg(rgb(0x1f1f24))
                    .border_1()
                    .border_color(rgb(0x3f3f46))
                    .shadow_lg()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .child(div().text_base().child("Password Required"))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xa1a1aa))
                            .child(format!("Enter password to unlock \"{file_name}\"")),
                    )
                    .when(prompt.wrong_password, |d| {
                        d.child(
                            div()
                                .text_xs()
                                .text_color(rgb(0xfca5a5))
                                .child("Incorrect password. Please try again."),
                        )
                    })
                    .child(
                        div()
                            .w_full()
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .bg(rgb(0x141418))
                            .border_1()
                            .border_color(rgb(0x60a5fa))
                            .text_sm()
                            .child(format!("{masked}|")),
                    )
                    .child(
                        div()
                            .flex()
                            .justify_end()
                            .gap_2()
                            .child(Button::new("pw-cancel", "Cancel").compact(true).on_click(
                                cx.listener(|this, _, _, cx| {
                                    this.current_tab_mut().password_prompt = None;
                                    cx.notify();
                                }),
                            ))
                            .child(
                                Button::new("pw-ok", "Unlock")
                                    .compact(true)
                                    .active(true)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        if let Some(p) = this.current_tab().password_prompt.clone()
                                        {
                                            let idx = this.active_tab;
                                            this.open_path_in_tab(
                                                idx,
                                                p.path,
                                                Some(p.input),
                                                false,
                                                None,
                                                win,
                                                cx,
                                            );
                                        }
                                    })),
                            ),
                    ),
            )
    }
}

struct OutlineRow {
    id: usize,
    key: String,
    title: String,
    page_index: Option<usize>,
    depth: usize,
    has_children: bool,
    collapsed: bool,
}

fn collect_outline_rows(
    items: &[OutlineItem],
    prefix: &str,
    depth: usize,
    collapsed_set: &std::collections::HashSet<String>,
    out: &mut Vec<OutlineRow>,
) {
    for (i, item) in items.iter().enumerate() {
        let key = if prefix.is_empty() {
            i.to_string()
        } else {
            format!("{prefix}.{i}")
        };
        let has_children = !item.children.is_empty();
        let collapsed = collapsed_set.contains(&key);
        let id = out.len();
        out.push(OutlineRow {
            id,
            key: key.clone(),
            title: item.title.clone(),
            page_index: item.page_index,
            depth,
            has_children,
            collapsed,
        });
        if has_children && !collapsed {
            collect_outline_rows(&item.children, &key, depth + 1, collapsed_set, out);
        }
    }
}

impl Render for PdfViewerApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (avail_w, avail_h) = self.available_viewport(window);
        let layout = self.layout_mode;
        let theme = self.theme;
        let cover = self.two_page_cover;
        let scale_factor = window.scale_factor();

        self.current_tab_mut()
            .sync_renders(window, avail_w, avail_h, layout, theme, cover);
        self.current_tab().page_bounds.borrow_mut().clear();

        let tab = self.current_tab();
        let has_doc = tab.doc.is_some();
        let page_count = tab.doc.as_ref().map_or(0, DocumentState::page_count);
        let cur_page = tab.page_index;
        let current_page_display = if has_doc { cur_page + 1 } else { 0 };
        let eff_zoom = tab.effective_zoom(cur_page, avail_w, avail_h, layout, cover);
        let zoom_percent = (eff_zoom * 100.0).round() as u32;
        let is_fit_page = matches!(tab.zoom_mode, ZoomMode::FitPage);
        let is_fit_width = matches!(tab.zoom_mode, ZoomMode::FitWidth);
        let can_prev = has_doc && cur_page > 0;
        let can_next = has_doc && cur_page + 1 < page_count;
        let can_zoom_out = has_doc && eff_zoom > MIN_ZOOM + 0.001;
        let can_zoom_in = has_doc && eff_zoom < MAX_ZOOM - 0.001;
        let can_back = tab.nav_history.can_back();
        let can_forward = tab.nav_history.can_forward();
        let is_svg = tab.render_mode == RenderMode::Svg;
        let is_tiled = tab.displayed_tile.is_some();

        let key_ctx = match self.active_input() {
            ActiveInput::None => "PdfViewer",
            _ => "TextInput",
        };

        let page_indicator_label = if let Some(buf) = &self.page_input {
            format!("[{buf}|] / {page_count}")
        } else {
            format!("{current_page_display} / {page_count}")
        };

        let match_counter = if self.search_query.trim().is_empty() {
            String::new()
        } else if tab.search_matches.is_empty() {
            "0 / 0".into()
        } else {
            format!("{} / {}", tab.active_match + 1, tab.search_matches.len())
        };

        let indexing_note = tab.doc.as_ref().and_then(|d| {
            if d.text_indexed_count < d.page_count() {
                Some(format!(
                    "Indexing {}/{}…",
                    d.text_indexed_count,
                    d.page_count()
                ))
            } else {
                None
            }
        });

        let viewport_bg = match self.theme {
            ReadingTheme::Light => rgb(0x323238),
            ReadingTheme::Sepia => rgb(0x2e2a24),
            ReadingTheme::Dark => rgb(0x141418),
        };

        // Build viewport content according to LayoutMode.
        let viewport_content = if !has_doc {
            let recents = self.session.recent_files.clone();
            div()
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_3()
                .text_color(rgb(0xa1a1aa))
                .child(div().text_lg().text_color(rgb(0xe4e4e7)).child(
                    if tab.is_loading {
                        "Loading PDF…"
                    } else {
                        "Open a PDF or drop a file here"
                    },
                ))
                .when(!tab.is_loading, |d| {
                    d.child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x71717a))
                            .child("Cmd/Ctrl+O Open · Cmd/Ctrl+F Search · B Sidebar · R Rotate · T Theme · Cmd/Ctrl+Shift+F Present"),
                    )
                })
                .when(!recents.is_empty() && !tab.is_loading, |d| {
                    d.child(
                        div()
                            .mt_4()
                            .w(px(380.0))
                            .p_3()
                            .rounded_lg()
                            .bg(rgb(0x1e1e23))
                            .border_1()
                            .border_color(rgb(0x33333c))
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x888894))
                                    .pb_1()
                                    .child("Recent Files"),
                            )
                            .children(recents.into_iter().take(6).enumerate().map(|(i, path)| {
                                let label = path
                                    .file_name()
                                    .map(|n| n.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| path.display().to_string());
                                div()
                                    .id(("empty-rec", i))
                                    .px_2()
                                    .py_1()
                                    .rounded_sm()
                                    .text_xs()
                                    .text_color(rgb(0xd4d4d8))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(rgb(0x2d2d36)))
                                    .on_click(cx.listener(move |this, _, win, cx| {
                                        this.open_path_smart(path.clone(), win, cx);
                                    }))
                                    .child(label)
                            })),
                    )
                })
        } else {
            match layout {
                LayoutMode::Single => {
                    let (pw, ph) = tab
                        .doc
                        .as_ref()
                        .and_then(|d| d.rotated_page_size(cur_page, tab.rotation))
                        .unwrap_or((612.0, 792.0));
                    let dw = pw * eff_zoom;
                    let dh = ph * eff_zoom;
                    let fits_x = dw <= avail_w;
                    let fits_y = dh <= avail_h;
                    div()
                        .min_w_full()
                        .min_h_full()
                        .flex()
                        .when(fits_x, |d| d.justify_center())
                        .when(fits_y, |d| d.items_center())
                        .p(px(VIEWPORT_PADDING * 0.5))
                        .child(self.render_page_box(cur_page, dw, dh, eff_zoom, scale_factor))
                }
                LayoutMode::TwoPage => {
                    let spread = spread_pages(cur_page, page_count, cover);
                    let total_w: f32 = spread
                        .iter()
                        .filter_map(|&p| {
                            tab.doc
                                .as_ref()
                                .and_then(|d| d.rotated_page_size(p, tab.rotation))
                                .map(|(w, _)| w * eff_zoom)
                        })
                        .sum::<f32>()
                        + if spread.len() > 1 { PAGE_GAP } else { 0.0 };
                    let max_h: f32 = spread
                        .iter()
                        .filter_map(|&p| {
                            tab.doc
                                .as_ref()
                                .and_then(|d| d.rotated_page_size(p, tab.rotation))
                                .map(|(_, h)| h * eff_zoom)
                        })
                        .fold(0.0_f32, f32::max);
                    let fits_x = total_w <= avail_w;
                    let fits_y = max_h <= avail_h;

                    div()
                        .min_w_full()
                        .min_h_full()
                        .flex()
                        .gap(px(PAGE_GAP))
                        .when(fits_x, |d| d.justify_center())
                        .when(fits_y, |d| d.items_center())
                        .p(px(VIEWPORT_PADDING * 0.5))
                        .children(spread.into_iter().map(|p| {
                            let (pw, ph) = tab
                                .doc
                                .as_ref()
                                .and_then(|d| d.rotated_page_size(p, tab.rotation))
                                .unwrap_or((612.0, 792.0));
                            self.render_page_box(
                                p,
                                pw * eff_zoom,
                                ph * eff_zoom,
                                eff_zoom,
                                scale_factor,
                            )
                        }))
                }
                LayoutMode::Continuous => {
                    let positions = tab.continuous_page_positions(avail_w, avail_h);
                    let scroll_y = (-f32::from(tab.scroll_handle.offset().y)).max(0.0);
                    let view_top = scroll_y - 250.0;
                    let view_bottom = scroll_y + avail_h + VIEWPORT_PADDING + 250.0;
                    let max_w = positions.iter().map(|p| p.1).fold(0.0_f32, f32::max);
                    let fits_x = max_w <= avail_w;

                    div()
                        .min_w_full()
                        .flex()
                        .flex_col()
                        .when(fits_x, |d| d.items_center())
                        .gap(px(PAGE_GAP))
                        .p(px(VIEWPORT_PADDING * 0.5))
                        .children(positions.into_iter().enumerate().map(
                            |(idx, (top, dw, dh, z))| {
                                let bottom = top + dh;
                                if bottom >= view_top && top <= view_bottom {
                                    self.render_page_box(idx, dw, dh, z, scale_factor)
                                        .into_any_element()
                                } else {
                                    // Lightweight virtualized placeholder for off-screen pages.
                                    div()
                                        .w(px(dw))
                                        .h(px(dh))
                                        .flex_none()
                                        .bg(rgb(0x26262c))
                                        .into_any_element()
                                }
                            },
                        ))
                }
            }
        };

        let status_left = if let Some(link) = &tab.hovered_link {
            link.clone()
        } else if let Some(toast) = &self.status_toast {
            toast.clone()
        } else if let Some(sel_text) = tab.selected_text() {
            format!(
                "Selected {} chars (Cmd/Ctrl+C to copy)",
                sel_text.chars().count()
            )
        } else if let Some(doc) = &tab.doc {
            doc.path.display().to_string()
        } else {
            "Ready".into()
        };

        let status_right = format!(
            "{} · {}%{} · {}{}",
            self.layout_mode.label(),
            zoom_percent,
            if is_tiled { " [Tiled]" } else { "" },
            self.theme.label(),
            if self.auto_reload {
                " · Auto-Reload"
            } else {
                ""
            },
        );

        let tab_headers: Vec<(usize, String, bool)> = self
            .tabs
            .iter()
            .enumerate()
            .map(|(i, t)| (i, t.title(), i == self.active_tab))
            .collect();

        let recents_for_menu = self.session.recent_files.clone();

        div()
            .id("pdf-root")
            .relative()
            .key_context(key_ctx)
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .on_action(cx.listener(|this, _: &OpenFile, win, cx| this.open_file_dialog(win, cx)))
            .on_action(cx.listener(|this, _: &NewTab, win, cx| this.new_tab(win, cx)))
            .on_action(cx.listener(|this, _: &CloseTab, win, cx| {
                let idx = this.active_tab;
                this.close_tab(idx, win, cx);
            }))
            .on_action(cx.listener(|this, _: &NextTab, win, cx| this.next_tab(win, cx)))
            .on_action(cx.listener(|this, _: &PrevTab, win, cx| this.prev_tab(win, cx)))
            .on_action(cx.listener(|this, _: &PrevPage, win, cx| this.prev_page(win, cx)))
            .on_action(cx.listener(|this, _: &NextPage, win, cx| this.next_page(win, cx)))
            .on_action(cx.listener(|this, _: &FirstPage, win, cx| {
                this.jump_to_page(0, true, win, cx);
            }))
            .on_action(cx.listener(|this, _: &LastPage, win, cx| {
                if let Some(count) = this
                    .current_tab()
                    .doc
                    .as_ref()
                    .map(DocumentState::page_count)
                    && count > 0
                {
                    this.jump_to_page(count - 1, true, win, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &NavBack, win, cx| this.nav_back(win, cx)))
            .on_action(cx.listener(|this, _: &NavForward, win, cx| this.nav_forward(win, cx)))
            .on_action(cx.listener(|this, _: &ZoomIn, win, cx| this.zoom_in(win, cx)))
            .on_action(cx.listener(|this, _: &ZoomOut, win, cx| this.zoom_out(win, cx)))
            .on_action(cx.listener(|this, _: &ZoomReset, win, cx| {
                this.set_zoom_mode(ZoomMode::Custom(1.0), win, cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomFitPage, win, cx| {
                this.set_zoom_mode(ZoomMode::FitPage, win, cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomFitWidth, win, cx| {
                this.set_zoom_mode(ZoomMode::FitWidth, win, cx);
            }))
            .on_action(cx.listener(|this, _: &RotateCw, _, cx| this.rotate(true, cx)))
            .on_action(cx.listener(|this, _: &RotateCcw, _, cx| this.rotate(false, cx)))
            .on_action(cx.listener(|this, _: &CycleTheme, _, cx| this.cycle_theme(cx)))
            .on_action(cx.listener(|this, _: &CycleLayout, win, cx| this.cycle_layout(win, cx)))
            .on_action(cx.listener(|this, _: &ToggleSidebar, _, cx| this.toggle_sidebar(cx)))
            .on_action(cx.listener(|this, _: &ToggleSearch, _, cx| this.toggle_search(cx)))
            .on_action(cx.listener(|this, _: &ToggleInfo, _, cx| {
                if this.current_tab().doc.is_some() {
                    this.show_info_modal = !this.show_info_modal;
                    cx.notify();
                }
            }))
            .on_action(cx.listener(|this, _: &TogglePresentation, win, cx| {
                this.toggle_presentation(win, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleRenderMode, _, cx| {
                let tab = this.current_tab_mut();
                tab.render_mode = tab.render_mode.toggled();
                tab.last_requested_keys.clear();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleAutoReload, _, cx| {
                this.auto_reload = !this.auto_reload;
                this.persist_session();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ExportPng, win, cx| {
                this.export_current_page(ExportFormat::Png, win, cx);
            }))
            .on_action(cx.listener(|this, _: &ExportSvg, win, cx| {
                this.export_current_page(ExportFormat::Svg, win, cx);
            }))
            .on_action(cx.listener(|this, _: &CopySelection, _, cx| this.copy_selection(cx)))
            .on_action(cx.listener(|this, _: &CopyPageText, _, cx| this.copy_page_text(cx)))
            .on_drop(cx.listener(Self::handle_drop))
            .flex()
            .flex_col()
            .size_full()
            .bg(viewport_bg)
            .text_color(rgb(0xf4f4f5))
            // Tab Bar
            .when(!self.presentation_mode, |root| {
                root.child(
                    div()
                        .w_full()
                        .h(px(TAB_BAR_HEIGHT))
                        .flex_none()
                        .px_2()
                        .bg(rgb(0x121216))
                        .border_b_1()
                        .border_color(rgb(0x27272f))
                        .flex()
                        .items_center()
                        .gap_1()
                        .children(tab_headers.into_iter().map(|(idx, title, is_active)| {
                            div()
                                .id(("tab", idx))
                                .flex()
                                .items_center()
                                .gap_2()
                                .px_2p5()
                                .py_1()
                                .max_w(px(200.0))
                                .rounded_md()
                                .cursor_pointer()
                                .text_xs()
                                .bg(if is_active {
                                    rgb(0x27272f)
                                } else {
                                    rgb(0x18181d)
                                })
                                .text_color(if is_active {
                                    rgb(0xffffff)
                                } else {
                                    rgb(0xa1a1aa)
                                })
                                .hover(|s| s.bg(rgb(0x2c2c36)))
                                .on_click(cx.listener(move |this, _, win, cx| {
                                    this.select_tab(idx, win, cx);
                                }))
                                .child(div().overflow_hidden().child(title))
                                .child(
                                    div()
                                        .id(("tab-close", idx))
                                        .px_1()
                                        .rounded_sm()
                                        .text_color(rgb(0x888894))
                                        .hover(|s| s.bg(rgb(0x3f3f4a)).text_color(rgb(0xffffff)))
                                        .on_click(cx.listener(move |this, _, win, cx| {
                                            cx.stop_propagation();
                                            this.close_tab(idx, win, cx);
                                        }))
                                        .child("×"),
                                )
                        }))
                        .child(
                            Button::new("new-tab", "+")
                                .compact(true)
                                .on_click(cx.listener(|this, _, win, cx| this.new_tab(win, cx))),
                        ),
                )
            })
            // Toolbar
            .when(!self.presentation_mode, |root| {
                root.child(
                    div()
                        .w_full()
                        .h(px(TOOLBAR_HEIGHT))
                        .flex_none()
                        .px_2()
                        .bg(rgb(0x18181c))
                        .border_b_1()
                        .border_color(rgb(0x32323b))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_1()
                        // Left group: Sidebar, Open, Recent, Back/Fwd
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(
                                    Button::new("btn-sidebar", "Sidebar")
                                        .compact(true)
                                        .active(self.sidebar_open)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_sidebar(cx);
                                        })),
                                )
                                .child(Button::new("btn-open", "Open").compact(true).on_click(
                                    cx.listener(|this, _, win, cx| {
                                        this.open_file_dialog(win, cx);
                                    }),
                                ))
                                .child(
                                    Button::new("btn-recent", "Recent")
                                        .compact(true)
                                        .disabled(self.session.recent_files.is_empty())
                                        .active(self.show_recent_menu)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.show_recent_menu = !this.show_recent_menu;
                                            this.show_export_menu = false;
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    Button::new("btn-back", "←")
                                        .compact(true)
                                        .disabled(!can_back)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.nav_back(win, cx);
                                        })),
                                )
                                .child(
                                    Button::new("btn-fwd", "→")
                                        .compact(true)
                                        .disabled(!can_forward)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.nav_forward(win, cx);
                                        })),
                                ),
                        )
                        // Center group: Page Navigation
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(
                                    Button::new("prev", "<")
                                        .compact(true)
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
                                        .text_xs()
                                        .bg(if self.page_input.is_some() {
                                            rgb(0x272730)
                                        } else {
                                            rgb(0x18181c)
                                        })
                                        .border_1()
                                        .border_color(if self.page_input.is_some() {
                                            rgb(0x60a5fa)
                                        } else {
                                            rgb(0x32323b)
                                        })
                                        .when(has_doc, |d| {
                                            d.cursor_pointer()
                                                .hover(|s| s.border_color(rgb(0x52525b)))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.page_input = Some(String::new());
                                                    this.find_bar_open = false;
                                                    cx.notify();
                                                }))
                                        })
                                        .child(page_indicator_label),
                                )
                                .child(
                                    Button::new("next", ">")
                                        .compact(true)
                                        .disabled(!can_next)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.next_page(win, cx);
                                        })),
                                ),
                        )
                        // Right group: Zoom, Layout, Rotate, Theme, Search, Info, Export, Present
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(
                                    Button::new("zoom-minus", "-")
                                        .compact(true)
                                        .disabled(!can_zoom_out)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.zoom_out(win, cx);
                                        })),
                                )
                                .child(
                                    Button::new("zoom-pct", format!("{zoom_percent}%"))
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.set_zoom_mode(ZoomMode::Custom(1.0), win, cx);
                                        })),
                                )
                                .child(
                                    Button::new("zoom-plus", "+")
                                        .compact(true)
                                        .disabled(!can_zoom_in)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.zoom_in(win, cx);
                                        })),
                                )
                                .child(
                                    Button::new("zoom-fit", "Fit")
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .active(has_doc && is_fit_page)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.set_zoom_mode(ZoomMode::FitPage, win, cx);
                                        })),
                                )
                                .child(
                                    Button::new("zoom-width", "Width")
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .active(has_doc && is_fit_width)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.set_zoom_mode(ZoomMode::FitWidth, win, cx);
                                        })),
                                )
                                .child(
                                    Button::new("layout-btn", self.layout_mode.label())
                                        .compact(true)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.cycle_layout(win, cx);
                                        })),
                                )
                                .when(self.layout_mode == LayoutMode::TwoPage, |d| {
                                    d.child(
                                        Button::new("cover-btn", "Cover")
                                            .compact(true)
                                            .active(self.two_page_cover)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.two_page_cover = !this.two_page_cover;
                                                this.persist_session();
                                                cx.notify();
                                            })),
                                    )
                                })
                                .child(
                                    Button::new("rot-cw", "⟳")
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.rotate(true, cx);
                                        })),
                                )
                                .child(
                                    Button::new("theme-btn", self.theme.label())
                                        .compact(true)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.cycle_theme(cx);
                                        })),
                                )
                                .child(
                                    Button::new("search-btn", "Find")
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .active(self.find_bar_open)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_search(cx);
                                        })),
                                )
                                .child(
                                    Button::new("info-btn", "Info")
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .active(self.show_info_modal)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.show_info_modal = !this.show_info_modal;
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    Button::new("export-btn", "Export")
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .active(self.show_export_menu)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.show_export_menu = !this.show_export_menu;
                                            this.show_recent_menu = false;
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    Button::new("reload-btn", "Watch")
                                        .compact(true)
                                        .active(self.auto_reload)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.auto_reload = !this.auto_reload;
                                            this.persist_session();
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    Button::new("mode-btn", tab.render_mode.label())
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .active(has_doc && is_svg)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            let t = this.current_tab_mut();
                                            t.render_mode = t.render_mode.toggled();
                                            t.last_requested_keys.clear();
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    Button::new("present-btn", "Present")
                                        .compact(true)
                                        .disabled(!has_doc)
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.toggle_presentation(win, cx);
                                        })),
                                ),
                        ),
                )
            })
            // Find Bar
            .when(self.find_bar_open && !self.presentation_mode, |root| {
                root.child(
                    div()
                        .w_full()
                        .h(px(FIND_BAR_HEIGHT))
                        .flex_none()
                        .px_3()
                        .bg(rgb(0x1e1e24))
                        .border_b_1()
                        .border_color(rgb(0x32323b))
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(div().text_xs().text_color(rgb(0x9ca3af)).child("Find:"))
                        .child(
                            div()
                                .w(px(260.0))
                                .px_2()
                                .py_1()
                                .rounded_md()
                                .bg(rgb(0x131318))
                                .border_1()
                                .border_color(rgb(0x60a5fa))
                                .text_xs()
                                .child(format!("{}|", self.search_query)),
                        )
                        .child(
                            Button::new("find-case", "Aa")
                                .compact(true)
                                .active(self.search_case_sensitive)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.search_case_sensitive = !this.search_case_sensitive;
                                    let q = this.search_query.clone();
                                    let cs = this.search_case_sensitive;
                                    this.current_tab_mut().recompute_search(&q, cs);
                                    cx.notify();
                                })),
                        )
                        .child(
                            Button::new("find-prev", "↑")
                                .compact(true)
                                .disabled(tab.search_matches.is_empty())
                                .on_click(cx.listener(|this, _, win, cx| {
                                    this.step_search_match(false, win, cx);
                                })),
                        )
                        .child(
                            Button::new("find-next", "↓")
                                .compact(true)
                                .disabled(tab.search_matches.is_empty())
                                .on_click(cx.listener(|this, _, win, cx| {
                                    this.step_search_match(true, win, cx);
                                })),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0xa1a1aa))
                                .child(match_counter),
                        )
                        .when_some(indexing_note, |d, note| {
                            d.child(div().text_xs().text_color(rgb(0x71717a)).child(note))
                        })
                        .child(div().flex_1())
                        .child(
                            Button::new("find-sidebar", "Show All")
                                .compact(true)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.select_sidebar_tab(SidebarTab::Search, cx);
                                })),
                        )
                        .child(
                            Button::new("find-close", "×")
                                .compact(true)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.find_bar_open = false;
                                    cx.notify();
                                })),
                        ),
                )
            })
            // Error banner
            .when_some(tab.error.clone(), |root, err| {
                root.child(
                    div()
                        .w_full()
                        .flex_none()
                        .px_4()
                        .py_1p5()
                        .bg(rgb(0x7f1d1d))
                        .text_xs()
                        .text_color(rgb(0xfecaca))
                        .child(err),
                )
            })
            // Body: Sidebar + Scrollable Viewport
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .flex()
                    .when(self.sidebar_open && !self.presentation_mode, |body| {
                        body.child(self.render_sidebar(cx))
                    })
                    .child(
                        div()
                            .id("pdf-viewport")
                            .flex_1()
                            .h_full()
                            .min_w_0()
                            .min_h_0()
                            .overflow_scroll()
                            .track_scroll(&self.current_tab().scroll_handle)
                            .on_pinch(cx.listener(Self::handle_pinch))
                            .on_scroll(cx.listener(Self::handle_scroll))
                            .on_mouse_down(MouseButton::Left, cx.listener(Self::handle_mouse_down))
                            .on_mouse_move(cx.listener(Self::handle_mouse_move))
                            .on_mouse_up(MouseButton::Left, cx.listener(Self::handle_mouse_up))
                            .child(viewport_content),
                    ),
            )
            // Status Bar
            .when(!self.presentation_mode, |root| {
                root.child(
                    div()
                        .w_full()
                        .h(px(STATUS_BAR_HEIGHT))
                        .flex_none()
                        .px_3()
                        .bg(rgb(0x141418))
                        .border_t_1()
                        .border_color(rgb(0x27272f))
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .text_color(rgb(0x9ca3af))
                        .child(div().overflow_hidden().child(status_left))
                        .child(div().flex_none().child(status_right)),
                )
            })
            // Recent Files Dropdown
            .when(self.show_recent_menu && !self.presentation_mode, |root| {
                root.child(
                    div()
                        .id("recent-menu")
                        .absolute()
                        .left(px(110.0))
                        .top(px(TAB_BAR_HEIGHT + TOOLBAR_HEIGHT))
                        .w(px(320.0))
                        .p_1()
                        .rounded_md()
                        .bg(rgb(0x1f1f25))
                        .border_1()
                        .border_color(rgb(0x3f3f4a))
                        .shadow_lg()
                        .flex()
                        .flex_col()
                        .children(recents_for_menu.into_iter().enumerate().map(|(i, path)| {
                            let label = path
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| path.display().to_string());
                            div()
                                .id(("recent-item", i))
                                .px_2()
                                .py_1()
                                .rounded_sm()
                                .text_xs()
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(0x2f2f3a)))
                                .on_click(cx.listener(move |this, _, win, cx| {
                                    this.open_path_smart(path.clone(), win, cx);
                                }))
                                .child(label)
                        })),
                )
            })
            // Export Dropdown
            .when(self.show_export_menu && !self.presentation_mode, |root| {
                root.child(
                    div()
                        .id("export-menu")
                        .absolute()
                        .right(px(110.0))
                        .top(px(TAB_BAR_HEIGHT + TOOLBAR_HEIGHT))
                        .w(px(190.0))
                        .p_1()
                        .rounded_md()
                        .bg(rgb(0x1f1f25))
                        .border_1()
                        .border_color(rgb(0x3f3f4a))
                        .shadow_lg()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .id("exp-png")
                                .px_2()
                                .py_1p5()
                                .rounded_sm()
                                .text_xs()
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(0x2f2f3a)))
                                .on_click(cx.listener(|this, _, win, cx| {
                                    this.export_current_page(ExportFormat::Png, win, cx);
                                }))
                                .child("Export Page as PNG (2x)"),
                        )
                        .child(
                            div()
                                .id("exp-svg")
                                .px_2()
                                .py_1p5()
                                .rounded_sm()
                                .text_xs()
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(0x2f2f3a)))
                                .on_click(cx.listener(|this, _, win, cx| {
                                    this.export_current_page(ExportFormat::Svg, win, cx);
                                }))
                                .child("Export Page as SVG"),
                        )
                        .child(
                            div()
                                .id("exp-copy-text")
                                .px_2()
                                .py_1p5()
                                .rounded_sm()
                                .text_xs()
                                .cursor_pointer()
                                .hover(|s| s.bg(rgb(0x2f2f3a)))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_export_menu = false;
                                    this.copy_page_text(cx);
                                }))
                                .child("Copy Page Text"),
                        ),
                )
            })
            // Info Modal
            .when(self.show_info_modal, |root| {
                root.child(self.render_info_modal(cx))
            })
            // Password Prompt Modal
            .when(self.current_tab().password_prompt.is_some(), |root| {
                root.child(self.render_password_modal(cx))
            })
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

fn open_external_uri(uri: &str) {
    // Only open safe URI schemes.
    let lower = uri.to_ascii_lowercase();
    if !(lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("mailto:"))
    {
        log::warn!("Blocked opening unsupported URI scheme: {uri}");
        return;
    }

    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(uri).spawn();
    #[cfg(target_os = "linux")]
    let _ = std::process::Command::new("xdg-open").arg(uri).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", uri])
        .spawn();
}

fn is_pdf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
}

fn register_keybindings(cx: &mut App) {
    #[cfg(target_os = "macos")]
    let (
        k_open,
        k_new_tab,
        k_close_tab,
        k_next_tab,
        k_prev_tab,
        k_back,
        k_fwd,
        k_zin,
        k_zin_s,
        k_zout,
        k_zreset,
        k_zfit,
        k_zwidth,
        k_find,
        k_sidebar,
        k_present,
        k_export,
        k_copy,
        k_copy_page,
        k_quit,
    ) = (
        "cmd-o",
        "cmd-t",
        "cmd-w",
        "ctrl-tab",
        "ctrl-shift-tab",
        "cmd-[",
        "cmd-]",
        "cmd-=",
        "cmd-+",
        "cmd--",
        "cmd-0",
        "cmd-9",
        "cmd-8",
        "cmd-f",
        "cmd-b",
        "cmd-shift-f",
        "cmd-e",
        "cmd-c",
        "cmd-shift-c",
        "cmd-q",
    );
    #[cfg(not(target_os = "macos"))]
    let (
        k_open,
        k_new_tab,
        k_close_tab,
        k_next_tab,
        k_prev_tab,
        k_back,
        k_fwd,
        k_zin,
        k_zin_s,
        k_zout,
        k_zreset,
        k_zfit,
        k_zwidth,
        k_find,
        k_sidebar,
        k_present,
        k_export,
        k_copy,
        k_copy_page,
        k_quit,
    ) = (
        "ctrl-o",
        "ctrl-t",
        "ctrl-w",
        "ctrl-tab",
        "ctrl-shift-tab",
        "alt-left",
        "alt-right",
        "ctrl-=",
        "ctrl-+",
        "ctrl--",
        "ctrl-0",
        "ctrl-9",
        "ctrl-8",
        "ctrl-f",
        "ctrl-b",
        "ctrl-shift-f",
        "ctrl-e",
        "ctrl-c",
        "ctrl-shift-c",
        "ctrl-q",
    );

    cx.bind_keys([
        KeyBinding::new(k_quit, Quit, None),
        KeyBinding::new(k_open, OpenFile, None),
        KeyBinding::new(k_new_tab, NewTab, None),
        KeyBinding::new(k_close_tab, CloseTab, None),
        KeyBinding::new(k_next_tab, NextTab, None),
        KeyBinding::new(k_prev_tab, PrevTab, None),
        KeyBinding::new(k_find, ToggleSearch, None),
        KeyBinding::new(k_sidebar, ToggleSidebar, None),
        KeyBinding::new(k_present, TogglePresentation, None),
        KeyBinding::new(k_export, ExportPng, None),
        KeyBinding::new(k_back, NavBack, Some("PdfViewer")),
        KeyBinding::new(k_fwd, NavForward, Some("PdfViewer")),
        KeyBinding::new(k_copy, CopySelection, Some("PdfViewer")),
        KeyBinding::new(k_copy_page, CopyPageText, Some("PdfViewer")),
        KeyBinding::new("left", PrevPage, Some("PdfViewer")),
        KeyBinding::new("pageup", PrevPage, Some("PdfViewer")),
        KeyBinding::new("k", PrevPage, Some("PdfViewer")),
        KeyBinding::new("right", NextPage, Some("PdfViewer")),
        KeyBinding::new("pagedown", NextPage, Some("PdfViewer")),
        KeyBinding::new("j", NextPage, Some("PdfViewer")),
        KeyBinding::new("space", NextPage, Some("PdfViewer")),
        KeyBinding::new("home", FirstPage, Some("PdfViewer")),
        KeyBinding::new("end", LastPage, Some("PdfViewer")),
        KeyBinding::new(k_zin, ZoomIn, Some("PdfViewer")),
        KeyBinding::new(k_zin_s, ZoomIn, Some("PdfViewer")),
        KeyBinding::new("=", ZoomIn, Some("PdfViewer")),
        KeyBinding::new("+", ZoomIn, Some("PdfViewer")),
        KeyBinding::new(k_zout, ZoomOut, Some("PdfViewer")),
        KeyBinding::new("-", ZoomOut, Some("PdfViewer")),
        KeyBinding::new(k_zreset, ZoomReset, Some("PdfViewer")),
        KeyBinding::new("0", ZoomReset, Some("PdfViewer")),
        KeyBinding::new(k_zfit, ZoomFitPage, Some("PdfViewer")),
        KeyBinding::new("f", ZoomFitPage, Some("PdfViewer")),
        KeyBinding::new(k_zwidth, ZoomFitWidth, Some("PdfViewer")),
        KeyBinding::new("w", ZoomFitWidth, Some("PdfViewer")),
        KeyBinding::new("r", RotateCw, Some("PdfViewer")),
        KeyBinding::new("shift-r", RotateCcw, Some("PdfViewer")),
        KeyBinding::new("t", CycleTheme, Some("PdfViewer")),
        KeyBinding::new("l", CycleLayout, Some("PdfViewer")),
        KeyBinding::new("b", ToggleSidebar, Some("PdfViewer")),
        KeyBinding::new("i", ToggleInfo, Some("PdfViewer")),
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
    let cli_files: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();

    application().run(move |cx: &mut App| {
        register_keybindings(cx);
        cx.on_action(|_: &Quit, cx| cx.quit());

        let bounds = Bounds::centered(None, size(px(1100.), px(900.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            move |window, cx| cx.new(|cx| PdfViewerApp::new(cli_files, window, cx)),
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tab::{compute_fit_zoom, quantize_scale};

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
        assert!((compute_fit_zoom(600.0, 800.0, 900.0, 800.0) - 1.0).abs() < 1e-5);
        assert!((compute_fit_zoom(600.0, 800.0, 300.0, 800.0) - 0.5).abs() < 1e-5);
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
    fn outline_flattening_respects_collapsed_nodes() {
        let items = vec![OutlineItem {
            title: "Chapter 1".into(),
            page_index: Some(0),
            children: vec![OutlineItem {
                title: "Section 1.1".into(),
                page_index: Some(1),
                children: Vec::new(),
            }],
        }];
        let mut collapsed = std::collections::HashSet::new();
        let mut expanded_rows = Vec::new();
        collect_outline_rows(&items, "", 0, &collapsed, &mut expanded_rows);
        assert_eq!(expanded_rows.len(), 2);

        collapsed.insert("0".into());
        let mut collapsed_rows = Vec::new();
        collect_outline_rows(&items, "", 0, &collapsed, &mut collapsed_rows);
        assert_eq!(collapsed_rows.len(), 1);
    }
}
