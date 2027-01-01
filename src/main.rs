mod ai_worker;
mod pdf_meta;
mod pdf_store;
mod pdf_text;
mod read_pdf;
mod session;
mod tab;

use std::cell::Cell;
use std::collections::VecDeque;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll, Waker};
use std::time::Duration;

use ai_worker::{
    AiEvent, AiTaskKind, AiWorker, ContextScope, DiscoveredModel, DocContextSource, TurnRequest,
    build_scope_sections, discover_cached_models, format_k_tokens,
};
use gpui::{
    Anchor, App, Application, Bounds, ClipboardItem, Context, Entity, ExternalPaths, FocusHandle,
    Focusable, KeyBinding, KeyDownEvent, Menu, MenuItem, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, OsAction, PinchEvent, Pixels, Point, ScrollDelta, ScrollEvent,
    Subscription, SystemMenuType, Task, Window, WindowBounds, WindowOptions, actions, canvas, div,
    point, prelude::*, px, rgb, rgba, size,
};
use gpui_component::alert::Alert;
use gpui_component::button::{Button, ButtonGroup, ButtonVariants as _};
use gpui_component::collapsible::Collapsible;
use gpui_component::command::{Command, CommandGroup, CommandItem, CommandState};
use gpui_component::description_list::{DescriptionItem, DescriptionList};
use gpui_component::dialog::DialogFooter;
use gpui_component::empty::{
    Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyMediaVariant, EmptyTitle,
};
use gpui_component::input::{Input, InputEvent, InputState, Textarea, TextareaState};
use gpui_component::kbd::Kbd;
use gpui_component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_component::notification::Notification;
use gpui_component::resizable::{ResizablePanelEvent, ResizableState, h_resizable, resizable_panel};
use gpui_component::scroll::ScrollableElement as _;
use gpui_component::separator::Separator;
use gpui_component::spinner::Spinner;
use gpui_component::status_bar::StatusBar;
use gpui_component::tab::{Tab, TabBar};
use gpui_component::tag::Tag;
use gpui_component::text::TextView;
use gpui_component::toolbar::{Toolbar, ToolbarGroup};
use gpui_component::{
    ActiveTheme as _, Disableable as _, Icon, IconName, IndexPath, Root, Selectable as _,
    Sizable as _, StyledExt as _, TITLE_BAR_HEIGHT, Theme, ThemeMode, TitleBar, WindowExt as _,
    h_flex, v_flex,
};
use pdf_meta::{LinkTarget, OutlineItem, format_file_size};
use pdf_store::{PdfRecord, StoredAiMessage, load_pdf_record, now_unix_secs, record_file_path};
use read_pdf::{
    ExportFormat, ExportRequest, PdfWorker, ReadingTheme, RenderMode, RenderedPage, WorkerEvent,
};
use session::{AppSession, LayoutMode, ZoomMode};
use tab::{
    DocumentState, FileStamp, MAX_ZOOM, MIN_ZOOM, PAGE_GAP, SidebarTab, TabState, TextSelection,
    VIEWPORT_PADDING, ZOOM_STEP, clamp_zoom, spread_pages,
};

const TOOLBAR_HEIGHT: f32 = 42.0;
const FIND_BAR_HEIGHT: f32 = 40.0;
const STATUS_BAR_HEIGHT: f32 = 26.0;
const SIDEBAR_WIDTH: f32 = 260.0;
const AI_PANEL_WIDTH: f32 = 390.0;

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
        ToggleNightMode,
        TogglePreserveImages,
        CycleLayout,
        ToggleSidebar,
        ToggleNotes,
        ToggleBookmark,
        ToggleAiPanel,
        ToggleCommandPalette,
        AiSummarize,
        AiExplainPage,
        AiExplainSelection,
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

#[derive(Clone, Debug)]
enum AiModelStatus {
    Unloaded,
    Loading(String),
    Loaded {
        name: String,
        backend: String,
        max_context: usize,
        has_mtp: bool,
    },
}

struct PdfViewerApp {
    focus_handle: FocusHandle,
    tabs: Vec<TabState>,
    active_tab: usize,
    next_tab_id: u64,
    session: AppSession,
    layout_mode: LayoutMode,
    theme: ReadingTheme,
    preserve_images_in_dark: bool,
    auto_reload: bool,
    two_page_cover: bool,
    sidebar_open: bool,
    sidebar_tab: SidebarTab,
    find_bar_open: bool,
    search_input: Entity<InputState>,
    syncing_search_input: bool,
    page_jump_editing: bool,
    page_jump_input: Entity<InputState>,
    // Notes composer (persisted per-PDF via Blake2b-256 record)
    note_input: Entity<TextareaState>,
    note_pin_to_page: bool,
    note_quote_draft: Option<String>,
    editing_note_id: Option<u64>,
    presentation_mode: bool,
    workspace_split: Entity<ResizableState>,
    _reload_task: Task<()>,
    _open_url_task: Task<()>,
    // AI Assistant (biv)
    ai_worker: AiWorker,
    _ai_task: Task<()>,
    ai_panel_open: bool,
    ai_model_status: AiModelStatus,
    ai_model_spec: String,
    ai_model_input: Entity<InputState>,
    ai_prompt_input: Entity<TextareaState>,
    ai_discovered_models: Vec<DiscoveredModel>,
    ai_thinking: bool,
    ai_use_cpu: bool,
    ai_generating: bool,
    ai_next_turn_id: u64,
    ai_active_turn_id: u64,
    ai_active_tab_id: u64,
    ai_error: Option<String>,
    _subscriptions: Vec<Subscription>,
}

impl Focusable for PdfViewerApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl PdfViewerApp {
    fn new(
        cli_files: Vec<PathBuf>,
        open_url_rx: OpenUrlReceiver,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        window.set_window_title("GlyphStone");

        let session = AppSession::load();
        let layout_mode = session.layout_mode;
        let theme = session.theme;
        let preserve_images_in_dark = session.preserve_images_in_dark;
        let auto_reload = session.auto_reload;
        let two_page_cover = session.two_page_cover;
        let ai_thinking = session.ai_thinking;
        let ai_use_cpu = session.ai_use_cpu;
        let saved_ai_model = session.ai_model.clone().unwrap_or_default();
        let ai_discovered_models = discover_cached_models();

        apply_reading_theme_to_ui(theme, Some(window), cx);

        let search_input = cx.new(|cx| InputState::new(window, cx).placeholder("Find in document…"));
        let page_jump_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("Page")
                .validate(|s, _| s.len() <= 6 && s.bytes().all(|b| b.is_ascii_digit()))
        });
        let ai_model_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder("hf.co/owner/repo:quant or /path/to/model.gguf")
                .default_value(saved_ai_model.clone())
        });
        let ai_prompt_input = cx.new(|cx| {
            TextareaState::new(window, cx)
                .placeholder("Ask anything about the document(s)… (Enter to send, Shift+Enter for newline)")
                .auto_grow(1, 5)
                .submit_on_enter(true)
        });
        let note_input = cx.new(|cx| {
            TextareaState::new(window, cx)
                .placeholder("Write a note about this page or document…")
                .auto_grow(2, 5)
        });
        let workspace_split = cx.new(|_| ResizableState::default());

        let mut subscriptions = Vec::new();
        subscriptions.push(cx.subscribe_in(
            &search_input,
            window,
            |this, state, event: &InputEvent, window, cx| match event {
                InputEvent::Change => {
                    if this.syncing_search_input {
                        return;
                    }
                    let q = state.read(cx).value().to_string();
                    let tab = this.current_tab_mut();
                    tab.search_query = q.clone();
                    let cs = tab.search_case_sensitive;
                    tab.recompute_search(&q, cs);
                    let first_hit = tab.search_matches.first().map(|m| m.page_index);
                    this.save_current_tab_record();
                    if let Some(first_hit) = first_hit {
                        this.current_tab_mut().active_match = 0;
                        this.jump_to_page(first_hit, false, window, cx);
                    } else {
                        cx.notify();
                    }
                }
                InputEvent::PressEnter { shift, .. } => {
                    let q = state.read(cx).value().to_string();
                    if let Some(record) = &mut this.current_tab_mut().record {
                        record.push_recent_search(&q);
                    }
                    this.save_current_tab_record();
                    this.step_search_match(!*shift, window, cx);
                }
                _ => {}
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &page_jump_input,
            window,
            |this, state, event: &InputEvent, window, cx| match event {
                InputEvent::PressEnter { .. } => {
                    let parsed = state.read(cx).value().trim().parse::<usize>().ok();
                    this.page_jump_editing = false;
                    window.focus(&this.focus_handle, cx);
                    if let Some(one_based) = parsed
                        && one_based >= 1
                    {
                        this.jump_to_page(one_based - 1, true, window, cx);
                    } else {
                        cx.notify();
                    }
                }
                InputEvent::Blur if this.page_jump_editing => {
                    this.page_jump_editing = false;
                    cx.notify();
                }
                _ => {}
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &ai_model_input,
            window,
            |this, state, event: &InputEvent, window, cx| match event {
                InputEvent::Change => {
                    this.ai_model_spec = state.read(cx).value().to_string();
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    let spec = state.read(cx).value().to_string();
                    this.load_ai_model(spec, window, cx);
                }
                _ => {}
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &ai_prompt_input,
            window,
            |this, _state, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter { shift: false, .. } = event {
                    this.ai_submit_prompt(window, cx);
                }
            },
        ));
        subscriptions.push(cx.subscribe(
            &workspace_split,
            |_this, _state, _event: &ResizablePanelEvent, cx| {
                cx.notify();
            },
        ));

        let (ai_worker, ai_rx) = AiWorker::spawn();
        let ai_task = cx.spawn_in(window, async move |this, cx| {
            while let Some(event) = ai_rx.recv().await {
                let ok = this.update_in(cx, |this, window, cx| {
                    this.handle_ai_event(event, window, cx);
                });
                if ok.is_err() {
                    break;
                }
            }
        });

        let open_url_task = cx.spawn_in(window, async move |this, cx| {
            while let Some(path) = open_url_rx.recv().await {
                let ok = this.update_in(cx, |this, window, cx| {
                    this.open_path_smart(path, window, cx);
                    cx.activate(true);
                });
                if ok.is_err() {
                    break;
                }
            }
        });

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
            preserve_images_in_dark,
            auto_reload,
            two_page_cover,
            sidebar_open: false,
            sidebar_tab: SidebarTab::Contents,
            find_bar_open: false,
            search_input,
            syncing_search_input: false,
            page_jump_editing: false,
            page_jump_input,
            note_input,
            note_pin_to_page: true,
            note_quote_draft: None,
            editing_note_id: None,
            presentation_mode: false,
            workspace_split,
            _reload_task: reload_task,
            _open_url_task: open_url_task,
            ai_worker,
            _ai_task: ai_task,
            ai_panel_open: false,
            ai_model_status: AiModelStatus::Unloaded,
            ai_model_spec: saved_ai_model,
            ai_model_input,
            ai_prompt_input,
            ai_discovered_models,
            ai_thinking,
            ai_use_cpu,
            ai_generating: false,
            ai_next_turn_id: 1,
            ai_active_turn_id: 0,
            ai_active_tab_id: 0,
            ai_error: None,
            _subscriptions: subscriptions,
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

    fn current_tab(&self) -> &TabState {
        &self.tabs[self.active_tab]
    }

    fn current_tab_mut(&mut self) -> &mut TabState {
        &mut self.tabs[self.active_tab]
    }

    fn active_ai_model_name(&self) -> Option<String> {
        match &self.ai_model_status {
            AiModelStatus::Loaded { name, .. } => Some(name.clone()),
            _ => {
                let spec = self.ai_model_spec.trim();
                if spec.is_empty() {
                    None
                } else {
                    Some(spec.to_string())
                }
            }
        }
    }

    fn save_tab_record(&mut self, tab_idx: usize) {
        if tab_idx >= self.tabs.len() {
            return;
        }
        let model = self.active_ai_model_name();
        self.tabs[tab_idx].save_record(model.as_deref());
    }

    fn save_current_tab_record(&mut self) {
        let idx = self.active_tab;
        self.save_tab_record(idx);
    }

    fn sync_search_input_from_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let query = self.current_tab().search_query.clone();
        self.syncing_search_input = true;
        self.search_input.update(cx, |input, cx| {
            if input.value().as_ref() != query.as_str() {
                input.set_value(query, window, cx);
            }
        });
        self.syncing_search_input = false;
    }

    fn apply_search_query(
        &mut self,
        query: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let cs = self.current_tab().search_case_sensitive;
        let first_hit = {
            let tab = self.current_tab_mut();
            tab.search_query = query.clone();
            tab.ensure_text_extraction_requested();
            tab.recompute_search(&query, cs);
            if let Some(record) = &mut tab.record {
                record.push_recent_search(&query);
            }
            tab.search_matches.first().map(|m| m.page_index)
        };
        self.sync_search_input_from_tab(window, cx);
        self.save_current_tab_record();
        if let Some(first_hit) = first_hit {
            self.current_tab_mut().active_match = 0;
            self.jump_to_page(first_hit, false, window, cx);
        } else {
            cx.notify();
        }
    }

    fn toggle_bookmark(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let page = self.current_tab().page_index;
        let label = format!("Page {}", page + 1);
        let Some(record) = &mut self.current_tab_mut().record else {
            return;
        };
        let added = record.toggle_bookmark(page, label);
        self.save_current_tab_record();
        window.push_notification(
            Notification::info(if added {
                format!("Bookmarked page {}", page + 1)
            } else {
                format!("Removed bookmark on page {}", page + 1)
            }),
            cx,
        );
        cx.notify();
    }

    fn toggle_notes_sidebar(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.sidebar_open && self.sidebar_tab == SidebarTab::Notes {
            self.sidebar_open = false;
            cx.notify();
        } else {
            self.select_sidebar_tab(SidebarTab::Notes, window, cx);
        }
    }

    fn quote_selection_for_note(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(sel) = self.current_tab().selected_text() {
            self.note_quote_draft = Some(sel);
            self.note_pin_to_page = true;
            self.sidebar_open = true;
            self.sidebar_tab = SidebarTab::Notes;
            self.note_input.update(cx, |input, cx| input.focus(window, cx));
            cx.notify();
        }
    }

    fn submit_note(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let body = self.note_input.read(cx).value().trim().to_string();
        if body.is_empty() {
            return;
        }
        let page = if self.note_pin_to_page {
            Some(self.current_tab().page_index)
        } else {
            None
        };
        let quote = self.note_quote_draft.take();
        let editing = self.editing_note_id.take();

        if let Some(record) = &mut self.current_tab_mut().record {
            if let Some(id) = editing {
                record.update_note(id, body);
            } else {
                record.add_note(page, quote, body);
            }
        } else {
            return;
        }
        self.note_input.update(cx, |input, cx| {
            input.set_value("", window, cx);
        });
        self.save_current_tab_record();
        window.push_notification(
            Notification::success(if editing.is_some() {
                "Note updated"
            } else {
                "Note saved"
            }),
            cx,
        );
        cx.notify();
    }

    fn start_edit_note(
        &mut self,
        note_id: u64,
        body: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.editing_note_id = Some(note_id);
        self.note_quote_draft = None;
        self.note_input.update(cx, |input, cx| {
            input.set_value(body, window, cx);
            input.focus(window, cx);
        });
        cx.notify();
    }

    fn cancel_edit_note(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.editing_note_id = None;
        self.note_quote_draft = None;
        self.note_input.update(cx, |input, cx| {
            input.set_value("", window, cx);
        });
        cx.notify();
    }

    fn delete_note(&mut self, note_id: u64, window: &mut Window, cx: &mut Context<Self>) {
        if self.editing_note_id == Some(note_id) {
            self.cancel_edit_note(window, cx);
        }
        if let Some(record) = &mut self.current_tab_mut().record
            && record.delete_note(note_id)
        {
            self.save_current_tab_record();
            window.push_notification(Notification::info("Note deleted"), cx);
            cx.notify();
        }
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
        self.page_jump_editing = false;
        self.editing_note_id = None;
        self.note_quote_draft = None;
        self.sync_search_input_from_tab(window, cx);
        self.update_window_title(window);
        cx.notify();
    }

    fn close_tab(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx >= self.tabs.len() {
            return;
        }
        self.save_tab_record(idx);
        self.tabs[idx].clear_all_images(window);
        self.tabs[idx].clear_thumbnails(window);
        self.tabs.remove(idx);
        if self.tabs.is_empty() {
            self.create_tab(window, cx);
            self.active_tab = 0;
        } else if self.active_tab >= self.tabs.len() {
            self.active_tab = self.tabs.len() - 1;
        }
        self.page_jump_editing = false;
        self.editing_note_id = None;
        self.note_quote_draft = None;
        self.sync_search_input_from_tab(window, cx);
        self.persist_session();
        self.update_window_title(window);
        cx.notify();
    }

    fn close_other_tabs(&mut self, keep_idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if keep_idx >= self.tabs.len() {
            return;
        }
        for i in (0..self.tabs.len()).rev() {
            if i != keep_idx {
                self.save_tab_record(i);
                self.tabs[i].clear_all_images(window);
                self.tabs[i].clear_thumbnails(window);
                self.tabs.remove(i);
            }
        }
        self.active_tab = 0;
        self.page_jump_editing = false;
        self.editing_note_id = None;
        self.note_quote_draft = None;
        self.sync_search_input_from_tab(window, cx);
        self.persist_session();
        self.update_window_title(window);
        cx.notify();
    }

    fn close_tabs_to_right(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx + 1 >= self.tabs.len() {
            return;
        }
        for i in (idx + 1..self.tabs.len()).rev() {
            self.save_tab_record(i);
            self.tabs[i].clear_all_images(window);
            self.tabs[i].clear_thumbnails(window);
            self.tabs.remove(i);
        }
        if self.active_tab >= self.tabs.len() {
            self.active_tab = self.tabs.len() - 1;
        }
        self.page_jump_editing = false;
        self.editing_note_id = None;
        self.note_quote_draft = None;
        self.sync_search_input_from_tab(window, cx);
        self.persist_session();
        self.update_window_title(window);
        cx.notify();
    }

    fn reorder_tab(&mut self, from: usize, to: usize, window: &mut Window, cx: &mut Context<Self>) {
        if from >= self.tabs.len() || to >= self.tabs.len() || from == to {
            return;
        }
        let tab = self.tabs.remove(from);
        self.tabs.insert(to, tab);
        if self.active_tab == from {
            self.active_tab = to;
        } else if from < self.active_tab && to >= self.active_tab {
            self.active_tab -= 1;
        } else if from > self.active_tab && to <= self.active_tab {
            self.active_tab += 1;
        }
        self.persist_session();
        self.update_window_title(window);
        cx.notify();
    }

    fn select_tab(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx >= self.tabs.len() || idx == self.active_tab {
            return;
        }
        self.save_current_tab_record();
        self.active_tab = idx;
        self.page_jump_editing = false;
        self.editing_note_id = None;
        self.note_quote_draft = None;
        if self.current_tab().ai_scope != ContextScope::AllDocs {
            self.current_tab_mut().ai_chat_has_context = false;
        }
        self.sync_search_input_from_tab(window, cx);
        let q = self.current_tab().search_query.clone();
        let cs = self.current_tab().search_case_sensitive;
        if !q.is_empty() {
            let tab = self.current_tab_mut();
            tab.ensure_text_extraction_requested();
            tab.recompute_search(&q, cs);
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
        self.page_jump_editing = false;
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
        let tab = self.current_tab();
        let Some(doc) = &tab.doc else {
            return;
        };
        let doc_id = doc.id;
        let tab_id = tab.id;
        let page_index = tab.page_index;
        let rotation = tab.rotation;
        let theme = self.theme;
        let preserve_images = self.preserve_images_in_dark;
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
                let _ = this.update_in(cx, |this, window, cx| {
                    if let Some(tab) = this.tabs.iter().find(|t| t.id == tab_id) {
                        tab.worker.export_page(ExportRequest {
                            doc_id,
                            page_index,
                            rotation,
                            theme,
                            preserve_images,
                            format,
                            scale: 2.0,
                            output_path: out_path,
                        });
                        window.push_notification(Notification::info("Exporting page…"), cx);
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
            if tab.is_loading {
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
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            window.push_notification(Notification::info(format!("Reloaded {name}")), cx);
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
                blake2b256,
                page_sizes,
                metadata,
                outline,
                links,
                keep_state,
            } => {
                if self.tabs[tab_idx].active_doc_id != doc_id {
                    return;
                }
                let prev_password = self.tabs[tab_idx].pending_password.take().or_else(|| {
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
                self.tabs[tab_idx].text_extraction_requested = false;
                self.tabs[tab_idx].selection = None;
                self.tabs[tab_idx].hovered_link = None;

                if page_sizes.is_empty() {
                    self.tabs[tab_idx].doc = None;
                    self.tabs[tab_idx].record = None;
                    self.tabs[tab_idx].error =
                        Some(format!("{} contains no pages.", path.display()));
                    if tab_idx == self.active_tab {
                        self.update_window_title(window);
                    }
                    cx.notify();
                    return;
                }

                let page_count = page_sizes.len();
                let existing_record = load_pdf_record(&blake2b256);
                let restored_from_store = existing_record.is_some();

                let record = if keep_state {
                    if let Some(mut existing) = existing_record {
                        existing.record_open(&path, (*metadata).clone());
                        existing
                    } else if let Some(mut prev_rec) = self.tabs[tab_idx].record.take() {
                        // Carry forward notes, bookmarks, AI content, and progress across auto-reload edits.
                        prev_rec.blake2b256 = blake2b256.clone();
                        prev_rec.record_open(&path, (*metadata).clone());
                        prev_rec
                    } else {
                        PdfRecord::new(blake2b256.clone(), &path, (*metadata).clone())
                    }
                } else if let Some(mut existing) = existing_record {
                    existing.record_open(&path, (*metadata).clone());
                    existing
                } else {
                    PdfRecord::new(blake2b256.clone(), &path, (*metadata).clone())
                };

                let target_page = if keep_state {
                    prev_page.min(page_count - 1)
                } else if let Some(restored) = restore_page {
                    restored.min(page_count - 1)
                } else {
                    record.current_page.min(page_count - 1)
                };

                self.tabs[tab_idx].page_index = target_page;
                if !keep_state {
                    self.tabs[tab_idx].nav_history.clear();
                    self.tabs[tab_idx]
                        .scroll_handle
                        .set_offset(Point::default());
                    if restore_page.is_none() && restored_from_store {
                        self.tabs[tab_idx].zoom_mode = record.zoom_mode;
                        self.tabs[tab_idx].rotation = record.rotation;
                        self.tabs[tab_idx].render_mode = record.render_mode;
                    }
                    self.tabs[tab_idx].collapsed_outlines =
                        record.collapsed_outlines.iter().cloned().collect();
                    self.tabs[tab_idx].search_query = record.search_query.clone();
                    self.tabs[tab_idx].search_case_sensitive = record.search_case_sensitive;
                    self.tabs[tab_idx].ai_messages = record.ai_messages.clone();
                    self.tabs[tab_idx].ai_scope = record.ai_scope;
                    self.tabs[tab_idx].ai_chat_has_context = false;
                    self.tabs[tab_idx].ai_context_used = 0;
                    self.tabs[tab_idx].ai_session_context = 0;
                }

                let stamp = FileStamp::read(&path);
                self.session.record_recent(&path);
                self.tabs[tab_idx].doc = Some(DocumentState {
                    id: doc_id,
                    path,
                    blake2b256,
                    page_sizes,
                    metadata: *metadata,
                    outline,
                    links,
                    text_pages: vec![None; page_count],
                    text_indexed_count: 0,
                    file_stamp: stamp,
                    password: prev_password,
                });
                let restored_notes = record.notes.len();
                let restored_ai = record.ai_messages.len();
                let restored_bookmarks = record.bookmarks.len();
                self.tabs[tab_idx].record = Some(record);
                self.tabs[tab_idx].error = None;
                self.tabs[tab_idx].ensure_text_extraction_requested();
                if self.sidebar_open && self.sidebar_tab == SidebarTab::Thumbnails {
                    self.tabs[tab_idx].ensure_thumbnails_requested();
                }

                self.save_tab_record(tab_idx);

                if tab_idx == self.active_tab {
                    self.sync_search_input_from_tab(window, cx);
                    self.update_window_title(window);
                    let (avail_w, avail_h) = self.available_viewport(window, cx);
                    let layout = self.layout_mode;
                    let theme = self.theme;
                    let preserve_images = self.preserve_images_in_dark;
                    let cover = self.two_page_cover;
                    self.tabs[tab_idx].sync_renders(
                        window,
                        avail_w,
                        avail_h,
                        layout,
                        theme,
                        preserve_images,
                        cover,
                    );

                    if restored_from_store
                        && !keep_state
                        && restore_page.is_none()
                        && (target_page > 0
                            || restored_notes > 0
                            || restored_bookmarks > 0
                            || restored_ai > 0)
                    {
                        let mut parts = vec![format!("page {}", target_page + 1)];
                        if restored_notes > 0 {
                            parts.push(format!("{restored_notes} notes"));
                        }
                        if restored_bookmarks > 0 {
                            parts.push(format!("{restored_bookmarks} bookmarks"));
                        }
                        if restored_ai > 0 {
                            parts.push(format!("{} AI messages", restored_ai));
                        }
                        window.push_notification(
                            Notification::info(format!("Restored {}", parts.join(" · "))),
                            cx,
                        );
                    }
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
                self.tabs[tab_idx].pending_password = None;
                self.open_password_dialog(tab_idx, path, wrong_password, window, cx);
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
                let q = self.tabs[tab_idx].search_query.clone();
                if !q.is_empty() {
                    let cs = self.tabs[tab_idx].search_case_sensitive;
                    self.tabs[tab_idx].recompute_search(&q, cs);
                    if tab_idx == self.active_tab {
                        cx.notify();
                    }
                }
            }
            WorkerEvent::Exported { path } => {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                window.push_notification(
                    Notification::success(format!("Exported {name}")).title("Export Complete"),
                    cx,
                );
                cx.notify();
            }
            WorkerEvent::ExportFailed { error } => {
                log::error!("Export failed: {error}");
                window.push_notification(
                    Notification::error(error).title("Export Failed"),
                    cx,
                );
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
        self.session.preserve_images_in_dark = self.preserve_images_in_dark;
        self.session.layout_mode = self.layout_mode;
        self.session.auto_reload = self.auto_reload;
        self.session.two_page_cover = self.two_page_cover;
        self.session.ai_model = if self.ai_model_spec.trim().is_empty() {
            None
        } else {
            Some(self.ai_model_spec.trim().to_string())
        };
        self.session.ai_thinking = self.ai_thinking;
        self.session.ai_use_cpu = self.ai_use_cpu;
        self.session.save();
    }

    fn toggle_ai_panel(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.ai_panel_open = !self.ai_panel_open;
        if self.ai_panel_open {
            self.ai_discovered_models = discover_cached_models();
            self.current_tab_mut().ensure_text_extraction_requested();
        } else {
            window.focus(&self.focus_handle, cx);
        }
        cx.notify();
    }

    fn load_ai_model(&mut self, spec: String, window: &mut Window, cx: &mut Context<Self>) {
        let trimmed = spec.trim().to_string();
        if trimmed.is_empty() {
            self.ai_error = Some("Enter a GGUF file path or hf.co/<owner>/<repo>[:quant].".into());
            cx.notify();
            return;
        }
        self.ai_model_spec = trimmed.clone();
        self.ai_model_input.update(cx, |input, cx| {
            if input.value().as_ref() != trimmed.as_str() {
                input.set_value(trimmed.clone(), window, cx);
            }
        });
        self.ai_error = None;
        self.ai_generating = false;
        for tab in &mut self.tabs {
            tab.ai_chat_has_context = false;
            tab.ai_context_used = 0;
            tab.ai_session_context = 0;
        }
        self.persist_session();
        self.ai_worker.load_model(trimmed, self.ai_use_cpu);
        cx.notify();
    }

    fn browse_ai_model(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        cx.spawn_in(window, async move |this, cx| {
            let file = rfd::AsyncFileDialog::new()
                .set_title("Select a GGUF Model for biv")
                .add_filter("GGUF Models", &["gguf"])
                .add_filter("All Files", &["*"])
                .pick_file()
                .await;
            if let Some(handle) = file {
                let path_str = handle.path().display().to_string();
                let _ = this.update_in(cx, |this, win, cx| {
                    this.load_ai_model(path_str, win, cx);
                });
            }
        })
        .detach();
    }

    fn reset_ai_chat(&mut self, cx: &mut Context<Self>) {
        self.ai_worker.reset_chat();
        let tab = self.current_tab_mut();
        tab.ai_messages.clear();
        tab.ai_chat_has_context = false;
        tab.ai_context_used = 0;
        tab.ai_session_context = 0;
        self.ai_generating = false;
        self.ai_error = None;
        self.save_current_tab_record();
        cx.notify();
    }

    fn collect_doc_sources(&self) -> (Option<DocContextSource>, Vec<DocContextSource>) {
        let build_source = |tab: &TabState| -> Option<DocContextSource> {
            let doc = tab.doc.as_ref()?;
            let pages = doc
                .text_pages
                .iter()
                .map(|p| p.as_ref().map(|pt| pt.text.clone()))
                .collect();
            Some(DocContextSource {
                file_name: doc.file_name(),
                current_page: tab.page_index,
                pages,
                outline: doc.outline.clone(),
                selection: tab.selected_text(),
            })
        };
        let active = build_source(self.current_tab());
        let all: Vec<DocContextSource> = self.tabs.iter().filter_map(build_source).collect();
        (active, all)
    }

    fn send_ai_request(
        &mut self,
        scope: ContextScope,
        task_kind: AiTaskKind,
        display_label: String,
        question: String,
        force_new_context: bool,
        cx: &mut Context<Self>,
    ) {
        match &self.ai_model_status {
            AiModelStatus::Loaded { .. } => {}
            AiModelStatus::Loading(_) => {
                self.ai_error = Some("Model is still loading…".into());
                cx.notify();
                return;
            }
            AiModelStatus::Unloaded => {
                if !self.ai_model_spec.trim().is_empty() {
                    self.ai_error = Some("Click Load to load the selected model first.".into());
                } else {
                    self.ai_error =
                        Some("Load a GGUF model first (Browse or pick from HF cache).".into());
                }
                cx.notify();
                return;
            }
        }

        if self.ai_generating {
            self.ai_worker.stop_generation();
        }

        // Ensure text extraction is running for all tabs if querying AllDocs.
        if scope == ContextScope::AllDocs {
            for tab in &mut self.tabs {
                tab.ensure_text_extraction_requested();
            }
        } else {
            self.current_tab_mut().ensure_text_extraction_requested();
        }

        let needs_context = force_new_context || !self.current_tab().ai_chat_has_context;
        let sections = if needs_context {
            let (active_doc, all_docs) = self.collect_doc_sources();
            match build_scope_sections(scope, active_doc.as_ref(), &all_docs) {
                Ok(secs) => Some(secs),
                Err(err) => {
                    self.ai_error = Some(err);
                    cx.notify();
                    return;
                }
            }
        } else {
            None
        };

        let turn_id = self.ai_next_turn_id;
        self.ai_next_turn_id += 1;
        self.ai_active_turn_id = turn_id;
        self.ai_active_tab_id = self.current_tab().id;
        self.ai_generating = true;
        self.ai_error = None;

        let now = now_unix_secs();
        {
            let tab = self.current_tab_mut();
            if force_new_context {
                tab.ai_context_used = 0;
                tab.ai_session_context = 0;
            }
            tab.ai_scope = scope;
            tab.ai_chat_has_context = true;
            tab.ai_messages.push(StoredAiMessage {
                is_user: true,
                label: display_label,
                thinking: String::new(),
                answer: String::new(),
                status: String::new(),
                show_thinking: false,
                created_at_unix: now,
            });
            tab.ai_messages.push(StoredAiMessage {
                is_user: false,
                label: "biv".into(),
                thinking: String::new(),
                answer: String::new(),
                status: "Preparing context…".into(),
                show_thinking: false,
                created_at_unix: now,
            });
        }
        self.save_current_tab_record();

        self.ai_worker.run_turn(TurnRequest {
            turn_id,
            task_kind,
            question,
            sections,
            thinking: self.ai_thinking,
        });
        cx.notify();
    }

    fn ai_summarize(&mut self, cx: &mut Context<Self>) {
        self.ai_panel_open = true;
        let tab_scope = self.current_tab().ai_scope;
        let scope = if tab_scope == ContextScope::Selection
            && self.current_tab().selected_text().is_none()
        {
            ContextScope::CurrentDoc
        } else {
            tab_scope
        };
        let label = format!("Summarize ({})", scope.label());
        let prompt = match scope {
            ContextScope::AllDocs => {
                "Provide a structured summary of each open document, highlight key themes, and note any relationships or contrasts between them. Cite [Page N] where helpful."
            }
            ContextScope::CurrentPage => {
                "Summarize the key points of this page clearly and concisely."
            }
            ContextScope::Selection => "Summarize this selected excerpt concisely.",
            ContextScope::CurrentDoc => {
                "Provide a clear, structured summary of this document with main takeaways and [Page N] citations."
            }
        };
        self.send_ai_request(scope, AiTaskKind::Summarize, label, prompt.into(), true, cx);
    }

    fn ai_explain_page(&mut self, cx: &mut Context<Self>) {
        self.ai_panel_open = true;
        let page_num = self.current_tab().page_index + 1;
        let label = format!("Explain Page {page_num}");
        let prompt = "Explain the content of this page in clear, plain language. Break down technical terms, formulas, or complex arguments step by step.";
        self.send_ai_request(
            ContextScope::CurrentPage,
            AiTaskKind::ExplainOrAsk,
            label,
            prompt.into(),
            true,
            cx,
        );
    }

    fn ai_explain_selection(&mut self, cx: &mut Context<Self>) {
        self.ai_panel_open = true;
        let prompt = "Explain this selected passage clearly in plain language, clarifying any technical concepts or implications.";
        self.send_ai_request(
            ContextScope::Selection,
            AiTaskKind::ExplainOrAsk,
            "Explain Selection".into(),
            prompt.into(),
            true,
            cx,
        );
    }

    fn ai_submit_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let q = self.ai_prompt_input.read(cx).value().trim().to_string();
        if q.is_empty() {
            return;
        }
        self.ai_prompt_input.update(cx, |input, cx| {
            input.set_value("", window, cx);
        });
        let scope = self.current_tab().ai_scope;
        let kind = if q.to_ascii_lowercase().contains("summar") {
            AiTaskKind::Summarize
        } else {
            AiTaskKind::ExplainOrAsk
        };
        self.send_ai_request(scope, kind, q.clone(), q, false, cx);
    }

    fn ai_target_tab_idx(&self) -> Option<usize> {
        self.tabs
            .iter()
            .position(|t| t.id == self.ai_active_tab_id)
    }

    fn handle_ai_event(&mut self, event: AiEvent, window: &mut Window, cx: &mut Context<Self>) {
        match event {
            AiEvent::ModelLoading { label } => {
                self.ai_model_status = AiModelStatus::Loading(label);
                self.ai_error = None;
                cx.notify();
            }
            AiEvent::ModelLoaded {
                name,
                backend,
                max_context,
                has_mtp,
                load_secs,
            } => {
                self.ai_model_status = AiModelStatus::Loaded {
                    name: name.clone(),
                    backend,
                    max_context,
                    has_mtp,
                };
                self.ai_error = None;
                window.push_notification(
                    Notification::success(format!(
                        "Loaded {name} in {load_secs:.1}s (adaptive max {} ctx)",
                        format_k_tokens(max_context)
                    ))
                    .title("AI Model Ready"),
                    cx,
                );
                cx.notify();
            }
            AiEvent::ModelLoadFailed { error } => {
                self.ai_model_status = AiModelStatus::Unloaded;
                self.ai_error = Some(error);
                cx.notify();
            }
            AiEvent::ModelUnloaded => {
                self.ai_model_status = AiModelStatus::Unloaded;
                self.ai_generating = false;
                for tab in &mut self.tabs {
                    tab.ai_chat_has_context = false;
                    tab.ai_context_used = 0;
                    tab.ai_session_context = 0;
                }
                cx.notify();
            }
            AiEvent::Progress { turn_id, status } => {
                if turn_id == self.ai_active_turn_id
                    && let Some(idx) = self.ai_target_tab_idx()
                    && let Some(msg) = self.tabs[idx].ai_messages.last_mut()
                {
                    msg.status = status;
                    cx.notify();
                }
            }
            AiEvent::PromptDone { turn_id } => {
                if turn_id == self.ai_active_turn_id
                    && let Some(idx) = self.ai_target_tab_idx()
                    && let Some(msg) = self.tabs[idx].ai_messages.last_mut()
                {
                    msg.status = "Generating…".into();
                    cx.notify();
                }
            }
            AiEvent::ThinkingDelta { turn_id, text } => {
                if turn_id == self.ai_active_turn_id
                    && let Some(idx) = self.ai_target_tab_idx()
                    && let Some(msg) = self.tabs[idx].ai_messages.last_mut()
                {
                    msg.thinking.push_str(&text);
                    msg.status = "Thinking…".into();
                    cx.notify();
                }
            }
            AiEvent::ThinkingDone { turn_id } => {
                if turn_id == self.ai_active_turn_id
                    && let Some(idx) = self.ai_target_tab_idx()
                    && let Some(msg) = self.tabs[idx].ai_messages.last_mut()
                {
                    msg.status = "Answering…".into();
                    cx.notify();
                }
            }
            AiEvent::AnswerDelta { turn_id, text } => {
                if turn_id == self.ai_active_turn_id
                    && let Some(idx) = self.ai_target_tab_idx()
                    && let Some(msg) = self.tabs[idx].ai_messages.last_mut()
                {
                    msg.answer.push_str(&text);
                    cx.notify();
                }
            }
            AiEvent::TurnFinished {
                turn_id,
                stats_summary,
                n_past,
                session_context,
            } => {
                if turn_id == self.ai_active_turn_id {
                    self.ai_generating = false;
                    if let Some(idx) = self.ai_target_tab_idx() {
                        self.tabs[idx].ai_context_used = n_past;
                        self.tabs[idx].ai_session_context = session_context;
                        if let Some(msg) = self.tabs[idx].ai_messages.last_mut() {
                            msg.status = stats_summary;
                        }
                        self.save_tab_record(idx);
                    }
                    cx.notify();
                }
            }
            AiEvent::TurnFailed { turn_id, error } => {
                if turn_id == self.ai_active_turn_id {
                    self.ai_generating = false;
                    self.ai_error = Some(error.clone());
                    if let Some(idx) = self.ai_target_tab_idx() {
                        if let Some(msg) = self.tabs[idx].ai_messages.last_mut()
                            && msg.answer.is_empty()
                        {
                            msg.status = error;
                        }
                        self.save_tab_record(idx);
                    }
                    cx.notify();
                }
            }
        }
    }

    fn update_window_title(&self, window: &mut Window) {
        let tab = self.current_tab();
        if let Some(doc) = &tab.doc {
            window.set_window_title(&format!("{} — GlyphStone", doc.file_name()));
        } else {
            window.set_window_title("GlyphStone");
        }
    }

    fn available_viewport(&self, window: &Window, cx: &App) -> (f32, f32) {
        let vp = window.viewport_size();
        let split_sizes = self.workspace_split.read(cx).sizes();
        let sidebar_w = if self.sidebar_open && !self.presentation_mode {
            split_sizes
                .first()
                .copied()
                .map(f32::from)
                .filter(|&w| w > 32.0)
                .unwrap_or(SIDEBAR_WIDTH)
        } else {
            0.0
        };
        let ai_w = if self.ai_panel_open && !self.presentation_mode {
            split_sizes
                .get(2)
                .copied()
                .map(f32::from)
                .filter(|&w| w > 32.0)
                .unwrap_or(AI_PANEL_WIDTH)
        } else {
            0.0
        };
        let chrome_h = if self.presentation_mode {
            0.0
        } else {
            f32::from(TITLE_BAR_HEIGHT)
                + TOOLBAR_HEIGHT
                + STATUS_BAR_HEIGHT
                + if self.find_bar_open {
                    FIND_BAR_HEIGHT
                } else {
                    0.0
                }
        };
        let w = (f32::from(vp.width) - sidebar_w - ai_w - VIEWPORT_PADDING).max(64.0);
        let h = (f32::from(vp.height) - chrome_h - VIEWPORT_PADDING).max(64.0);
        (w, h)
    }

    fn start_page_jump(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.current_tab().doc.is_none() {
            return;
        }
        let current = (self.current_tab().page_index + 1).to_string();
        self.page_jump_editing = true;
        self.page_jump_input.update(cx, |input, cx| {
            input.set_value(current, window, cx);
            input.focus(window, cx);
        });
        cx.notify();
    }

    fn jump_to_page(
        &mut self,
        target_index: usize,
        record_history: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (avail_w, avail_h) = self.available_viewport(window, cx);
        let layout = self.layout_mode;
        self.page_jump_editing = false;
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

        self.save_current_tab_record();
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
        let (avail_w, avail_h) = self.available_viewport(window, cx);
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
        self.save_current_tab_record();
        self.persist_session();
        cx.notify();
    }

    fn zoom_in(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (avail_w, avail_h) = self.available_viewport(window, cx);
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
        let (avail_w, avail_h) = self.available_viewport(window, cx);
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
        self.save_current_tab_record();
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
        self.save_current_tab_record();
        self.persist_session();
        cx.notify();
    }

    fn set_reading_theme(
        &mut self,
        theme: ReadingTheme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.theme = theme;
        apply_reading_theme_to_ui(theme, Some(window), cx);
        for tab in &mut self.tabs {
            tab.last_requested_keys.clear();
        }
        self.persist_session();
        cx.notify();
    }

    fn cycle_theme(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_reading_theme(self.theme.next(), window, cx);
    }

    fn toggle_night_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let next = if self.theme == ReadingTheme::Night {
            ReadingTheme::Light
        } else {
            ReadingTheme::Night
        };
        self.set_reading_theme(next, window, cx);
    }

    fn toggle_preserve_images(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.preserve_images_in_dark = !self.preserve_images_in_dark;
        for tab in &mut self.tabs {
            tab.last_requested_keys.clear();
        }
        self.persist_session();
        window.push_notification(
            Notification::info(if self.preserve_images_in_dark {
                "Images stay original in Dark / Night mode"
            } else {
                "Images invert with page in Dark / Night mode"
            }),
            cx,
        );
        cx.notify();
    }

    fn set_layout_mode(
        &mut self,
        layout: LayoutMode,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.layout_mode = layout;
        let page = self.current_tab().page_index;
        for tab in &mut self.tabs {
            tab.last_requested_keys.clear();
        }
        self.jump_to_page(page, false, window, cx);
    }

    fn cycle_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_layout_mode(self.layout_mode.next(), window, cx);
    }

    fn toggle_sidebar(&mut self, cx: &mut Context<Self>) {
        self.sidebar_open = !self.sidebar_open;
        if self.sidebar_open && self.sidebar_tab == SidebarTab::Thumbnails {
            self.current_tab_mut().ensure_thumbnails_requested();
        }
        cx.notify();
    }

    fn select_sidebar_tab(
        &mut self,
        tab: SidebarTab,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.sidebar_tab = tab;
        self.sidebar_open = true;
        if tab == SidebarTab::Thumbnails {
            self.current_tab_mut().ensure_thumbnails_requested();
        } else if tab == SidebarTab::Search {
            self.find_bar_open = true;
            self.current_tab_mut().ensure_text_extraction_requested();
            self.search_input.update(cx, |input, cx| input.focus(window, cx));
        }
        cx.notify();
    }

    fn toggle_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.find_bar_open = !self.find_bar_open;
        if self.find_bar_open {
            self.page_jump_editing = false;
            self.sync_search_input_from_tab(window, cx);
            let q = self.current_tab().search_query.clone();
            let cs = self.current_tab().search_case_sensitive;
            let tab = self.current_tab_mut();
            tab.ensure_text_extraction_requested();
            tab.recompute_search(&q, cs);
            self.search_input.update(cx, |input, cx| input.focus(window, cx));
        } else {
            window.focus(&self.focus_handle, cx);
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
            window.close_all_dialogs(cx);
            self.find_bar_open = false;
            self.page_jump_editing = false;
            window.focus(&self.focus_handle, cx);
        }
        window.toggle_fullscreen();
        cx.notify();
    }

    fn copy_selection(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = self.current_tab().selected_text() {
            let count = text.chars().count();
            cx.write_to_clipboard(ClipboardItem::new_string(text));
            window.push_notification(
                Notification::success(format!("Copied {count} characters to clipboard")),
                cx,
            );
            cx.notify();
        }
    }

    fn copy_page_text(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let tab = self.current_tab();
        let Some(doc) = &tab.doc else {
            return;
        };
        if let Some(Some(pt)) = doc.text_pages.get(tab.page_index)
            && !pt.text.is_empty()
        {
            let count = pt.text.chars().count();
            cx.write_to_clipboard(ClipboardItem::new_string(pt.text.clone()));
            window.push_notification(
                Notification::success(format!(
                    "Copied page {} text ({count} characters)",
                    tab.page_index + 1
                )),
                cx,
            );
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
        self.page_jump_editing = false;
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
                    window.push_notification(Notification::info(format!("Opened {uri}")), cx);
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
        let (avail_w, avail_h) = self.available_viewport(window, cx);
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
                let (avail_w, avail_h) = self.available_viewport(window, cx);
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
        if event.keystroke.key.as_str() != "escape" {
            return;
        }
        if self.page_jump_editing {
            self.page_jump_editing = false;
            window.focus(&self.focus_handle, cx);
            cx.notify();
            return;
        }
        if self.find_bar_open {
            self.find_bar_open = false;
            window.focus(&self.focus_handle, cx);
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
        if window.has_focused_input(cx) {
            window.focus(&self.focus_handle, cx);
        }
    }

    fn open_info_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let tab = self.current_tab();
        let Some(doc) = &tab.doc else {
            return;
        };
        let meta = doc.metadata.clone();
        let hash = doc.blake2b256.clone();
        let record_path = record_file_path(&hash)
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "—".into());
        let progress_summary = tab
            .record
            .as_ref()
            .map(|r| {
                format!(
                    "{} / {} pages ({:.0}%) · furthest p. {} · opened {}×",
                    r.pages_visited.len(),
                    doc.page_count(),
                    r.progress_percent(),
                    r.max_page_reached + 1,
                    r.open_count
                )
            })
            .unwrap_or_else(|| "—".into());
        let stored_counts = tab
            .record
            .as_ref()
            .map(|r| {
                format!(
                    "{} notes · {} bookmarks · {} AI messages",
                    r.notes.len(),
                    r.bookmarks.len(),
                    r.ai_messages.len()
                )
            })
            .unwrap_or_else(|| "—".into());
        let cur_size = doc
            .raw_page_size(tab.page_index)
            .map(|(w, h)| format!("{w:.0} × {h:.0} pt ({:.1} × {:.1} in)", w / 72.0, h / 72.0))
            .unwrap_or_else(|| "—".into());
        let rows: Vec<(&'static str, String)> = vec![
            ("File", doc.path.display().to_string()),
            ("BLAKE2b-256", hash.clone()),
            ("Reading Progress", progress_summary),
            ("Saved Data", stored_counts),
            ("Record File", record_path),
            ("Title", meta.title.unwrap_or_else(|| "—".into())),
            ("Author", meta.author.unwrap_or_else(|| "—".into())),
            ("Subject", meta.subject.unwrap_or_else(|| "—".into())),
            ("Keywords", meta.keywords.unwrap_or_else(|| "—".into())),
            ("Creator", meta.creator.unwrap_or_else(|| "—".into())),
            ("Producer", meta.producer.unwrap_or_else(|| "—".into())),
            ("PDF Version", meta.pdf_version),
            ("Pages", meta.page_count.to_string()),
            ("Current Page Size", cur_size),
            ("File Size", format_file_size(meta.file_size_bytes)),
            (
                "Text Indexed",
                format!("{} / {} pages", doc.text_indexed_count, doc.page_count()),
            ),
        ];

        window.open_dialog(cx, move |dialog, _, _| {
            let hash_for_copy = hash.clone();
            let list = DescriptionList::horizontal()
                .columns(1)
                .label_width(px(140.0))
                .small()
                .children(
                    rows.iter()
                        .map(|(label, val)| DescriptionItem::new(*label).value(val.clone())),
                );

            dialog
                .title("Document Information")
                .width(px(620.0))
                .child(list)
                .footer(
                    DialogFooter::new()
                        .child(
                            Button::new("info-copy-hash")
                                .outline()
                                .icon(IconName::Copy)
                                .label("Copy BLAKE2b-256")
                                .on_click(move |_, window, cx| {
                                    cx.write_to_clipboard(ClipboardItem::new_string(
                                        hash_for_copy.clone(),
                                    ));
                                    window.push_notification(
                                        Notification::success("Copied BLAKE2b-256 hash"),
                                        cx,
                                    );
                                }),
                        )
                        .child(
                            Button::new("info-close")
                                .primary()
                                .label("Done")
                                .on_click(|_, window, cx| {
                                    window.close_dialog(cx);
                                }),
                        ),
                )
        });
    }

    fn open_password_dialog(
        &mut self,
        tab_idx: usize,
        path: PathBuf,
        wrong_password: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let pw_input = cx.new(|cx| {
            InputState::new(window, cx)
                .masked(true)
                .placeholder("Enter document password…")
        });
        let app_weak = cx.entity().downgrade();
        let path_for_enter = path.clone();
        cx.subscribe_in(
            &pw_input,
            window,
            move |_this, state, event: &InputEvent, window, cx| {
                if let InputEvent::PressEnter { .. } = event {
                    let pw = state.read(cx).value().to_string();
                    window.close_dialog(cx);
                    if let Some(app) = app_weak.upgrade() {
                        app.update(cx, |this, cx| {
                            this.open_path_in_tab(
                                tab_idx,
                                path_for_enter.clone(),
                                Some(pw),
                                false,
                                None,
                                window,
                                cx,
                            );
                        });
                    }
                }
            },
        )
        .detach();

        let app_weak = cx.entity().downgrade();
        let initial_focus = Cell::new(true);
        window.open_dialog(cx, move |dialog, window, cx| {
            if initial_focus.replace(false) {
                pw_input.focus_handle(cx).focus(window, cx);
            }
            let pw_for_ok = pw_input.clone();
            let app_for_ok = app_weak.clone();
            let path_for_ok = path.clone();
            let submit = Rc::new(move |window: &mut Window, cx: &mut App| {
                let pw = pw_for_ok.read(cx).value().to_string();
                window.close_dialog(cx);
                if let Some(app) = app_for_ok.upgrade() {
                    app.update(cx, |this, cx| {
                        this.open_path_in_tab(
                            tab_idx,
                            path_for_ok.clone(),
                            Some(pw),
                            false,
                            None,
                            window,
                            cx,
                        );
                    });
                }
            });
            let submit_btn = submit.clone();

            dialog
                .title("Password Required")
                .width(px(420.0))
                .child(
                    v_flex()
                        .gap_3()
                        .child(
                            div()
                                .text_sm()
                                .text_color(cx.theme().muted_foreground)
                                .child(format!("Enter password to unlock \"{file_name}\"")),
                        )
                        .when(wrong_password, |this| {
                            this.child(
                                Alert::error(
                                    "pw-wrong",
                                    "Incorrect password. Please try again.",
                                )
                                .small(),
                            )
                        })
                        .child(Input::new(&pw_input).mask_toggle()),
                )
                .footer(
                    DialogFooter::new()
                        .child(
                            Button::new("pw-cancel")
                                .label("Cancel")
                                .on_click(|_, window, cx| window.close_dialog(cx)),
                        )
                        .child(
                            Button::new("pw-unlock")
                                .primary()
                                .label("Unlock")
                                .on_click(move |_, window, cx| submit_btn(window, cx)),
                        ),
                )
        });
    }

    fn open_command_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let cmd_state = cx.new(|cx| CommandState::new(window, cx));
        let app_weak = cx.entity().downgrade();
        let has_doc = self.current_tab().doc.is_some();
        let has_selection = self.current_tab().selected_text().is_some();
        let initial_focus = Cell::new(true);

        window.open_dialog(cx, move |dialog, window, cx| {
            if initial_focus.replace(false) {
                cmd_state.update(cx, |s, cx| s.focus(window, cx));
            }
            let app_weak = app_weak.clone();
            let palette = Command::new(&cmd_state)
                .bordered(false)
                .highlight_matches(true)
                .placeholder("Type a command or search actions…")
                .group(
                    CommandGroup::new()
                        .label("File")
                        .item(
                            CommandItem::new()
                                .label("Open PDF…")
                                .icon(IconName::FolderOpen)
                                .action(Box::new(OpenFile)),
                        )
                        .item(
                            CommandItem::new()
                                .label("New Tab")
                                .icon(IconName::Plus)
                                .action(Box::new(NewTab)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Close Tab")
                                .icon(IconName::Close)
                                .action(Box::new(CloseTab)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Document Information")
                                .icon(IconName::Info)
                                .disabled(!has_doc)
                                .action(Box::new(ToggleInfo)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Export Current Page as PNG (2x)")
                                .icon(IconName::ExternalLink)
                                .disabled(!has_doc)
                                .action(Box::new(ExportPng)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Export Current Page as SVG")
                                .icon(IconName::FileText)
                                .disabled(!has_doc)
                                .action(Box::new(ExportSvg)),
                        ),
                )
                .group(
                    CommandGroup::new()
                        .label("View & Navigation")
                        .item(
                            CommandItem::new()
                                .label("Find in Document")
                                .icon(IconName::Search)
                                .disabled(!has_doc)
                                .action(Box::new(ToggleSearch)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Toggle Sidebar")
                                .icon(IconName::PanelLeft)
                                .action(Box::new(ToggleSidebar)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Notes & Bookmarks")
                                .icon(IconName::BookOpen)
                                .disabled(!has_doc)
                                .action(Box::new(ToggleNotes)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Bookmark Current Page")
                                .icon(IconName::Star)
                                .disabled(!has_doc)
                                .action(Box::new(ToggleBookmark)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Fit Page")
                                .icon(IconName::Maximize)
                                .disabled(!has_doc)
                                .action(Box::new(ZoomFitPage)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Fit Width")
                                .icon(IconName::Frame)
                                .disabled(!has_doc)
                                .action(Box::new(ZoomFitWidth)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Actual Size (100%)")
                                .icon(IconName::Search)
                                .disabled(!has_doc)
                                .action(Box::new(ZoomReset)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Cycle Layout (Single / Scroll / 2-Page)")
                                .icon(IconName::LayoutDashboard)
                                .action(Box::new(CycleLayout)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Cycle Theme (Light / Sepia / Dark / Night)")
                                .icon(IconName::Palette)
                                .action(Box::new(CycleTheme)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Toggle Night Mode (Black Background)")
                                .icon(IconName::Moon)
                                .action(Box::new(ToggleNightMode)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Keep Images Original in Dark / Night Mode")
                                .icon(IconName::Eye)
                                .action(Box::new(TogglePreserveImages)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Rotate Clockwise")
                                .icon(IconName::RotateCw)
                                .disabled(!has_doc)
                                .action(Box::new(RotateCw)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Toggle Auto-Reload")
                                .icon(IconName::RefreshCw)
                                .action(Box::new(ToggleAutoReload)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Toggle Raster / SVG Renderer")
                                .icon(IconName::Eye)
                                .disabled(!has_doc)
                                .action(Box::new(ToggleRenderMode)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Toggle Presentation Mode")
                                .icon(IconName::Play)
                                .disabled(!has_doc)
                                .action(Box::new(TogglePresentation)),
                        ),
                )
                .group(
                    CommandGroup::new()
                        .label("AI Assistant (biv)")
                        .item(
                            CommandItem::new()
                                .label("Toggle AI Assistant Panel")
                                .icon(IconName::Bot)
                                .action(Box::new(ToggleAiPanel)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Summarize Document")
                                .icon(IconName::BookOpen)
                                .disabled(!has_doc)
                                .action(Box::new(AiSummarize)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Explain Current Page")
                                .icon(IconName::FileText)
                                .disabled(!has_doc)
                                .action(Box::new(AiExplainPage)),
                        )
                        .item(
                            CommandItem::new()
                                .label("Explain Selected Text")
                                .icon(IconName::Copy)
                                .disabled(!has_selection)
                                .action(Box::new(AiExplainSelection)),
                        ),
                )
                .on_confirm(move |path: IndexPath, window, cx| {
                    window.close_dialog(cx);
                    if let Some(app) = app_weak.upgrade() {
                        app.update(cx, |this, cx| {
                            match (path.section, path.row) {
                                // File
                                (0, 0) => this.open_file_dialog(window, cx),
                                (0, 1) => this.new_tab(window, cx),
                                (0, 2) => {
                                    let idx = this.active_tab;
                                    this.close_tab(idx, window, cx);
                                }
                                (0, 3) => this.open_info_dialog(window, cx),
                                (0, 4) => this.export_current_page(ExportFormat::Png, window, cx),
                                (0, 5) => this.export_current_page(ExportFormat::Svg, window, cx),
                                // View & Navigation
                                (1, 0) => this.toggle_search(window, cx),
                                (1, 1) => this.toggle_sidebar(cx),
                                (1, 2) => this.toggle_notes_sidebar(window, cx),
                                (1, 3) => this.toggle_bookmark(window, cx),
                                (1, 4) => this.set_zoom_mode(ZoomMode::FitPage, window, cx),
                                (1, 5) => this.set_zoom_mode(ZoomMode::FitWidth, window, cx),
                                (1, 6) => this.set_zoom_mode(ZoomMode::Custom(1.0), window, cx),
                                (1, 7) => this.cycle_layout(window, cx),
                                (1, 8) => this.cycle_theme(window, cx),
                                (1, 9) => this.toggle_night_mode(window, cx),
                                (1, 10) => this.toggle_preserve_images(window, cx),
                                (1, 11) => this.rotate(true, cx),
                                (1, 12) => {
                                    this.auto_reload = !this.auto_reload;
                                    this.persist_session();
                                    cx.notify();
                                }
                                (1, 13) => {
                                    let tab = this.current_tab_mut();
                                    tab.render_mode = tab.render_mode.toggled();
                                    tab.last_requested_keys.clear();
                                    this.save_current_tab_record();
                                    cx.notify();
                                }
                                (1, 14) => this.toggle_presentation(window, cx),
                                // AI
                                (2, 0) => this.toggle_ai_panel(window, cx),
                                (2, 1) => this.ai_summarize(cx),
                                (2, 2) => this.ai_explain_page(cx),
                                (2, 3) => this.ai_explain_selection(cx),
                                _ => {}
                            }
                        });
                    }
                });

            dialog
                .width(px(540.0))
                .close_button(false)
                .p_0()
                .child(palette)
        });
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

        let desired_full = tab.desired_key_for_page(
            page_index,
            zoom,
            scale_factor,
            self.theme,
            self.preserve_images_in_dark,
            None,
        );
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

        let expected_preserve = self.preserve_images_in_dark && self.theme.is_inverted();
        let active_tile = tab.displayed_tile.as_ref().and_then(|(key, page)| {
            if key.page_index == page_index
                && key.rotation == rotation
                && key.theme == self.theme
                && key.preserve_images == expected_preserve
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
            ReadingTheme::Night => rgb(0x000000),
        };

        // Search highlight rects on this page
        let search_overlays: Vec<([f32; 4], bool)> = if !tab.search_query.is_empty() {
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
        let theme = cx.theme();
        let sidebar_bg = theme.sidebar;
        let border_color = theme.sidebar_border;
        let fg = theme.foreground;
        let muted_fg = theme.muted_foreground;
        let accent_bg = theme.sidebar_accent;
        let primary = theme.primary;
        let secondary_bg = theme.secondary;

        let active_tab_ix = match active_tab {
            SidebarTab::Contents => 0,
            SidebarTab::Thumbnails => 1,
            SidebarTab::Search => 2,
            SidebarTab::Notes => 3,
        };
        let notes_count = tab.record.as_ref().map_or(0, |r| r.notes.len());
        let notes_label = if notes_count > 0 {
            format!("Notes ({notes_count})")
        } else {
            "Notes".into()
        };

        v_flex()
            .size_full()
            .bg(sidebar_bg)
            // Sidebar segmented tab selector
            .child(
                div()
                    .w_full()
                    .p_2()
                    .border_b_1()
                    .border_color(border_color)
                    .child(
                        TabBar::new("sidebar-tabs")
                            .segmented()
                            .xsmall()
                            .selected_index(active_tab_ix)
                            .on_click(cx.listener(|this, &ix, window, cx| {
                                let target = match ix {
                                    0 => SidebarTab::Contents,
                                    1 => SidebarTab::Thumbnails,
                                    2 => SidebarTab::Search,
                                    _ => SidebarTab::Notes,
                                };
                                this.select_sidebar_tab(target, window, cx);
                            }))
                            .child(Tab::new().label("TOC"))
                            .child(Tab::new().label("Pages"))
                            .child(Tab::new().label("Search"))
                            .child(Tab::new().label(notes_label)),
                    ),
            )
            // Sidebar body with native-styled overlay scrollbar
            .child(
                div()
                    .id("sidebar-scroll")
                    .flex_1()
                    .min_h_0()
                    .p_2()
                    .overflow_y_scrollbar()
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
                                    .text_color(muted_fg)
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
                                v_flex()
                                    .gap_0p5()
                                    .children(rows.into_iter().map(|row| {
                                        let key_for_toggle = row.key.clone();
                                        let key_for_row = row.key.clone();
                                        let target_page = row.page_index;
                                        let has_children = row.has_children;
                                        let is_current = target_page == Some(current_page);
                                        h_flex()
                                            .id(("toc", row.id))
                                            .items_center()
                                            .gap_1()
                                            .pl(px(row.depth as f32 * 12.0 + 6.0))
                                            .pr_2()
                                            .py_1()
                                            .rounded_sm()
                                            .text_xs()
                                            .text_color(fg)
                                            .when(is_current, |d| d.bg(accent_bg))
                                            .when(target_page.is_some() || has_children, |d| {
                                                d.cursor_pointer()
                                                    .hover(move |s| s.bg(accent_bg))
                                                    .on_click(cx.listener(
                                                        move |this, _, win, cx| {
                                                            if let Some(p) = target_page {
                                                                this.jump_to_page(p, true, win, cx);
                                                            } else if has_children {
                                                                let set = &mut this
                                                                    .current_tab_mut()
                                                                    .collapsed_outlines;
                                                                if !set.remove(&key_for_row) {
                                                                    set.insert(key_for_row.clone());
                                                                }
                                                                this.save_current_tab_record();
                                                                cx.notify();
                                                            }
                                                        },
                                                    ))
                                            })
                                            .when(row.has_children, |d| {
                                                d.child(
                                                    div()
                                                        .id(("toc-exp", row.id))
                                                        .flex()
                                                        .items_center()
                                                        .justify_center()
                                                        .w(px(16.0))
                                                        .h(px(16.0))
                                                        .cursor_pointer()
                                                        .text_color(muted_fg)
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                cx.stop_propagation();
                                                                let set = &mut this
                                                                    .current_tab_mut()
                                                                    .collapsed_outlines;
                                                                if !set.remove(&key_for_toggle) {
                                                                    set.insert(
                                                                        key_for_toggle.clone(),
                                                                    );
                                                                }
                                                                this.save_current_tab_record();
                                                                cx.notify();
                                                            },
                                                        ))
                                                        .child(
                                                            Icon::new(if row.collapsed {
                                                                IconName::ChevronRight
                                                            } else {
                                                                IconName::ChevronDown
                                                            })
                                                            .xsmall(),
                                                        ),
                                                )
                                            })
                                            .child(
                                                div()
                                                    .flex_1()
                                                    .min_w_0()
                                                    .overflow_hidden()
                                                    .child(row.title),
                                            )
                                            .when_some(target_page, |d, p| {
                                                d.child(
                                                    div()
                                                        .flex_none()
                                                        .text_color(muted_fg)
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
                                    .text_color(muted_fg)
                                    .child("Open a PDF to view thumbnails.")
                            } else {
                                v_flex().items_center().gap_3().children((0..count).map(|idx| {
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

                                    v_flex()
                                        .id(("thumb", idx))
                                        .items_center()
                                        .gap_1()
                                        .p_1()
                                        .rounded_md()
                                        .cursor_pointer()
                                        .border_2()
                                        .border_color(if is_cur { primary } else { border_color })
                                        .hover(move |s| s.border_color(primary))
                                        .on_click(cx.listener(move |this, _, win, cx| {
                                            this.jump_to_page(idx, true, win, cx);
                                        }))
                                        .child(
                                            div()
                                                .w(px(thumb_w))
                                                .h(px(thumb_h))
                                                .bg(rgb(0xffffff))
                                                .rounded_xs()
                                                .shadow_sm()
                                                .overflow_hidden()
                                                .when_some(thumb, |d, img| {
                                                    d.child(
                                                        gpui::img(gpui::ImageSource::Render(img))
                                                            .size_full(),
                                                    )
                                                }),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(if is_cur { primary } else { muted_fg })
                                                .child(format!("{}", idx + 1)),
                                        )
                                }))
                            }
                        }
                        SidebarTab::Search => {
                            if tab.search_query.trim().is_empty() {
                                div()
                                    .p_3()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .child("Press Cmd/Ctrl+F and type to search across all pages.")
                            } else if tab.search_matches.is_empty() {
                                div()
                                    .p_3()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .child("No matches found.")
                            } else {
                                v_flex().gap_1().children(
                                    tab.search_matches.iter().enumerate().take(200).map(
                                        |(m_idx, m)| {
                                            let is_cur = m_idx == tab.active_match;
                                            let page = m.page_index;
                                            v_flex()
                                                .id(("sres", m_idx))
                                                .gap_1()
                                                .p_2()
                                                .rounded_md()
                                                .cursor_pointer()
                                                .bg(if is_cur { accent_bg } else { secondary_bg })
                                                .hover(move |s| s.bg(accent_bg))
                                                .on_click(cx.listener(move |this, _, win, cx| {
                                                    this.current_tab_mut().active_match = m_idx;
                                                    this.jump_to_page(page, true, win, cx);
                                                }))
                                                .child(
                                                    Tag::secondary()
                                                        .xsmall()
                                                        .child(format!("Page {}", page + 1)),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(fg)
                                                        .child(m.snippet.clone()),
                                                )
                                        },
                                    ),
                                )
                            }
                        }
                        SidebarTab::Notes => {
                            let has_doc = tab.doc.is_some();
                            let has_selection = tab.selected_text().is_some();
                            let is_bookmarked = tab
                                .record
                                .as_ref()
                                .is_some_and(|r| r.is_bookmarked(current_page));
                            let bookmarks = tab
                                .record
                                .as_ref()
                                .map(|r| r.bookmarks.clone())
                                .unwrap_or_default();
                            let notes = tab
                                .record
                                .as_ref()
                                .map(|r| r.notes.clone())
                                .unwrap_or_default();
                            let note_has_text = !self.note_input.read(cx).value().trim().is_empty();
                            let editing_id = self.editing_note_id;
                            let quote_draft = self.note_quote_draft.clone();

                            if !has_doc {
                                div()
                                    .p_3()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .child("Open a PDF to add notes and bookmarks.")
                            } else {
                                v_flex()
                                    .gap_3()
                                    // Bookmarks section
                                    .child(
                                        v_flex()
                                            .gap_1p5()
                                            .p_2()
                                            .rounded_md()
                                            .bg(secondary_bg)
                                            .border_1()
                                            .border_color(border_color)
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_medium()
                                                            .text_color(muted_fg)
                                                            .child(format!(
                                                                "Bookmarks ({})",
                                                                bookmarks.len()
                                                            )),
                                                    )
                                                    .child(
                                                        Button::new("sb-bm-toggle")
                                                            .xsmall()
                                                            .ghost()
                                                            .icon(if is_bookmarked {
                                                                IconName::StarFill
                                                            } else {
                                                                IconName::Star
                                                            })
                                                            .label(if is_bookmarked {
                                                                "Bookmarked"
                                                            } else {
                                                                "Bookmark Page"
                                                            })
                                                            .on_click(cx.listener(
                                                                |this, _, win, cx| {
                                                                    this.toggle_bookmark(win, cx);
                                                                },
                                                            )),
                                                    ),
                                            )
                                            .when(!bookmarks.is_empty(), |box_div| {
                                                box_div.child(
                                                    h_flex().flex_wrap().gap_1().children(
                                                        bookmarks.into_iter().map(|bm| {
                                                            let p = bm.page_index;
                                                            let is_cur = p == current_page;
                                                            Button::new(("bm-jump", p))
                                                                .xsmall()
                                                                .compact()
                                                                .outline()
                                                                .selected(is_cur)
                                                                .label(format!("p. {}", p + 1))
                                                                .on_click(cx.listener(
                                                                    move |this, _, win, cx| {
                                                                        this.jump_to_page(
                                                                            p, true, win, cx,
                                                                        );
                                                                    },
                                                                ))
                                                        }),
                                                    ),
                                                )
                                            }),
                                    )
                                    // Note composer
                                    .child(
                                        v_flex()
                                            .gap_1p5()
                                            .p_2()
                                            .rounded_md()
                                            .bg(secondary_bg)
                                            .border_1()
                                            .border_color(border_color)
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_medium()
                                                            .text_color(fg)
                                                            .child(if editing_id.is_some() {
                                                                "Edit Note"
                                                            } else {
                                                                "Add Note"
                                                            }),
                                                    )
                                                    .when(editing_id.is_none(), |h| {
                                                        h.child(
                                                            ButtonGroup::new("note-scope-grp")
                                                                .xsmall()
                                                                .compact()
                                                                .outline()
                                                                .child(
                                                                    Button::new("note-pin-page")
                                                                        .label(format!(
                                                                            "Page {}",
                                                                            current_page + 1
                                                                        ))
                                                                        .selected(
                                                                            self.note_pin_to_page,
                                                                        )
                                                                        .on_click(cx.listener(
                                                                            |this, _, _, cx| {
                                                                                this.note_pin_to_page = true;
                                                                                cx.notify();
                                                                            },
                                                                        )),
                                                                )
                                                                .child(
                                                                    Button::new("note-pin-doc")
                                                                        .label("Doc")
                                                                        .selected(
                                                                            !self.note_pin_to_page,
                                                                        )
                                                                        .on_click(cx.listener(
                                                                            |this, _, _, cx| {
                                                                                this.note_pin_to_page = false;
                                                                                cx.notify();
                                                                            },
                                                                        )),
                                                                ),
                                                        )
                                                    }),
                                            )
                                            .when_some(quote_draft, |box_div, q| {
                                                box_div.child(
                                                    h_flex()
                                                        .items_start()
                                                        .gap_1()
                                                        .p_1p5()
                                                        .rounded_sm()
                                                        .border_l_2()
                                                        .border_color(primary)
                                                        .bg(accent_bg)
                                                        .child(
                                                            div()
                                                                .flex_1()
                                                                .min_w_0()
                                                                .text_xs()
                                                                .text_color(muted_fg)
                                                                .child(q),
                                                        )
                                                        .child(
                                                            Button::new("note-clear-quote")
                                                                .xsmall()
                                                                .ghost()
                                                                .icon(IconName::Close)
                                                                .on_click(cx.listener(
                                                                    |this, _, _, cx| {
                                                                        this.note_quote_draft =
                                                                            None;
                                                                        cx.notify();
                                                                    },
                                                                )),
                                                        ),
                                                )
                                            })
                                            .child(Textarea::new(&self.note_input).xsmall())
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .gap_1()
                                                    .child(
                                                        Button::new("note-quote-sel")
                                                            .xsmall()
                                                            .ghost()
                                                            .label("Quote Sel")
                                                            .disabled(
                                                                !has_selection
                                                                    || editing_id.is_some(),
                                                            )
                                                            .tooltip(
                                                                "Attach selected PDF text as quote",
                                                            )
                                                            .on_click(cx.listener(
                                                                |this, _, win, cx| {
                                                                    this.quote_selection_for_note(
                                                                        win, cx,
                                                                    );
                                                                },
                                                            )),
                                                    )
                                                    .child(
                                                        h_flex()
                                                            .items_center()
                                                            .gap_1()
                                                            .when(editing_id.is_some(), |h| {
                                                                h.child(
                                                                    Button::new("note-cancel")
                                                                        .xsmall()
                                                                        .ghost()
                                                                        .label("Cancel")
                                                                        .on_click(cx.listener(
                                                                            |this, _, win, cx| {
                                                                                this.cancel_edit_note(
                                                                                    win, cx,
                                                                                );
                                                                            },
                                                                        )),
                                                                )
                                                            })
                                                            .child(
                                                                Button::new("note-save")
                                                                    .xsmall()
                                                                    .primary()
                                                                    .label(if editing_id.is_some() {
                                                                        "Update"
                                                                    } else {
                                                                        "Save"
                                                                    })
                                                                    .disabled(!note_has_text)
                                                                    .on_click(cx.listener(
                                                                        |this, _, win, cx| {
                                                                            this.submit_note(
                                                                                win, cx,
                                                                            );
                                                                        },
                                                                    )),
                                                            ),
                                                    ),
                                            ),
                                    )
                                    // Saved notes list
                                    .when(notes.is_empty(), |box_div| {
                                        box_div.child(
                                            div()
                                                .px_2()
                                                .text_xs()
                                                .text_color(muted_fg)
                                                .child(
                                                    "No notes saved for this PDF yet. Notes are stored automatically by BLAKE2b-256 hash.",
                                                ),
                                        )
                                    })
                                    .children(notes.into_iter().map(|note| {
                                        let note_id = note.id;
                                        let note_body_for_edit = note.body.clone();
                                        let note_page = note.page_index;
                                        let is_editing = editing_id == Some(note_id);
                                        v_flex()
                                            .id(("pdf-note", note_id))
                                            .gap_1p5()
                                            .p_2()
                                            .rounded_md()
                                            .bg(secondary_bg)
                                            .border_1()
                                            .border_color(if is_editing {
                                                primary
                                            } else {
                                                border_color
                                            })
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .gap_1()
                                                    .child(if let Some(p) = note_page {
                                                        Button::new(("note-jump", note_id))
                                                            .xsmall()
                                                            .compact()
                                                            .outline()
                                                            .label(format!("Page {}", p + 1))
                                                            .tooltip("Jump to page")
                                                            .on_click(cx.listener(
                                                                move |this, _, win, cx| {
                                                                    this.jump_to_page(
                                                                        p, true, win, cx,
                                                                    );
                                                                },
                                                            ))
                                                            .into_any_element()
                                                    } else {
                                                        Tag::secondary()
                                                            .xsmall()
                                                            .child("Document")
                                                            .into_any_element()
                                                    })
                                                    .child(
                                                        h_flex()
                                                            .items_center()
                                                            .gap_0p5()
                                                            .child(
                                                                Button::new(("note-edit", note_id))
                                                                    .xsmall()
                                                                    .ghost()
                                                                    .label("Edit")
                                                                    .on_click(cx.listener(
                                                                        move |this, _, win, cx| {
                                                                            this.start_edit_note(
                                                                                note_id,
                                                                                note_body_for_edit
                                                                                    .clone(),
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        },
                                                                    )),
                                                            )
                                                            .child(
                                                                Button::new(("note-del", note_id))
                                                                    .xsmall()
                                                                    .ghost()
                                                                    .icon(IconName::Delete)
                                                                    .tooltip("Delete note")
                                                                    .on_click(cx.listener(
                                                                        move |this, _, win, cx| {
                                                                            this.delete_note(
                                                                                note_id, win, cx,
                                                                            );
                                                                        },
                                                                    )),
                                                            ),
                                                    ),
                                            )
                                            .when_some(note.quote, |card, q| {
                                                card.child(
                                                    div()
                                                        .p_1p5()
                                                        .rounded_sm()
                                                        .border_l_2()
                                                        .border_color(primary)
                                                        .bg(accent_bg)
                                                        .text_xs()
                                                        .text_color(muted_fg)
                                                        .child(q),
                                                )
                                            })
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(fg)
                                                    .child(note.body),
                                            )
                                    }))
                            }
                        }
                    }),
            )
    }

    fn render_ai_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tab = self.current_tab();
        let has_doc = tab.doc.is_some();
        let has_selection = tab.selected_text().is_some();
        let open_docs_count = self.tabs.iter().filter(|t| t.doc.is_some()).count();
        let is_loaded = matches!(self.ai_model_status, AiModelStatus::Loaded { .. });
        let is_loading_model = matches!(self.ai_model_status, AiModelStatus::Loading(_));
        let prompt_has_text = !self.ai_prompt_input.read(cx).value().trim().is_empty();
        let model_has_text = !self.ai_model_input.read(cx).value().trim().is_empty();
        let ai_scope = tab.ai_scope;
        let ai_context_used = tab.ai_context_used;
        let ai_session_context = tab.ai_session_context;
        let ai_is_streaming_this_tab = self.ai_generating && self.ai_active_tab_id == tab.id;

        let theme = cx.theme();
        let sidebar_bg = theme.sidebar;
        let border_color = theme.sidebar_border;
        let fg = theme.foreground;
        let muted_fg = theme.muted_foreground;
        let muted_bg = theme.muted;
        let secondary_bg = theme.secondary;
        let primary = theme.primary;
        let primary_fg = theme.primary_foreground;
        let success = theme.success;
        let warning = theme.warning;

        let status_line = match &self.ai_model_status {
            AiModelStatus::Unloaded => "No model loaded".to_string(),
            AiModelStatus::Loading(label) => format!("Loading {label}…"),
            AiModelStatus::Loaded {
                name,
                backend,
                max_context,
                has_mtp,
            } => {
                let mtp = if *has_mtp { " · MTP" } else { "" };
                if ai_session_context > 0 {
                    format!(
                        "{name} · {backend}{mtp} ({}/{} · max {})",
                        ai_context_used,
                        format_k_tokens(ai_session_context),
                        format_k_tokens(*max_context)
                    )
                } else {
                    format!(
                        "{name} · {backend}{mtp} (adaptive up to {} ctx)",
                        format_k_tokens(*max_context)
                    )
                }
            }
        };

        let discovered = self.ai_discovered_models.clone();
        let messages = tab.ai_messages.clone();
        let msg_count = messages.len();
        let ai_generating = self.ai_generating;
        let app_weak_for_models = cx.entity().downgrade();

        v_flex()
            .id("ai-panel")
            .size_full()
            .bg(sidebar_bg)
            // Header
            .child(
                h_flex()
                    .items_center()
                    .justify_between()
                    .px_3()
                    .py_2()
                    .border_b_1()
                    .border_color(border_color)
                    .child(
                        h_flex()
                            .items_center()
                            .gap_2()
                            .child(Icon::new(IconName::Bot).small().text_color(primary))
                            .child(
                                div()
                                    .text_sm()
                                    .font_medium()
                                    .text_color(fg)
                                    .child("AI (biv)"),
                            )
                            .when(is_loading_model || ai_generating, |d| {
                                d.child(Spinner::new().xsmall())
                            })
                            .when(!is_loading_model && !ai_generating, |d| {
                                d.child(div().w(px(8.0)).h(px(8.0)).rounded_full().bg(
                                    if is_loaded { success } else { muted_fg },
                                ))
                            }),
                    )
                    .child(
                        h_flex()
                            .items_center()
                            .gap_1()
                            .child(
                                Button::new("ai-think")
                                    .xsmall()
                                    .compact()
                                    .label("Think")
                                    .selected(self.ai_thinking)
                                    .tooltip("Toggle chain-of-thought reasoning")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.ai_thinking = !this.ai_thinking;
                                        this.persist_session();
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("ai-backend")
                                    .xsmall()
                                    .compact()
                                    .icon(IconName::Cpu)
                                    .label(if self.ai_use_cpu { "CPU" } else { "GPU" })
                                    .selected(!self.ai_use_cpu)
                                    .tooltip("Switch between Metal GPU and CPU inference")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.ai_use_cpu = !this.ai_use_cpu;
                                        this.persist_session();
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("ai-reset")
                                    .xsmall()
                                    .ghost()
                                    .icon(IconName::Delete)
                                    .tooltip("Clear conversation")
                                    .disabled(messages.is_empty() && !ai_generating)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.reset_ai_chat(cx);
                                    })),
                            )
                            .child(
                                Button::new("ai-close")
                                    .xsmall()
                                    .ghost()
                                    .icon(IconName::Close)
                                    .tooltip("Close AI panel")
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.toggle_ai_panel(win, cx);
                                    })),
                            ),
                    ),
            )
            // Model Bar
            .child(
                v_flex()
                    .gap_1p5()
                    .p_2()
                    .border_b_1()
                    .border_color(border_color)
                    .child(
                        div()
                            .text_xs()
                            .text_color(if is_loaded {
                                success
                            } else if is_loading_model {
                                warning
                            } else {
                                muted_fg
                            })
                            .overflow_hidden()
                            .child(status_line),
                    )
                    .child(
                        h_flex()
                            .items_center()
                            .gap_1()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .child(Input::new(&self.ai_model_input).xsmall().cleanable(true)),
                            )
                            .child(
                                Button::new("ai-load")
                                    .xsmall()
                                    .primary()
                                    .label(if is_loading_model { "…" } else { "Load" })
                                    .disabled(is_loading_model || !model_has_text)
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        let spec = this.ai_model_input.read(cx).value().to_string();
                                        this.load_ai_model(spec, win, cx);
                                    })),
                            )
                            .child(
                                Button::new("ai-browse")
                                    .xsmall()
                                    .outline()
                                    .icon(IconName::FolderOpen)
                                    .tooltip("Browse local GGUF model")
                                    .on_click(cx.listener(|this, _, win, cx| {
                                        this.browse_ai_model(win, cx);
                                    })),
                            )
                            .when(is_loaded, |d| {
                                d.child(
                                    Button::new("ai-unload")
                                        .xsmall()
                                        .ghost()
                                        .label("Eject")
                                        .tooltip("Unload model from memory")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.ai_worker.unload_model();
                                            cx.notify();
                                        })),
                                )
                            }),
                    )
                    .when(!discovered.is_empty(), |d| {
                        let count = discovered.len();
                        let models_for_menu = discovered.clone();
                        let app_weak = app_weak_for_models.clone();
                        d.child(
                            Button::new("ai-cached-models")
                                .xsmall()
                                .ghost()
                                .icon(IconName::HardDrive)
                                .label(format!("Cached HF Models ({count})"))
                                .dropdown_caret(true)
                                .dropdown_menu_with_anchor(Anchor::TopLeft, move |mut menu, _, _| {
                                    menu = menu.scrollable(true).max_h(px(240.0));
                                    for m in &models_for_menu {
                                        let path_str = m.path.display().to_string();
                                        let app_weak = app_weak.clone();
                                        menu = menu.item(
                                            PopupMenuItem::new(m.label.clone())
                                                .icon(IconName::HardDrive)
                                                .on_click(move |_, window, cx| {
                                                    if let Some(app) = app_weak.upgrade() {
                                                        app.update(cx, |this, cx| {
                                                            this.load_ai_model(
                                                                path_str.clone(),
                                                                window,
                                                                cx,
                                                            );
                                                        });
                                                    }
                                                }),
                                        );
                                    }
                                    menu
                                }),
                        )
                    }),
            )
            // Context Scope + Quick Action Buttons
            .child(
                v_flex()
                    .gap_1p5()
                    .p_2()
                    .border_b_1()
                    .border_color(border_color)
                    .child(
                        h_flex()
                            .items_center()
                            .gap_1p5()
                            .child(div().text_xs().text_color(muted_fg).child("Scope:"))
                            .child(
                                ButtonGroup::new("ai-scope-group")
                                    .xsmall()
                                    .compact()
                                    .outline()
                                    .child(
                                        Button::new("scope-sel")
                                            .label("Sel")
                                            .tooltip("Use selected PDF text")
                                            .disabled(!has_selection)
                                            .selected(ai_scope == ContextScope::Selection)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let t = this.current_tab_mut();
                                                t.ai_scope = ContextScope::Selection;
                                                t.ai_chat_has_context = false;
                                                this.save_current_tab_record();
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        Button::new("scope-page")
                                            .label("Page")
                                            .tooltip("Use current page")
                                            .disabled(!has_doc)
                                            .selected(ai_scope == ContextScope::CurrentPage)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let t = this.current_tab_mut();
                                                t.ai_scope = ContextScope::CurrentPage;
                                                t.ai_chat_has_context = false;
                                                this.save_current_tab_record();
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        Button::new("scope-doc")
                                            .label("Doc")
                                            .tooltip("Use current document")
                                            .disabled(!has_doc)
                                            .selected(ai_scope == ContextScope::CurrentDoc)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let t = this.current_tab_mut();
                                                t.ai_scope = ContextScope::CurrentDoc;
                                                t.ai_chat_has_context = false;
                                                this.save_current_tab_record();
                                                cx.notify();
                                            })),
                                    )
                                    .child(
                                        Button::new("scope-all")
                                            .label(if open_docs_count > 1 {
                                                format!("All ({open_docs_count})")
                                            } else {
                                                "All".into()
                                            })
                                            .tooltip("Use all open PDF documents")
                                            .disabled(open_docs_count == 0)
                                            .selected(ai_scope == ContextScope::AllDocs)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let t = this.current_tab_mut();
                                                t.ai_scope = ContextScope::AllDocs;
                                                t.ai_chat_has_context = false;
                                                this.save_current_tab_record();
                                                cx.notify();
                                            })),
                                    ),
                            ),
                    )
                    .child(
                        h_flex()
                            .items_center()
                            .gap_1()
                            .child(
                                Button::new("ai-act-sum")
                                    .xsmall()
                                    .outline()
                                    .icon(IconName::BookOpen)
                                    .label("Summarize")
                                    .disabled(!has_doc || !is_loaded)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.ai_summarize(cx);
                                    })),
                            )
                            .child(
                                Button::new("ai-act-exp")
                                    .xsmall()
                                    .outline()
                                    .icon(IconName::FileText)
                                    .label("Explain Page")
                                    .disabled(!has_doc || !is_loaded)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.ai_explain_page(cx);
                                    })),
                            )
                            .child(
                                Button::new("ai-act-sel")
                                    .xsmall()
                                    .outline()
                                    .label("Explain Sel")
                                    .disabled(!has_selection || !is_loaded)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.ai_explain_selection(cx);
                                    })),
                            ),
                    ),
            )
            // Optional AI Error Banner
            .when_some(self.ai_error.clone(), |panel, err| {
                panel.child(
                    div().p_2().child(
                        Alert::error("ai-error", err)
                            .small()
                            .on_close(cx.listener(|this, _, _, cx| {
                                this.ai_error = None;
                                cx.notify();
                            })),
                    ),
                )
            })
            // Conversation Stream with Markdown + Collapsible Reasoning + Overlay Scrollbar
            .child(
                div()
                    .id("ai-messages-scroll")
                    .flex_1()
                    .min_h_0()
                    .p_3()
                    .overflow_y_scrollbar()
                    .child(
                        v_flex()
                            .gap_3()
                            .when(messages.is_empty(), |d| {
                                d.child(
                                    div()
                                        .p_3()
                                        .rounded_md()
                                        .bg(secondary_bg)
                                        .border_1()
                                        .border_color(border_color)
                                        .text_xs()
                                        .text_color(muted_fg)
                                        .child(
                                            "Local inference powered by biv (Metal / CPU). Load a supported GGUF model (e.g. Qwen3.5, Qwen3.8, Qwen4, Flint, Inkling-2), then click Summarize, Explain Page, Explain Selection, or ask any question across your open PDF(s).",
                                        ),
                                )
                            })
                            .children(messages.into_iter().enumerate().map(|(idx, msg)| {
                                if msg.is_user {
                                    div()
                                        .p_2p5()
                                        .rounded_md()
                                        .bg(primary)
                                        .text_xs()
                                        .text_color(primary_fg)
                                        .child(msg.label)
                                } else {
                                    let has_thinking = !msg.thinking.is_empty();
                                    let is_streaming =
                                        ai_is_streaming_this_tab && idx + 1 == msg_count;
                                    let answer_for_copy = msg.answer.clone();
                                    v_flex()
                                        .p_2p5()
                                        .rounded_md()
                                        .bg(secondary_bg)
                                        .border_1()
                                        .border_color(border_color)
                                        .gap_2()
                                        .child(
                                            h_flex()
                                                .items_center()
                                                .justify_between()
                                                .gap_2()
                                                .text_xs()
                                                .text_color(muted_fg)
                                                .child(
                                                    h_flex()
                                                        .items_center()
                                                        .gap_1p5()
                                                        .when(is_streaming, |h| {
                                                            h.child(Spinner::new().xsmall())
                                                        })
                                                        .child(msg.status),
                                                )
                                                .when(!msg.answer.is_empty(), |hdr| {
                                                    hdr.child(
                                                        Button::new(("ai-copy", idx))
                                                            .xsmall()
                                                            .ghost()
                                                            .icon(IconName::Copy)
                                                            .tooltip("Copy response")
                                                            .on_click(cx.listener(
                                                                move |_this, _, win, cx| {
                                                                    cx.write_to_clipboard(
                                                                        ClipboardItem::new_string(
                                                                            answer_for_copy.clone(),
                                                                        ),
                                                                    );
                                                                    win.push_notification(
                                                                        Notification::success(
                                                                            "Copied AI response",
                                                                        ),
                                                                        cx,
                                                                    );
                                                                },
                                                            )),
                                                    )
                                                }),
                                        )
                                        .when(has_thinking, |body| {
                                            body.child(
                                                Collapsible::new()
                                                    .open(msg.show_thinking)
                                                    .motion_id(("ai-think-col", idx))
                                                    .child(
                                                        Button::new(("ai-think-tog", idx))
                                                            .xsmall()
                                                            .ghost()
                                                            .icon(if msg.show_thinking {
                                                                IconName::ChevronDown
                                                            } else {
                                                                IconName::ChevronRight
                                                            })
                                                            .label("Reasoning")
                                                            .on_click(cx.listener(
                                                                move |this, _, _, cx| {
                                                                    if let Some(m) = this
                                                                        .current_tab_mut()
                                                                        .ai_messages
                                                                        .get_mut(idx)
                                                                    {
                                                                        m.show_thinking =
                                                                            !m.show_thinking;
                                                                        this.save_current_tab_record();
                                                                        cx.notify();
                                                                    }
                                                                },
                                                            )),
                                                    )
                                                    .content(
                                                        div()
                                                            .mt_1()
                                                            .p_2()
                                                            .rounded_sm()
                                                            .bg(muted_bg)
                                                            .text_xs()
                                                            .text_color(muted_fg)
                                                            .child(msg.thinking),
                                                    ),
                                            )
                                        })
                                        .when(!msg.answer.is_empty(), |body| {
                                            body.child(
                                                div().text_xs().text_color(fg).child(
                                                    TextView::markdown(
                                                        ("ai-md", idx),
                                                        msg.answer,
                                                    )
                                                    .selectable(true)
                                                    .stream_fade(is_streaming),
                                                ),
                                            )
                                        })
                                }
                            })),
                    ),
            )
            // Bottom Auto-Growing Textarea Prompt Composer
            .child(
                h_flex()
                    .p_2()
                    .border_t_1()
                    .border_color(border_color)
                    .items_end()
                    .gap_1p5()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(Textarea::new(&self.ai_prompt_input).small()),
                    )
                    .when(ai_generating, |row| {
                        row.child(
                            Button::new("ai-stop")
                                .small()
                                .danger()
                                .icon(IconName::Square)
                                .label("Stop")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.ai_worker.stop_generation();
                                    cx.notify();
                                })),
                        )
                    })
                    .when(!ai_generating, |row| {
                        row.child(
                            Button::new("ai-send")
                                .small()
                                .primary()
                                .label("Ask")
                                .disabled(!is_loaded || !prompt_has_text)
                                .on_click(cx.listener(|this, _, win, cx| {
                                    this.ai_submit_prompt(win, cx);
                                })),
                        )
                    }),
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
        let (avail_w, avail_h) = self.available_viewport(window, cx);
        let layout = self.layout_mode;
        let theme = self.theme;
        let preserve_images = self.preserve_images_in_dark;
        let cover = self.two_page_cover;
        let scale_factor = window.scale_factor();

        self.current_tab_mut().sync_renders(
            window,
            avail_w,
            avail_h,
            layout,
            theme,
            preserve_images,
            cover,
        );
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
        let has_selection = tab.selected_text().is_some();

        let ui_theme = cx.theme();
        let tab_bar_bg = ui_theme.tokens.tab_bar;
        let toolbar_bg = ui_theme.tokens.tab_active;
        let border_color = ui_theme.border;
        let fg = ui_theme.foreground;
        let muted_fg = ui_theme.muted_foreground;
        let secondary_bg = ui_theme.secondary;
        let accent_bg = ui_theme.accent;
        let card_bg = ui_theme.background;

        let key_ctx = if window.has_focused_input(cx) || window.has_active_dialog(cx) {
            "TextInput"
        } else {
            "PdfViewer"
        };

        let match_counter = if tab.search_query.trim().is_empty() {
            String::new()
        } else if tab.search_matches.is_empty() {
            "0 / 0".into()
        } else {
            format!("{} / {}", tab.active_match + 1, tab.search_matches.len())
        };
        let search_case_sensitive = tab.search_case_sensitive;
        let recent_searches = tab
            .record
            .as_ref()
            .map(|r| r.recent_searches.clone())
            .unwrap_or_default();
        let is_page_bookmarked = tab
            .record
            .as_ref()
            .is_some_and(|r| r.is_bookmarked(cur_page));
        let reading_progress_label = tab
            .record
            .as_ref()
            .filter(|_| has_doc && page_count > 0)
            .map(|r| format!("Read {:.0}%", r.progress_percent()));
        let notes_bookmarks_badge = tab.record.as_ref().and_then(|r| {
            let n = r.notes.len();
            let b = r.bookmarks.len();
            if n == 0 && b == 0 {
                None
            } else if n > 0 && b > 0 {
                Some(format!("{n} notes · {b}★"))
            } else if n > 0 {
                Some(format!("{n} notes"))
            } else {
                Some(format!("{b}★"))
            }
        });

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
            ReadingTheme::Light => rgb(0xe4e4e7),
            ReadingTheme::Sepia => rgb(0xddd4c0),
            ReadingTheme::Dark => rgb(0x141418),
            ReadingTheme::Night => rgb(0x000000),
        };
        let placeholder_bg = match self.theme {
            ReadingTheme::Light => rgb(0xd4d4d8),
            ReadingTheme::Sepia => rgb(0xcfc4ad),
            ReadingTheme::Dark => rgb(0x26262c),
            ReadingTheme::Night => rgb(0x0d0d10),
        };

        // Build viewport content according to LayoutMode.
        let viewport_content = if !has_doc {
            let recents = self.session.recent_files.clone();
            let is_loading = tab.is_loading;
            let k_open_label = if cfg!(target_os = "macos") { "⌘O" } else { "Ctrl+O" };
            let k_cmd_label = if cfg!(target_os = "macos") { "⌘K" } else { "Ctrl+K" };
            let k_find_label = if cfg!(target_os = "macos") { "⌘F" } else { "Ctrl+F" };

            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .p_6()
                .child(
                    Empty::new()
                        .max_w(px(480.0))
                        .bg(card_bg)
                        .border_1()
                        .shadow_sm()
                        .header(
                            EmptyHeader::new()
                                .media(
                                    EmptyMedia::new()
                                        .with_variant(EmptyMediaVariant::Icon)
                                        .child(if is_loading {
                                            Spinner::new().into_any_element()
                                        } else {
                                            Icon::new(IconName::BookOpen).into_any_element()
                                        }),
                                )
                                .title(EmptyTitle::new().child(if is_loading {
                                    "Loading PDF…"
                                } else {
                                    "Open a PDF or drop a file here"
                                }))
                                .description(EmptyDescription::new().child(if is_loading {
                                    "Preparing pages and extracting document outline…"
                                } else {
                                    "Fast GPU-accelerated PDF viewer with embedded local AI."
                                })),
                        )
                        .when(!is_loading, |empty| {
                            empty.content(
                                EmptyContent::new()
                                    .gap_3()
                                    .child(
                                        h_flex()
                                            .gap_2()
                                            .justify_center()
                                            .child(
                                                Button::new("empty-open")
                                                    .primary()
                                                    .small()
                                                    .icon(IconName::FolderOpen)
                                                    .label("Open PDF")
                                                    .on_click(cx.listener(|this, _, win, cx| {
                                                        this.open_file_dialog(win, cx);
                                                    })),
                                            )
                                            .child(
                                                Button::new("empty-palette")
                                                    .outline()
                                                    .small()
                                                    .icon(IconName::Search)
                                                    .label("Commands")
                                                    .on_click(cx.listener(|this, _, win, cx| {
                                                        this.open_command_palette(win, cx);
                                                    })),
                                            ),
                                    )
                                    .child(
                                        h_flex()
                                            .flex_wrap()
                                            .justify_center()
                                            .gap_2()
                                            .text_xs()
                                            .text_color(muted_fg)
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_1()
                                                    .child(Kbd::label(k_open_label))
                                                    .child("Open"),
                                            )
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_1()
                                                    .child(Kbd::label(k_cmd_label))
                                                    .child("Commands"),
                                            )
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_1()
                                                    .child(Kbd::label(k_find_label))
                                                    .child("Find"),
                                            )
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_1()
                                                    .child(Kbd::label("B"))
                                                    .child("Sidebar"),
                                            )
                                            .child(
                                                h_flex()
                                                    .items_center()
                                                    .gap_1()
                                                    .child(Kbd::label("A"))
                                                    .child("AI"),
                                            ),
                                    )
                                    .when(!recents.is_empty(), |c| {
                                        c.child(
                                            v_flex()
                                                .mt_2()
                                                .w_full()
                                                .p_2()
                                                .rounded_md()
                                                .bg(secondary_bg)
                                                .border_1()
                                                .border_color(border_color)
                                                .gap_1()
                                                .text_left()
                                                .child(
                                                    div()
                                                        .px_2()
                                                        .py_0p5()
                                                        .text_xs()
                                                        .font_medium()
                                                        .text_color(muted_fg)
                                                        .child("Recent Files"),
                                                )
                                                .children(recents.into_iter().take(6).enumerate().map(
                                                    |(i, path)| {
                                                        let label = path
                                                            .file_name()
                                                            .map(|n| n.to_string_lossy().into_owned())
                                                            .unwrap_or_else(|| {
                                                                path.display().to_string()
                                                            });
                                                        h_flex()
                                                            .id(("empty-rec", i))
                                                            .items_center()
                                                            .gap_2()
                                                            .px_2()
                                                            .py_1()
                                                            .rounded_sm()
                                                            .text_xs()
                                                            .text_color(fg)
                                                            .cursor_pointer()
                                                            .hover(move |s| s.bg(accent_bg))
                                                            .on_click(cx.listener(
                                                                move |this, _, win, cx| {
                                                                    this.open_path_smart(
                                                                        path.clone(),
                                                                        win,
                                                                        cx,
                                                                    );
                                                                },
                                                            ))
                                                            .child(
                                                                Icon::new(IconName::FileText)
                                                                    .xsmall()
                                                                    .text_color(muted_fg),
                                                            )
                                                            .child(
                                                                div()
                                                                    .flex_1()
                                                                    .min_w_0()
                                                                    .overflow_hidden()
                                                                    .child(label),
                                                            )
                                                    },
                                                )),
                                        )
                                    }),
                            )
                        }),
                )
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
                                        .bg(placeholder_bg)
                                        .into_any_element()
                                }
                            },
                        ))
                }
            }
        };

        let status_left = if let Some(link) = &tab.hovered_link {
            link.clone()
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

        let tab_headers: Vec<(usize, String)> = self
            .tabs
            .iter()
            .enumerate()
            .map(|(i, t)| (i, t.title()))
            .collect();
        let tab_count = self.tabs.len();

        let recents_for_menu = self.session.recent_files.clone();
        let has_recents = !recents_for_menu.is_empty();
        let app_weak = cx.entity().downgrade();
        let current_layout = self.layout_mode;
        let current_cover = self.two_page_cover;
        let current_theme = self.theme;
        let current_preserve_images = self.preserve_images_in_dark;
        let theme_icon = match current_theme {
            ReadingTheme::Light => IconName::Sun,
            ReadingTheme::Sepia => IconName::Palette,
            ReadingTheme::Dark | ReadingTheme::Night => IconName::Moon,
        };

        v_flex()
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
            .on_action(cx.listener(|this, _: &CycleTheme, win, cx| this.cycle_theme(win, cx)))
            .on_action(cx.listener(|this, _: &ToggleNightMode, win, cx| {
                this.toggle_night_mode(win, cx);
            }))
            .on_action(cx.listener(|this, _: &TogglePreserveImages, win, cx| {
                this.toggle_preserve_images(win, cx);
            }))
            .on_action(cx.listener(|this, _: &CycleLayout, win, cx| this.cycle_layout(win, cx)))
            .on_action(cx.listener(|this, _: &ToggleSidebar, _, cx| this.toggle_sidebar(cx)))
            .on_action(cx.listener(|this, _: &ToggleNotes, win, cx| {
                this.toggle_notes_sidebar(win, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleBookmark, win, cx| {
                this.toggle_bookmark(win, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleAiPanel, win, cx| {
                this.toggle_ai_panel(win, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleCommandPalette, win, cx| {
                this.open_command_palette(win, cx);
            }))
            .on_action(cx.listener(|this, _: &AiSummarize, _, cx| this.ai_summarize(cx)))
            .on_action(cx.listener(|this, _: &AiExplainPage, _, cx| this.ai_explain_page(cx)))
            .on_action(cx.listener(|this, _: &AiExplainSelection, _, cx| {
                this.ai_explain_selection(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleSearch, win, cx| this.toggle_search(win, cx)))
            .on_action(cx.listener(|this, _: &ToggleInfo, win, cx| {
                this.open_info_dialog(win, cx);
            }))
            .on_action(cx.listener(|this, _: &TogglePresentation, win, cx| {
                this.toggle_presentation(win, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleRenderMode, _, cx| {
                let tab = this.current_tab_mut();
                tab.render_mode = tab.render_mode.toggled();
                tab.last_requested_keys.clear();
                this.save_current_tab_record();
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
            .on_action(cx.listener(|this, _: &CopySelection, win, cx| {
                this.copy_selection(win, cx);
            }))
            .on_action(cx.listener(|this, _: &CopyPageText, win, cx| {
                this.copy_page_text(win, cx);
            }))
            .on_drop(cx.listener(Self::handle_drop))
            .size_full()
            .bg(viewport_bg)
            .text_color(fg)
            // Title Bar with integrated browser-style Folder Tabs (drag-to-reorder, overflow menu, context menu)
            .when(!self.presentation_mode, |root| {
                let app_for_ctx = app_weak.clone();
                let app_for_reorder = app_weak.clone();
                root.child(
                    TitleBar::new()
                        .bg(tab_bar_bg)
                        .border_b_0()
                        .child(
                            TabBar::new("doc-tabs")
                                .folder()
                                .flex_1()
                                .min_w_0()
                                .h_full()
                                .bg(gpui::transparent_black())
                                .menu(true)
                                .max_width(px(220.0))
                                .selected_index(self.active_tab)
                                .last_empty_space(div().flex_1().min_w(px(24.0)).h_full())
                                .on_click(cx.listener(|this, &idx, win, cx| {
                                    this.select_tab(idx, win, cx);
                                }))
                                .on_reorder(move |from, to, win, cx| {
                                    if let Some(app) = app_for_reorder.upgrade() {
                                        app.update(cx, |this, cx| {
                                            this.reorder_tab(from, to, win, cx);
                                        });
                                    }
                                })
                                .context_menu(move |ix, menu, _, _| {
                                    let app_close = app_for_ctx.clone();
                                    let app_others = app_for_ctx.clone();
                                    let app_right = app_for_ctx.clone();
                                    let app_new = app_for_ctx.clone();
                                    menu.item(
                                        PopupMenuItem::new("Close Tab")
                                            .icon(IconName::Close)
                                            .on_click(move |_, win, cx| {
                                                if let Some(app) = app_close.upgrade() {
                                                    app.update(cx, |this, cx| {
                                                        this.close_tab(ix, win, cx);
                                                    });
                                                }
                                            }),
                                    )
                                    .item(
                                        PopupMenuItem::new("Close Other Tabs")
                                            .disabled(tab_count <= 1)
                                            .on_click(move |_, win, cx| {
                                                if let Some(app) = app_others.upgrade() {
                                                    app.update(cx, |this, cx| {
                                                        this.close_other_tabs(ix, win, cx);
                                                    });
                                                }
                                            }),
                                    )
                                    .item(
                                        PopupMenuItem::new("Close Tabs to the Right")
                                            .disabled(ix + 1 >= tab_count)
                                            .on_click(move |_, win, cx| {
                                                if let Some(app) = app_right.upgrade() {
                                                    app.update(cx, |this, cx| {
                                                        this.close_tabs_to_right(ix, win, cx);
                                                    });
                                                }
                                            }),
                                    )
                                    .separator()
                                    .item(
                                        PopupMenuItem::new("New Tab")
                                            .icon(IconName::Plus)
                                            .on_click(move |_, win, cx| {
                                                if let Some(app) = app_new.upgrade() {
                                                    app.update(cx, |this, cx| {
                                                        this.new_tab(win, cx)
                                                    });
                                                }
                                            }),
                                    )
                                })
                                .children(tab_headers.into_iter().map(|(idx, title)| {
                                    Tab::new().label(title).suffix(
                                        Button::new(("tab-close", idx))
                                            .xsmall()
                                            .ghost()
                                            .icon(IconName::Close)
                                            .on_click(cx.listener(move |this, _, win, cx| {
                                                cx.stop_propagation();
                                                this.close_tab(idx, win, cx);
                                            })),
                                    )
                                }))
                                .suffix(
                                    h_flex()
                                        .items_center()
                                        .gap_1()
                                        .px_1p5()
                                        .child(
                                            Button::new("new-tab")
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::Plus)
                                                .tooltip("New Tab (Cmd/Ctrl+T)")
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.new_tab(win, cx);
                                                })),
                                        )
                                        .child(
                                            Button::new("cmd-palette-btn")
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::Search)
                                                .tooltip("Command Palette (Cmd/Ctrl+K)")
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.open_command_palette(win, cx);
                                                })),
                                        ),
                                ),
                        ),
                )
            })
            // Main Toolbar (gpui-component Toolbar + ToolbarGroup + ButtonGroup + DropdownMenu)
            .when(!self.presentation_mode, |root| {
                let app_for_recent = app_weak.clone();
                let app_for_layout = app_weak.clone();
                let app_for_theme = app_weak.clone();
                let app_for_export = app_weak.clone();

                root.child(
                    div()
                        .w_full()
                        .h(px(TOOLBAR_HEIGHT))
                        .flex_none()
                        .px_2()
                        .bg(toolbar_bg)
                        .border_b_1()
                        .border_color(border_color)
                        .flex()
                        .items_center()
                        .child(
                            Toolbar::new("main-toolbar")
                                .small()
                                .w_full()
                                .justify_between()
                                // Left group: Sidebar, Open, Recent, History
                                .content(
                                    ToolbarGroup::new("tb-left")
                                        .label("Document")
                                        .xsmall()
                                        .child(
                                            Button::new("btn-sidebar")
                                                .ghost()
                                                .icon(if self.sidebar_open {
                                                    IconName::PanelLeftClose
                                                } else {
                                                    IconName::PanelLeftOpen
                                                })
                                                .selected(self.sidebar_open)
                                                .tooltip("Toggle Sidebar (B)")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.toggle_sidebar(cx);
                                                })),
                                        )
                                        .child(
                                            Button::new("btn-open")
                                                .ghost()
                                                .icon(IconName::FolderOpen)
                                                .label("Open")
                                                .tooltip("Open PDF (Cmd/Ctrl+O)")
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.open_file_dialog(win, cx);
                                                })),
                                        )
                                        .content(
                                            Button::new("btn-recent")
                                                .xsmall()
                                                .ghost()
                                                .label("Recent")
                                                .dropdown_caret(true)
                                                .disabled(!has_recents)
                                                .tooltip("Recently opened PDFs")
                                                .dropdown_menu(move |mut menu, _, _| {
                                                    for path in &recents_for_menu {
                                                        let label = path
                                                            .file_name()
                                                            .map(|n| {
                                                                n.to_string_lossy().into_owned()
                                                            })
                                                            .unwrap_or_else(|| {
                                                                path.display().to_string()
                                                            });
                                                        let p = path.clone();
                                                        let app = app_for_recent.clone();
                                                        menu = menu.item(
                                                            PopupMenuItem::new(label)
                                                                .icon(IconName::FileText)
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = app.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.open_path_smart(
                                                                                p.clone(),
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        );
                                                    }
                                                    menu
                                                }),
                                        )
                                        .content(Separator::vertical().h(px(16.0)))
                                        .content(
                                            ButtonGroup::new("nav-history-group")
                                                .xsmall()
                                                .ghost()
                                                .child(
                                                    Button::new("btn-back")
                                                        .icon(IconName::ArrowLeft)
                                                        .tooltip("Navigate Back")
                                                        .disabled(!can_back)
                                                        .on_click(cx.listener(|this, _, win, cx| {
                                                            this.nav_back(win, cx);
                                                        })),
                                                )
                                                .child(
                                                    Button::new("btn-fwd")
                                                        .icon(IconName::ArrowRight)
                                                        .tooltip("Navigate Forward")
                                                        .disabled(!can_forward)
                                                        .on_click(cx.listener(|this, _, win, cx| {
                                                            this.nav_forward(win, cx);
                                                        })),
                                                ),
                                        ),
                                )
                                // Center group: Page Navigation + Inline Jump Input
                                .content(
                                    ToolbarGroup::new("tb-pages")
                                        .label("Page Navigation")
                                        .xsmall()
                                        .child(
                                            Button::new("prev")
                                                .ghost()
                                                .icon(IconName::ChevronLeft)
                                                .tooltip("Previous Page")
                                                .disabled(!can_prev)
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.prev_page(win, cx);
                                                })),
                                        )
                                        .content(if self.page_jump_editing {
                                            h_flex()
                                                .items_center()
                                                .gap_1()
                                                .child(
                                                    div().w(px(64.0)).child(
                                                        Input::new(&self.page_jump_input).xsmall(),
                                                    ),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(muted_fg)
                                                        .child(format!("/ {page_count}")),
                                                )
                                                .into_any_element()
                                        } else {
                                            Button::new("page-indicator")
                                                .xsmall()
                                                .outline()
                                                .label(format!(
                                                    "{current_page_display} / {page_count}"
                                                ))
                                                .disabled(!has_doc)
                                                .tooltip("Click to jump to page")
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.start_page_jump(win, cx);
                                                }))
                                                .into_any_element()
                                        })
                                        .child(
                                            Button::new("next")
                                                .ghost()
                                                .icon(IconName::ChevronRight)
                                                .tooltip("Next Page")
                                                .disabled(!can_next)
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.next_page(win, cx);
                                                })),
                                        )
                                        .child(
                                            Button::new("bookmark-btn")
                                                .ghost()
                                                .icon(if is_page_bookmarked {
                                                    IconName::StarFill
                                                } else {
                                                    IconName::Star
                                                })
                                                .selected(is_page_bookmarked)
                                                .tooltip("Bookmark Current Page (D)")
                                                .disabled(!has_doc)
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.toggle_bookmark(win, cx);
                                                })),
                                        ),
                                )
                                // Right group: Zoom, Layout, Theme, Rotate, Find, Info, Export, View options, AI
                                .content(
                                    ToolbarGroup::new("tb-right")
                                        .label("View and Tools")
                                        .xsmall()
                                        .content(
                                            ButtonGroup::new("zoom-group")
                                                .xsmall()
                                                .outline()
                                                .compact()
                                                .child(
                                                    Button::new("zoom-minus")
                                                        .icon(IconName::Minus)
                                                        .tooltip("Zoom Out (-)")
                                                        .disabled(!can_zoom_out)
                                                        .on_click(cx.listener(|this, _, win, cx| {
                                                            this.zoom_out(win, cx);
                                                        })),
                                                )
                                                .child(
                                                    Button::new("zoom-pct")
                                                        .label(format!("{zoom_percent}%"))
                                                        .tooltip("Reset Zoom to 100% (0)")
                                                        .disabled(!has_doc)
                                                        .on_click(cx.listener(|this, _, win, cx| {
                                                            this.set_zoom_mode(
                                                                ZoomMode::Custom(1.0),
                                                                win,
                                                                cx,
                                                            );
                                                        })),
                                                )
                                                .child(
                                                    Button::new("zoom-plus")
                                                        .icon(IconName::Plus)
                                                        .tooltip("Zoom In (+)")
                                                        .disabled(!can_zoom_in)
                                                        .on_click(cx.listener(|this, _, win, cx| {
                                                            this.zoom_in(win, cx);
                                                        })),
                                                ),
                                        )
                                        .content(
                                            ButtonGroup::new("fit-group")
                                                .xsmall()
                                                .outline()
                                                .compact()
                                                .child(
                                                    Button::new("zoom-fit")
                                                        .icon(IconName::Maximize)
                                                        .tooltip("Fit Page (F)")
                                                        .disabled(!has_doc)
                                                        .selected(has_doc && is_fit_page)
                                                        .on_click(cx.listener(|this, _, win, cx| {
                                                            this.set_zoom_mode(
                                                                ZoomMode::FitPage,
                                                                win,
                                                                cx,
                                                            );
                                                        })),
                                                )
                                                .child(
                                                    Button::new("zoom-width")
                                                        .icon(IconName::Frame)
                                                        .tooltip("Fit Width (W)")
                                                        .disabled(!has_doc)
                                                        .selected(has_doc && is_fit_width)
                                                        .on_click(cx.listener(|this, _, win, cx| {
                                                            this.set_zoom_mode(
                                                                ZoomMode::FitWidth,
                                                                win,
                                                                cx,
                                                            );
                                                        })),
                                                ),
                                        )
                                        .content(
                                            Button::new("layout-btn")
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::LayoutDashboard)
                                                .label(current_layout.label())
                                                .dropdown_caret(true)
                                                .tooltip("Page Layout (L)")
                                                .dropdown_menu_with_anchor(
                                                    Anchor::TopRight,
                                                    move |menu, _, _| {
                                                        let a1 = app_for_layout.clone();
                                                        let a2 = app_for_layout.clone();
                                                        let a3 = app_for_layout.clone();
                                                        let a4 = app_for_layout.clone();
                                                        menu.item(
                                                            PopupMenuItem::new("Single Page")
                                                                .checked(
                                                                    current_layout
                                                                        == LayoutMode::Single,
                                                                )
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a1.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.set_layout_mode(
                                                                                LayoutMode::Single,
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                        .item(
                                                            PopupMenuItem::new("Continuous Scroll")
                                                                .checked(
                                                                    current_layout
                                                                        == LayoutMode::Continuous,
                                                                )
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a2.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.set_layout_mode(
                                                                                LayoutMode::Continuous,
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                        .item(
                                                            PopupMenuItem::new("Two-Page Spread")
                                                                .checked(
                                                                    current_layout
                                                                        == LayoutMode::TwoPage,
                                                                )
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a3.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.set_layout_mode(
                                                                                LayoutMode::TwoPage,
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                        .separator()
                                                        .item(
                                                            PopupMenuItem::new("Show Cover Page Alone")
                                                                .checked(current_cover)
                                                                .disabled(
                                                                    current_layout
                                                                        != LayoutMode::TwoPage,
                                                                )
                                                                .on_click(move |_, _, cx| {
                                                                    if let Some(a) = a4.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.two_page_cover =
                                                                                !this.two_page_cover;
                                                                            this.persist_session();
                                                                            cx.notify();
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                    },
                                                ),
                                        )
                                        .child(
                                            Button::new("rot-cw")
                                                .ghost()
                                                .icon(IconName::RotateCw)
                                                .tooltip("Rotate Clockwise (R)")
                                                .disabled(!has_doc)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.rotate(true, cx);
                                                })),
                                        )
                                        .content(
                                            Button::new("theme-btn")
                                                .xsmall()
                                                .ghost()
                                                .icon(theme_icon)
                                                .dropdown_caret(true)
                                                .tooltip(format!(
                                                    "Reading Theme: {} (T)",
                                                    current_theme.label()
                                                ))
                                                .dropdown_menu_with_anchor(
                                                    Anchor::TopRight,
                                                    move |menu, _, _| {
                                                        let a1 = app_for_theme.clone();
                                                        let a2 = app_for_theme.clone();
                                                        let a3 = app_for_theme.clone();
                                                        let a4 = app_for_theme.clone();
                                                        let a5 = app_for_theme.clone();
                                                        menu.item(
                                                            PopupMenuItem::new("Light")
                                                                .icon(IconName::Sun)
                                                                .checked(
                                                                    current_theme
                                                                        == ReadingTheme::Light,
                                                                )
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a1.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.set_reading_theme(
                                                                                ReadingTheme::Light,
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                        .item(
                                                            PopupMenuItem::new("Sepia")
                                                                .icon(IconName::Palette)
                                                                .checked(
                                                                    current_theme
                                                                        == ReadingTheme::Sepia,
                                                                )
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a2.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.set_reading_theme(
                                                                                ReadingTheme::Sepia,
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                        .item(
                                                            PopupMenuItem::new("Dark")
                                                                .icon(IconName::Moon)
                                                                .checked(
                                                                    current_theme
                                                                        == ReadingTheme::Dark,
                                                                )
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a3.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.set_reading_theme(
                                                                                ReadingTheme::Dark,
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                        .item(
                                                            PopupMenuItem::new("Night (Black)")
                                                                .icon(IconName::Moon)
                                                                .checked(
                                                                    current_theme
                                                                        == ReadingTheme::Night,
                                                                )
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a4.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.set_reading_theme(
                                                                                ReadingTheme::Night,
                                                                                win,
                                                                                cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                        .separator()
                                                        .item(
                                                            PopupMenuItem::new(
                                                                "Keep Images Original",
                                                            )
                                                            .checked(current_preserve_images)
                                                            .on_click(move |_, win, cx| {
                                                                if let Some(a) = a5.upgrade() {
                                                                    a.update(cx, |this, cx| {
                                                                        this.toggle_preserve_images(
                                                                            win, cx,
                                                                        );
                                                                    });
                                                                }
                                                            }),
                                                        )
                                                    },
                                                ),
                                        )
                                        .content(Separator::vertical().h(px(16.0)))
                                        .child(
                                            Button::new("search-btn")
                                                .ghost()
                                                .icon(IconName::Search)
                                                .tooltip("Find in Document (Cmd/Ctrl+F)")
                                                .disabled(!has_doc)
                                                .selected(self.find_bar_open)
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.toggle_search(win, cx);
                                                })),
                                        )
                                        .child(
                                            Button::new("info-btn")
                                                .ghost()
                                                .icon(IconName::Info)
                                                .tooltip("Document Information (I)")
                                                .disabled(!has_doc)
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.open_info_dialog(win, cx);
                                                })),
                                        )
                                        .content(
                                            Button::new("export-btn")
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::ExternalLink)
                                                .dropdown_caret(true)
                                                .disabled(!has_doc)
                                                .tooltip("Export & Copy")
                                                .dropdown_menu_with_anchor(
                                                    Anchor::TopRight,
                                                    move |menu, _, _| {
                                                        let a_png = app_for_export.clone();
                                                        let a_svg = app_for_export.clone();
                                                        let a_page = app_for_export.clone();
                                                        let a_sel = app_for_export.clone();
                                                        menu.item(
                                                            PopupMenuItem::new(
                                                                "Export Page as PNG (2x)",
                                                            )
                                                            .icon(IconName::ExternalLink)
                                                            .on_click(move |_, win, cx| {
                                                                if let Some(a) = a_png.upgrade() {
                                                                    a.update(cx, |this, cx| {
                                                                        this.export_current_page(
                                                                            ExportFormat::Png,
                                                                            win,
                                                                            cx,
                                                                        );
                                                                    });
                                                                }
                                                            }),
                                                        )
                                                        .item(
                                                            PopupMenuItem::new(
                                                                "Export Page as SVG",
                                                            )
                                                            .icon(IconName::FileText)
                                                            .on_click(move |_, win, cx| {
                                                                if let Some(a) = a_svg.upgrade() {
                                                                    a.update(cx, |this, cx| {
                                                                        this.export_current_page(
                                                                            ExportFormat::Svg,
                                                                            win,
                                                                            cx,
                                                                        );
                                                                    });
                                                                }
                                                            }),
                                                        )
                                                        .separator()
                                                        .item(
                                                            PopupMenuItem::new("Copy Page Text")
                                                                .icon(IconName::Copy)
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a_page.upgrade()
                                                                    {
                                                                        a.update(cx, |this, cx| {
                                                                            this.copy_page_text(
                                                                                win, cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                        .item(
                                                            PopupMenuItem::new("Copy Selection")
                                                                .icon(IconName::Copy)
                                                                .disabled(!has_selection)
                                                                .on_click(move |_, win, cx| {
                                                                    if let Some(a) = a_sel.upgrade() {
                                                                        a.update(cx, |this, cx| {
                                                                            this.copy_selection(
                                                                                win, cx,
                                                                            );
                                                                        });
                                                                    }
                                                                }),
                                                        )
                                                    },
                                                ),
                                        )
                                        .child(
                                            Button::new("reload-btn")
                                                .ghost()
                                                .icon(IconName::RefreshCw)
                                                .tooltip("Toggle Auto-Reload on File Change")
                                                .selected(self.auto_reload)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.auto_reload = !this.auto_reload;
                                                    this.persist_session();
                                                    cx.notify();
                                                })),
                                        )
                                        .child(
                                            Button::new("mode-btn")
                                                .ghost()
                                                .label(tab.render_mode.label())
                                                .tooltip("Toggle Raster / SVG Renderer (M)")
                                                .disabled(!has_doc)
                                                .selected(has_doc && is_svg)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    let t = this.current_tab_mut();
                                                    t.render_mode = t.render_mode.toggled();
                                                    t.last_requested_keys.clear();
                                                    this.save_current_tab_record();
                                                    cx.notify();
                                                })),
                                        )
                                        .child(
                                            Button::new("present-btn")
                                                .ghost()
                                                .icon(IconName::Play)
                                                .tooltip("Presentation Mode (Cmd/Ctrl+Shift+F)")
                                                .disabled(!has_doc)
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.toggle_presentation(win, cx);
                                                })),
                                        )
                                        .content(Separator::vertical().h(px(16.0)))
                                        .child(
                                            Button::new("ai-btn")
                                                .ghost()
                                                .icon(IconName::Bot)
                                                .label("AI")
                                                .selected(self.ai_panel_open)
                                                .tooltip("Toggle AI Assistant (A)")
                                                .on_click(cx.listener(|this, _, win, cx| {
                                                    this.toggle_ai_panel(win, cx);
                                                })),
                                        ),
                                ),
                        ),
                )
            })
            // Find Bar (with real gpui-component Input + ButtonGroup + Recent Searches)
            .when(self.find_bar_open && !self.presentation_mode, |root| {
                let app_for_searches = app_weak.clone();
                let has_recent_searches = !recent_searches.is_empty();
                root.child(
                    h_flex()
                        .w_full()
                        .h(px(FIND_BAR_HEIGHT))
                        .flex_none()
                        .px_3()
                        .bg(secondary_bg)
                        .border_b_1()
                        .border_color(border_color)
                        .items_center()
                        .gap_2()
                        .child(
                            div().w(px(280.0)).child(
                                Input::new(&self.search_input)
                                    .xsmall()
                                    .cleanable(true)
                                    .prefix(Icon::new(IconName::Search).xsmall()),
                            ),
                        )
                        .when(has_recent_searches, |bar| {
                            let queries = recent_searches.clone();
                            bar.child(
                                Button::new("find-history")
                                    .xsmall()
                                    .ghost()
                                    .label("Recent")
                                    .dropdown_caret(true)
                                    .tooltip("Recent searches in this PDF")
                                    .dropdown_menu(move |mut menu, _, _| {
                                        for q in &queries {
                                            let query = q.clone();
                                            let app = app_for_searches.clone();
                                            menu = menu.item(
                                                PopupMenuItem::new(query.clone())
                                                    .icon(IconName::Search)
                                                    .on_click(move |_, win, cx| {
                                                        if let Some(a) = app.upgrade() {
                                                            a.update(cx, |this, cx| {
                                                                this.apply_search_query(
                                                                    query.clone(),
                                                                    win,
                                                                    cx,
                                                                );
                                                            });
                                                        }
                                                    }),
                                            );
                                        }
                                        menu
                                    }),
                            )
                        })
                        .child(
                            Button::new("find-case")
                                .xsmall()
                                .outline()
                                .icon(IconName::CaseSensitive)
                                .tooltip("Match Case")
                                .selected(search_case_sensitive)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let tab = this.current_tab_mut();
                                    tab.search_case_sensitive = !tab.search_case_sensitive;
                                    let q = tab.search_query.clone();
                                    let cs = tab.search_case_sensitive;
                                    tab.recompute_search(&q, cs);
                                    this.save_current_tab_record();
                                    cx.notify();
                                })),
                        )
                        .child(
                            ButtonGroup::new("find-nav-group")
                                .xsmall()
                                .outline()
                                .compact()
                                .child(
                                    Button::new("find-prev")
                                        .icon(IconName::ChevronUp)
                                        .tooltip("Previous Match (Shift+Enter)")
                                        .disabled(tab.search_matches.is_empty())
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.step_search_match(false, win, cx);
                                        })),
                                )
                                .child(
                                    Button::new("find-next")
                                        .icon(IconName::ChevronDown)
                                        .tooltip("Next Match (Enter)")
                                        .disabled(tab.search_matches.is_empty())
                                        .on_click(cx.listener(|this, _, win, cx| {
                                            this.step_search_match(true, win, cx);
                                        })),
                                ),
                        )
                        .when(!match_counter.is_empty(), |d| {
                            d.child(Tag::secondary().xsmall().child(match_counter))
                        })
                        .when_some(indexing_note, |d, note| {
                            d.child(
                                h_flex()
                                    .items_center()
                                    .gap_1()
                                    .text_xs()
                                    .text_color(muted_fg)
                                    .child(Spinner::new().xsmall())
                                    .child(note),
                            )
                        })
                        .child(div().flex_1())
                        .child(
                            Button::new("find-sidebar")
                                .xsmall()
                                .ghost()
                                .label("Show All")
                                .on_click(cx.listener(|this, _, win, cx| {
                                    this.select_sidebar_tab(SidebarTab::Search, win, cx);
                                })),
                        )
                        .child(
                            Button::new("find-close")
                                .xsmall()
                                .ghost()
                                .icon(IconName::Close)
                                .tooltip("Close Find Bar (Esc)")
                                .on_click(cx.listener(|this, _, win, cx| {
                                    this.find_bar_open = false;
                                    win.focus(&this.focus_handle, cx);
                                    cx.notify();
                                })),
                        ),
                )
            })
            // Document Error Banner (gpui-component Alert)
            .when_some(tab.error.clone(), |root, err| {
                root.child(
                    Alert::error("doc-error", err)
                        .banner()
                        .small()
                        .on_close(cx.listener(|this, _, _, cx| {
                            this.current_tab_mut().error = None;
                            cx.notify();
                        })),
                )
            })
            // Body: Resizable 3-Pane Layout (Sidebar | PDF Viewport | AI Panel)
            .child(
                div().flex_1().w_full().min_h_0().child(
                    h_resizable("workspace-split")
                        .with_state(&self.workspace_split)
                        .child(
                            resizable_panel()
                                .visible(self.sidebar_open && !self.presentation_mode)
                                .size(px(SIDEBAR_WIDTH))
                                .size_range(px(180.0)..px(520.0))
                                .fixed()
                                .flex_none()
                                .child(self.render_sidebar(cx)),
                        )
                        .child(
                            resizable_panel().child(
                                div()
                                    .id("pdf-viewport")
                                    .size_full()
                                    .overflow_scroll()
                                    .track_scroll(&self.current_tab().scroll_handle)
                                    .on_pinch(cx.listener(Self::handle_pinch))
                                    .on_scroll(cx.listener(Self::handle_scroll))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(Self::handle_mouse_down),
                                    )
                                    .on_mouse_move(cx.listener(Self::handle_mouse_move))
                                    .on_mouse_up(
                                        MouseButton::Left,
                                        cx.listener(Self::handle_mouse_up),
                                    )
                                    .child(viewport_content),
                            ),
                        )
                        .child(
                            resizable_panel()
                                .visible(self.ai_panel_open && !self.presentation_mode)
                                .size(px(AI_PANEL_WIDTH))
                                .size_range(px(280.0)..px(680.0))
                                .fixed()
                                .flex_none()
                                .child(self.render_ai_panel(cx)),
                        ),
                ),
            )
            // Status Bar (gpui-component StatusBar)
            .when(!self.presentation_mode, |root| {
                root.child(
                    StatusBar::new()
                        .h(px(STATUS_BAR_HEIGHT))
                        .flex_none()
                        .left(div().overflow_hidden().child(status_left))
                        .when_some(reading_progress_label, |bar, progress| {
                            bar.right(Tag::secondary().xsmall().child(progress))
                        })
                        .when_some(notes_bookmarks_badge, |bar, badge| {
                            bar.right(Tag::secondary().xsmall().child(badge))
                        })
                        .right(self.layout_mode.label())
                        .right(format!("{zoom_percent}%"))
                        .when(is_tiled, |bar| {
                            bar.right(Tag::secondary().xsmall().child("Tiled"))
                        })
                        .right(self.theme.label())
                        .when(self.theme.is_inverted(), |bar| {
                            bar.right(Tag::secondary().xsmall().child(
                                if self.preserve_images_in_dark {
                                    "Images: Original"
                                } else {
                                    "Images: Inverted"
                                },
                            ))
                        })
                        .when(self.auto_reload, |bar| {
                            bar.right(Tag::secondary().xsmall().child("Auto-Reload"))
                        }),
                )
            })
    }
}

fn apply_reading_theme_to_ui(theme: ReadingTheme, window: Option<&mut Window>, cx: &mut App) {
    let mode = match theme {
        ReadingTheme::Dark | ReadingTheme::Night => ThemeMode::Dark,
        ReadingTheme::Light | ReadingTheme::Sepia => ThemeMode::Light,
    };
    Theme::change(mode, window, cx);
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
        #[cfg(target_os = "macos")]
        KeyBinding::new("cmd-shift-a", ToggleAiPanel, None),
        #[cfg(not(target_os = "macos"))]
        KeyBinding::new("ctrl-shift-a", ToggleAiPanel, None),
        #[cfg(target_os = "macos")]
        KeyBinding::new("cmd-k", ToggleCommandPalette, None),
        #[cfg(not(target_os = "macos"))]
        KeyBinding::new("ctrl-k", ToggleCommandPalette, None),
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
        KeyBinding::new("shift-t", ToggleNightMode, Some("PdfViewer")),
        KeyBinding::new("shift-i", TogglePreserveImages, Some("PdfViewer")),
        KeyBinding::new("l", CycleLayout, Some("PdfViewer")),
        KeyBinding::new("b", ToggleSidebar, Some("PdfViewer")),
        KeyBinding::new("n", ToggleNotes, Some("PdfViewer")),
        KeyBinding::new("d", ToggleBookmark, Some("PdfViewer")),
        KeyBinding::new("a", ToggleAiPanel, Some("PdfViewer")),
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

fn register_menus(cx: &mut App) {
    cx.set_menus(vec![
        Menu::new("GlyphStone").items([
            MenuItem::action("Document Info", ToggleInfo),
            MenuItem::separator(),
            MenuItem::os_submenu("Services", SystemMenuType::Services),
            MenuItem::separator(),
            MenuItem::action("Quit GlyphStone", Quit),
        ]),
        Menu::new("File").items([
            MenuItem::action("Open…", OpenFile),
            MenuItem::action("New Tab", NewTab),
            MenuItem::action("Close Tab", CloseTab),
            MenuItem::separator(),
            MenuItem::action("Export Page as PNG…", ExportPng),
            MenuItem::action("Export Page as SVG…", ExportSvg),
            MenuItem::separator(),
            MenuItem::action("Document Info", ToggleInfo),
        ]),
        Menu::new("Edit").items([
            MenuItem::os_action("Copy Selection", CopySelection, OsAction::Copy),
            MenuItem::action("Copy Full Page Text", CopyPageText),
            MenuItem::separator(),
            MenuItem::action("Find…", ToggleSearch),
        ]),
        Menu::new("View").items([
            MenuItem::action("Command Palette…", ToggleCommandPalette),
            MenuItem::separator(),
            MenuItem::action("Toggle Sidebar", ToggleSidebar),
            MenuItem::action("Notes & Bookmarks", ToggleNotes),
            MenuItem::action("Bookmark Current Page", ToggleBookmark),
            MenuItem::action("Toggle AI Assistant", ToggleAiPanel),
            MenuItem::separator(),
            MenuItem::action("Zoom In", ZoomIn),
            MenuItem::action("Zoom Out", ZoomOut),
            MenuItem::action("Actual Size", ZoomReset),
            MenuItem::action("Fit Page", ZoomFitPage),
            MenuItem::action("Fit Width", ZoomFitWidth),
            MenuItem::separator(),
            MenuItem::action("Cycle Layout (Single / Scroll / 2-Page)", CycleLayout),
            MenuItem::action("Cycle Theme (Light / Sepia / Dark / Night)", CycleTheme),
            MenuItem::action("Toggle Night Mode (Black)", ToggleNightMode),
            MenuItem::action(
                "Keep Images Original in Dark / Night Mode",
                TogglePreserveImages,
            ),
            MenuItem::action("Rotate Clockwise", RotateCw),
            MenuItem::action("Rotate Counter-Clockwise", RotateCcw),
            MenuItem::action("Toggle Auto-Reload", ToggleAutoReload),
            MenuItem::action("Toggle Raster / SVG", ToggleRenderMode),
            MenuItem::separator(),
            MenuItem::action("Presentation Mode", TogglePresentation),
        ]),
        Menu::new("Go").items([
            MenuItem::action("Previous Page", PrevPage),
            MenuItem::action("Next Page", NextPage),
            MenuItem::action("First Page", FirstPage),
            MenuItem::action("Last Page", LastPage),
            MenuItem::separator(),
            MenuItem::action("Back", NavBack),
            MenuItem::action("Forward", NavForward),
        ]),
        Menu::new("AI").items([
            MenuItem::action("Toggle AI Assistant (biv)", ToggleAiPanel),
            MenuItem::separator(),
            MenuItem::action("Summarize Document", AiSummarize),
            MenuItem::action("Explain Current Page", AiExplainPage),
            MenuItem::action("Explain Selection", AiExplainSelection),
        ]),
        Menu::new("Window").items([
            MenuItem::action("Next Tab", NextTab),
            MenuItem::action("Previous Tab", PrevTab),
        ]),
    ]);
}

#[derive(Clone)]
struct OpenUrlChannel {
    state: Arc<Mutex<OpenUrlState>>,
}

struct OpenUrlState {
    queue: VecDeque<PathBuf>,
    waker: Option<Waker>,
}

#[derive(Clone)]
struct OpenUrlReceiver {
    state: Arc<Mutex<OpenUrlState>>,
}

impl OpenUrlChannel {
    fn new() -> (Self, OpenUrlReceiver) {
        let state = Arc::new(Mutex::new(OpenUrlState {
            queue: VecDeque::new(),
            waker: None,
        }));
        (
            Self {
                state: Arc::clone(&state),
            },
            OpenUrlReceiver { state },
        )
    }

    fn push(&self, path: PathBuf) {
        let waker = {
            let mut st = self.state.lock().unwrap();
            st.queue.push_back(path);
            st.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

impl OpenUrlReceiver {
    fn recv(&self) -> OpenUrlRecvFuture<'_> {
        OpenUrlRecvFuture { receiver: self }
    }
}

struct OpenUrlRecvFuture<'a> {
    receiver: &'a OpenUrlReceiver,
}

impl Future for OpenUrlRecvFuture<'_> {
    type Output = Option<PathBuf>;

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        let mut st = self.receiver.state.lock().unwrap();
        if let Some(path) = st.queue.pop_front() {
            Poll::Ready(Some(path))
        } else {
            st.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

/// Decodes a `file://` URL (including percent-encoded UTF-8 paths) or plain file path from macOS
/// Finder / Dock `application:openURLs:` events.
fn decode_file_url(url: &str) -> Option<PathBuf> {
    let raw = if let Some(rest) = url.strip_prefix("file://localhost/") {
        format!("/{rest}")
    } else if let Some(rest) = url.strip_prefix("file://") {
        rest.to_string()
    } else {
        url.to_string()
    };
    let mut bytes = Vec::with_capacity(raw.len());
    let raw_bytes = raw.as_bytes();
    let mut i = 0;
    while i < raw_bytes.len() {
        if raw_bytes[i] == b'%'
            && i + 2 < raw_bytes.len()
            && let (Some(hi), Some(lo)) =
                (hex_nibble(raw_bytes[i + 1]), hex_nibble(raw_bytes[i + 2]))
        {
            bytes.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        bytes.push(raw_bytes[i]);
        i += 1;
    }
    let decoded = String::from_utf8(bytes).ok()?;
    if decoded.is_empty() {
        None
    } else {
        Some(PathBuf::from(decoded))
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn open_main_window(cli_files: Vec<PathBuf>, open_url_rx: OpenUrlReceiver, cx: &mut App) {
    let bounds = Bounds::centered(None, size(px(1160.), px(900.0)), cx);
    cx.open_window(
        WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            ..TitleBar::window_options()
        },
        move |window, cx| {
            let view = cx.new(|cx| PdfViewerApp::new(cli_files, open_url_rx, window, cx));
            cx.new(|cx| Root::new(view, window, cx))
        },
    )
    .detach_and_log_err(cx);
}

fn create_application() -> Application {
    #[cfg(target_os = "macos")]
    {
        Application::with_platform(Rc::new(gpui_platform_macos::MacPlatform::new(false)))
            .with_assets(gpui_kit_assets::Assets)
    }
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    {
        Application::with_platform(gpui_platform_linux::current_platform(false))
            .with_assets(gpui_kit_assets::Assets)
    }
    #[cfg(target_os = "windows")]
    {
        Application::with_platform(Rc::new(
            gpui_platform_windows::WindowsPlatform::new(false)
                .expect("failed to initialize Windows platform"),
        ))
        .with_assets(gpui_kit_assets::Assets)
    }
}

fn main() -> anyhow::Result<()> {
    init_logger();
    // Filter out macOS LaunchServices `-psn_*` process serial number arguments.
    let cli_files: Vec<PathBuf> = std::env::args_os()
        .skip(1)
        .filter(|arg| !arg.to_string_lossy().starts_with("-psn_"))
        .map(PathBuf::from)
        .collect();

    let (open_url_tx, open_url_rx) = OpenUrlChannel::new();
    let app = create_application();

    let open_tx_for_urls = open_url_tx.clone();
    app.on_open_urls(move |urls| {
        for url in urls {
            if let Some(path) = decode_file_url(&url) {
                open_tx_for_urls.push(path);
            }
        }
    });

    let reopen_rx = open_url_rx.clone();
    app.on_reopen(move |cx| {
        if cx.windows().is_empty() {
            open_main_window(Vec::new(), reopen_rx.clone(), cx);
        }
        cx.activate(true);
    });

    app.run(move |cx: &mut App| {
        gpui_component::init(cx);
        register_keybindings(cx);
        register_menus(cx);
        cx.on_action(|_: &Quit, cx| cx.quit());
        open_main_window(cli_files, open_url_rx, cx);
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
    fn decodes_macos_file_urls_with_percent_encoding() {
        assert_eq!(
            decode_file_url("file:///Users/tab/My%20Docs/paper%20%231.pdf"),
            Some(PathBuf::from("/Users/tab/My Docs/paper #1.pdf"))
        );
        assert_eq!(
            decode_file_url("file://localhost/tmp/test.pdf"),
            Some(PathBuf::from("/tmp/test.pdf"))
        );
        assert_eq!(
            decode_file_url("/tmp/plain.pdf"),
            Some(PathBuf::from("/tmp/plain.pdf"))
        );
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
