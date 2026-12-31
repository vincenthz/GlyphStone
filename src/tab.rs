use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::SystemTime;

use gpui::{Bounds, Pixels, RenderImage, ScrollHandle, Task, Window};

use crate::ai_worker::ContextScope;
use crate::pdf_meta::{DocMetadata, OutlineItem, PageLink};
use crate::pdf_store::{PdfRecord, StoredAiMessage, save_pdf_record};
use crate::pdf_text::{PageText, SearchMatch, search_pages};
use crate::read_pdf::{
    MAX_FULL_PAGE_DIM, MAX_TILE_DIM, PdfWorker, ReadingTheme, RenderKey, RenderMode, RenderedPage,
    Rotation, TileRect,
};
use crate::session::{LayoutMode, SavedTab, ZoomMode};

pub const MIN_ZOOM: f32 = 0.25;
pub const MAX_ZOOM: f32 = 16.0;
pub const ZOOM_STEP: f32 = 1.25;
pub const PAGE_CACHE_CAPACITY: usize = 12;
pub const PAGE_GAP: f32 = 16.0;
pub const VIEWPORT_PADDING: f32 = 24.0;
pub const TILE_MARGIN_PX: u32 = 256;
pub const TILE_QUANTUM_PX: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidebarTab {
    Contents,
    Thumbnails,
    Search,
    Notes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextSelection {
    pub page_index: usize,
    pub anchor: usize,
    pub head: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    pub modified: Option<SystemTime>,
    pub len: u64,
}

impl FileStamp {
    pub fn read(path: &PathBuf) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        Some(Self {
            modified: meta.modified().ok(),
            len: meta.len(),
        })
    }
}

pub struct DocumentState {
    pub id: u64,
    pub path: PathBuf,
    pub blake2b256: String,
    pub page_sizes: Vec<(f32, f32)>,
    pub metadata: DocMetadata,
    pub outline: Vec<OutlineItem>,
    pub links: Vec<Vec<PageLink>>,
    pub text_pages: Vec<Option<PageText>>,
    pub text_indexed_count: usize,
    pub file_stamp: Option<FileStamp>,
    pub password: Option<String>,
}

impl DocumentState {
    pub fn page_count(&self) -> usize {
        self.page_sizes.len()
    }

    pub fn raw_page_size(&self, index: usize) -> Option<(f32, f32)> {
        self.page_sizes.get(index).copied()
    }

    pub fn rotated_page_size(&self, index: usize, rotation: Rotation) -> Option<(f32, f32)> {
        let (w, h) = self.raw_page_size(index)?;
        Some(rotation.rotated_size(w, h))
    }

    pub fn file_name(&self) -> String {
        self.path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.path.display().to_string())
    }
}

/// Bounded LRU cache of rendered pages/tiles. Returns evicted GPU images so the caller can
/// drop them via `window.drop_image(...)`.
pub struct PageCache {
    entries: VecDeque<(RenderKey, RenderedPage)>,
    capacity: usize,
}

impl PageCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    pub fn get(&mut self, key: RenderKey) -> Option<RenderedPage> {
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        let entry = self.entries.remove(pos)?;
        let page = entry.1.clone();
        self.entries.push_back(entry);
        Some(page)
    }

    pub fn peek(&self, key: RenderKey) -> Option<&RenderedPage> {
        self.entries.iter().find(|(k, _)| *k == key).map(|(_, p)| p)
    }

    /// Returns the most recent full-page (`tile: None`) cached render for `page_index`,
    /// used as an instant visual fallback while a higher-res or tiled render is in flight.
    pub fn fallback_full_page(&self, page_index: usize) -> Option<(RenderKey, RenderedPage)> {
        self.entries
            .iter()
            .rev()
            .find(|(k, _)| k.page_index == page_index && k.tile.is_none())
            .map(|(k, p)| (*k, p.clone()))
    }

    pub fn contains(&self, key: RenderKey) -> bool {
        self.entries.iter().any(|(k, _)| *k == key)
    }

    pub fn insert(&mut self, key: RenderKey, page: RenderedPage) -> Vec<Arc<RenderImage>> {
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

    pub fn clear(&mut self) -> Vec<Arc<RenderImage>> {
        self.entries
            .drain(..)
            .filter_map(|(_, page)| page.into_render_image())
            .collect()
    }
}

/// Browser-style back/forward page jump history.
#[derive(Default)]
pub struct NavHistory {
    back: Vec<usize>,
    forward: Vec<usize>,
}

impl NavHistory {
    pub fn push(&mut self, from_page: usize) {
        if self.back.last().copied() != Some(from_page) {
            self.back.push(from_page);
            if self.back.len() > 64 {
                self.back.remove(0);
            }
        }
        self.forward.clear();
    }

    pub fn can_back(&self) -> bool {
        !self.back.is_empty()
    }

    pub fn can_forward(&self) -> bool {
        !self.forward.is_empty()
    }

    pub fn go_back(&mut self, current_page: usize) -> Option<usize> {
        let target = self.back.pop()?;
        self.forward.push(current_page);
        Some(target)
    }

    pub fn go_forward(&mut self, current_page: usize) -> Option<usize> {
        let target = self.forward.pop()?;
        self.back.push(current_page);
        Some(target)
    }

    pub fn clear(&mut self) {
        self.back.clear();
        self.forward.clear();
    }
}

pub struct TabState {
    pub id: u64,
    pub worker: PdfWorker,
    pub _worker_task: Task<()>,
    pub scroll_handle: ScrollHandle,
    pub next_doc_id: u64,
    pub active_doc_id: u64,
    pub doc: Option<DocumentState>,
    pub pending_restore_page: Option<usize>,
    pub page_index: usize,
    pub zoom_mode: ZoomMode,
    pub rotation: Rotation,
    pub render_mode: RenderMode,
    pub page_cache: PageCache,
    /// Per-page most-recently-displayed image (keeps images alive during transitions).
    pub displayed_full: HashMap<usize, (RenderKey, RenderedPage)>,
    /// Active high-zoom viewport tile for the current page, if any.
    pub displayed_tile: Option<(RenderKey, RenderedPage)>,
    pub last_requested_keys: Vec<RenderKey>,
    pub thumbnails: HashMap<usize, Arc<RenderImage>>,
    pub thumbnails_requested: bool,
    pub text_extraction_requested: bool,
    pub collapsed_outlines: HashSet<String>,
    pub nav_history: NavHistory,
    pub search_matches: Vec<SearchMatch>,
    pub active_match: usize,
    pub selection: Option<TextSelection>,
    pub dragging_selection: bool,
    pub hovered_link: Option<String>,
    /// Painted bounds of each currently rendered page (updated every frame by `canvas`).
    pub page_bounds: Rc<RefCell<HashMap<usize, Bounds<Pixels>>>>,
    pub is_loading: bool,
    pub error: Option<String>,
    pub pending_password: Option<String>,
    pub pending_path: Option<PathBuf>,
    // Per-PDF persistent state (backed by blake2b256 JSON record)
    pub record: Option<PdfRecord>,
    pub search_query: String,
    pub search_case_sensitive: bool,
    pub ai_messages: Vec<StoredAiMessage>,
    pub ai_scope: ContextScope,
    pub ai_chat_has_context: bool,
    pub ai_context_used: usize,
    pub ai_session_context: usize,
}

impl TabState {
    pub fn new(id: u64, worker: PdfWorker, worker_task: Task<()>) -> Self {
        Self {
            id,
            worker,
            _worker_task: worker_task,
            scroll_handle: ScrollHandle::new(),
            next_doc_id: 1,
            active_doc_id: 0,
            doc: None,
            pending_restore_page: None,
            page_index: 0,
            zoom_mode: ZoomMode::FitPage,
            rotation: Rotation::Deg0,
            render_mode: RenderMode::Raster,
            page_cache: PageCache::new(PAGE_CACHE_CAPACITY),
            displayed_full: HashMap::new(),
            displayed_tile: None,
            last_requested_keys: Vec::new(),
            thumbnails: HashMap::new(),
            thumbnails_requested: false,
            text_extraction_requested: false,
            collapsed_outlines: HashSet::new(),
            nav_history: NavHistory::default(),
            search_matches: Vec::new(),
            active_match: 0,
            selection: None,
            dragging_selection: false,
            hovered_link: None,
            page_bounds: Rc::new(RefCell::new(HashMap::new())),
            is_loading: false,
            error: None,
            pending_password: None,
            pending_path: None,
            record: None,
            search_query: String::new(),
            search_case_sensitive: false,
            ai_messages: Vec::new(),
            ai_scope: ContextScope::CurrentDoc,
            ai_chat_has_context: false,
            ai_context_used: 0,
            ai_session_context: 0,
        }
    }

    /// Mirrors current tab state into `self.record` and persists it to the app data directory.
    pub fn save_record(&mut self, active_ai_model: Option<&str>) {
        let Some(record) = &mut self.record else {
            return;
        };
        record.record_page_visit(self.page_index);
        record.zoom_mode = self.zoom_mode;
        record.rotation = self.rotation;
        record.render_mode = self.render_mode;
        let mut outlines: Vec<String> = self.collapsed_outlines.iter().cloned().collect();
        outlines.sort();
        record.collapsed_outlines = outlines;
        record.set_search_state(&self.search_query, self.search_case_sensitive);
        record.ai_messages = self.ai_messages.clone();
        record.ai_scope = self.ai_scope;
        if let Some(model) = active_ai_model
            && !model.is_empty()
        {
            record.ai_model_used = Some(model.to_string());
        }
        save_pdf_record(record);
    }

    pub fn title(&self) -> String {
        if let Some(doc) = &self.doc {
            doc.file_name()
        } else if let Some(path) = &self.pending_path {
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "Loading…".into())
        } else {
            "New Tab".into()
        }
    }

    pub fn to_saved_tab(&self) -> Option<SavedTab> {
        let doc = self.doc.as_ref()?;
        Some(SavedTab {
            path: doc.path.clone(),
            page_index: self.page_index,
            zoom_mode: self.zoom_mode,
            rotation: self.rotation,
        })
    }

    pub fn start_load(
        &mut self,
        path: PathBuf,
        password: Option<String>,
        keep_state: bool,
        restore_page: Option<usize>,
    ) {
        let doc_id = self.next_doc_id;
        self.next_doc_id += 1;
        self.active_doc_id = doc_id;
        self.pending_path = Some(path.clone());
        self.pending_restore_page = restore_page;
        self.is_loading = true;
        self.error = None;
        self.pending_password = password.clone();
        self.last_requested_keys.clear();
        self.worker.load(doc_id, path, password, keep_state);
    }

    pub fn recompute_search(&mut self, query: &str, case_sensitive: bool) {
        let Some(doc) = &self.doc else {
            self.search_matches.clear();
            self.active_match = 0;
            return;
        };
        self.search_matches = search_pages(&doc.text_pages, query, case_sensitive);
        if self.active_match >= self.search_matches.len() {
            self.active_match = 0;
        }
    }

    pub fn clear_all_images(&mut self, window: &mut Window) {
        let mut dropped_ids = HashSet::new();
        let mut drop_img = |img: Arc<RenderImage>| {
            if dropped_ids.insert(img.id) {
                let _ = window.drop_image(img);
            }
        };

        for img in self.page_cache.clear() {
            drop_img(img);
        }
        for (_, (_, page)) in self.displayed_full.drain() {
            if let Some(img) = page.into_render_image() {
                drop_img(img);
            }
        }
        if let Some((_, page)) = self.displayed_tile.take()
            && let Some(img) = page.into_render_image()
        {
            drop_img(img);
        }
    }

    pub fn clear_thumbnails(&mut self, window: &mut Window) {
        for (_, img) in self.thumbnails.drain() {
            let _ = window.drop_image(img);
        }
        self.thumbnails_requested = false;
    }

    pub fn drop_evicted_images(&self, images: Vec<Arc<RenderImage>>, window: &mut Window) {
        let mut in_use = HashSet::new();
        for (_, page) in self.displayed_full.values() {
            if let RenderedPage::Raster(img) = page {
                in_use.insert(img.id);
            }
        }
        if let Some((_, RenderedPage::Raster(img))) = &self.displayed_tile {
            in_use.insert(img.id);
        }
        for img in images {
            if !in_use.contains(&img.id) {
                let _ = window.drop_image(img);
            }
        }
    }

    pub fn set_displayed_page(&mut self, key: RenderKey, page: RenderedPage, window: &mut Window) {
        if key.tile.is_some() {
            let old = self.displayed_tile.replace((key, page));
            if let Some((old_key, old_page)) = old
                && !self.page_cache.contains(old_key)
                && let Some(img) = old_page.into_render_image()
            {
                let _ = window.drop_image(img);
            }
        } else {
            let old = self.displayed_full.insert(key.page_index, (key, page));
            if let Some((old_key, old_page)) = old
                && !self.page_cache.contains(old_key)
                && let Some(img) = old_page.into_render_image()
            {
                let _ = window.drop_image(img);
            }
        }
    }

    /// Computes effective zoom factor for `page_index` given available viewport dimensions.
    pub fn effective_zoom(
        &self,
        page_index: usize,
        avail_w: f32,
        avail_h: f32,
        layout: LayoutMode,
        two_page_cover: bool,
    ) -> f32 {
        match self.zoom_mode {
            ZoomMode::Custom(z) => clamp_zoom(z),
            ZoomMode::FitPage => {
                let Some(doc) = &self.doc else {
                    return 1.0;
                };
                if layout == LayoutMode::TwoPage {
                    let spread = spread_pages(page_index, doc.page_count(), two_page_cover);
                    let total_w: f32 = spread
                        .iter()
                        .filter_map(|&p| doc.rotated_page_size(p, self.rotation).map(|(w, _)| w))
                        .sum::<f32>()
                        + if spread.len() > 1 { PAGE_GAP } else { 0.0 };
                    let max_h: f32 = spread
                        .iter()
                        .filter_map(|&p| doc.rotated_page_size(p, self.rotation).map(|(_, h)| h))
                        .fold(0.0_f32, f32::max);
                    return compute_fit_zoom(total_w, max_h, avail_w, avail_h);
                }
                let Some((pw, ph)) = doc.rotated_page_size(page_index, self.rotation) else {
                    return 1.0;
                };
                compute_fit_zoom(pw, ph, avail_w, avail_h)
            }
            ZoomMode::FitWidth => {
                let Some(doc) = &self.doc else {
                    return 1.0;
                };
                if layout == LayoutMode::TwoPage {
                    let spread = spread_pages(page_index, doc.page_count(), two_page_cover);
                    let total_w: f32 = spread
                        .iter()
                        .filter_map(|&p| doc.rotated_page_size(p, self.rotation).map(|(w, _)| w))
                        .sum::<f32>()
                        + if spread.len() > 1 { PAGE_GAP } else { 0.0 };
                    if total_w <= 0.0 {
                        return 1.0;
                    }
                    return clamp_zoom(avail_w / total_w);
                }
                let Some((pw, _)) = doc.rotated_page_size(page_index, self.rotation) else {
                    return 1.0;
                };
                if pw <= 0.0 {
                    return 1.0;
                }
                clamp_zoom(avail_w / pw)
            }
        }
    }

    /// Computes vertical page layout `[top_y, height]` in Continuous scroll mode.
    pub fn continuous_page_positions(
        &self,
        avail_w: f32,
        avail_h: f32,
    ) -> Vec<(f32, f32, f32, f32)> {
        let Some(doc) = &self.doc else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(doc.page_count());
        let mut y = VIEWPORT_PADDING * 0.5;
        for i in 0..doc.page_count() {
            let zoom = self.effective_zoom(i, avail_w, avail_h, LayoutMode::Continuous, true);
            let (pw, ph) = doc
                .rotated_page_size(i, self.rotation)
                .unwrap_or((612.0, 792.0));
            let dw = pw * zoom;
            let dh = ph * zoom;
            out.push((y, dw, dh, zoom));
            y += dh + PAGE_GAP;
        }
        out
    }

    /// Computes the viewport tile rectangle (in device pixels) when zoomed past `MAX_FULL_PAGE_DIM`.
    pub fn desired_tile_for_single_page(
        &self,
        page_index: usize,
        zoom: f32,
        scale_factor: f32,
        vp_w: f32,
        vp_h: f32,
    ) -> Option<TileRect> {
        if self.render_mode != RenderMode::Raster {
            return None;
        }
        let doc = self.doc.as_ref()?;
        let (pw, ph) = doc.rotated_page_size(page_index, self.rotation)?;
        let raster_scale = quantize_scale(zoom * scale_factor);
        let full_w = (pw * raster_scale).round();
        let full_h = (ph * raster_scale).round();
        if full_w <= MAX_FULL_PAGE_DIM && full_h <= MAX_FULL_PAGE_DIM {
            return None;
        }

        let offset = self.scroll_handle.offset();
        let scroll_x = (-f32::from(offset.x) - VIEWPORT_PADDING * 0.5).max(0.0);
        let scroll_y = (-f32::from(offset.y) - VIEWPORT_PADDING * 0.5).max(0.0);

        let dev_x0 = (scroll_x * scale_factor).floor().max(0.0) as u32;
        let dev_y0 = (scroll_y * scale_factor).floor().max(0.0) as u32;
        let dev_vp_w = (vp_w * scale_factor).ceil().max(64.0) as u32;
        let dev_vp_h = (vp_h * scale_factor).ceil().max(64.0) as u32;

        let full_w_u = full_w.max(1.0) as u32;
        let full_h_u = full_h.max(1.0) as u32;

        let padded_x0 = dev_x0.saturating_sub(TILE_MARGIN_PX);
        let padded_y0 = dev_y0.saturating_sub(TILE_MARGIN_PX);
        // Quantize tile origin to a grid so micro-scrolls reuse the cached tile.
        let qx = (padded_x0 / TILE_QUANTUM_PX) * TILE_QUANTUM_PX;
        let qy = (padded_y0 / TILE_QUANTUM_PX) * TILE_QUANTUM_PX;

        let x = qx.min(full_w_u.saturating_sub(1));
        let y = qy.min(full_h_u.saturating_sub(1));
        let wanted_w = (dev_vp_w + TILE_MARGIN_PX * 2 + TILE_QUANTUM_PX).min(MAX_TILE_DIM);
        let wanted_h = (dev_vp_h + TILE_MARGIN_PX * 2 + TILE_QUANTUM_PX).min(MAX_TILE_DIM);

        let width = wanted_w.min(full_w_u.saturating_sub(x)).max(1);
        let height = wanted_h.min(full_h_u.saturating_sub(y)).max(1);

        Some(TileRect {
            x,
            y,
            width,
            height,
        })
    }

    pub fn desired_key_for_page(
        &self,
        page_index: usize,
        zoom: f32,
        scale_factor: f32,
        theme: ReadingTheme,
        preserve_images: bool,
        tile: Option<TileRect>,
    ) -> RenderKey {
        let mut raster_scale = quantize_scale(zoom * scale_factor);
        if tile.is_none()
            && let Some(doc) = &self.doc
            && let Some((pw, ph)) = doc.rotated_page_size(page_index, self.rotation)
        {
            let max_dim = pw.max(ph).max(1.0);
            if max_dim * raster_scale > MAX_FULL_PAGE_DIM {
                raster_scale = quantize_scale((MAX_FULL_PAGE_DIM / max_dim).max(0.05));
            }
        }
        RenderKey::new(
            page_index,
            raster_scale,
            self.rotation,
            theme,
            preserve_images,
            self.render_mode,
            tile,
        )
    }

    /// Computes which pages are currently visible, ensures they are rendered (using cache hits
    /// immediately), and queues prefetches for adjacent pages.
    #[allow(clippy::too_many_arguments)]
    pub fn sync_renders(
        &mut self,
        window: &mut Window,
        avail_w: f32,
        avail_h: f32,
        layout: LayoutMode,
        theme: ReadingTheme,
        preserve_images: bool,
        two_page_cover: bool,
    ) {
        let Some(doc_id) = self.doc.as_ref().map(|d| d.id) else {
            return;
        };
        let page_count = self.doc.as_ref().map_or(0, DocumentState::page_count);
        if page_count == 0 {
            return;
        }
        let scale_factor = window.scale_factor();

        type ActiveRenderList = Vec<(usize, f32, Option<TileRect>)>;
        type PrefetchRenderList = Vec<(usize, f32)>;

        let (visible_pages, prefetch_pages): (ActiveRenderList, PrefetchRenderList) = match layout {
            LayoutMode::Single => {
                let zoom =
                    self.effective_zoom(self.page_index, avail_w, avail_h, layout, two_page_cover);
                let tile = self.desired_tile_for_single_page(
                    self.page_index,
                    zoom,
                    scale_factor,
                    avail_w + VIEWPORT_PADDING,
                    avail_h + VIEWPORT_PADDING,
                );
                let mut active = Vec::new();
                if let Some(t) = tile {
                    // Also ensure a full-page base fallback exists at MAX_FULL_PAGE_DIM
                    // so panning outside the tile never flashes blank.
                    active.push((self.page_index, zoom, Some(t)));
                    if self
                        .page_cache
                        .fallback_full_page(self.page_index)
                        .is_none()
                    {
                        active.push((self.page_index, zoom, None));
                    }
                } else {
                    active.push((self.page_index, zoom, None));
                }

                let mut pf = Vec::new();
                if self.page_index + 1 < page_count {
                    let nz = self.effective_zoom(
                        self.page_index + 1,
                        avail_w,
                        avail_h,
                        layout,
                        two_page_cover,
                    );
                    pf.push((self.page_index + 1, nz));
                }
                if self.page_index > 0 {
                    let pz = self.effective_zoom(
                        self.page_index - 1,
                        avail_w,
                        avail_h,
                        layout,
                        two_page_cover,
                    );
                    pf.push((self.page_index - 1, pz));
                }
                (active, pf)
            }
            LayoutMode::TwoPage => {
                let spread = spread_pages(self.page_index, page_count, two_page_cover);
                let zoom =
                    self.effective_zoom(self.page_index, avail_w, avail_h, layout, two_page_cover);
                let active = spread.iter().map(|&p| (p, zoom, None)).collect();
                let mut pf = Vec::new();
                if let Some(&last) = spread.last() {
                    for p in
                        spread_pages((last + 1).min(page_count - 1), page_count, two_page_cover)
                    {
                        if !spread.contains(&p) {
                            pf.push((p, zoom));
                        }
                    }
                }
                if let Some(&first) = spread.first()
                    && first > 0
                {
                    for p in spread_pages(first - 1, page_count, two_page_cover) {
                        if !spread.contains(&p) {
                            pf.push((p, zoom));
                        }
                    }
                }
                (active, pf)
            }
            LayoutMode::Continuous => {
                let positions = self.continuous_page_positions(avail_w, avail_h);
                let scroll_y = (-f32::from(self.scroll_handle.offset().y)).max(0.0);
                let view_top = scroll_y;
                let view_bottom = scroll_y + avail_h + VIEWPORT_PADDING;

                let mut active = Vec::new();
                let mut first_vis = None;
                let mut last_vis = None;
                let view_mid = 0.5 * (view_top + view_bottom);
                let mut center_page = self.page_index;
                let mut best_dist = f32::INFINITY;

                for (idx, &(top, _, dh, zoom)) in positions.iter().enumerate() {
                    let bottom = top + dh;
                    let mid = 0.5 * (top + bottom);
                    let dist = (mid - view_mid).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        center_page = idx;
                    }
                    if bottom >= view_top - 100.0 && top <= view_bottom + 100.0 {
                        first_vis.get_or_insert(idx);
                        last_vis = Some(idx);
                        active.push((idx, zoom, None));
                    }
                }
                self.page_index = center_page;

                if active.is_empty() && !positions.is_empty() {
                    let idx = self.page_index.min(positions.len() - 1);
                    active.push((idx, positions[idx].3, None));
                    first_vis = Some(idx);
                    last_vis = Some(idx);
                }

                let mut pf = Vec::new();
                if let Some(last) = last_vis
                    && last + 1 < positions.len()
                {
                    pf.push((last + 1, positions[last + 1].3));
                }
                if let Some(first) = first_vis
                    && first > 0
                {
                    pf.push((first - 1, positions[first - 1].3));
                }
                (active, pf)
            }
        };

        let mut missing_active = Vec::new();
        let mut all_desired = Vec::new();
        for (page_idx, zoom, tile) in visible_pages {
            let key = self.desired_key_for_page(
                page_idx,
                zoom,
                scale_factor,
                theme,
                preserve_images,
                tile,
            );
            all_desired.push(key);
            if let Some(cached) = self.page_cache.get(key) {
                let already_shown = if key.tile.is_some() {
                    self.displayed_tile.as_ref().is_some_and(|(k, _)| *k == key)
                } else {
                    self.displayed_full
                        .get(&page_idx)
                        .is_some_and(|(k, _)| *k == key)
                };
                if !already_shown {
                    self.set_displayed_page(key, cached, window);
                }
            } else {
                missing_active.push(key);
            }
        }

        // Drop stale tile if we're no longer in tiled mode.
        let wants_tile = all_desired.iter().any(|k| k.tile.is_some());
        if !wants_tile
            && let Some((old_key, old_page)) = self.displayed_tile.take()
            && !self.page_cache.contains(old_key)
            && let Some(img) = old_page.into_render_image()
        {
            let _ = window.drop_image(img);
        }

        let missing_prefetch: Vec<RenderKey> = prefetch_pages
            .into_iter()
            .map(|(p, z)| {
                self.desired_key_for_page(p, z, scale_factor, theme, preserve_images, None)
            })
            .filter(|k| !self.page_cache.contains(*k))
            .collect();

        if !missing_active.is_empty() {
            if self.last_requested_keys != missing_active {
                self.last_requested_keys = missing_active.clone();
                self.worker
                    .request_renders(doc_id, missing_active, missing_prefetch);
            }
        } else {
            self.last_requested_keys.clear();
            if !missing_prefetch.is_empty() {
                self.worker.queue_prefetch(doc_id, missing_prefetch);
            }
        }
    }

    pub fn ensure_thumbnails_requested(&mut self) {
        if self.thumbnails_requested {
            return;
        }
        let Some(doc) = &self.doc else {
            return;
        };
        self.thumbnails_requested = true;
        let count = doc.page_count();
        // Order thumbnails starting around the current page so visible sidebar items appear first.
        let mut order = Vec::with_capacity(count);
        for i in self.page_index..count {
            order.push(i);
        }
        for i in (0..self.page_index).rev() {
            order.push(i);
        }
        self.worker.request_thumbnails(doc.id, order);
    }

    pub fn ensure_text_extraction_requested(&mut self) {
        if self.text_extraction_requested {
            return;
        }
        let Some(doc) = &self.doc else {
            return;
        };
        self.text_extraction_requested = true;
        let count = doc.page_count();
        let mut order = Vec::with_capacity(count);
        for (i, page) in doc.text_pages.iter().enumerate().skip(self.page_index) {
            if page.is_none() {
                order.push(i);
            }
        }
        for (i, page) in doc.text_pages.iter().enumerate().take(self.page_index) {
            if page.is_none() {
                order.push(i);
            }
        }
        if !order.is_empty() {
            self.worker.request_text_extraction(doc.id, order);
        }
    }

    /// Returns the currently selected text on the active page, if any.
    pub fn selected_text(&self) -> Option<String> {
        let sel = self.selection?;
        let doc = self.doc.as_ref()?;
        let pt = doc.text_pages.get(sel.page_index)?.as_ref()?;
        let (text, _) = pt.selection_slice(sel.anchor, sel.head);
        if text.is_empty() { None } else { Some(text) }
    }
}

/// Returns the 1 or 2 page indices displayed in Two-Page Spread mode.
pub fn spread_pages(page_index: usize, page_count: usize, cover_page: bool) -> Vec<usize> {
    if page_count == 0 {
        return Vec::new();
    }
    let idx = page_index.min(page_count - 1);
    if cover_page {
        if idx == 0 {
            return vec![0];
        }
        let left = if idx % 2 == 1 { idx } else { idx - 1 };
        if left + 1 < page_count {
            vec![left, left + 1]
        } else {
            vec![left]
        }
    } else {
        let left = (idx / 2) * 2;
        if left + 1 < page_count {
            vec![left, left + 1]
        } else {
            vec![left]
        }
    }
}

pub fn clamp_zoom(zoom: f32) -> f32 {
    if zoom.is_finite() {
        zoom.clamp(MIN_ZOOM, MAX_ZOOM)
    } else {
        1.0
    }
}

pub fn compute_fit_zoom(page_w: f32, page_h: f32, avail_w: f32, avail_h: f32) -> f32 {
    if page_w <= 0.0 || page_h <= 0.0 {
        return 1.0;
    }
    clamp_zoom((avail_w / page_w).min(avail_h / page_h))
}

pub fn quantize_scale(scale: f32) -> f32 {
    ((scale * 20.0).round() / 20.0).max(0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_pages_handles_cover_and_non_cover_modes() {
        assert_eq!(spread_pages(0, 5, true), vec![0]);
        assert_eq!(spread_pages(1, 5, true), vec![1, 2]);
        assert_eq!(spread_pages(2, 5, true), vec![1, 2]);
        assert_eq!(spread_pages(3, 5, true), vec![3, 4]);

        assert_eq!(spread_pages(0, 5, false), vec![0, 1]);
        assert_eq!(spread_pages(1, 5, false), vec![0, 1]);
        assert_eq!(spread_pages(4, 5, false), vec![4]);
    }

    #[test]
    fn nav_history_back_and_forward() {
        let mut hist = NavHistory::default();
        hist.push(0);
        hist.push(5);
        assert!(hist.can_back());
        assert!(!hist.can_forward());

        assert_eq!(hist.go_back(12), Some(5));
        assert!(hist.can_forward());
        assert_eq!(hist.go_back(5), Some(0));
        assert!(!hist.can_back());
        assert_eq!(hist.go_forward(0), Some(5));
        assert_eq!(hist.go_forward(5), Some(12));
        assert!(!hist.can_forward());
    }

    #[test]
    fn page_cache_evicts_lru_entry() {
        let mut cache = PageCache::new(2);
        let k1 = RenderKey::new(
            0,
            1.0,
            Rotation::Deg0,
            ReadingTheme::Light,
            false,
            RenderMode::Svg,
            None,
        );
        let k2 = RenderKey::new(
            1,
            1.0,
            Rotation::Deg0,
            ReadingTheme::Light,
            false,
            RenderMode::Svg,
            None,
        );
        let k3 = RenderKey::new(
            2,
            1.0,
            Rotation::Deg0,
            ReadingTheme::Light,
            false,
            RenderMode::Svg,
            None,
        );
        let dummy = || {
            RenderedPage::Svg(Arc::new(gpui::Image::from_bytes(
                gpui::ImageFormat::Svg,
                Vec::new(),
            )))
        };

        cache.insert(k1, dummy());
        cache.insert(k2, dummy());
        assert!(cache.get(k1).is_some());
        cache.insert(k3, dummy());

        assert!(cache.contains(k1));
        assert!(!cache.contains(k2));
        assert!(cache.contains(k3));
    }
}
