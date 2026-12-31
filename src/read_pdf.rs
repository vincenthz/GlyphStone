use std::collections::VecDeque;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};

use gpui::{Image, ImageFormat, ImageSource, RenderImage};
use hayro::vello_cpu::color::palette::css::{TRANSPARENT, WHITE};
use hayro::vello_cpu::peniko::{Fill, ImageAlphaType};
use hayro::vello_cpu::{Pixmap, RasterizerSettings, RenderContext, Resources, TargetInit};
use hayro::{RenderSettings, render_into};
use hayro_interpret::font::GlyphRun;
use hayro_interpret::hayro_syntax::LoadPdfError;
use hayro_interpret::hayro_syntax::page::Page;
use hayro_interpret::kurbo::{Affine, BezPath, Rect};
use hayro_interpret::util::{RectExt, TransformExt};
use hayro_interpret::{
    BlendMode, ClipPath, Context as InterpretContext, Device, DrawMode, DrawProps, FillRule,
    Image as PdfImage, ImageDrawProps, InterpreterCache, InterpreterSettings, SoftMask,
    interpret_page,
};
use hayro_svg::{SvgRenderSettings, convert};
use image::{Frame, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::pdf_meta::{
    DocMetadata, OutlineItem, PageLink, build_page_id_map, extract_all_links, extract_metadata,
    extract_outline,
};
use crate::pdf_text::{PageText, extract_page_text};

/// Pages whose rasterized width & height stay within this bound are rendered whole for fast
/// scrolling and caching. Above this bound, the viewer renders cropped viewport tiles instead.
pub const MAX_FULL_PAGE_DIM: f32 = 2560.0;

/// Hard cap for any single rendered pixmap dimension (full page or viewport tile).
pub const MAX_TILE_DIM: u32 = 4096;

/// Target width in device pixels for sidebar thumbnails.
pub const THUMBNAIL_WIDTH: f32 = 160.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Rotation {
    #[default]
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl Rotation {
    pub fn cw(self) -> Self {
        match self {
            Self::Deg0 => Self::Deg90,
            Self::Deg90 => Self::Deg180,
            Self::Deg180 => Self::Deg270,
            Self::Deg270 => Self::Deg0,
        }
    }

    pub fn ccw(self) -> Self {
        match self {
            Self::Deg0 => Self::Deg270,
            Self::Deg90 => Self::Deg0,
            Self::Deg180 => Self::Deg90,
            Self::Deg270 => Self::Deg180,
        }
    }

    /// Returns `(width, height)` after applying this rotation.
    pub fn rotated_size(self, w: f32, h: f32) -> (f32, f32) {
        match self {
            Self::Deg0 | Self::Deg180 => (w, h),
            Self::Deg90 | Self::Deg270 => (h, w),
        }
    }

    /// Affine transform mapping top-left unrotated page coords `(0..w, 0..h)` into
    /// top-left rotated coords `(0..rot_w, 0..rot_h)`.
    pub fn affine(self, w: f64, h: f64) -> Affine {
        match self {
            Self::Deg0 => Affine::IDENTITY,
            Self::Deg90 => Affine::new([0.0, 1.0, -1.0, 0.0, h, 0.0]),
            Self::Deg180 => Affine::new([-1.0, 0.0, 0.0, -1.0, w, h]),
            Self::Deg270 => Affine::new([0.0, -1.0, 1.0, 0.0, 0.0, w]),
        }
    }

    /// Maps an unrotated rect `[x0, y0, x1, y1]` into rotated page coordinates.
    pub fn transform_rect(self, rect: [f32; 4], w: f32, h: f32) -> [f32; 4] {
        let corners = [
            self.transform_point(rect[0], rect[1], w, h),
            self.transform_point(rect[2], rect[3], w, h),
        ];
        [
            corners[0].0.min(corners[1].0),
            corners[0].1.min(corners[1].1),
            corners[0].0.max(corners[1].0),
            corners[0].1.max(corners[1].1),
        ]
    }

    pub fn transform_point(self, x: f32, y: f32, w: f32, h: f32) -> (f32, f32) {
        match self {
            Self::Deg0 => (x, y),
            Self::Deg90 => (h - y, x),
            Self::Deg180 => (w - x, h - y),
            Self::Deg270 => (y, w - x),
        }
    }

    /// Inverse of `transform_point`: maps rotated page coords back to unrotated page coords.
    pub fn untransform_point(self, rx: f32, ry: f32, w: f32, h: f32) -> (f32, f32) {
        match self {
            Self::Deg0 => (rx, ry),
            Self::Deg90 => (ry, h - rx),
            Self::Deg180 => (w - rx, h - ry),
            Self::Deg270 => (w - ry, rx),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReadingTheme {
    #[default]
    Light,
    Sepia,
    Dark,
    Night,
}

impl ReadingTheme {
    pub fn label(self) -> &'static str {
        match self {
            Self::Light => "Light",
            Self::Sepia => "Sepia",
            Self::Dark => "Dark",
            Self::Night => "Night",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Light => Self::Sepia,
            Self::Sepia => Self::Dark,
            Self::Dark => Self::Night,
            Self::Night => Self::Light,
        }
    }

    /// Returns `true` for themes that invert page colors (`Dark` and `Night`).
    pub fn is_inverted(self) -> bool {
        matches!(self, Self::Dark | Self::Night)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RenderMode {
    #[default]
    Raster,
    Svg,
}

impl RenderMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Raster => "Raster",
            Self::Svg => "SVG",
        }
    }

    pub fn toggled(self) -> Self {
        match self {
            Self::Raster => Self::Svg,
            Self::Svg => Self::Raster,
        }
    }
}

/// Device-pixel crop rectangle within the full rotated+scaled page for high-zoom tiled rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Quantized render key used for caching and matching completed renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderKey {
    pub page_index: usize,
    /// Raster scale quantized in thousandths (`(scale * 1000.0).round()`), or `0` for SVG.
    pub scale_milli: u32,
    pub rotation: Rotation,
    pub theme: ReadingTheme,
    pub preserve_images: bool,
    pub mode: RenderMode,
    pub tile: Option<TileRect>,
}

impl RenderKey {
    pub fn new(
        page_index: usize,
        raster_scale: f32,
        rotation: Rotation,
        theme: ReadingTheme,
        preserve_images: bool,
        mode: RenderMode,
        tile: Option<TileRect>,
    ) -> Self {
        let (scale_milli, tile) = match mode {
            RenderMode::Raster => ((raster_scale.max(0.05) * 1000.0).round() as u32, tile),
            RenderMode::Svg => (0, None),
        };
        Self {
            page_index,
            scale_milli,
            rotation,
            theme,
            preserve_images: preserve_images && theme.is_inverted(),
            mode,
            tile,
        }
    }

    pub fn raster_scale(self) -> f32 {
        (self.scale_milli as f32 / 1000.0).max(0.05)
    }
}

#[derive(Clone)]
pub enum RenderedPage {
    Raster(Arc<RenderImage>),
    Svg(Arc<Image>),
}

impl RenderedPage {
    pub fn as_image_source(&self) -> ImageSource {
        match self {
            Self::Raster(image) => ImageSource::Render(image.clone()),
            Self::Svg(image) => ImageSource::Image(image.clone()),
        }
    }

    pub fn into_render_image(self) -> Option<Arc<RenderImage>> {
        match self {
            Self::Raster(image) => Some(image),
            Self::Svg(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    Png,
    Svg,
}

pub enum WorkerEvent {
    Loaded {
        doc_id: u64,
        path: PathBuf,
        blake2b256: String,
        page_sizes: Vec<(f32, f32)>,
        metadata: Box<DocMetadata>,
        outline: Vec<OutlineItem>,
        links: Vec<Vec<PageLink>>,
        keep_state: bool,
    },
    PasswordRequired {
        doc_id: u64,
        path: PathBuf,
        wrong_password: bool,
    },
    LoadFailed {
        doc_id: u64,
        path: PathBuf,
        error: String,
    },
    Rendered {
        doc_id: u64,
        key: RenderKey,
        page: RenderedPage,
    },
    RenderFailed {
        doc_id: u64,
        key: RenderKey,
        error: String,
    },
    ThumbnailRendered {
        doc_id: u64,
        page_index: usize,
        image: Arc<RenderImage>,
    },
    PageTextExtracted {
        doc_id: u64,
        page_index: usize,
        text: PageText,
    },
    Exported {
        path: PathBuf,
    },
    ExportFailed {
        error: String,
    },
}

struct LoadRequest {
    doc_id: u64,
    path: PathBuf,
    password: Option<String>,
    keep_state: bool,
}

#[derive(Clone, Copy, Debug)]
struct RenderRequest {
    doc_id: u64,
    key: RenderKey,
}

pub struct ExportRequest {
    pub doc_id: u64,
    pub page_index: usize,
    pub rotation: Rotation,
    pub theme: ReadingTheme,
    pub preserve_images: bool,
    pub format: ExportFormat,
    pub scale: f32,
    pub output_path: PathBuf,
}

struct Mailbox {
    pending_load: Option<LoadRequest>,
    /// Active visible pages to render immediately (supports single, spread, and continuous).
    active_renders: VecDeque<RenderRequest>,
    prefetch_queue: VecDeque<RenderRequest>,
    thumbnail_queue: VecDeque<(u64, usize)>,
    text_queue: VecDeque<(u64, usize)>,
    pending_export: Option<ExportRequest>,
    shutdown: bool,
}

impl Mailbox {
    fn new() -> Self {
        Self {
            pending_load: None,
            active_renders: VecDeque::new(),
            prefetch_queue: VecDeque::new(),
            thumbnail_queue: VecDeque::new(),
            text_queue: VecDeque::new(),
            pending_export: None,
            shutdown: false,
        }
    }
}

struct ChannelState<T> {
    queue: VecDeque<T>,
    waker: Option<Waker>,
    closed: bool,
}

pub struct AsyncSender<T> {
    state: Arc<Mutex<ChannelState<T>>>,
}

pub struct AsyncReceiver<T> {
    state: Arc<Mutex<ChannelState<T>>>,
}

impl<T> AsyncSender<T> {
    fn send(&self, value: T) {
        let waker = {
            let mut state = self.state.lock().unwrap();
            if state.closed {
                return;
            }
            state.queue.push_back(value);
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

impl<T> Drop for AsyncSender<T> {
    fn drop(&mut self) {
        let waker = {
            let mut state = self.state.lock().unwrap();
            state.closed = true;
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

impl<T> AsyncReceiver<T> {
    pub fn recv(&self) -> RecvFuture<'_, T> {
        RecvFuture { receiver: self }
    }
}

pub struct RecvFuture<'a, T> {
    receiver: &'a AsyncReceiver<T>,
}

impl<T> Future for RecvFuture<'_, T> {
    type Output = Option<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.receiver.state.lock().unwrap();
        if let Some(value) = state.queue.pop_front() {
            Poll::Ready(Some(value))
        } else if state.closed {
            Poll::Ready(None)
        } else {
            state.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

fn async_channel<T>() -> (AsyncSender<T>, AsyncReceiver<T>) {
    let state = Arc::new(Mutex::new(ChannelState {
        queue: VecDeque::new(),
        waker: None,
        closed: false,
    }));
    (
        AsyncSender {
            state: Arc::clone(&state),
        },
        AsyncReceiver { state },
    )
}

/// Dedicated background worker owning a parsed `Pdf` and its `hayro` caches on the stack.
pub struct PdfWorker {
    mailbox: Arc<(Mutex<Mailbox>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl PdfWorker {
    pub fn spawn() -> (Self, AsyncReceiver<WorkerEvent>) {
        let mailbox = Arc::new((Mutex::new(Mailbox::new()), Condvar::new()));
        let (tx, rx) = async_channel();

        let worker_mailbox = Arc::clone(&mailbox);
        let thread = thread::Builder::new()
            .name("pdf-worker".into())
            .spawn(move || worker_loop(worker_mailbox, tx))
            .expect("failed to spawn pdf worker thread");

        (
            Self {
                mailbox,
                thread: Some(thread),
            },
            rx,
        )
    }

    pub fn load(&self, doc_id: u64, path: PathBuf, password: Option<String>, keep_state: bool) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.pending_load = Some(LoadRequest {
            doc_id,
            path,
            password,
            keep_state,
        });
        mb.active_renders.clear();
        mb.prefetch_queue.clear();
        mb.thumbnail_queue.clear();
        mb.text_queue.clear();
        cvar.notify_one();
    }

    /// Replaces the current active render batch and prefetch queue.
    pub fn request_renders(&self, doc_id: u64, active: Vec<RenderKey>, prefetch: Vec<RenderKey>) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.active_renders.clear();
        for key in active {
            mb.active_renders.push_back(RenderRequest { doc_id, key });
        }
        mb.prefetch_queue.clear();
        for key in prefetch {
            mb.prefetch_queue.push_back(RenderRequest { doc_id, key });
        }
        cvar.notify_one();
    }

    pub fn queue_prefetch(&self, doc_id: u64, prefetch: Vec<RenderKey>) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.prefetch_queue.clear();
        for key in prefetch {
            mb.prefetch_queue.push_back(RenderRequest { doc_id, key });
        }
        cvar.notify_one();
    }

    pub fn request_thumbnails(&self, doc_id: u64, pages: Vec<usize>) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.thumbnail_queue.clear();
        for page_index in pages {
            mb.thumbnail_queue.push_back((doc_id, page_index));
        }
        cvar.notify_one();
    }

    pub fn request_text_extraction(&self, doc_id: u64, pages: Vec<usize>) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.text_queue.clear();
        for page_index in pages {
            mb.text_queue.push_back((doc_id, page_index));
        }
        cvar.notify_one();
    }

    pub fn export_page(&self, request: ExportRequest) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.pending_export = Some(request);
        cvar.notify_one();
    }
}

impl Drop for PdfWorker {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.mailbox;
            let mut mb = lock.lock().unwrap();
            mb.shutdown = true;
            cvar.notify_one();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

enum WorkerJob {
    Render(RenderRequest),
    Export(ExportRequest),
    Thumbnail(usize),
    ExtractText(usize),
}

fn worker_loop(mailbox: Arc<(Mutex<Mailbox>, Condvar)>, tx: AsyncSender<WorkerEvent>) {
    let (lock, cvar) = &*mailbox;

    loop {
        let load_req = {
            let mut mb = lock.lock().unwrap();
            loop {
                if mb.shutdown {
                    return;
                }
                if let Some(load) = mb.pending_load.take() {
                    break load;
                }
                mb.active_renders.clear();
                mb.prefetch_queue.clear();
                mb.thumbnail_queue.clear();
                mb.text_queue.clear();
                mb.pending_export = None;
                mb = cvar.wait(mb).unwrap();
            }
        };

        let doc_id = load_req.doc_id;
        log::info!("Loading PDF: {}", load_req.path.display());

        let data = match std::fs::read(&load_req.path) {
            Ok(bytes) => Arc::new(bytes),
            Err(err) => {
                tx.send(WorkerEvent::LoadFailed {
                    doc_id,
                    path: load_req.path,
                    error: format!("Failed to read file: {err}"),
                });
                continue;
            }
        };
        let file_size_bytes = data.len() as u64;
        let blake2b256 = crate::pdf_store::blake2b256_hex(&data);

        let password_str = load_req.password.as_deref().unwrap_or("");
        let pdf = match hayro::hayro_syntax::Pdf::new_with_password(data, password_str) {
            Ok(pdf) => pdf,
            Err(LoadPdfError::Decryption(_)) => {
                tx.send(WorkerEvent::PasswordRequired {
                    doc_id,
                    path: load_req.path,
                    wrong_password: load_req.password.is_some(),
                });
                continue;
            }
            Err(err) => {
                tx.send(WorkerEvent::LoadFailed {
                    doc_id,
                    path: load_req.path,
                    error: format!("Failed to parse PDF: {err}"),
                });
                continue;
            }
        };

        let page_sizes: Vec<(f32, f32)> = pdf
            .pages()
            .iter()
            .map(|page| page.render_dimensions())
            .collect();
        let metadata = extract_metadata(&pdf, file_size_bytes);
        let page_ids = build_page_id_map(&pdf);
        let outline = extract_outline(&pdf, &page_ids);
        let links = extract_all_links(&pdf, &page_ids);

        tx.send(WorkerEvent::Loaded {
            doc_id,
            path: load_req.path,
            blake2b256,
            page_sizes,
            metadata: Box::new(metadata),
            outline,
            links,
            keep_state: load_req.keep_state,
        });

        let interpreter_settings = InterpreterSettings::default();
        let raster_cache = hayro::RenderCache::new();
        let svg_cache = hayro_svg::RenderCache::new();
        let text_cache = InterpreterCache::new();

        loop {
            let job = {
                let mut mb = lock.lock().unwrap();
                loop {
                    if mb.shutdown {
                        return;
                    }
                    if mb.pending_load.is_some() {
                        break None;
                    }
                    if let Some(exp) = mb.pending_export.take() {
                        if exp.doc_id == doc_id {
                            break Some(WorkerJob::Export(exp));
                        }
                        continue;
                    }
                    if let Some(req) = mb.active_renders.pop_front() {
                        if req.doc_id == doc_id {
                            break Some(WorkerJob::Render(req));
                        }
                        continue;
                    }
                    if let Some(req) = mb.prefetch_queue.pop_front() {
                        if req.doc_id == doc_id {
                            break Some(WorkerJob::Render(req));
                        }
                        continue;
                    }
                    if let Some((tid, page_index)) = mb.thumbnail_queue.pop_front() {
                        if tid == doc_id {
                            break Some(WorkerJob::Thumbnail(page_index));
                        }
                        continue;
                    }
                    if let Some((tid, page_index)) = mb.text_queue.pop_front() {
                        if tid == doc_id {
                            break Some(WorkerJob::ExtractText(page_index));
                        }
                        continue;
                    }
                    mb = cvar.wait(mb).unwrap();
                }
            };

            let Some(job) = job else {
                break;
            };

            match job {
                WorkerJob::Render(req) => {
                    let Some(page) = pdf.pages().get(req.key.page_index) else {
                        tx.send(WorkerEvent::RenderFailed {
                            doc_id,
                            key: req.key,
                            error: format!("Page {} is out of range", req.key.page_index + 1),
                        });
                        continue;
                    };

                    let result = match req.key.mode {
                        RenderMode::Raster => render_page_raster(
                            page,
                            &raster_cache,
                            &text_cache,
                            &interpreter_settings,
                            req.key.raster_scale(),
                            req.key.rotation,
                            req.key.theme,
                            req.key.preserve_images,
                            req.key.tile,
                        )
                        .map(RenderedPage::Raster),
                        RenderMode::Svg => {
                            let svg = convert(
                                page,
                                &svg_cache,
                                &interpreter_settings,
                                &SvgRenderSettings::default(),
                            );
                            Ok(RenderedPage::Svg(Arc::new(Image::from_bytes(
                                ImageFormat::Svg,
                                svg.into_bytes(),
                            ))))
                        }
                    };

                    match result {
                        Ok(rendered) => tx.send(WorkerEvent::Rendered {
                            doc_id,
                            key: req.key,
                            page: rendered,
                        }),
                        Err(err) => tx.send(WorkerEvent::RenderFailed {
                            doc_id,
                            key: req.key,
                            error: err.to_string(),
                        }),
                    }
                }
                WorkerJob::Thumbnail(page_index) => {
                    let Some(page) = pdf.pages().get(page_index) else {
                        continue;
                    };
                    let (w, _h) = page.render_dimensions();
                    let scale = (THUMBNAIL_WIDTH / w.max(1.0)).clamp(0.05, 1.0);
                    if let Ok(image) = render_page_raster(
                        page,
                        &raster_cache,
                        &text_cache,
                        &interpreter_settings,
                        scale,
                        Rotation::Deg0,
                        ReadingTheme::Light,
                        false,
                        None,
                    ) {
                        tx.send(WorkerEvent::ThumbnailRendered {
                            doc_id,
                            page_index,
                            image,
                        });
                    }
                }
                WorkerJob::ExtractText(page_index) => {
                    let Some(page) = pdf.pages().get(page_index) else {
                        continue;
                    };
                    let text = extract_page_text(page, &text_cache, &interpreter_settings);
                    tx.send(WorkerEvent::PageTextExtracted {
                        doc_id,
                        page_index,
                        text,
                    });
                }
                WorkerJob::Export(exp) => {
                    let Some(page) = pdf.pages().get(exp.page_index) else {
                        tx.send(WorkerEvent::ExportFailed {
                            error: "Page out of range".into(),
                        });
                        continue;
                    };
                    let res = match exp.format {
                        ExportFormat::Png => export_page_png(
                            page,
                            &raster_cache,
                            &text_cache,
                            &interpreter_settings,
                            exp.scale,
                            exp.rotation,
                            exp.theme,
                            exp.preserve_images,
                            &exp.output_path,
                        ),
                        ExportFormat::Svg => {
                            let svg = convert(
                                page,
                                &svg_cache,
                                &interpreter_settings,
                                &SvgRenderSettings::default(),
                            );
                            std::fs::write(&exp.output_path, svg.into_bytes())
                                .map_err(|e| anyhow::anyhow!("Failed to write SVG: {e}"))
                        }
                    };
                    match res {
                        Ok(()) => tx.send(WorkerEvent::Exported {
                            path: exp.output_path,
                        }),
                        Err(err) => tx.send(WorkerEvent::ExportFailed {
                            error: err.to_string(),
                        }),
                    }
                }
            }
        }
    }
}

/// Lightweight `hayro_interpret::Device` that records the exact clipped footprint of every
/// raster image (`PdfImage::Raster`) on a page, ignoring text, vector paths, and stencil masks.
struct ImageMaskDevice<'r> {
    ctx: &'r mut RenderContext,
    has_raster_image: bool,
}

impl<'a> Device<'a> for ImageMaskDevice<'_> {
    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {}
    fn draw_rect(&mut self, _: &Rect, _: DrawProps<'a>, _: &DrawMode) {}
    fn draw_glyph_run(&mut self, _: &GlyphRun<'_, 'a>, _: DrawProps<'a>, _: &DrawMode) {}

    fn push_clip_path(&mut self, clip_path: &ClipPath) {
        let old_transform = *self.ctx.transform();
        let fill = match clip_path.fill {
            FillRule::NonZero => Fill::NonZero,
            FillRule::EvenOdd => Fill::EvenOdd,
        };
        self.ctx.set_fill_rule(fill);
        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.push_clip_path(&clip_path.path);
        self.ctx.set_transform(old_transform);
    }

    fn push_clip_rect(&mut self, rect: &Rect) {
        let old_transform = *self.ctx.transform();
        self.ctx.set_fill_rule(Fill::NonZero);
        self.ctx.set_transform(Affine::IDENTITY);
        self.ctx.push_clip_rect(rect);
        self.ctx.set_transform(old_transform);
    }

    fn pop_clip(&mut self) {
        self.ctx.pop_clip();
    }

    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }

    fn pop_transparency_group(&mut self) {}

    fn draw_image(&mut self, image: PdfImage<'a, '_>, props: ImageDrawProps<'a>) {
        // Stencil images are monochrome masks painted with the current text/vector fill color
        // (e.g. Type3 glyphs or icons) and should invert with text. Preserve only raster images.
        if !matches!(image, PdfImage::Raster(_)) {
            return;
        }
        let local = Rect::new(0.0, 0.0, image.width() as f64, image.height() as f64);
        let target = Rect::new(0.0, 0.0, self.ctx.width() as f64, self.ctx.height() as f64);
        if !props.transform.transform_rect_bbox(local).overlaps(target) {
            return;
        }
        self.has_raster_image = true;
        self.ctx.set_transform(props.transform);
        self.ctx.set_paint(WHITE);
        self.ctx.fill_rect(&local);
    }
}

/// Computes the page/tile viewport geometry `(ctx_w, ctx_h, transform)` shared by the full
/// rasterizer and the optional raster-image mask pass.
fn compute_render_geometry(
    page: &Page<'_>,
    desired_scale: f32,
    rotation: Rotation,
    tile: Option<TileRect>,
) -> (u16, u16, Affine) {
    let (raw_w, raw_h) = page.render_dimensions();
    let (rot_w, rot_h) = rotation.rotated_size(raw_w, raw_h);
    let scale = clamp_raster_scale(rot_w, rot_h, desired_scale, tile.is_some());

    let (ctx_w, ctx_h, offset_x, offset_y) = if let Some(t) = tile {
        let w = t.width.clamp(1, MAX_TILE_DIM) as u16;
        let h = t.height.clamp(1, MAX_TILE_DIM) as u16;
        (w, h, f64::from(t.x), f64::from(t.y))
    } else {
        let w = ((rot_w * scale).round() as u32).clamp(1, MAX_TILE_DIM) as u16;
        let h = ((rot_h * scale).round() as u32).clamp(1, MAX_TILE_DIM) as u16;
        (w, h, 0.0, 0.0)
    };

    let base_transform = Affine::scale(f64::from(scale))
        * rotation.affine(f64::from(raw_w), f64::from(raw_h))
        * page.initial_transform(true).to_kurbo();
    let transform = Affine::translate((-offset_x, -offset_y)) * base_transform;
    (ctx_w, ctx_h, transform)
}

/// Renders a matching-size RGBA mask where `alpha > 0` marks pixels belonging to PDF raster
/// images. Returns `None` without rasterizing when the page/tile contains no raster images.
fn render_image_mask<'a>(
    page: &'a Page<'a>,
    interpreter_cache: &InterpreterCache<'a>,
    interpreter_settings: &InterpreterSettings,
    ctx_w: u16,
    ctx_h: u16,
    transform: Affine,
) -> Option<Vec<u8>> {
    let mut mask_ctx = RenderContext::new(ctx_w, ctx_h);
    let target = Rect::new(0.0, 0.0, ctx_w as f64, ctx_h as f64);
    let mut state = InterpretContext::new(
        transform,
        target,
        interpreter_cache,
        page.xref(),
        interpreter_settings.clone(),
    );
    let mut device = ImageMaskDevice {
        ctx: &mut mask_ctx,
        has_raster_image: false,
    };

    let crop_box = page.intersected_crop_box().to_kurbo();
    let [a, b, c, d, _, _] = transform.as_coeffs();
    let axis_aligned = (b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0);
    let mapped_crop_box = transform
        .transform_rect_bbox(crop_box)
        .inflate(1.0 / 256.0, 1.0 / 256.0);
    let clip_crop_box = !axis_aligned || !mapped_crop_box.contains_rect(target);

    if clip_crop_box {
        device.ctx.set_transform(transform);
        device.ctx.push_clip_rect(&crop_box);
    }

    interpret_page(page, &mut state, &mut device);

    if clip_crop_box {
        device.pop_clip();
    }

    if !device.has_raster_image {
        return None;
    }

    mask_ctx.flush();
    let mut mask_pixmap = Pixmap::new(ctx_w, ctx_h);
    mask_ctx.render_with(
        &mut mask_pixmap,
        &mut Resources::default(),
        RasterizerSettings {
            target_init: TargetInit::Clear(TRANSPARENT),
            ..Default::default()
        },
    );
    Some(mask_pixmap.take_rgba8(ImageAlphaType::Alpha))
}

/// Renders either the full page or a cropped `TileRect` using `hayro::render_into`, returning the
/// rendered pixmap alongside the geometry used (for optional image-preservation masking).
fn render_to_pixmap<'a>(
    page: &'a Page<'a>,
    cache: &hayro::RenderCache<'a>,
    interpreter_settings: &InterpreterSettings,
    desired_scale: f32,
    rotation: Rotation,
    tile: Option<TileRect>,
) -> anyhow::Result<(Pixmap, u16, u16, Affine)> {
    let (ctx_w, ctx_h, transform) = compute_render_geometry(page, desired_scale, rotation, tile);

    let mut ctx = RenderContext::new(ctx_w, ctx_h);
    render_into(
        page,
        cache,
        interpreter_settings,
        &RenderSettings::default(),
        &mut ctx,
        transform,
    );
    ctx.flush();

    let mut pixmap = Pixmap::new(ctx.width(), ctx.height());
    ctx.render_with(
        &mut pixmap,
        &mut Resources::default(),
        RasterizerSettings {
            target_init: TargetInit::Clear(WHITE),
            ..Default::default()
        },
    );
    Ok((pixmap, ctx_w, ctx_h, transform))
}

#[allow(clippy::too_many_arguments)]
fn render_page_raster<'a>(
    page: &'a Page<'a>,
    cache: &hayro::RenderCache<'a>,
    interpreter_cache: &InterpreterCache<'a>,
    interpreter_settings: &InterpreterSettings,
    desired_scale: f32,
    rotation: Rotation,
    theme: ReadingTheme,
    preserve_images: bool,
    tile: Option<TileRect>,
) -> anyhow::Result<Arc<RenderImage>> {
    let (pixmap, ctx_w, ctx_h, transform) = render_to_pixmap(
        page,
        cache,
        interpreter_settings,
        desired_scale,
        rotation,
        tile,
    )?;
    let width = u32::from(pixmap.width());
    let height = u32::from(pixmap.height());
    if width == 0 || height == 0 {
        anyhow::bail!("rendered pixmap has zero dimensions ({width}x{height})");
    }

    let image_mask = if preserve_images && theme.is_inverted() {
        render_image_mask(
            page,
            interpreter_cache,
            interpreter_settings,
            ctx_w,
            ctx_h,
            transform,
        )
    } else {
        None
    };

    let mut bytes = pixmap.take_rgba8(ImageAlphaType::Alpha);
    rgba_to_bgra_with_theme_in_place(&mut bytes, theme, image_mask.as_deref());

    let buffer = RgbaImage::from_raw(width, height, bytes)
        .ok_or_else(|| anyhow::anyhow!("pixmap byte length mismatch for {width}x{height}"))?;
    Ok(Arc::new(RenderImage::new([Frame::new(buffer)])))
}

#[allow(clippy::too_many_arguments)]
fn export_page_png<'a>(
    page: &'a Page<'a>,
    cache: &hayro::RenderCache<'a>,
    interpreter_cache: &InterpreterCache<'a>,
    interpreter_settings: &InterpreterSettings,
    scale: f32,
    rotation: Rotation,
    theme: ReadingTheme,
    preserve_images: bool,
    output_path: &PathBuf,
) -> anyhow::Result<()> {
    let (pixmap, ctx_w, ctx_h, transform) =
        render_to_pixmap(page, cache, interpreter_settings, scale, rotation, None)?;
    if theme != ReadingTheme::Light {
        let image_mask = if preserve_images && theme.is_inverted() {
            render_image_mask(
                page,
                interpreter_cache,
                interpreter_settings,
                ctx_w,
                ctx_h,
                transform,
            )
        } else {
            None
        };
        let (pw, ph) = (pixmap.width(), pixmap.height());
        let mut rgba = pixmap.take_rgba8(ImageAlphaType::Alpha);
        apply_theme_rgba_in_place(&mut rgba, theme, image_mask.as_deref());
        let themed = hayro::vello_cpu::Pixmap::from_parts(
            rgba,
            pw,
            ph,
            hayro::vello_cpu::PixelMetadata::new(ImageAlphaType::Alpha, false),
        );
        let png = themed
            .into_png()
            .map_err(|e| anyhow::anyhow!("PNG encoding failed: {e:?}"))?;
        std::fs::write(output_path, png)?;
        return Ok(());
    }
    let png = pixmap
        .into_png()
        .map_err(|e| anyhow::anyhow!("PNG encoding failed: {e:?}"))?;
    std::fs::write(output_path, png)?;
    Ok(())
}

/// Clamps raster scale so output dimensions stay valid (`>= 1px` and bounded).
pub fn clamp_raster_scale(
    page_width: f32,
    page_height: f32,
    desired_scale: f32,
    is_tiled: bool,
) -> f32 {
    let max_dim = page_width.max(page_height).max(1.0);
    let min_dim = page_width.min(page_height).max(1.0);
    let cap = if is_tiled {
        32768.0
    } else {
        MAX_TILE_DIM as f32
    };
    let max_scale = (cap / max_dim).max(0.05);
    let min_scale = (1.0 / min_dim).max(0.05);
    desired_scale.clamp(min_scale, max_scale)
}

#[inline]
fn blend_u8(inverted: u8, original: u8, keep_alpha: u8) -> u8 {
    match keep_alpha {
        0 => inverted,
        255 => original,
        a => {
            let a16 = u16::from(a);
            let inv_a16 = 255 - a16;
            ((u16::from(original) * a16 + u16::from(inverted) * inv_a16 + 127) / 255) as u8
        }
    }
}

/// Converts RGBA pixels in place to BGRA for GPUI while applying the selected reading theme.
/// When `image_mask` is `Some` (same RGBA length as `bytes`), pixels with non-zero mask alpha
/// keep their original un-inverted RGB colors in `Dark` and `Night` modes.
pub fn rgba_to_bgra_with_theme_in_place(
    bytes: &mut [u8],
    theme: ReadingTheme,
    image_mask: Option<&[u8]>,
) {
    match theme {
        ReadingTheme::Light => {
            for px in bytes.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        ReadingTheme::Sepia => {
            for px in bytes.as_chunks_mut::<4>().0 {
                let r = ((u16::from(px[0]) * 246) / 255) as u8;
                let g = ((u16::from(px[1]) * 236) / 255) as u8;
                let b = ((u16::from(px[2]) * 212) / 255) as u8;
                px[0] = b;
                px[1] = g;
                px[2] = r;
            }
        }
        ReadingTheme::Dark | ReadingTheme::Night => {
            let invert = if theme == ReadingTheme::Night {
                invert_night_mode
            } else {
                invert_luminance_preserving_hue
            };
            if let Some(mask) = image_mask
                && mask.len() == bytes.len()
            {
                for (px, mpx) in bytes
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(mask.as_chunks::<4>().0.iter())
                {
                    let keep = mpx[3];
                    let (orig_r, orig_g, orig_b) = (px[0], px[1], px[2]);
                    let (r, g, b) = if keep == 255 {
                        (orig_r, orig_g, orig_b)
                    } else {
                        let (ir, ig, ib) = invert(orig_r, orig_g, orig_b);
                        (
                            blend_u8(ir, orig_r, keep),
                            blend_u8(ig, orig_g, keep),
                            blend_u8(ib, orig_b, keep),
                        )
                    };
                    px[0] = b;
                    px[1] = g;
                    px[2] = r;
                }
            } else {
                for px in bytes.as_chunks_mut::<4>().0 {
                    let (r, g, b) = invert(px[0], px[1], px[2]);
                    px[0] = b;
                    px[1] = g;
                    px[2] = r;
                }
            }
        }
    }
}

fn apply_theme_rgba_in_place(bytes: &mut [u8], theme: ReadingTheme, image_mask: Option<&[u8]>) {
    match theme {
        ReadingTheme::Light => {}
        ReadingTheme::Sepia => {
            for px in bytes.as_chunks_mut::<4>().0 {
                px[0] = ((u16::from(px[0]) * 246) / 255) as u8;
                px[1] = ((u16::from(px[1]) * 236) / 255) as u8;
                px[2] = ((u16::from(px[2]) * 212) / 255) as u8;
            }
        }
        ReadingTheme::Dark | ReadingTheme::Night => {
            let invert = if theme == ReadingTheme::Night {
                invert_night_mode
            } else {
                invert_luminance_preserving_hue
            };
            if let Some(mask) = image_mask
                && mask.len() == bytes.len()
            {
                for (px, mpx) in bytes
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(mask.as_chunks::<4>().0.iter())
                {
                    let keep = mpx[3];
                    if keep == 255 {
                        continue;
                    }
                    let (orig_r, orig_g, orig_b) = (px[0], px[1], px[2]);
                    let (ir, ig, ib) = invert(orig_r, orig_g, orig_b);
                    px[0] = blend_u8(ir, orig_r, keep);
                    px[1] = blend_u8(ig, orig_g, keep);
                    px[2] = blend_u8(ib, orig_b, keep);
                }
            } else {
                for px in bytes.as_chunks_mut::<4>().0 {
                    let (r, g, b) = invert(px[0], px[1], px[2]);
                    px[0] = r;
                    px[1] = g;
                    px[2] = b;
                }
            }
        }
    }
}

/// Soft dark-mode transform: inverts perceived lightness while keeping color hue intact,
/// remapping pure white -> `#1c1c20` and pure black -> `#e8e8ec`.
fn invert_luminance_preserving_hue(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rf = f32::from(r) / 255.0;
    let gf = f32::from(g) / 255.0;
    let bf = f32::from(b) / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let l = 0.5 * (max + min);

    // Map lightness: 1.0 (white paper) -> 0.115 (dark charcoal), 0.0 (black ink) -> 0.91.
    let target_l = 0.91 - l * 0.795;
    let delta = target_l - l;

    let out_r = (rf + delta).clamp(0.0, 1.0);
    let out_g = (gf + delta).clamp(0.0, 1.0);
    let out_b = (bf + delta).clamp(0.0, 1.0);

    (
        (out_r * 255.0).round() as u8,
        (out_g * 255.0).round() as u8,
        (out_b * 255.0).round() as u8,
    )
}

/// True night-mode transform: inverts lightness fully so white backgrounds (`#ffffff`) become
/// pure black (`#000000`) and black ink (`#000000`) becomes pure white (`#ffffff`), while
/// keeping chromatic hues natural.
fn invert_night_mode(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let rf = f32::from(r) / 255.0;
    let gf = f32::from(g) / 255.0;
    let bf = f32::from(b) / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let l = 0.5 * (max + min);

    let target_l = 1.0 - l;
    let delta = target_l - l;

    let out_r = (rf + delta).clamp(0.0, 1.0);
    let out_g = (gf + delta).clamp(0.0, 1.0);
    let out_b = (bf + delta).clamp(0.0, 1.0);

    (
        (out_r * 255.0).round() as u8,
        (out_g * 255.0).round() as u8,
        (out_b * 255.0).round() as u8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_point_round_trips() {
        let (w, h) = (612.0_f32, 792.0_f32);
        let (x, y) = (123.5_f32, 456.25_f32);
        for rot in [
            Rotation::Deg0,
            Rotation::Deg90,
            Rotation::Deg180,
            Rotation::Deg270,
        ] {
            let (rx, ry) = rot.transform_point(x, y, w, h);
            let (ux, uy) = rot.untransform_point(rx, ry, w, h);
            assert!((ux - x).abs() < 1e-4, "failed x for {rot:?}");
            assert!((uy - y).abs() < 1e-4, "failed y for {rot:?}");
        }
    }

    #[test]
    fn clamps_scale_for_full_vs_tiled() {
        let full = clamp_raster_scale(4000.0, 2000.0, 4.0, false);
        assert!((full * 4000.0 - MAX_TILE_DIM as f32).abs() < 1.0);

        let tiled = clamp_raster_scale(612.0, 792.0, 16.0, true);
        assert!((tiled - 16.0).abs() < 1e-4);
    }

    #[test]
    fn swaps_rgba_to_bgra_and_applies_dark_and_night_themes() {
        let mut light = vec![10, 20, 30, 255];
        rgba_to_bgra_with_theme_in_place(&mut light, ReadingTheme::Light, None);
        assert_eq!(light, vec![30, 20, 10, 255]);

        let mut white_dark = vec![255, 255, 255, 255];
        rgba_to_bgra_with_theme_in_place(&mut white_dark, ReadingTheme::Dark, None);
        assert!(white_dark[0] < 45 && white_dark[1] < 45 && white_dark[2] < 45);

        let mut black_dark = vec![0, 0, 0, 255];
        rgba_to_bgra_with_theme_in_place(&mut black_dark, ReadingTheme::Dark, None);
        assert!(black_dark[0] > 210 && black_dark[1] > 210 && black_dark[2] > 210);

        // Night mode maps pure white background -> pure black (#000000) and black -> pure white (#ffffff).
        let mut white_night = vec![255, 255, 255, 255];
        rgba_to_bgra_with_theme_in_place(&mut white_night, ReadingTheme::Night, None);
        assert_eq!(white_night, vec![0, 0, 0, 255]);

        let mut black_night = vec![0, 0, 0, 255];
        rgba_to_bgra_with_theme_in_place(&mut black_night, ReadingTheme::Night, None);
        assert_eq!(black_night, vec![255, 255, 255, 255]);
    }

    #[test]
    fn night_mode_image_mask_preserves_raster_image_pixels() {
        // Two pixels: pixel 0 is page background (white, mask alpha = 0 -> invert to black);
        // pixel 1 is inside a raster image (warm orange, mask alpha = 255 -> keep original).
        let mut pixels = vec![255, 255, 255, 255, 220, 120, 40, 255];
        let mask = vec![0, 0, 0, 0, 255, 255, 255, 255];
        rgba_to_bgra_with_theme_in_place(&mut pixels, ReadingTheme::Night, Some(&mask));

        // Pixel 0 (BGRA): pure black
        assert_eq!(&pixels[0..4], &[0, 0, 0, 255]);
        // Pixel 1 (BGRA): original RGB (220, 120, 40) swapped to BGRA (40, 120, 220)
        assert_eq!(&pixels[4..8], &[40, 120, 220, 255]);
    }

    #[test]
    fn worker_reports_load_failure_and_shuts_down_cleanly() {
        let (worker, rx) = PdfWorker::spawn();
        worker.load(
            1,
            PathBuf::from("/nonexistent/does-not-exist-glyphstone.pdf"),
            None,
            false,
        );

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let received = loop {
            {
                let mut state = rx.state.lock().unwrap();
                if let Some(ev) = state.queue.pop_front() {
                    break Some(ev);
                }
            }
            if std::time::Instant::now() >= deadline {
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };

        assert!(matches!(
            received,
            Some(WorkerEvent::LoadFailed { doc_id: 1, .. })
        ));
        drop(worker);
    }
}
