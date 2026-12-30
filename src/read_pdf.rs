use std::collections::VecDeque;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};

use gpui::{Image, ImageFormat, ImageSource, RenderImage};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::vello_cpu::peniko::ImageAlphaType;
use hayro::{PixmapSettings, RenderSettings, render};
use hayro_interpret::InterpreterSettings;
use hayro_interpret::hayro_syntax::page::Page;
use hayro_svg::{SvgRenderSettings, convert};
use image::{Frame, RgbaImage};

/// Maximum width or height (in device pixels) for a single rasterized page.
/// Prevents `u16` overflow in `hayro::render` and bounds memory usage on huge pages.
pub const MAX_PIXMAP_DIM: f32 = 8192.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderMode {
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

/// Quantized render key used for caching and matching completed renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderKey {
    pub page_index: usize,
    /// Raster scale quantized in thousandths (`(scale * 1000.0).round()`), or `0` for SVG.
    pub scale_milli: u32,
    pub mode: RenderMode,
}

impl RenderKey {
    pub fn new(page_index: usize, raster_scale: f32, mode: RenderMode) -> Self {
        let scale_milli = match mode {
            RenderMode::Raster => (raster_scale.max(0.05) * 1000.0).round() as u32,
            RenderMode::Svg => 0,
        };
        Self {
            page_index,
            scale_milli,
            mode,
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

pub enum WorkerEvent {
    Loaded {
        doc_id: u64,
        path: PathBuf,
        page_sizes: Vec<(f32, f32)>,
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
}

#[derive(Clone, Copy, Debug)]
struct RenderRequest {
    doc_id: u64,
    key: RenderKey,
}

struct Mailbox {
    pending_load: Option<(u64, PathBuf)>,
    pending_render: Option<RenderRequest>,
    prefetch_queue: VecDeque<RenderRequest>,
    shutdown: bool,
}

impl Mailbox {
    fn new() -> Self {
        Self {
            pending_load: None,
            pending_render: None,
            prefetch_queue: VecDeque::new(),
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

/// Dedicated background thread that owns the parsed PDF and `hayro` caches.
///
/// Keeping `Pdf` and `RenderCache<'a>` on the worker's stack lets us reuse parsed fonts,
/// glyphs, and interpreter caches across page turns and zooms without unsafe self-referential
/// structs, while keeping the GPUI main thread completely non-blocking.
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

    pub fn load(&self, doc_id: u64, path: PathBuf) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.pending_load = Some((doc_id, path));
        mb.pending_render = None;
        mb.prefetch_queue.clear();
        cvar.notify_one();
    }

    /// Requests rendering of `key`, replacing any older unstarted active render request,
    /// and optionally queues lower-priority speculative prefetches for adjacent pages.
    pub fn request_render(&self, doc_id: u64, key: RenderKey, prefetch: Vec<RenderKey>) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.pending_render = Some(RenderRequest { doc_id, key });
        mb.prefetch_queue.clear();
        for pf in prefetch {
            mb.prefetch_queue
                .push_back(RenderRequest { doc_id, key: pf });
        }
        cvar.notify_one();
    }

    /// Queues speculative prefetches without overriding an active render request.
    pub fn queue_prefetch(&self, doc_id: u64, prefetch: Vec<RenderKey>) {
        let (lock, cvar) = &*self.mailbox;
        let mut mb = lock.lock().unwrap();
        mb.prefetch_queue.clear();
        for pf in prefetch {
            mb.prefetch_queue
                .push_back(RenderRequest { doc_id, key: pf });
        }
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

fn worker_loop(mailbox: Arc<(Mutex<Mailbox>, Condvar)>, tx: AsyncSender<WorkerEvent>) {
    let (lock, cvar) = &*mailbox;

    loop {
        let (doc_id, path) = {
            let mut mb = lock.lock().unwrap();
            loop {
                if mb.shutdown {
                    return;
                }
                if let Some(load) = mb.pending_load.take() {
                    break load;
                }
                // Drop stale render requests when no document is loaded.
                mb.pending_render = None;
                mb.prefetch_queue.clear();
                mb = cvar.wait(mb).unwrap();
            }
        };

        log::info!("Loading PDF: {}", path.display());
        let data = match std::fs::read(&path) {
            Ok(bytes) => Arc::new(bytes),
            Err(err) => {
                tx.send(WorkerEvent::LoadFailed {
                    doc_id,
                    path,
                    error: format!("Failed to read file: {err}"),
                });
                continue;
            }
        };

        let pdf = match hayro::hayro_syntax::Pdf::new(data) {
            Ok(pdf) => pdf,
            Err(err) => {
                tx.send(WorkerEvent::LoadFailed {
                    doc_id,
                    path,
                    error: format!("Failed to parse PDF: {err:?}"),
                });
                continue;
            }
        };

        let page_sizes: Vec<(f32, f32)> = pdf
            .pages()
            .iter()
            .map(|page| page.render_dimensions())
            .collect();

        tx.send(WorkerEvent::Loaded {
            doc_id,
            path,
            page_sizes,
        });

        // Keep `RenderCache`s alive for the entire lifetime of `pdf` so fonts, glyphs,
        // and outlines are reused across page turns and zoom changes.
        let interpreter_settings = InterpreterSettings::default();
        let raster_cache = hayro::RenderCache::new();
        let svg_cache = hayro_svg::RenderCache::new();

        loop {
            let request = {
                let mut mb = lock.lock().unwrap();
                loop {
                    if mb.shutdown {
                        return;
                    }
                    if mb.pending_load.is_some() {
                        break None;
                    }
                    if let Some(req) = mb.pending_render.take() {
                        if req.doc_id == doc_id {
                            break Some(req);
                        }
                        continue;
                    }
                    if let Some(req) = mb.prefetch_queue.pop_front() {
                        if req.doc_id == doc_id {
                            break Some(req);
                        }
                        continue;
                    }
                    mb = cvar.wait(mb).unwrap();
                }
            };

            let Some(req) = request else {
                // A newer document load arrived; drop current PDF & caches.
                break;
            };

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
                    &interpreter_settings,
                    req.key.raster_scale(),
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
    }
}

/// Clamps raster scale so output pixmap dimensions stay within `[1, MAX_PIXMAP_DIM]`.
pub fn clamp_raster_scale(page_width: f32, page_height: f32, desired_scale: f32) -> f32 {
    let max_dim = page_width.max(page_height).max(1.0);
    let min_dim = page_width.min(page_height).max(1.0);
    let max_scale = (MAX_PIXMAP_DIM / max_dim).max(0.05);
    let min_scale = (1.0 / min_dim).max(0.05);
    desired_scale.clamp(min_scale, max_scale)
}

/// Swaps RGBA pixel bytes in place to BGRA for GPUI's `RenderImage`.
pub fn rgba_to_bgra_in_place(bytes: &mut [u8]) {
    for px in bytes.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
}

fn render_page_raster<'a>(
    page: &'a Page<'a>,
    cache: &hayro::RenderCache<'a>,
    interpreter_settings: &InterpreterSettings,
    desired_scale: f32,
) -> anyhow::Result<Arc<RenderImage>> {
    let (page_w, page_h) = page.render_dimensions();
    let scale = clamp_raster_scale(page_w, page_h, desired_scale);

    let render_settings = RenderSettings::default();
    let pixmap_settings = PixmapSettings {
        x_scale: scale,
        y_scale: scale,
        // hayro defaults to transparent; fill with white so pages without an explicit
        // background rectangle remain legible.
        bg_color: WHITE,
    };

    let pixmap = render(
        page,
        cache,
        interpreter_settings,
        &render_settings,
        &pixmap_settings,
    );
    let width = u32::from(pixmap.width());
    let height = u32::from(pixmap.height());
    if width == 0 || height == 0 {
        anyhow::bail!("rendered pixmap has zero dimensions ({width}x{height})");
    }

    let mut rgba = pixmap.take_rgba8(ImageAlphaType::Alpha);
    rgba_to_bgra_in_place(&mut rgba);

    let buffer = RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| anyhow::anyhow!("pixmap byte length mismatch for {width}x{height}"))?;
    Ok(Arc::new(RenderImage::new([Frame::new(buffer)])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_scale_for_large_pages() {
        // 4000pt page at 4x would be 16000px > MAX_PIXMAP_DIM (8192)
        let scale = clamp_raster_scale(4000.0, 2000.0, 4.0);
        assert!((scale * 4000.0 - MAX_PIXMAP_DIM).abs() < 1e-2);
    }

    #[test]
    fn clamps_negative_or_tiny_scale() {
        let scale = clamp_raster_scale(612.0, 792.0, -2.0);
        assert!(scale >= 0.05);
        assert!(scale * 612.0 >= 1.0);
    }

    #[test]
    fn swaps_rgba_to_bgra_in_place() {
        let mut pixels = vec![10, 20, 30, 255, 1, 2, 3, 128];
        rgba_to_bgra_in_place(&mut pixels);
        assert_eq!(pixels, vec![30, 20, 10, 255, 3, 2, 1, 128]);
    }

    #[test]
    fn render_key_svg_ignores_scale() {
        let a = RenderKey::new(2, 1.0, RenderMode::Svg);
        let b = RenderKey::new(2, 3.5, RenderMode::Svg);
        assert_eq!(a, b);
    }

    #[test]
    fn worker_reports_load_failure_and_shuts_down_cleanly() {
        let (worker, rx) = PdfWorker::spawn();
        worker.load(
            1,
            PathBuf::from("/nonexistent/does-not-exist-gpui-hayro.pdf"),
        );

        // Poll until the worker sends the LoadFailed event.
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
