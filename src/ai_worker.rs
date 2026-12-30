use std::collections::VecDeque;
use std::fs::File;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread::{self, JoinHandle};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use biv::chat::{Chat, ChatOptions, Event};
use biv::engine::Engine;
use biv::gguf::{Gguf, Shard};
use biv::model::Model;
use biv::sampler::{Sampler, SamplerConfig};
use biv::tokenizer::Tokenizer;
use memmap2::Mmap;

pub const DEFAULT_CONTEXT_TOKENS: usize = 16384;
const DEFAULT_MAX_GEN_TOKENS: usize = 4096;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContextScope {
    Selection,
    CurrentPage,
    #[default]
    CurrentDoc,
    AllDocs,
}

impl ContextScope {
    pub fn label(self) -> &'static str {
        match self {
            Self::Selection => "Selection",
            Self::CurrentPage => "Page",
            Self::CurrentDoc => "Document",
            Self::AllDocs => "All Docs",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DiscoveredModel {
    pub label: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug)]
pub struct DocContextSource {
    pub file_name: String,
    pub current_page: usize,
    pub pages: Vec<Option<String>>,
    pub selection: Option<String>,
}

pub struct BuiltPrompt {
    pub system_prompt: String,
    pub user_prompt: String,
    pub truncated: bool,
}

pub fn build_document_prompt(
    scope: ContextScope,
    question: &str,
    active_doc: Option<&DocContextSource>,
    all_docs: &[DocContextSource],
    context_tokens: usize,
) -> Result<BuiltPrompt, String> {
    // Leave generous headroom for system prompt, user question, follow-up turns, and answer.
    let usable_tokens = context_tokens
        .saturating_sub(DEFAULT_MAX_GEN_TOKENS)
        .saturating_sub(1024)
        .max(2048);
    // Conservative ~3 chars per token estimate for mixed prose/code/PDF text.
    let max_chars = usable_tokens * 3;

    let mut context_body = String::new();
    let mut truncated = false;

    match scope {
        ContextScope::Selection => {
            let doc = active_doc.ok_or_else(|| "Open a PDF first.".to_string())?;
            let sel = doc
                .selection
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "Select some text on the page first.".to_string())?;
            context_body.push_str(&format!(
                "=== Document: {} (Page {}, selected excerpt) ===\n",
                doc.file_name,
                doc.current_page + 1
            ));
            append_bounded(&mut context_body, sel, max_chars, &mut truncated);
        }
        ContextScope::CurrentPage => {
            let doc = active_doc.ok_or_else(|| "Open a PDF first.".to_string())?;
            let page_text = doc
                .pages
                .get(doc.current_page)
                .and_then(|p| p.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    format!(
                        "No extracted text available on page {} yet.",
                        doc.current_page + 1
                    )
                })?;
            context_body.push_str(&format!(
                "=== Document: {} — [Page {}] ===\n",
                doc.file_name,
                doc.current_page + 1
            ));
            append_bounded(&mut context_body, page_text, max_chars, &mut truncated);
        }
        ContextScope::CurrentDoc => {
            let doc = active_doc.ok_or_else(|| "Open a PDF first.".to_string())?;
            let added = append_doc_pages(&mut context_body, doc, max_chars, &mut truncated);
            if added == 0 {
                return Err(
                    "No extracted text available for this PDF yet (still indexing or scanned image-only PDF)."
                        .into(),
                );
            }
        }
        ContextScope::AllDocs => {
            if all_docs.is_empty() {
                return Err("Open at least one PDF first.".into());
            }
            let per_doc_budget = (max_chars / all_docs.len().max(1)).max(1500);
            let mut total_added = 0;
            for doc in all_docs {
                let remaining = max_chars.saturating_sub(context_body.len());
                if remaining < 256 {
                    truncated = true;
                    break;
                }
                let budget = per_doc_budget.min(remaining);
                total_added += append_doc_pages(&mut context_body, doc, budget, &mut truncated);
            }
            if total_added == 0 {
                return Err(
                    "No extracted text available in any open PDF yet (still indexing or image-only PDF)."
                        .into(),
                );
            }
        }
    }

    let system_prompt =
        "You are a concise, accurate PDF reading assistant embedded in gpui-hayro. \
Answer strictly from the provided PDF document excerpt(s) when summarizing or explaining them. \
Cite page numbers like [Page N] when referencing specific passages. \
If the provided text does not contain enough information, say so clearly."
            .to_string();

    let trunc_note = if truncated {
        "\n[Note: document text was truncated to fit the model context window.]\n"
    } else {
        ""
    };
    let user_prompt = format!("{context_body}{trunc_note}\n---\n{question}");

    Ok(BuiltPrompt {
        system_prompt,
        user_prompt,
        truncated,
    })
}

fn append_doc_pages(
    out: &mut String,
    doc: &DocContextSource,
    budget_chars: usize,
    truncated: &mut bool,
) -> usize {
    let start_len = out.len();
    out.push_str(&format!(
        "=== Document: {} ({} pages) ===\n",
        doc.file_name,
        doc.pages.len()
    ));

    // Order pages starting from page 0, unless the document won't fit—in that case include
    // the current page and nearby pages first so explanations stay relevant.
    let total_text_len: usize = doc
        .pages
        .iter()
        .filter_map(|p| p.as_deref())
        .map(str::len)
        .sum();
    let order: Vec<usize> = if total_text_len <= budget_chars {
        (0..doc.pages.len()).collect()
    } else {
        let mut ord = Vec::with_capacity(doc.pages.len());
        if doc.current_page < doc.pages.len() {
            ord.push(doc.current_page);
        }
        let mut delta = 1;
        while ord.len() < doc.pages.len() {
            if doc.current_page + delta < doc.pages.len() {
                ord.push(doc.current_page + delta);
            }
            if let Some(prev) = doc.current_page.checked_sub(delta) {
                ord.push(prev);
            }
            delta += 1;
        }
        ord
    };

    let mut included: Vec<(usize, &str)> = Vec::new();
    let mut used = out.len() - start_len;
    for idx in order {
        let Some(text) = doc
            .pages
            .get(idx)
            .and_then(|p| p.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let header_len = 16;
        if used + header_len >= budget_chars {
            *truncated = true;
            break;
        }
        let avail = budget_chars - used - header_len;
        if text.len() <= avail {
            included.push((idx, text));
            used += header_len + text.len();
        } else {
            let cut = floor_char_boundary(text, avail);
            if cut > 0 {
                included.push((idx, &text[..cut]));
            }
            *truncated = true;
            break;
        }
    }

    // Re-sort included pages in natural reading order.
    included.sort_by_key(|(idx, _)| *idx);
    for (idx, text) in &included {
        out.push_str(&format!("\n[Page {}]\n{}\n", idx + 1, text));
    }
    included.len()
}

fn append_bounded(out: &mut String, text: &str, max_chars: usize, truncated: &mut bool) {
    let remaining = max_chars.saturating_sub(out.len());
    if text.len() <= remaining {
        out.push_str(text);
    } else {
        let cut = floor_char_boundary(text, remaining);
        out.push_str(&text[..cut]);
        *truncated = true;
    }
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    let mut i = max_bytes.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Resolves the Hugging Face hub cache directory (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `~/.cache/huggingface/hub`).
pub fn hf_cache_dir() -> PathBuf {
    let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    if let Some(dir) = var("HF_HUB_CACHE").or_else(|| var("HUGGINGFACE_HUB_CACHE")) {
        return PathBuf::from(dir);
    }
    let hf_home = var("HF_HOME").map(PathBuf::from).unwrap_or_else(|| {
        var("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(".cache"))
            .join("huggingface")
    });
    hf_home.join("hub")
}

/// Scans the Hugging Face hub cache for primary GGUF model files.
pub fn discover_cached_models() -> Vec<DiscoveredModel> {
    let hub = hf_cache_dir();
    let Ok(entries) = std::fs::read_dir(&hub) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(dir_name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(repo_slug) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_display = repo_slug.replacen("--", "/", 1);
        let snapshots = dir.join("snapshots");
        let mut ggufs = Vec::new();
        collect_gguf_files(&snapshots, &mut ggufs);
        ggufs.sort();
        for p in ggufs {
            if !is_primary_gguf(&p) {
                continue;
            }
            let quant = quant_suffix(&p).unwrap_or_else(|| {
                p.file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
            let label = format!("{repo_display}:{quant}");
            if !found.iter().any(|m: &DiscoveredModel| m.label == label) {
                found.push(DiscoveredModel { label, path: p });
            }
        }
    }
    found.sort_by(|a, b| a.label.cmp(&b.label));
    found
}

/// Resolves either a local GGUF file path or a `hf.co/<owner>/<repo>[:<quant>]` name in the HF cache.
pub fn resolve_model_spec(spec: &str) -> Result<PathBuf, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(
            "No model specified. Select a GGUF file or enter a Hugging Face model name.".into(),
        );
    }
    let as_path = Path::new(trimmed);
    if as_path.is_file() {
        return Ok(as_path.to_path_buf());
    }
    let name = ["hf.co/", "huggingface.co/"]
        .iter()
        .find_map(|prefix| trimmed.strip_prefix(prefix))
        .unwrap_or(trimmed);
    let (repo, quant) = match name.rsplit_once(':') {
        Some((r, q)) => (r, Some(q)),
        None => (name, None),
    };
    let mut parts = repo.split('/');
    let (Some(owner), Some(repo_name), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(format!(
            "'{trimmed}' is neither an existing file nor an '<owner>/<repo>[:<quant>]' Hugging Face cache name."
        ));
    };
    let snapshots = hf_cache_dir()
        .join(format!("models--{owner}--{repo_name}"))
        .join("snapshots");
    let mut ggufs = Vec::new();
    collect_gguf_files(&snapshots, &mut ggufs);
    ggufs.retain(|p| is_primary_gguf(p));
    ggufs.sort();

    if ggufs.is_empty() {
        return Err(format!(
            "No GGUF found in Hugging Face cache for '{repo}' (looked in {}).",
            snapshots.display()
        ));
    }

    if let Some(q) = quant {
        let q_lower = q.to_ascii_lowercase();
        if let Some(exact) = ggufs
            .iter()
            .find(|p| quant_suffix(p).as_deref() == Some(q_lower.as_str()))
        {
            return Ok(exact.clone());
        }
        if let Some(substr) = ggufs.iter().find(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase().contains(&q_lower))
                .unwrap_or(false)
        }) {
            return Ok(substr.clone());
        }
        return Err(format!(
            "No '{q}' quantization found in cache for '{repo}'."
        ));
    }

    Ok(ggufs.swap_remove(0))
}

fn collect_gguf_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_gguf_files(&p, out);
        } else if p
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            out.push(p);
        }
    }
}

fn is_primary_gguf(p: &Path) -> bool {
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if name.starts_with("mmproj") || name.starts_with("mtp-") {
        return false;
    }
    !name.contains("-of-") || name.contains("-00001-of-")
}

fn is_mtp_gguf(p: &Path) -> bool {
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    name.starts_with("mtp-") && (!name.contains("-of-") || name.contains("-00001-of-"))
}

fn quant_suffix(p: &Path) -> Option<String> {
    let n = p
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())?;
    let stem = n.strip_suffix(".gguf")?;
    let stem = stem.split("-00001-of-").next().unwrap_or(stem);
    stem.rsplit_once(['-', '.']).map(|(_, q)| q.to_string())
}

fn shard_paths(path: &Path) -> Vec<PathBuf> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if let Some(stem) = name.strip_suffix(".gguf")
        && let Some((head, total)) = stem.rsplit_once("-of-")
        && let Some((prefix, _idx)) = head.rsplit_once('-')
        && let Ok(n) = total.parse::<usize>()
    {
        let width = total.len();
        return (1..=n)
            .map(|i| path.with_file_name(format!("{prefix}-{i:0width$}-of-{total}.gguf")))
            .collect();
    }
    vec![path.to_path_buf()]
}

fn find_sibling_mtp(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return None;
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "gguf") && is_mtp_gguf(p))
        .collect();
    if files.is_empty() {
        return None;
    }
    files.sort();
    if let Some(q) = quant_suffix(model_path)
        && let Some(p) = files
            .iter()
            .find(|p| quant_suffix(p).as_deref() == Some(q.as_str()))
    {
        return Some(p.clone());
    }
    for pref in ["q8_0", "bf16"] {
        if let Some(p) = files
            .iter()
            .find(|p| quant_suffix(p).as_deref() == Some(pref))
        {
            return Some(p.clone());
        }
    }
    files.into_iter().next()
}

fn map_file(path: &Path) -> Result<Mmap, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    // SAFETY: model GGUF files are immutable read-only weights for the lifetime of the mapping.
    unsafe { Mmap::map(&file) }.map_err(|e| format!("{}: {e}", path.display()))
}

fn open_gguf_with_mtp(path: &Path) -> Result<(Gguf, Option<PathBuf>), String> {
    let mut shards: Vec<Shard> = Vec::new();
    for shard_path in shard_paths(path) {
        shards.push(Box::new(map_file(&shard_path)?));
    }
    let mut gguf = Gguf::from_shards(shards).map_err(|e| format!("{}: {e}", path.display()))?;

    let mut attached_mtp = None;
    if biv::memory::Footprint::from_gguf(&gguf).is_ok_and(|f| !f.has_mtp)
        && let Some(mtp_path) = find_sibling_mtp(path)
        && let Ok(mmap) = map_file(&mtp_path)
        && gguf.add_mtp(Box::new(mmap)).is_ok()
    {
        attached_mtp = Some(mtp_path);
    }

    Ok((gguf, attached_mtp))
}

#[derive(Clone, Debug)]
pub enum AiEvent {
    ModelLoading {
        label: String,
    },
    ModelLoaded {
        name: String,
        backend: String,
        context_len: usize,
        has_mtp: bool,
        load_secs: f32,
    },
    ModelLoadFailed {
        error: String,
    },
    ModelUnloaded,
    PromptDone {
        turn_id: u64,
    },
    ThinkingDelta {
        turn_id: u64,
        text: String,
    },
    ThinkingDone {
        turn_id: u64,
    },
    AnswerDelta {
        turn_id: u64,
        text: String,
    },
    TurnFinished {
        turn_id: u64,
        stats_summary: String,
        n_past: usize,
    },
    TurnFailed {
        turn_id: u64,
        error: String,
    },
}

enum AiCommand {
    LoadModel {
        spec: String,
        use_cpu: bool,
        context: usize,
    },
    UnloadModel,
    SendTurn {
        turn_id: u64,
        system_prompt: String,
        user_prompt: String,
        thinking: bool,
        reset_chat: bool,
    },
    ResetChat,
    Shutdown,
}

struct ChannelState<T> {
    queue: VecDeque<T>,
    waker: Option<Waker>,
    closed: bool,
}

struct AsyncSender<T> {
    state: Arc<Mutex<ChannelState<T>>>,
}

pub struct AiReceiver {
    state: Arc<Mutex<ChannelState<AiEvent>>>,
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

impl AiReceiver {
    pub fn recv(&self) -> AiRecvFuture<'_> {
        AiRecvFuture { receiver: self }
    }
}

pub struct AiRecvFuture<'a> {
    receiver: &'a AiReceiver,
}

impl Future for AiRecvFuture<'_> {
    type Output = Option<AiEvent>;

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

/// Dedicated background thread running `biv` inference (Metal on macOS, or CPU).
pub struct AiWorker {
    queue: Arc<(Mutex<VecDeque<AiCommand>>, Condvar)>,
    stop_flag: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl AiWorker {
    pub fn spawn() -> (Self, AiReceiver) {
        let queue = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let ch_state = Arc::new(Mutex::new(ChannelState {
            queue: VecDeque::new(),
            waker: None,
            closed: false,
        }));
        let tx = AsyncSender {
            state: Arc::clone(&ch_state),
        };
        let rx = AiReceiver { state: ch_state };

        let worker_queue = Arc::clone(&queue);
        let worker_stop = Arc::clone(&stop_flag);
        let thread = thread::Builder::new()
            .name("biv-worker".into())
            .spawn(move || ai_worker_loop(worker_queue, worker_stop, tx))
            .expect("failed to spawn biv worker thread");

        (
            Self {
                queue,
                stop_flag,
                thread: Some(thread),
            },
            rx,
        )
    }

    pub fn load_model(&self, spec: String, use_cpu: bool, context: usize) {
        self.stop_flag.store(true, Ordering::Relaxed);
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap();
        q.clear();
        q.push_back(AiCommand::LoadModel {
            spec,
            use_cpu,
            context,
        });
        cvar.notify_one();
    }

    pub fn unload_model(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap();
        q.clear();
        q.push_back(AiCommand::UnloadModel);
        cvar.notify_one();
    }

    pub fn send_turn(
        &self,
        turn_id: u64,
        system_prompt: String,
        user_prompt: String,
        thinking: bool,
        reset_chat: bool,
    ) {
        self.stop_flag.store(false, Ordering::Relaxed);
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap();
        q.push_back(AiCommand::SendTurn {
            turn_id,
            system_prompt,
            user_prompt,
            thinking,
            reset_chat,
        });
        cvar.notify_one();
    }

    pub fn reset_chat(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap();
        q.push_back(AiCommand::ResetChat);
        cvar.notify_one();
    }

    pub fn stop_generation(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }
}

impl Drop for AiWorker {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        {
            let (lock, cvar) = &*self.queue;
            let mut q = lock.lock().unwrap();
            q.clear();
            q.push_back(AiCommand::Shutdown);
            cvar.notify_one();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn make_engine<'m>(
    model: &'m Model<'m>,
    gguf: &Gguf,
    use_cpu: bool,
    batch: usize,
) -> Result<Box<dyn Engine + 'm>, String> {
    if use_cpu {
        return Ok(Box::new(model));
    }
    #[cfg(target_os = "macos")]
    {
        use biv::memory::{Backend, Footprint};
        if Footprint::from_gguf(gguf)
            .map_err(|e| e.to_string())?
            .supports(Backend::Metal { max_batch: batch })
        {
            match biv::metal::MetalEngine::new(model, batch) {
                Ok(engine) => return Ok(Box::new(engine)),
                Err(err) => {
                    log::warn!("Metal backend failed ({err}), falling back to CPU");
                }
            }
        } else {
            log::warn!("Model geometry unsupported on Metal, falling back to CPU");
        }
        Ok(Box::new(model))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (gguf, batch);
        Ok(Box::new(model))
    }
}

fn ai_worker_loop(
    queue: Arc<(Mutex<VecDeque<AiCommand>>, Condvar)>,
    stop_flag: Arc<AtomicBool>,
    tx: AsyncSender<AiEvent>,
) {
    let (lock, cvar) = &*queue;

    let mut pending_load: Option<(String, bool, usize)> = None;

    loop {
        let (spec, use_cpu, requested_ctx) = if let Some(load) = pending_load.take() {
            load
        } else {
            let mut q = lock.lock().unwrap();
            loop {
                match q.pop_front() {
                    Some(AiCommand::Shutdown) => return,
                    Some(AiCommand::LoadModel {
                        spec,
                        use_cpu,
                        context,
                    }) => break (spec, use_cpu, context),
                    Some(AiCommand::UnloadModel) => {
                        tx.send(AiEvent::ModelUnloaded);
                    }
                    Some(AiCommand::SendTurn { turn_id, .. }) => {
                        tx.send(AiEvent::TurnFailed {
                            turn_id,
                            error: "No model loaded. Select a GGUF model first.".into(),
                        });
                    }
                    Some(AiCommand::ResetChat) => {}
                    None => q = cvar.wait(q).unwrap(),
                }
            }
        };

        tx.send(AiEvent::ModelLoading {
            label: spec.clone(),
        });

        let t0 = Instant::now();
        let path = match resolve_model_spec(&spec) {
            Ok(p) => p,
            Err(error) => {
                tx.send(AiEvent::ModelLoadFailed { error });
                continue;
            }
        };
        let (gguf, mtp_path) = match open_gguf_with_mtp(&path) {
            Ok(res) => res,
            Err(error) => {
                tx.send(AiEvent::ModelLoadFailed { error });
                continue;
            }
        };
        let tok = match Tokenizer::from_gguf(&gguf) {
            Ok(t) => t,
            Err(e) => {
                tx.send(AiEvent::ModelLoadFailed {
                    error: format!("Tokenizer error: {e}"),
                });
                continue;
            }
        };
        let model = match Model::load(&gguf) {
            Ok(m) => m,
            Err(e) => {
                tx.send(AiEvent::ModelLoadFailed {
                    error: format!("Model load error: {e}"),
                });
                continue;
            }
        };

        let batch = if use_cpu { 64 } else { 512 };
        let engine = match make_engine(&model, &gguf, use_cpu, batch) {
            Ok(e) => e,
            Err(error) => {
                tx.send(AiEvent::ModelLoadFailed { error });
                continue;
            }
        };

        let context_len = requested_ctx.min(model.cfg.context_length);
        let name = gguf.metadata.general.name.clone().unwrap_or_else(|| {
            path.file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".into())
        });
        let has_mtp = model.has_mtp();
        let backend = match &mtp_path {
            Some(_) => format!("{} + MTP", engine.description()),
            None => engine.description().to_string(),
        };

        tx.send(AiEvent::ModelLoaded {
            name,
            backend,
            context_len,
            has_mtp,
            load_secs: t0.elapsed().as_secs_f32(),
        });

        let sampling = &gguf.metadata.general.sampling;
        let defaults = SamplerConfig::default();
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42);
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: sampling.temp.unwrap_or(defaults.temperature),
            top_k: sampling.top_k.map(|v| v as usize).unwrap_or(defaults.top_k),
            top_p: sampling.top_p.unwrap_or(defaults.top_p),
            seed,
            ..defaults
        });

        let mut chat: Option<Chat<'_>> = None;

        loop {
            let cmd = {
                let mut q = lock.lock().unwrap();
                loop {
                    if let Some(c) = q.pop_front() {
                        break c;
                    }
                    q = cvar.wait(q).unwrap();
                }
            };

            match cmd {
                AiCommand::Shutdown => return,
                AiCommand::UnloadModel => {
                    tx.send(AiEvent::ModelUnloaded);
                    break;
                }
                AiCommand::LoadModel {
                    spec,
                    use_cpu,
                    context,
                } => {
                    pending_load = Some((spec, use_cpu, context));
                    break;
                }
                AiCommand::ResetChat => {
                    if let Some(c) = &mut chat {
                        let _ = c.reset();
                    }
                }
                AiCommand::SendTurn {
                    turn_id,
                    system_prompt,
                    user_prompt,
                    thinking,
                    reset_chat,
                } => {
                    stop_flag.store(false, Ordering::Relaxed);

                    let needs_new_chat = reset_chat
                        || chat.is_none()
                        || chat.as_ref().is_some_and(|c| c.opts.thinking != thinking);

                    if needs_new_chat {
                        let opts = ChatOptions {
                            system: Some(system_prompt),
                            thinking,
                            max_tokens: DEFAULT_MAX_GEN_TOKENS,
                            context: context_len,
                            ..ChatOptions::default()
                        };
                        match Chat::new(engine.as_ref(), &tok, opts) {
                            Ok(new_chat) => chat = Some(new_chat),
                            Err(e) => {
                                tx.send(AiEvent::TurnFailed {
                                    turn_id,
                                    error: format!("Failed to initialize chat: {e}"),
                                });
                                continue;
                            }
                        }
                    }

                    let Some(active_chat) = chat.as_mut() else {
                        continue;
                    };

                    let turn_start = Instant::now();
                    let mut gen_start: Option<Instant> = None;
                    let result = active_chat.send(
                        &user_prompt,
                        &mut sampler,
                        |ev| match ev {
                            Event::PromptDone => {
                                gen_start = Some(Instant::now());
                                tx.send(AiEvent::PromptDone { turn_id });
                            }
                            Event::Thinking(chunk) => {
                                tx.send(AiEvent::ThinkingDelta {
                                    turn_id,
                                    text: chunk.to_string(),
                                });
                            }
                            Event::ThinkingDone => {
                                tx.send(AiEvent::ThinkingDone { turn_id });
                            }
                            Event::Answer(chunk) => {
                                tx.send(AiEvent::AnswerDelta {
                                    turn_id,
                                    text: chunk.to_string(),
                                });
                            }
                            Event::ToolCall(_) => {}
                        },
                        || stop_flag.load(Ordering::Relaxed),
                    );

                    match result {
                        Ok(stats) => {
                            let gen_secs = gen_start
                                .map(|t| t.elapsed().as_secs_f32())
                                .unwrap_or_else(|| turn_start.elapsed().as_secs_f32())
                                .max(0.001);
                            let tok_per_sec = stats.gen_tokens as f32 / gen_secs;
                            let summary = if stop_flag.load(Ordering::Relaxed) {
                                format!(
                                    "Stopped · {} tok ({:.1} tok/s)",
                                    stats.gen_tokens, tok_per_sec
                                )
                            } else {
                                format!(
                                    "{} prompt + {} gen tok · {:.1} tok/s",
                                    stats.prompt_tokens, stats.gen_tokens, tok_per_sec
                                )
                            };
                            tx.send(AiEvent::TurnFinished {
                                turn_id,
                                stats_summary: summary,
                                n_past: active_chat.n_past(),
                            });
                        }
                        Err(e) => {
                            tx.send(AiEvent::TurnFailed {
                                turn_id,
                                error: format!("Inference failed: {e}"),
                            });
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_single_and_multi_doc_prompts() {
        let doc1 = DocContextSource {
            file_name: "paper.pdf".into(),
            current_page: 0,
            pages: vec![
                Some("Introduction to neural PDF engines.".into()),
                Some("Experimental benchmarks on Apple Silicon.".into()),
            ],
            selection: Some("neural PDF engines".into()),
        };
        let doc2 = DocContextSource {
            file_name: "notes.pdf".into(),
            current_page: 0,
            pages: vec![Some("Comparison with baseline viewer.".into())],
            selection: None,
        };

        let sel = build_document_prompt(
            ContextScope::Selection,
            "Explain this.",
            Some(&doc1),
            &[doc1.clone(), doc2.clone()],
            8192,
        )
        .unwrap();
        assert!(sel.user_prompt.contains("neural PDF engines"));
        assert!(!sel.truncated);

        let docs = vec![doc1.clone(), doc2];
        let all = build_document_prompt(
            ContextScope::AllDocs,
            "Compare both documents.",
            Some(&doc1),
            &docs,
            8192,
        )
        .unwrap();
        assert!(all.user_prompt.contains("Document: paper.pdf"));
        assert!(all.user_prompt.contains("Document: notes.pdf"));
        assert!(all.user_prompt.contains("[Page 1]"));
        assert!(all.user_prompt.contains("[Page 2]"));
    }

    #[test]
    fn detects_split_shards_and_primary_gguf() {
        let p = Path::new("/tmp/Qwen4-00001-of-00003.gguf");
        assert!(is_primary_gguf(p));
        let shards = shard_paths(p);
        assert_eq!(shards.len(), 3);
        assert_eq!(shards[2], PathBuf::from("/tmp/Qwen4-00003-of-00003.gguf"));

        assert!(!is_primary_gguf(Path::new(
            "/tmp/Qwen4-00002-of-00003.gguf"
        )));
        assert!(!is_primary_gguf(Path::new("/tmp/mtp-Qwen4-Q8_0.gguf")));
        assert!(is_mtp_gguf(Path::new("/tmp/mtp-Qwen4-Q8_0.gguf")));
    }

    #[test]
    fn resolves_invalid_spec_with_clear_error() {
        let err = resolve_model_spec("not-a-valid-model-spec").unwrap_err();
        assert!(err.contains("neither an existing file"));
    }
}
