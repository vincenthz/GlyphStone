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
use serde::{Deserialize, Serialize};

use crate::pdf_meta::OutlineItem;

/// Upper ceiling for auto-sized contexts even on very large memory machines so KV allocation
/// stays responsive while still covering long papers and books in one pass when possible.
pub const MAX_AUTO_CONTEXT_TOKENS: usize = 131_072;
const MIN_CONTEXT_TOKENS: usize = 4096;
const DEFAULT_MAX_GEN_TOKENS: usize = 4096;
const MAP_CHUNK_GEN_TOKENS: usize = 1024;
const FOLLOWUP_HEADROOM_TOKENS: usize = 2048;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiTaskKind {
    Summarize,
    ExplainOrAsk,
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
    pub outline: Vec<OutlineItem>,
    pub selection: Option<String>,
}

/// A logical section of a document (a TOC chapter/section or a page range) used as the unit of
/// chapter-aware chunking when content exceeds a single model context window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocSection {
    pub label: String,
    pub text: String,
}

/// A chunk packed from one or more `DocSection`s that fits within the token budget of a single
/// map pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContentChunk {
    pub label: String,
    pub text: String,
    pub token_count: usize,
}

const SYSTEM_PROMPT_DIRECT: &str = "You are a concise, accurate PDF reading assistant embedded in GlyphStone. \
Answer strictly from the provided PDF document excerpt(s) when summarizing or explaining them. \
Cite page numbers like [Page N] when referencing specific passages. \
If the provided text does not contain enough information, say so clearly.";

const SYSTEM_PROMPT_MAP_SUMMARIZE: &str = "You are a precise PDF summarizer performing stage 1 of a hierarchical summary. \
Summarize the provided chapter/section clearly and densely, preserving key arguments, facts, definitions, numbers, and [Page N] citations. \
Use concise bullet points. Do not include filler.";

const SYSTEM_PROMPT_MAP_QA: &str = "You are a precise research assistant reading one section of a larger PDF document(s) to help answer a user's question. \
Extract ONLY facts, explanations, definitions, and relevant details from this section that help answer the question, with [Page N] citations. \
If this section contains nothing relevant to the question, reply with exactly: NO_RELEVANT_CONTENT";

const SYSTEM_PROMPT_REDUCE: &str = "You are a concise, accurate PDF reading assistant embedded in GlyphStone. \
You are given structured notes/summaries extracted from chapters or sections of one or more PDF documents. \
Synthesize them into a clear, cohesive final answer to the user's request, preserving [Page N] citations and noting document/chapter names when helpful.";

/// Extracts chapter-aware sections from one document using its PDF `/Outlines` TOC when available,
/// falling back to page-grouped sections otherwise.
pub fn extract_doc_sections(doc: &DocContextSource) -> Vec<DocSection> {
    let total_pages = doc.pages.len();
    if total_pages == 0 {
        return Vec::new();
    }

    // Collect top-level (or flattened 2-level if top-level has only 1 wrapper root) chapters
    // with valid page starts.
    let mut chapters = collect_chapter_starts(&doc.outline, total_pages);
    if chapters.len() == 1 && !doc.outline.is_empty() && !doc.outline[0].children.is_empty() {
        let sub = collect_chapter_starts(&doc.outline[0].children, total_pages);
        if sub.len() > 1 {
            chapters = sub;
        }
    }

    // Sort by starting page and deduplicate entries pointing to the exact same starting page.
    chapters.sort_by_key(|(start, _)| *start);
    let mut deduped: Vec<(usize, String)> = Vec::new();
    for (start, title) in chapters {
        if let Some((last_start, last_title)) = deduped.last_mut()
            && *last_start == start
        {
            if last_title.is_empty() {
                *last_title = title;
            }
            continue;
        }
        deduped.push((start, title));
    }

    let mut ranges: Vec<(usize, usize, String)> = Vec::new();
    if deduped.is_empty() {
        // No usable outline: create one section per page so packing can group pages evenly.
        for idx in 0..total_pages {
            ranges.push((idx, idx + 1, format!("Page {}", idx + 1)));
        }
    } else {
        if deduped[0].0 > 0 {
            ranges.push((0, deduped[0].0, "Front Matter".into()));
        }
        for i in 0..deduped.len() {
            let start = deduped[i].0;
            let end = deduped.get(i + 1).map_or(total_pages, |(next, _)| *next);
            if start < end {
                ranges.push((start, end, deduped[i].1.clone()));
            }
        }
    }

    let mut sections = Vec::new();
    for (start, end, title) in ranges {
        let mut body = String::new();
        for idx in start..end {
            if let Some(text) = doc
                .pages
                .get(idx)
                .and_then(|p| p.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                body.push_str(&format!("\n[Page {}]\n{}\n", idx + 1, text));
            }
        }
        if body.trim().is_empty() {
            continue;
        }
        let page_span = if start + 1 == end {
            format!("Page {}", start + 1)
        } else {
            format!("Pages {}–{}", start + 1, end)
        };
        let label = if title == page_span {
            format!("{} ({page_span})", doc.file_name)
        } else {
            format!("{} — {title} ({page_span})", doc.file_name)
        };
        sections.push(DocSection {
            label: label.clone(),
            text: format!("=== {label} ===\n{}", body.trim()),
        });
    }

    sections
}

fn collect_chapter_starts(outline: &[OutlineItem], total_pages: usize) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for item in outline {
        if let Some(p) = item.page_index
            && p < total_pages
        {
            out.push((p, item.title.clone()));
        } else if let Some(first_child_p) = first_descendant_page(item, total_pages) {
            out.push((first_child_p, item.title.clone()));
        }
    }
    out
}

fn first_descendant_page(item: &OutlineItem, total_pages: usize) -> Option<usize> {
    if let Some(p) = item.page_index
        && p < total_pages
    {
        return Some(p);
    }
    for child in &item.children {
        if let Some(p) = first_descendant_page(child, total_pages) {
            return Some(p);
        }
    }
    None
}

/// Builds sections for the requested `ContextScope`.
pub fn build_scope_sections(
    scope: ContextScope,
    active_doc: Option<&DocContextSource>,
    all_docs: &[DocContextSource],
) -> Result<Vec<DocSection>, String> {
    match scope {
        ContextScope::Selection => {
            let doc = active_doc.ok_or_else(|| "Open a PDF first.".to_string())?;
            let sel = doc
                .selection
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "Select some text on the page first.".to_string())?;
            let label = format!(
                "{} (Page {}, selection)",
                doc.file_name,
                doc.current_page + 1
            );
            Ok(vec![DocSection {
                label: label.clone(),
                text: format!("=== {label} ===\n{sel}"),
            }])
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
            let label = format!("{} (Page {})", doc.file_name, doc.current_page + 1);
            Ok(vec![DocSection {
                label: label.clone(),
                text: format!(
                    "=== {label} ===\n[Page {}]\n{page_text}",
                    doc.current_page + 1
                ),
            }])
        }
        ContextScope::CurrentDoc => {
            let doc = active_doc.ok_or_else(|| "Open a PDF first.".to_string())?;
            let sections = extract_doc_sections(doc);
            if sections.is_empty() {
                return Err(
                    "No extracted text available for this PDF yet (still indexing or scanned image-only PDF)."
                        .into(),
                );
            }
            Ok(sections)
        }
        ContextScope::AllDocs => {
            if all_docs.is_empty() {
                return Err("Open at least one PDF first.".into());
            }
            let mut all_sections = Vec::new();
            for doc in all_docs {
                all_sections.extend(extract_doc_sections(doc));
            }
            if all_sections.is_empty() {
                return Err(
                    "No extracted text available in any open PDF yet (still indexing or image-only PDF)."
                        .into(),
                );
            }
            Ok(all_sections)
        }
    }
}

/// Packs `sections` into chunks where each chunk's token count (measured by `count_tokens`)
/// stays within `chunk_token_budget`. Oversized individual chapters/sections are split cleanly
/// along page or paragraph boundaries so no content is silently lost.
pub fn pack_sections_into_chunks<F>(
    sections: &[DocSection],
    chunk_token_budget: usize,
    mut count_tokens: F,
) -> Vec<ContentChunk>
where
    F: FnMut(&str) -> usize,
{
    let budget = chunk_token_budget.max(512);
    let mut expanded: Vec<(String, String, usize)> = Vec::new();

    for sec in sections {
        let toks = count_tokens(&sec.text);
        if toks <= budget {
            expanded.push((sec.label.clone(), sec.text.clone(), toks));
        } else {
            // Split oversized chapter/section by page blocks ("\n[Page ") or paragraphs.
            let pieces = split_oversized_text(&sec.text, budget, &mut count_tokens);
            let total_parts = pieces.len();
            for (idx, (piece, piece_toks)) in pieces.into_iter().enumerate() {
                let part_label = format!("{} [part {}/{}]", sec.label, idx + 1, total_parts);
                expanded.push((part_label, piece, piece_toks));
            }
        }
    }

    let mut chunks: Vec<ContentChunk> = Vec::new();
    let mut cur_labels: Vec<String> = Vec::new();
    let mut cur_text = String::new();
    let mut cur_tokens = 0usize;

    for (label, text, toks) in expanded {
        if !cur_text.is_empty() && cur_tokens + toks + 4 > budget {
            chunks.push(ContentChunk {
                label: summarize_chunk_labels(&cur_labels),
                text: std::mem::take(&mut cur_text),
                token_count: cur_tokens,
            });
            cur_labels.clear();
            cur_tokens = 0;
        }
        if !cur_text.is_empty() {
            cur_text.push_str("\n\n");
        }
        cur_text.push_str(&text);
        cur_labels.push(label);
        cur_tokens += toks;
    }

    if !cur_text.is_empty() {
        chunks.push(ContentChunk {
            label: summarize_chunk_labels(&cur_labels),
            text: cur_text,
            token_count: cur_tokens,
        });
    }

    chunks
}

fn summarize_chunk_labels(labels: &[String]) -> String {
    match labels {
        [] => "Section".into(),
        [only] => only.clone(),
        [first, .., last] => format!("{first} … {last} ({} sections)", labels.len()),
    }
}

fn split_oversized_text<F>(text: &str, budget: usize, count_tokens: &mut F) -> Vec<(String, usize)>
where
    F: FnMut(&str) -> usize,
{
    // First try splitting on page markers, then paragraphs, then lines, then character slices.
    let units: Vec<&str> = if text.contains("\n[Page ") {
        let mut parts = Vec::new();
        let mut start = 0;
        for (pos, _) in text.match_indices("\n[Page ") {
            if pos > start {
                parts.push(&text[start..pos]);
            }
            start = pos + 1; // keep "[Page " at start of next unit
        }
        if start < text.len() {
            parts.push(&text[start..]);
        }
        parts
    } else if text.contains("\n\n") {
        text.split("\n\n").collect()
    } else {
        text.lines().collect()
    };

    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_toks = 0usize;

    for unit in units {
        let unit_toks = count_tokens(unit);
        if unit_toks > budget {
            if !cur.is_empty() {
                out.push((std::mem::take(&mut cur), cur_toks));
                cur_toks = 0;
            }
            // Hard-split a single giant page/paragraph into char-safe pieces.
            let n_slices = unit_toks.div_ceil(budget).max(2);
            let approx_bytes = (unit.len() / n_slices).max(256);
            let mut offset = 0;
            while offset < unit.len() {
                let mut end = floor_char_boundary(unit, offset + approx_bytes);
                if end <= offset {
                    end = unit.len();
                }
                // Try to snap backward to a whitespace boundary for clean splits.
                if end < unit.len()
                    && let Some(ws) = unit[offset..end].rfind(char::is_whitespace)
                    && ws > approx_bytes / 2
                {
                    end = offset + ws;
                }
                let slice = unit[offset..end].trim();
                if !slice.is_empty() {
                    let t = count_tokens(slice);
                    out.push((slice.to_string(), t));
                }
                offset = end;
                while offset < unit.len() && unit[offset..].starts_with(char::is_whitespace) {
                    offset += unit[offset..].chars().next().map_or(1, char::len_utf8);
                }
            }
            continue;
        }

        if !cur.is_empty() && cur_toks + unit_toks + 2 > budget {
            out.push((std::mem::take(&mut cur), cur_toks));
            cur_toks = 0;
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(unit);
        cur_toks += unit_toks;
    }

    if !cur.is_empty() {
        out.push((cur, cur_toks));
    }
    out
}

/// Computes the maximum safe context length for this machine & loaded model by checking actual
/// GPU working set (or host RAM on CPU) against `biv`'s `Chat::session_memory` peak estimate.
fn compute_max_safe_context(engine: &dyn Engine, model_ctx_limit: usize) -> usize {
    let model_cap = model_ctx_limit.clamp(MIN_CONTEXT_TOKENS, MAX_AUTO_CONTEXT_TOKENS);
    let model_bytes = engine.model_memory().total();

    let total_budget_bytes: usize = if let Some(device) = engine.device_memory() {
        // Use up to 85% of Metal's recommendedMaxWorkingSetSize so macOS & GPUI stay smooth.
        (device.working_set as u128 * 85 / 100) as usize
    } else if let Some(ram) = host_ram_bytes() {
        // On CPU, keep model + KV within 70% of physical RAM.
        (ram as u128 * 70 / 100) as usize
    } else {
        // Conservative fallback if memory size cannot be queried.
        return model_cap.min(32_768);
    };

    let available_for_session = total_budget_bytes.saturating_sub(model_bytes);
    if available_for_session == 0 {
        return MIN_CONTEXT_TOKENS.min(model_cap);
    }

    // Binary search for the largest multiple of 2048 tokens whose peak session memory fits.
    let mut lo = MIN_CONTEXT_TOKENS.min(model_cap);
    let mut hi = model_cap;
    let mut best = lo;

    while lo <= hi {
        let mid = ((lo + hi) / 2) & !1023;
        let probe_ctx = mid.max(MIN_CONTEXT_TOKENS).min(model_cap);
        let opts = ChatOptions {
            context: probe_ctx,
            max_tokens: DEFAULT_MAX_GEN_TOKENS,
            ..ChatOptions::default()
        };
        let peak = Chat::session_memory(engine, &opts).peak();
        if peak <= available_for_session {
            best = probe_ctx;
            if probe_ctx >= model_cap {
                break;
            }
            lo = probe_ctx + 2048;
        } else {
            if probe_ctx <= MIN_CONTEXT_TOKENS {
                break;
            }
            hi = probe_ctx.saturating_sub(2048);
        }
    }

    best
}

/// Chooses the session context size tailored to the actual content tokens needed right now,
/// rounded up to clean power-of-two/step buckets and capped by `max_safe_context`.
pub fn choose_session_context(needed_tokens: usize, max_safe_context: usize) -> usize {
    let cap = max_safe_context.max(MIN_CONTEXT_TOKENS);
    let target = needed_tokens.max(MIN_CONTEXT_TOKENS);
    if target >= cap {
        return cap;
    }
    // Round up to 4K increments below 32K, 8K increments above 32K to avoid tiny reallocations
    // while keeping KV cache memory proportional to document size.
    let step = if target <= 32_768 { 4096 } else { 8192 };
    target.div_ceil(step).saturating_mul(step).min(cap)
}

fn host_ram_bytes() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        let s = std::str::from_utf8(&out.stdout).ok()?.trim();
        s.parse::<usize>().ok()
    }
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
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
        max_context: usize,
        has_mtp: bool,
        load_secs: f32,
    },
    ModelLoadFailed {
        error: String,
    },
    ModelUnloaded,
    Progress {
        turn_id: u64,
        status: String,
    },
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
        session_context: usize,
    },
    TurnFailed {
        turn_id: u64,
        error: String,
    },
}

pub struct TurnRequest {
    pub turn_id: u64,
    pub task_kind: AiTaskKind,
    pub question: String,
    /// When `Some`, starts a fresh document-grounded session (single-pass or hierarchical chunked
    /// map-reduce depending on real token count vs hardware budget). When `None`, sends a follow-up
    /// message directly into the warm `biv::chat::Chat` session.
    pub sections: Option<Vec<DocSection>>,
    pub thinking: bool,
}

enum AiCommand {
    LoadModel { spec: String, use_cpu: bool },
    UnloadModel,
    RunTurn(TurnRequest),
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

    pub fn load_model(&self, spec: String, use_cpu: bool) {
        self.stop_flag.store(true, Ordering::Relaxed);
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap();
        q.clear();
        q.push_back(AiCommand::LoadModel { spec, use_cpu });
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

    pub fn run_turn(&self, req: TurnRequest) {
        self.stop_flag.store(false, Ordering::Relaxed);
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock().unwrap();
        q.push_back(AiCommand::RunTurn(req));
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

    let mut pending_load: Option<(String, bool)> = None;

    loop {
        let (spec, use_cpu) = if let Some(load) = pending_load.take() {
            load
        } else {
            let mut q = lock.lock().unwrap();
            loop {
                match q.pop_front() {
                    Some(AiCommand::Shutdown) => return,
                    Some(AiCommand::LoadModel { spec, use_cpu }) => break (spec, use_cpu),
                    Some(AiCommand::UnloadModel) => {
                        tx.send(AiEvent::ModelUnloaded);
                    }
                    Some(AiCommand::RunTurn(req)) => {
                        tx.send(AiEvent::TurnFailed {
                            turn_id: req.turn_id,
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

        let max_safe_context = compute_max_safe_context(engine.as_ref(), model.cfg.context_length);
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

        log::info!(
            "Loaded {name} ({backend}); model max ctx={}, adaptive machine max ctx={}",
            model.cfg.context_length,
            max_safe_context
        );

        tx.send(AiEvent::ModelLoaded {
            name,
            backend,
            max_context: max_safe_context,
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
                AiCommand::LoadModel { spec, use_cpu } => {
                    pending_load = Some((spec, use_cpu));
                    break;
                }
                AiCommand::ResetChat => {
                    if let Some(c) = &mut chat {
                        let _ = c.reset();
                    }
                }
                AiCommand::RunTurn(req) => {
                    stop_flag.store(false, Ordering::Relaxed);
                    handle_turn(
                        req,
                        engine.as_ref(),
                        &tok,
                        max_safe_context,
                        &mut sampler,
                        &mut chat,
                        &stop_flag,
                        &tx,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_turn<'m>(
    req: TurnRequest,
    engine: &'m dyn Engine,
    tok: &'m Tokenizer,
    max_safe_context: usize,
    sampler: &mut Sampler,
    chat: &mut Option<Chat<'m>>,
    stop_flag: &AtomicBool,
    tx: &AsyncSender<AiEvent>,
) {
    let turn_id = req.turn_id;

    // Follow-up turn on an already-warm chat session.
    let Some(sections) = req.sections else {
        if let Some(active_chat) = chat.as_mut() {
            let q_toks = tok.encode(&req.question).len();
            if active_chat.n_past() + q_toks + 512 >= active_chat.opts.context {
                tx.send(AiEvent::TurnFailed {
                    turn_id,
                    error: "Conversation reached the session context limit. Click Clear or re-run Summarize/Ask to start a fresh session.".into(),
                });
                return;
            }
            active_chat.opts.thinking = req.thinking;
            stream_final_turn(
                turn_id,
                &req.question,
                None,
                active_chat,
                sampler,
                stop_flag,
                tx,
            );
            return;
        }
        tx.send(AiEvent::TurnFailed {
            turn_id,
            error: "No active conversation context; click Clear and ask again.".into(),
        });
        return;
    };

    // Measure real token size of the document sections + question using the model's tokenizer.
    tx.send(AiEvent::Progress {
        turn_id,
        status: "Counting document tokens…".into(),
    });
    let question_tokens = tok.encode(&req.question).len();
    let max_gen = DEFAULT_MAX_GEN_TOKENS.min(max_safe_context / 3).max(512);
    let single_pass_budget = max_safe_context
        .saturating_sub(max_gen)
        .saturating_sub(question_tokens)
        .saturating_sub(512)
        .max(1024);

    let mut total_doc_tokens = 0usize;
    let mut combined_doc = String::new();
    for sec in &sections {
        total_doc_tokens += tok.encode(&sec.text).len() + 2;
        if !combined_doc.is_empty() {
            combined_doc.push_str("\n\n");
        }
        combined_doc.push_str(&sec.text);
    }

    // Fast path: everything fits comfortably in one pass -> size KV cache adaptively to content!
    if total_doc_tokens <= single_pass_budget {
        let needed = total_doc_tokens + question_tokens + max_gen + FOLLOWUP_HEADROOM_TOKENS;
        let session_ctx = choose_session_context(needed, max_safe_context);
        tx.send(AiEvent::Progress {
            turn_id,
            status: format!(
                "Prefilling {} tok (ctx {})…",
                total_doc_tokens + question_tokens,
                format_k_tokens(session_ctx)
            ),
        });

        let opts = ChatOptions {
            system: Some(SYSTEM_PROMPT_DIRECT.into()),
            thinking: req.thinking,
            max_tokens: max_gen,
            context: session_ctx,
            ..ChatOptions::default()
        };
        match Chat::new(engine, tok, opts) {
            Ok(new_chat) => *chat = Some(new_chat),
            Err(e) => {
                tx.send(AiEvent::TurnFailed {
                    turn_id,
                    error: format!(
                        "Failed to allocate {} context: {e}",
                        format_k_tokens(session_ctx)
                    ),
                });
                return;
            }
        }

        let user_prompt = format!("{combined_doc}\n\n---\n{}", req.question);
        if let Some(active_chat) = chat.as_mut() {
            stream_final_turn(
                turn_id,
                &user_prompt,
                None,
                active_chat,
                sampler,
                stop_flag,
                tx,
            );
        }
        return;
    }

    // Hierarchical chapter/chunk map-reduce path when content exceeds `single_pass_budget`!
    // Drop any previous Chat first so its KV cache memory is freed before map passes run.
    *chat = None;

    let map_gen = MAP_CHUNK_GEN_TOKENS.min(max_safe_context / 4).max(256);
    let map_budget = max_safe_context
        .saturating_sub(map_gen)
        .saturating_sub(question_tokens)
        .saturating_sub(640)
        .max(1024);

    let initial_chunks = pack_sections_into_chunks(&sections, map_budget, |s| tok.encode(s).len());
    let total_initial_chunks = initial_chunks.len();

    let mut stage_notes: Vec<DocSection> = Vec::new();
    for (idx, chunk) in initial_chunks.iter().enumerate() {
        if stop_flag.load(Ordering::Relaxed) {
            tx.send(AiEvent::TurnFailed {
                turn_id,
                error: "Stopped during chunk analysis.".into(),
            });
            return;
        }
        tx.send(AiEvent::Progress {
            turn_id,
            status: format!(
                "Stage 1 · chunk {}/{} ({} tok): {}",
                idx + 1,
                total_initial_chunks,
                chunk.token_count,
                truncate_label(&chunk.label, 38)
            ),
        });

        let chunk_ctx = choose_session_context(
            chunk.token_count + question_tokens + map_gen + 512,
            max_safe_context,
        );
        let map_system = match req.task_kind {
            AiTaskKind::Summarize => SYSTEM_PROMPT_MAP_SUMMARIZE,
            AiTaskKind::ExplainOrAsk => SYSTEM_PROMPT_MAP_QA,
        };
        let map_prompt = match req.task_kind {
            AiTaskKind::Summarize => format!(
                "{}\n\n---\nTask: Summarize this section thoroughly for a final document summary.\nOriginal request: {}",
                chunk.text, req.question
            ),
            AiTaskKind::ExplainOrAsk => format!(
                "{}\n\n---\nUser question: {}\nExtract all relevant information, explanations, and [Page N] citations from this section.",
                chunk.text, req.question
            ),
        };

        let summary_text = match run_silent_map_pass(
            engine,
            tok,
            chunk_ctx,
            map_gen,
            map_system,
            &map_prompt,
            sampler,
            stop_flag,
        ) {
            Ok(s) => s,
            Err(error) => {
                tx.send(AiEvent::TurnFailed { turn_id, error });
                return;
            }
        };

        let trimmed = summary_text.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("NO_RELEVANT_CONTENT") {
            stage_notes.push(DocSection {
                label: chunk.label.clone(),
                text: format!("### {}\n{}", chunk.label, trimmed),
            });
        }
    }

    if stage_notes.is_empty() {
        tx.send(AiEvent::AnswerDelta {
            turn_id,
            text: "None of the document sections contained relevant information for this question."
                .into(),
        });
        tx.send(AiEvent::TurnFinished {
            turn_id,
            stats_summary: format!(
                "Scanned {total_initial_chunks} chunks ({total_doc_tokens} doc tok)"
            ),
            n_past: 0,
            session_context: max_safe_context,
        });
        return;
    }

    // Recursive reduce if the combined chapter summaries STILL exceed `single_pass_budget`!
    let mut reduce_round = 1usize;
    while reduce_round <= 3 {
        let notes_tokens: usize = stage_notes
            .iter()
            .map(|s| tok.encode(&s.text).len() + 2)
            .sum();
        if notes_tokens <= single_pass_budget {
            break;
        }
        reduce_round += 1;
        let grouped = pack_sections_into_chunks(&stage_notes, map_budget, |s| tok.encode(s).len());
        if grouped.len() <= 1 {
            break;
        }
        let mut next_notes = Vec::with_capacity(grouped.len());
        for (idx, grp) in grouped.iter().enumerate() {
            if stop_flag.load(Ordering::Relaxed) {
                tx.send(AiEvent::TurnFailed {
                    turn_id,
                    error: "Stopped during summary reduction.".into(),
                });
                return;
            }
            tx.send(AiEvent::Progress {
                turn_id,
                status: format!(
                    "Stage {reduce_round} · merging summaries {}/{}…",
                    idx + 1,
                    grouped.len()
                ),
            });
            let grp_ctx = choose_session_context(
                grp.token_count + question_tokens + map_gen + 512,
                max_safe_context,
            );
            let merge_prompt = format!(
                "{}\n\n---\nCombine these section summaries into a denser consolidated summary preserving key points and [Page N] citations.\nOriginal request: {}",
                grp.text, req.question
            );
            let merged = match run_silent_map_pass(
                engine,
                tok,
                grp_ctx,
                map_gen,
                SYSTEM_PROMPT_MAP_SUMMARIZE,
                &merge_prompt,
                sampler,
                stop_flag,
            ) {
                Ok(s) => s,
                Err(error) => {
                    tx.send(AiEvent::TurnFailed { turn_id, error });
                    return;
                }
            };
            if !merged.trim().is_empty() {
                next_notes.push(DocSection {
                    label: grp.label.clone(),
                    text: format!("### {}\n{}", grp.label, merged.trim()),
                });
            }
        }
        if next_notes.is_empty() {
            break;
        }
        stage_notes = next_notes;
    }

    // Final synthesis pass — streamed live into the UI and kept warm for follow-up questions!
    let mut final_context = String::new();
    for note in &stage_notes {
        if !final_context.is_empty() {
            final_context.push_str("\n\n");
        }
        final_context.push_str(&note.text);
    }
    let final_notes_tokens = tok.encode(&final_context).len();
    let final_ctx = choose_session_context(
        final_notes_tokens + question_tokens + max_gen + FOLLOWUP_HEADROOM_TOKENS,
        max_safe_context,
    );

    tx.send(AiEvent::Progress {
        turn_id,
        status: format!(
            "Synthesizing final answer from {} section summaries ({} ctx)…",
            stage_notes.len(),
            format_k_tokens(final_ctx)
        ),
    });

    let opts = ChatOptions {
        system: Some(SYSTEM_PROMPT_REDUCE.into()),
        thinking: req.thinking,
        max_tokens: max_gen,
        context: final_ctx,
        ..ChatOptions::default()
    };
    match Chat::new(engine, tok, opts) {
        Ok(new_chat) => *chat = Some(new_chat),
        Err(e) => {
            tx.send(AiEvent::TurnFailed {
                turn_id,
                error: format!("Failed to initialize synthesis chat: {e}"),
            });
            return;
        }
    }

    let final_user_prompt = format!("{final_context}\n\n---\n{}", req.question);
    let prefix_note = format!("Chunked {total_initial_chunks} parts ({total_doc_tokens} doc tok)");
    if let Some(active_chat) = chat.as_mut() {
        stream_final_turn(
            turn_id,
            &final_user_prompt,
            Some(&prefix_note),
            active_chat,
            sampler,
            stop_flag,
            tx,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_silent_map_pass(
    engine: &dyn Engine,
    tok: &Tokenizer,
    context_len: usize,
    max_tokens: usize,
    system_prompt: &str,
    user_prompt: &str,
    sampler: &mut Sampler,
    stop_flag: &AtomicBool,
) -> Result<String, String> {
    // Disable verbose thinking during intermediate map passes so chunk summarization stays brisk.
    let opts = ChatOptions {
        system: Some(system_prompt.into()),
        thinking: false,
        max_tokens,
        context: context_len,
        ..ChatOptions::default()
    };
    let mut map_chat =
        Chat::new(engine, tok, opts).map_err(|e| format!("Failed to create chunk session: {e}"))?;
    let mut answer = String::new();
    map_chat
        .send(
            user_prompt,
            sampler,
            |ev| {
                if let Event::Answer(chunk) = ev {
                    answer.push_str(chunk);
                }
            },
            || stop_flag.load(Ordering::Relaxed),
        )
        .map_err(|e| format!("Chunk inference failed: {e}"))?;
    Ok(answer)
}

fn stream_final_turn(
    turn_id: u64,
    user_prompt: &str,
    stats_prefix: Option<&str>,
    active_chat: &mut Chat<'_>,
    sampler: &mut Sampler,
    stop_flag: &AtomicBool,
    tx: &AsyncSender<AiEvent>,
) {
    let turn_start = Instant::now();
    let mut gen_start: Option<Instant> = None;
    let session_context = active_chat.opts.context;

    let result = active_chat.send(
        user_prompt,
        sampler,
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
            let core = if stop_flag.load(Ordering::Relaxed) {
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
            let summary = match stats_prefix {
                Some(prefix) => format!("{prefix} · {core}"),
                None => core,
            };
            tx.send(AiEvent::TurnFinished {
                turn_id,
                stats_summary: summary,
                n_past: active_chat.n_past(),
                session_context,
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

pub fn format_k_tokens(tokens: usize) -> String {
    if tokens >= 1024 {
        format!("{}K", tokens / 1024)
    } else {
        format!("{tokens}")
    }
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_session_context_scales_with_content_and_caps_at_machine_limit() {
        // Small document -> lean 8K session
        assert_eq!(choose_session_context(6_000, 65_536), 8_192);
        // Medium document -> 24K session
        assert_eq!(choose_session_context(22_000, 65_536), 24_576);
        // Large document -> 48K session (8K buckets above 32K)
        assert_eq!(choose_session_context(42_000, 131_072), 49_152);
        // Exceeds machine limit -> capped cleanly
        assert_eq!(choose_session_context(100_000, 32_768), 32_768);
    }

    #[test]
    fn extracts_chapter_sections_from_outline_and_packs_chunks() {
        let doc = DocContextSource {
            file_name: "book.pdf".into(),
            current_page: 0,
            pages: vec![
                Some("Preface text here.".into()),
                Some("Chapter 1 page 2 content.".into()),
                Some("Chapter 1 page 3 content.".into()),
                Some("Chapter 2 page 4 content.".into()),
            ],
            outline: vec![
                OutlineItem {
                    title: "Chapter 1".into(),
                    page_index: Some(1),
                    children: Vec::new(),
                },
                OutlineItem {
                    title: "Chapter 2".into(),
                    page_index: Some(3),
                    children: Vec::new(),
                },
            ],
            selection: None,
        };

        let sections = extract_doc_sections(&doc);
        assert_eq!(sections.len(), 3);
        assert!(sections[0].label.contains("Front Matter"));
        assert!(sections[1].label.contains("Chapter 1"));
        assert!(sections[1].text.contains("[Page 2]"));
        assert!(sections[1].text.contains("[Page 3]"));
        assert!(sections[2].label.contains("Chapter 2"));

        // With a tight token budget (simulated at 1 token per char), sections split into multiple chunks.
        let chunks = pack_sections_into_chunks(&sections, 600, |s| s.len());
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| c.token_count <= 600));
    }

    #[test]
    fn splits_oversized_single_chapter_along_page_boundaries() {
        let big_page = "word ".repeat(300); // ~1500 chars
        let doc = DocContextSource {
            file_name: "huge.pdf".into(),
            current_page: 0,
            pages: vec![Some(big_page.clone()), Some(big_page)],
            outline: vec![OutlineItem {
                title: "Giant Chapter".into(),
                page_index: Some(0),
                children: Vec::new(),
            }],
            selection: None,
        };
        let sections = extract_doc_sections(&doc);
        assert_eq!(sections.len(), 1);

        // Budget smaller than whole chapter forces clean multi-part splitting.
        let chunks = pack_sections_into_chunks(&sections, 600, |s| s.len());
        assert!(chunks.len() >= 4);
        assert!(chunks.iter().all(|c| c.token_count <= 600));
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
