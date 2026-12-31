use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use cryptoxide::hashing::blake2b::Blake2b;
use serde::{Deserialize, Serialize};

use crate::ai_worker::ContextScope;
use crate::pdf_meta::DocMetadata;
use crate::read_pdf::{RenderMode, Rotation};
use crate::session::ZoomMode;

pub const PDF_RECORD_SCHEMA_VERSION: u32 = 1;
const MAX_KNOWN_PATHS: usize = 10;
const MAX_RECENT_SEARCHES: usize = 20;

fn default_schema_version() -> u32 {
    PDF_RECORD_SCHEMA_VERSION
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Computes the 64-character lowercase hexadecimal BLAKE2b-256 hash of `bytes` using `cryptoxide`.
pub fn blake2b256_hex(bytes: &[u8]) -> String {
    let mut ctx = Blake2b::<256>::new();
    ctx.update_mut(bytes);
    let digest = ctx.finalize();
    encode_hex_lower(&digest)
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn is_valid_blake2b256_hex(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfNote {
    pub id: u64,
    /// 0-indexed page number if pinned to a specific page, or `None` for a document-wide note.
    #[serde(default)]
    pub page_index: Option<usize>,
    /// Optional highlighted text excerpt captured from the PDF when creating the note.
    #[serde(default)]
    pub quote: Option<String>,
    pub body: String,
    #[serde(default)]
    pub created_at_unix: u64,
    #[serde(default)]
    pub updated_at_unix: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfBookmark {
    pub page_index: usize,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub created_at_unix: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredAiMessage {
    pub is_user: bool,
    pub label: String,
    #[serde(default)]
    pub thinking: String,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub show_thinking: bool,
    #[serde(default)]
    pub created_at_unix: u64,
}

/// Persistent per-PDF metadata, reading progress, search state, AI conversation, notes, and
/// bookmarks, keyed on disk by the document's BLAKE2b-256 content hash.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PdfRecord {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub blake2b256: String,
    pub file_name: String,
    pub last_path: PathBuf,
    #[serde(default)]
    pub known_paths: Vec<PathBuf>,
    #[serde(default)]
    pub metadata: DocMetadata,
    // Reading progress & view preferences
    #[serde(default)]
    pub current_page: usize,
    #[serde(default)]
    pub max_page_reached: usize,
    #[serde(default)]
    pub pages_visited: Vec<usize>,
    #[serde(default)]
    pub zoom_mode: ZoomMode,
    #[serde(default)]
    pub rotation: Rotation,
    #[serde(default)]
    pub render_mode: RenderMode,
    #[serde(default)]
    pub collapsed_outlines: Vec<String>,
    // Search state
    #[serde(default)]
    pub search_query: String,
    #[serde(default)]
    pub search_case_sensitive: bool,
    #[serde(default)]
    pub recent_searches: Vec<String>,
    // AI Assistant (biv)
    #[serde(default)]
    pub ai_messages: Vec<StoredAiMessage>,
    #[serde(default)]
    pub ai_scope: ContextScope,
    #[serde(default)]
    pub ai_model_used: Option<String>,
    // User annotations
    #[serde(default)]
    pub notes: Vec<PdfNote>,
    #[serde(default = "default_next_note_id")]
    pub next_note_id: u64,
    #[serde(default)]
    pub bookmarks: Vec<PdfBookmark>,
    // Activity stats
    #[serde(default)]
    pub first_opened_unix: u64,
    #[serde(default)]
    pub last_opened_unix: u64,
    #[serde(default)]
    pub open_count: u64,
}

fn default_next_note_id() -> u64 {
    1
}

impl PdfRecord {
    pub fn new(blake2b256: String, path: &Path, metadata: DocMetadata) -> Self {
        let now = now_unix_secs();
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let pages_visited = if metadata.page_count > 0 {
            vec![0]
        } else {
            Vec::new()
        };
        Self {
            schema_version: PDF_RECORD_SCHEMA_VERSION,
            blake2b256,
            file_name,
            last_path: path.to_path_buf(),
            known_paths: vec![path.to_path_buf()],
            metadata,
            current_page: 0,
            max_page_reached: 0,
            pages_visited,
            zoom_mode: ZoomMode::FitPage,
            rotation: Rotation::Deg0,
            render_mode: RenderMode::Raster,
            collapsed_outlines: Vec::new(),
            search_query: String::new(),
            search_case_sensitive: false,
            recent_searches: Vec::new(),
            ai_messages: Vec::new(),
            ai_scope: ContextScope::CurrentDoc,
            ai_model_used: None,
            notes: Vec::new(),
            next_note_id: 1,
            bookmarks: Vec::new(),
            first_opened_unix: now,
            last_opened_unix: now,
            open_count: 1,
        }
    }

    /// Updates path, metadata, and open statistics when an existing record is reopened.
    pub fn record_open(&mut self, path: &Path, metadata: DocMetadata) {
        let now = now_unix_secs();
        self.file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        self.last_path = path.to_path_buf();
        self.known_paths.retain(|p| p != path);
        self.known_paths.insert(0, path.to_path_buf());
        self.known_paths.truncate(MAX_KNOWN_PATHS);
        self.metadata = metadata;
        if self.first_opened_unix == 0 {
            self.first_opened_unix = now;
        }
        self.last_opened_unix = now;
        self.open_count = self.open_count.saturating_add(1);

        if self.metadata.page_count > 0 {
            let max_idx = self.metadata.page_count - 1;
            self.current_page = self.current_page.min(max_idx);
            self.max_page_reached = self.max_page_reached.min(max_idx);
            self.pages_visited.retain(|&p| p <= max_idx);
            self.record_page_visit(self.current_page);
        }

        // Ensure next_note_id stays strictly above any existing note id.
        let max_id = self.notes.iter().map(|n| n.id).max().unwrap_or(0);
        if self.next_note_id <= max_id {
            self.next_note_id = max_id + 1;
        }
    }

    pub fn record_page_visit(&mut self, page_index: usize) {
        self.current_page = page_index;
        if page_index > self.max_page_reached {
            self.max_page_reached = page_index;
        }
        if let Err(pos) = self.pages_visited.binary_search(&page_index) {
            self.pages_visited.insert(pos, page_index);
        }
    }

    pub fn progress_percent(&self) -> f32 {
        let total = self.metadata.page_count;
        if total == 0 {
            return 0.0;
        }
        ((self.pages_visited.len() as f32 / total as f32) * 100.0).clamp(0.0, 100.0)
    }

    pub fn set_search_state(&mut self, query: &str, case_sensitive: bool) {
        self.search_query = query.to_string();
        self.search_case_sensitive = case_sensitive;
    }

    pub fn push_recent_search(&mut self, query: &str) {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return;
        }
        self.recent_searches.retain(|q| q != trimmed);
        self.recent_searches.insert(0, trimmed.to_string());
        self.recent_searches.truncate(MAX_RECENT_SEARCHES);
    }

    pub fn add_note(
        &mut self,
        page_index: Option<usize>,
        quote: Option<String>,
        body: String,
    ) -> u64 {
        let now = now_unix_secs();
        let id = self.next_note_id.max(1);
        self.next_note_id = id + 1;
        let quote = quote.and_then(|q| {
            let trimmed = q.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        self.notes.insert(
            0,
            PdfNote {
                id,
                page_index,
                quote,
                body,
                created_at_unix: now,
                updated_at_unix: now,
            },
        );
        id
    }

    pub fn update_note(&mut self, id: u64, body: String) -> bool {
        if let Some(note) = self.notes.iter_mut().find(|n| n.id == id) {
            note.body = body;
            note.updated_at_unix = now_unix_secs();
            true
        } else {
            false
        }
    }

    pub fn delete_note(&mut self, id: u64) -> bool {
        let before = self.notes.len();
        self.notes.retain(|n| n.id != id);
        self.notes.len() != before
    }

    pub fn is_bookmarked(&self, page_index: usize) -> bool {
        self.bookmarks.iter().any(|b| b.page_index == page_index)
    }

    /// Toggles a bookmark on `page_index`. Returns `true` if added, `false` if removed.
    pub fn toggle_bookmark(&mut self, page_index: usize, label: String) -> bool {
        if let Some(pos) = self
            .bookmarks
            .iter()
            .position(|b| b.page_index == page_index)
        {
            self.bookmarks.remove(pos);
            false
        } else {
            self.bookmarks.push(PdfBookmark {
                page_index,
                label,
                created_at_unix: now_unix_secs(),
            });
            self.bookmarks.sort_by_key(|b| b.page_index);
            true
        }
    }
}

/// System application data directory where per-PDF JSON records are stored.
///
/// - macOS: `~/Library/Application Support/glyphstone/pdfs`
/// - Linux: `~/.local/share/glyphstone/pdfs`
/// - Windows: `%LOCALAPPDATA%\glyphstone\pdfs`
pub fn pdf_records_dir() -> Option<PathBuf> {
    dirs::data_local_dir()
        .or_else(dirs::config_dir)
        .map(|dir| dir.join("glyphstone").join("pdfs"))
}

pub fn record_file_path(blake2b256: &str) -> Option<PathBuf> {
    if !is_valid_blake2b256_hex(blake2b256) {
        return None;
    }
    pdf_records_dir().map(|dir| dir.join(format!("{blake2b256}.json")))
}

pub fn load_pdf_record(blake2b256: &str) -> Option<PdfRecord> {
    let dir = pdf_records_dir()?;
    load_pdf_record_from_dir(&dir, blake2b256)
}

pub fn save_pdf_record(record: &PdfRecord) {
    let Some(dir) = pdf_records_dir() else {
        return;
    };
    if let Err(err) = save_pdf_record_to_dir(&dir, record) {
        log::warn!(
            "Failed to persist PDF record for {}: {err}",
            record.blake2b256
        );
    }
}

pub fn load_pdf_record_from_dir(dir: &Path, blake2b256: &str) -> Option<PdfRecord> {
    if !is_valid_blake2b256_hex(blake2b256) {
        return None;
    }
    let path = dir.join(format!("{blake2b256}.json"));
    let contents = std::fs::read_to_string(&path).ok()?;
    match serde_json::from_str::<PdfRecord>(&contents) {
        Ok(record) => Some(record),
        Err(err) => {
            log::warn!(
                "Failed to parse persisted PDF record {}: {err}",
                path.display()
            );
            None
        }
    }
}

pub fn save_pdf_record_to_dir(dir: &Path, record: &PdfRecord) -> std::io::Result<()> {
    if !is_valid_blake2b256_hex(&record.blake2b256) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "invalid blake2b256 hash",
        ));
    }
    std::fs::create_dir_all(dir)?;
    let target = dir.join(format!("{}.json", record.blake2b256));
    let tmp = dir.join(format!("{}.json.tmp", record.blake2b256));
    let json = serde_json::to_string_pretty(record)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, &target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake2b256_matches_official_test_vectors() {
        assert_eq!(
            blake2b256_hex(b""),
            "0e5751c026e543b2e8ab2eb06099daa1d1e5df47778f7787faab45cdf12fe3a8"
        );
        assert_eq!(
            blake2b256_hex(b"abc"),
            "bddd813c634239723171ef3fee98579b94964e3bb1cb3e427262c8c068d52319"
        );
    }

    #[test]
    fn pdf_record_round_trips_on_disk_with_notes_ai_progress_and_search() {
        let dir = std::env::temp_dir().join(format!(
            "glyphstone-pdf-store-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let hash = blake2b256_hex(b"%PDF-1.7 sample content");
        let meta = DocMetadata {
            title: Some("Sample Paper".into()),
            author: Some("Ada Lovelace".into()),
            pdf_version: "Pdf17".into(),
            file_size_bytes: 1234,
            page_count: 10,
            ..Default::default()
        };
        let mut record = PdfRecord::new(hash.clone(), Path::new("/tmp/sample.pdf"), meta.clone());
        record.record_page_visit(3);
        record.record_page_visit(7);
        record.record_page_visit(3);
        record.zoom_mode = ZoomMode::FitWidth;
        record.rotation = Rotation::Deg90;
        record.render_mode = RenderMode::Svg;
        record.set_search_state("blake2b", true);
        record.push_recent_search("blake2b");
        record.ai_messages.push(StoredAiMessage {
            is_user: true,
            label: "Summarize".into(),
            thinking: String::new(),
            answer: String::new(),
            status: String::new(),
            show_thinking: false,
            created_at_unix: 100,
        });
        record.ai_messages.push(StoredAiMessage {
            is_user: false,
            label: "biv".into(),
            thinking: "Considering key sections".into(),
            answer: "Key finding on [Page 4].".into(),
            status: "Done".into(),
            show_thinking: false,
            created_at_unix: 101,
        });
        let note_id = record.add_note(
            Some(3),
            Some("Quoted passage".into()),
            "Check theorem 2".into(),
        );
        assert!(record.toggle_bookmark(3, "Page 4".into()));
        assert!(record.is_bookmarked(3));
        assert_eq!(record.pages_visited, vec![0, 3, 7]);
        assert!((record.progress_percent() - 30.0).abs() < 1e-4);

        save_pdf_record_to_dir(&dir, &record).unwrap();
        let mut loaded = load_pdf_record_from_dir(&dir, &hash).expect("record should load");
        assert_eq!(loaded, record);

        // Reopening under a moved path preserves notes/AI/progress and tracks the new path.
        loaded.record_open(Path::new("/tmp/moved/sample-renamed.pdf"), meta);
        assert_eq!(loaded.open_count, 2);
        assert_eq!(loaded.file_name, "sample-renamed.pdf");
        assert_eq!(loaded.known_paths.len(), 2);
        assert!(loaded.update_note(note_id, "Verified theorem 2".into()));
        assert_eq!(loaded.notes[0].body, "Verified theorem 2");
        assert!(loaded.delete_note(note_id));
        assert!(loaded.notes.is_empty());
        assert!(!loaded.toggle_bookmark(3, "Page 4".into()));
        assert!(!loaded.is_bookmarked(3));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_invalid_hash_paths() {
        let dir = std::env::temp_dir();
        assert!(load_pdf_record_from_dir(&dir, "../etc/passwd").is_none());
        assert!(record_file_path("not-a-valid-hash").is_none());
    }
}
