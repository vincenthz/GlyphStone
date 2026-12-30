use std::collections::{HashMap, HashSet};

use hayro_interpret::hayro_syntax::Pdf;
use hayro_interpret::hayro_syntax::object::{
    Array, Dict, Name, Object, ObjectIdentifier, Rect as PdfRect, String as PdfString,
};
use hayro_interpret::hayro_syntax::page::Page;
use hayro_interpret::util::TransformExt;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DocMetadata {
    pub title: Option<String>,
    pub author: Option<String>,
    pub subject: Option<String>,
    pub keywords: Option<String>,
    pub creator: Option<String>,
    pub producer: Option<String>,
    pub pdf_version: String,
    pub file_size_bytes: u64,
    pub page_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlineItem {
    pub title: String,
    pub page_index: Option<usize>,
    pub children: Vec<OutlineItem>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LinkTarget {
    Page(usize),
    Uri(String),
}

/// A clickable link region in top-left display coordinates (before user rotation/zoom).
#[derive(Clone, Debug, PartialEq)]
pub struct PageLink {
    pub rect: [f32; 4], // [x0, y0, x1, y1]
    pub target: LinkTarget,
}

impl PageLink {
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.rect[0] && x <= self.rect[2] && y >= self.rect[1] && y <= self.rect[3]
    }

    pub fn display_label(&self) -> String {
        match &self.target {
            LinkTarget::Page(idx) => format!("Jump to page {}", idx + 1),
            LinkTarget::Uri(uri) => uri.clone(),
        }
    }
}

pub fn extract_metadata(pdf: &Pdf, file_size_bytes: u64) -> DocMetadata {
    let meta = pdf.metadata();
    let decode_opt = |bytes: &Option<Box<[u8]>>| -> Option<String> {
        bytes
            .as_deref()
            .map(decode_pdf_text_string)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    DocMetadata {
        title: decode_opt(&meta.title),
        author: decode_opt(&meta.author),
        subject: decode_opt(&meta.subject),
        keywords: decode_opt(&meta.keywords),
        creator: decode_opt(&meta.creator),
        producer: decode_opt(&meta.producer),
        pdf_version: format!("{:?}", pdf.version()),
        file_size_bytes,
        page_count: pdf.pages().len(),
    }
}

/// Builds a map from page object ID to 0-based page index for fast destination resolution.
pub fn build_page_id_map(pdf: &Pdf) -> HashMap<ObjectIdentifier, usize> {
    let mut map = HashMap::with_capacity(pdf.pages().len());
    for (idx, page) in pdf.pages().iter().enumerate() {
        if let Some(id) = page.raw().obj_id() {
            map.insert(id, idx);
        }
    }
    map
}

pub fn extract_outline(pdf: &Pdf, page_ids: &HashMap<ObjectIdentifier, usize>) -> Vec<OutlineItem> {
    let xref = pdf.xref();
    let Some(catalog) = xref.get::<Dict<'_>>(xref.root_id()) else {
        return Vec::new();
    };
    let Some(outlines) = catalog.get::<Dict<'_>>(b"Outlines") else {
        return Vec::new();
    };
    let named_dests = collect_named_dests(&catalog);
    let mut visited = HashSet::new();
    extract_outline_siblings(&outlines, b"First", page_ids, &named_dests, &mut visited, 0)
}

fn extract_outline_siblings<'a>(
    parent: &Dict<'a>,
    first_key: &[u8],
    page_ids: &HashMap<ObjectIdentifier, usize>,
    named_dests: &HashMap<Vec<u8>, usize>,
    visited: &mut HashSet<ObjectIdentifier>,
    depth: usize,
) -> Vec<OutlineItem> {
    if depth > 32 {
        return Vec::new();
    }
    let mut items = Vec::new();
    let mut current = parent.get::<Dict<'a>>(first_key);

    while let Some(dict) = current {
        if let Some(id) = dict.obj_id()
            && !visited.insert(id)
        {
            break;
        }

        let title = dict
            .get::<PdfString<'a>>(b"Title")
            .map(|s| decode_pdf_text_string(s.as_bytes()))
            .unwrap_or_default()
            .trim()
            .to_string();

        let page_index = resolve_outline_page(&dict, page_ids, named_dests);
        let children = if dict.contains_key(b"First") {
            extract_outline_siblings(&dict, b"First", page_ids, named_dests, visited, depth + 1)
        } else {
            Vec::new()
        };

        if !title.is_empty() || !children.is_empty() {
            items.push(OutlineItem {
                title: if title.is_empty() {
                    "(Untitled)".to_string()
                } else {
                    title
                },
                page_index,
                children,
            });
        }

        current = dict.get::<Dict<'a>>(b"Next");
    }

    items
}

pub fn extract_page_links(
    page: &Page<'_>,
    page_ids: &HashMap<ObjectIdentifier, usize>,
    named_dests: &HashMap<Vec<u8>, usize>,
) -> Vec<PageLink> {
    let Some(annots) = page.raw().get::<Array<'_>>(b"Annots") else {
        return Vec::new();
    };
    let initial = page.initial_transform(true).to_kurbo();
    let mut links = Vec::new();

    for annot in annots.iter::<Dict<'_>>() {
        let is_link = annot
            .get::<Name<'_>>(b"Subtype")
            .is_some_and(|s| s.as_ref() == b"Link");
        if !is_link {
            continue;
        }
        let Some(pdf_rect) = annot.get::<PdfRect>(b"Rect") else {
            continue;
        };
        let Some(target) = resolve_link_target(&annot, page_ids, named_dests) else {
            continue;
        };

        let p0 = initial * hayro_interpret::kurbo::Point::new(pdf_rect.x0, pdf_rect.y0);
        let p1 = initial * hayro_interpret::kurbo::Point::new(pdf_rect.x1, pdf_rect.y1);
        let x0 = p0.x.min(p1.x) as f32;
        let y0 = p0.y.min(p1.y) as f32;
        let x1 = p0.x.max(p1.x) as f32;
        let y1 = p0.y.max(p1.y) as f32;
        if (x1 - x0) > 0.5 && (y1 - y0) > 0.5 {
            links.push(PageLink {
                rect: [x0, y0, x1, y1],
                target,
            });
        }
    }

    links
}

pub fn extract_all_links(
    pdf: &Pdf,
    page_ids: &HashMap<ObjectIdentifier, usize>,
) -> Vec<Vec<PageLink>> {
    let xref = pdf.xref();
    let named_dests = xref
        .get::<Dict<'_>>(xref.root_id())
        .map(|cat| collect_named_dests(&cat))
        .unwrap_or_default();

    pdf.pages()
        .iter()
        .map(|page| extract_page_links(page, page_ids, &named_dests))
        .collect()
}

fn resolve_outline_page(
    dict: &Dict<'_>,
    page_ids: &HashMap<ObjectIdentifier, usize>,
    named_dests: &HashMap<Vec<u8>, usize>,
) -> Option<usize> {
    if let Some(obj) = dict.get::<Object<'_>>(b"Dest")
        && let Some(page) = resolve_dest_object(obj, page_ids, named_dests)
    {
        return Some(page);
    }
    if let Some(action) = dict.get::<Dict<'_>>(b"A") {
        let is_goto = action
            .get::<Name<'_>>(b"S")
            .is_some_and(|s| s.as_ref() == b"GoTo");
        if is_goto && let Some(dest) = action.get::<Object<'_>>(b"D") {
            return resolve_dest_object(dest, page_ids, named_dests);
        }
    }
    None
}

fn resolve_link_target(
    annot: &Dict<'_>,
    page_ids: &HashMap<ObjectIdentifier, usize>,
    named_dests: &HashMap<Vec<u8>, usize>,
) -> Option<LinkTarget> {
    if let Some(action) = annot.get::<Dict<'_>>(b"A")
        && let Some(subtype) = action.get::<Name<'_>>(b"S")
    {
        match subtype.as_ref() {
            b"URI" => {
                if let Some(uri) = action.get::<PdfString<'_>>(b"URI") {
                    let s = decode_pdf_text_string(uri.as_bytes());
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        return Some(LinkTarget::Uri(trimmed.to_string()));
                    }
                }
            }
            b"GoTo" => {
                if let Some(dest) = action.get::<Object<'_>>(b"D")
                    && let Some(page) = resolve_dest_object(dest, page_ids, named_dests)
                {
                    return Some(LinkTarget::Page(page));
                }
            }
            _ => {}
        }
    }
    if let Some(dest) = annot.get::<Object<'_>>(b"Dest")
        && let Some(page) = resolve_dest_object(dest, page_ids, named_dests)
    {
        return Some(LinkTarget::Page(page));
    }
    None
}

fn resolve_dest_object(
    obj: Object<'_>,
    page_ids: &HashMap<ObjectIdentifier, usize>,
    named_dests: &HashMap<Vec<u8>, usize>,
) -> Option<usize> {
    match obj {
        Object::Array(arr) => resolve_dest_array(&arr, page_ids),
        Object::String(s) => named_dests.get(s.as_bytes()).copied(),
        Object::Name(n) => named_dests.get(n.as_ref()).copied(),
        Object::Dict(d) => d
            .get::<Array<'_>>(b"D")
            .and_then(|arr| resolve_dest_array(&arr, page_ids)),
        _ => None,
    }
}

fn resolve_dest_array(
    arr: &Array<'_>,
    page_ids: &HashMap<ObjectIdentifier, usize>,
) -> Option<usize> {
    let first = arr.raw_iter().next()?;
    if let Some(obj_ref) = first.as_obj_ref() {
        let id: ObjectIdentifier = obj_ref.into();
        if let Some(&idx) = page_ids.get(&id) {
            return Some(idx);
        }
    }
    // Some PDFs use a 0-based integer page index directly.
    arr.iter::<usize>().next()
}

fn collect_named_dests(catalog: &Dict<'_>) -> HashMap<Vec<u8>, usize> {
    let mut map = HashMap::new();
    // PDF 1.2+ /Names -> /Dests name tree
    if let Some(names) = catalog.get::<Dict<'_>>(b"Names")
        && let Some(dests_tree) = names.get::<Dict<'_>>(b"Dests")
    {
        let mut visited = HashSet::new();
        walk_dest_name_tree(&dests_tree, &mut map, &mut visited, 0);
    }
    map
}

fn walk_dest_name_tree(
    node: &Dict<'_>,
    out: &mut HashMap<Vec<u8>, usize>,
    visited: &mut HashSet<ObjectIdentifier>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    if let Some(id) = node.obj_id()
        && !visited.insert(id)
    {
        return;
    }
    if let Some(names_arr) = node.get::<Array<'_>>(b"Names") {
        let mut iter = names_arr.iter::<Object<'_>>();
        while let (Some(key_obj), Some(val_obj)) = (iter.next(), iter.next()) {
            let key_bytes = match key_obj {
                Object::String(s) => s.as_bytes().to_vec(),
                Object::Name(n) => n.as_ref().to_vec(),
                _ => continue,
            };
            // Store integer page destinations if present; object-ref destinations are resolved
            // via the page_ids map when needed.
            if let Object::Array(arr) = val_obj
                && let Some(idx) = arr.iter::<usize>().next()
            {
                out.insert(key_bytes, idx);
            }
        }
    }
    if let Some(kids) = node.get::<Array<'_>>(b"Kids") {
        for kid in kids.iter::<Dict<'_>>() {
            walk_dest_name_tree(&kid, out, visited, depth + 1);
        }
    }
}

/// Decodes a PDF text string (UTF-16BE with BOM, UTF-8 with BOM, or PDFDocEncoding/Latin-1).
pub fn decode_pdf_text_string(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(rest).into_owned();
    }
    if let Ok(utf8) = std::str::from_utf8(bytes) {
        return utf8.to_string();
    }
    bytes.iter().map(|&b| char::from(b)).collect()
}

pub fn format_file_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.2} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_utf16be_and_utf8_and_latin1() {
        // UTF-16BE BOM + "Hi"
        let utf16 = [0xFE, 0xFF, 0x00, b'H', 0x00, b'i'];
        assert_eq!(decode_pdf_text_string(&utf16), "Hi");

        // UTF-8 BOM + "Café"
        let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
        utf8_bom.extend_from_slice("Café".as_bytes());
        assert_eq!(decode_pdf_text_string(&utf8_bom), "Café");

        // Latin-1 fallback (0xE9 = 'é')
        assert_eq!(decode_pdf_text_string(&[b'C', b'a', b'f', 0xE9]), "Café");
    }

    #[test]
    fn formats_file_sizes() {
        assert_eq!(format_file_size(512), "512 B");
        assert_eq!(format_file_size(2048), "2.0 KB");
        assert_eq!(format_file_size(5 * 1024 * 1024), "5.00 MB");
    }

    #[test]
    fn page_link_hit_testing() {
        let link = PageLink {
            rect: [10.0, 20.0, 110.0, 40.0],
            target: LinkTarget::Uri("https://example.com".into()),
        };
        assert!(link.contains(50.0, 30.0));
        assert!(!link.contains(5.0, 30.0));
        assert_eq!(link.display_label(), "https://example.com");
    }
}
