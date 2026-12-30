use hayro_interpret::font::GlyphRun;
use hayro_interpret::hayro_cmap::BfString;
use hayro_interpret::hayro_syntax::page::Page;
use hayro_interpret::kurbo::{BezPath, Point, Rect};
use hayro_interpret::util::TransformExt;
use hayro_interpret::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, SoftMask, interpret_page,
};

/// A single extracted character or ligature with its bounding box in top-left page coordinates.
#[derive(Clone, Debug)]
pub struct TextChar {
    pub byte_start: usize,
    pub byte_end: usize,
    /// `[x0, y0, x1, y1]` in top-left display coordinates (before user rotation/zoom).
    pub rect: [f32; 4],
    pub line: usize,
}

/// Extracted text and per-character geometry for one PDF page.
#[derive(Clone, Debug, Default)]
pub struct PageText {
    pub text: String,
    pub chars: Vec<TextChar>,
}

/// A search hit on a specific page, with merged line highlight boxes and a preview snippet.
#[derive(Clone, Debug)]
pub struct SearchMatch {
    pub page_index: usize,
    pub rects: Vec<[f32; 4]>,
    pub snippet: String,
}

impl PageText {
    /// Returns the index in `self.chars` closest to `(x, y)` in page coordinates.
    pub fn hit_test(&self, x: f32, y: f32) -> Option<usize> {
        if self.chars.is_empty() {
            return None;
        }
        // First check direct containment with a tiny vertical tolerance.
        for (idx, ch) in self.chars.iter().enumerate() {
            if x >= ch.rect[0] - 1.5
                && x <= ch.rect[2] + 1.5
                && y >= ch.rect[1] - 2.0
                && y <= ch.rect[3] + 2.0
            {
                return Some(idx);
            }
        }
        // Otherwise find the nearest character, weighting vertical distance more heavily so
        // dragging across lines snaps cleanly to the line under the cursor.
        let mut best_idx = 0;
        let mut best_dist = f32::INFINITY;
        for (idx, ch) in self.chars.iter().enumerate() {
            let cx = 0.5 * (ch.rect[0] + ch.rect[2]);
            let cy = 0.5 * (ch.rect[1] + ch.rect[3]);
            let dx = x - cx;
            let dy = (y - cy) * 3.0;
            let d = dx * dx + dy * dy;
            if d < best_dist {
                best_dist = d;
                best_idx = idx;
            }
        }
        Some(best_idx)
    }

    /// Expands a character index to word boundaries (for double-click selection).
    pub fn word_bounds(&self, char_idx: usize) -> Option<(usize, usize)> {
        let ch = self.chars.get(char_idx)?;
        let is_word = |idx: usize| -> bool {
            let c = &self.chars[idx];
            self.text[c.byte_start..c.byte_end]
                .chars()
                .any(|ch| ch.is_alphanumeric() || ch == '_')
        };
        if !is_word(char_idx) {
            return Some((char_idx, char_idx));
        }
        let line = ch.line;
        let mut start = char_idx;
        while start > 0 && self.chars[start - 1].line == line && is_word(start - 1) {
            start -= 1;
        }
        let mut end = char_idx;
        while end + 1 < self.chars.len() && self.chars[end + 1].line == line && is_word(end + 1) {
            end += 1;
        }
        Some((start, end))
    }

    /// Expands a character index to full line boundaries (for triple-click selection).
    pub fn line_bounds(&self, char_idx: usize) -> Option<(usize, usize)> {
        let line = self.chars.get(char_idx)?.line;
        let mut start = char_idx;
        while start > 0 && self.chars[start - 1].line == line {
            start -= 1;
        }
        let mut end = char_idx;
        while end + 1 < self.chars.len() && self.chars[end + 1].line == line {
            end += 1;
        }
        Some((start, end))
    }

    /// Returns the selected substring and merged per-line highlight rects for `[a..=b]`.
    pub fn selection_slice(&self, a: usize, b: usize) -> (String, Vec<[f32; 4]>) {
        if self.chars.is_empty() {
            return (String::new(), Vec::new());
        }
        let lo = a.min(b).min(self.chars.len() - 1);
        let hi = a.max(b).min(self.chars.len() - 1);
        let byte_start = self.chars[lo].byte_start;
        let byte_end = self.chars[hi].byte_end;
        let slice = self.text[byte_start..byte_end].to_string();
        let rects = merge_char_rects(&self.chars[lo..=hi]);
        (slice, rects)
    }

    /// Returns merged highlight rects for any byte range in `self.text`.
    pub fn rects_for_byte_range(&self, byte_start: usize, byte_end: usize) -> Vec<[f32; 4]> {
        let matching: Vec<TextChar> = self
            .chars
            .iter()
            .filter(|c| c.byte_end > byte_start && c.byte_start < byte_end)
            .cloned()
            .collect();
        merge_char_rects(&matching)
    }
}

fn merge_char_rects(chars: &[TextChar]) -> Vec<[f32; 4]> {
    let mut rects: Vec<[f32; 4]> = Vec::new();
    let mut current_line: Option<usize> = None;

    for ch in chars {
        if current_line == Some(ch.line)
            && let Some(last) = rects.last_mut()
            && ch.rect[0] <= last[2] + (last[3] - last[1]).max(8.0) * 1.5
        {
            last[0] = last[0].min(ch.rect[0]);
            last[1] = last[1].min(ch.rect[1]);
            last[2] = last[2].max(ch.rect[2]);
            last[3] = last[3].max(ch.rect[3]);
            continue;
        }
        current_line = Some(ch.line);
        rects.push(ch.rect);
    }

    rects
}

pub fn extract_page_text<'a>(
    page: &'a Page<'a>,
    cache: &InterpreterCache<'a>,
    settings: &InterpreterSettings,
) -> PageText {
    let (w, h) = page.render_dimensions();
    let transform = page.initial_transform(true).to_kurbo();
    let target = Rect::new(0.0, 0.0, f64::from(w), f64::from(h));
    let mut state = Context::new(transform, target, cache, page.xref(), settings.clone());
    let mut device = TextExtractorDevice::default();
    interpret_page(page, &mut state, &mut device);
    device.finish()
}

#[derive(Default)]
struct TextExtractorDevice {
    text: String,
    chars: Vec<TextChar>,
    current_line: usize,
    last_baseline_y: Option<f32>,
    last_right_x: Option<f32>,
    last_font_size: f32,
}

impl TextExtractorDevice {
    fn finish(self) -> PageText {
        PageText {
            text: self.text,
            chars: self.chars,
        }
    }

    fn push_glyph(&mut self, s: &str, x: f32, baseline_y: f32, width: f32, font_size: f32) {
        if s.is_empty() {
            return;
        }

        let size = font_size.max(4.0);
        if let Some(prev_y) = self.last_baseline_y {
            let line_threshold = size.max(self.last_font_size) * 0.65;
            if (baseline_y - prev_y).abs() > line_threshold {
                if !self.text.is_empty() && !self.text.ends_with('\n') {
                    self.text.push('\n');
                }
                self.current_line += 1;
                self.last_right_x = None;
            } else if let Some(prev_right) = self.last_right_x {
                let gap = x - prev_right;
                if gap > size * 0.22
                    && !self.text.is_empty()
                    && !self.text.ends_with([' ', '\n', '\t'])
                    && !s.starts_with(' ')
                {
                    let space_start = self.text.len();
                    self.text.push(' ');
                    let space_end = self.text.len();
                    self.chars.push(TextChar {
                        byte_start: space_start,
                        byte_end: space_end,
                        rect: [
                            prev_right,
                            baseline_y - size * 0.85,
                            x,
                            baseline_y + size * 0.2,
                        ],
                        line: self.current_line,
                    });
                }
            }
        }

        let byte_start = self.text.len();
        self.text.push_str(s);
        let byte_end = self.text.len();

        let rect = [
            x,
            baseline_y - size * 0.85,
            x + width.max(size * 0.25),
            baseline_y + size * 0.2,
        ];
        self.chars.push(TextChar {
            byte_start,
            byte_end,
            rect,
            line: self.current_line,
        });

        self.last_baseline_y = Some(baseline_y);
        self.last_right_x = Some(rect[2]);
        self.last_font_size = size;
    }
}

impl<'a> Device<'a> for TextExtractorDevice {
    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {}
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {}
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}

    fn draw_glyph_run(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        _draw_mode: &DrawMode,
    ) {
        let glyphs = glyph_run.glyphs();
        if glyphs.is_empty() {
            return;
        }

        let positions: Vec<(Point, f32)> = glyphs
            .iter()
            .map(|g| {
                let full = props.transform * g.transform();
                let origin = full * Point::ZERO;
                let [a, b, c, d, _, _] = full.as_coeffs();
                let sx = a.hypot(b);
                let sy = c.hypot(d);
                let font_size = sy.max(sx) as f32;
                (origin, font_size)
            })
            .collect();

        for (i, glyph) in glyphs.iter().enumerate() {
            let unicode = match glyph.as_unicode() {
                Some(BfString::Char(c)) => {
                    let mut s = String::with_capacity(4);
                    s.push(c);
                    s
                }
                Some(BfString::String(s)) => s,
                None => {
                    let code = glyph.char_code();
                    if (0x20..=0x7E).contains(&code)
                        && let Some(c) = char::from_u32(code)
                    {
                        c.to_string()
                    } else {
                        continue;
                    }
                }
            };

            let (origin, font_size) = positions[i];
            let width = if let Some((next_origin, _)) = positions.get(i + 1) {
                let dx = (next_origin.x - origin.x) as f32;
                let dy = (next_origin.y - origin.y).abs() as f32;
                if dx > 0.0 && dy < font_size.max(4.0) * 0.5 {
                    dx.min(font_size.max(4.0) * 1.5)
                } else {
                    font_size * 0.55
                }
            } else {
                font_size * 0.55
            };

            self.push_glyph(&unicode, origin.x as f32, origin.y as f32, width, font_size);
        }
    }
}

pub fn search_pages(
    pages: &[Option<PageText>],
    query: &str,
    case_sensitive: bool,
) -> Vec<SearchMatch> {
    let query = query.trim();
    if query.is_empty() {
        return Vec::new();
    }

    let needle = if case_sensitive {
        query.to_string()
    } else {
        query.to_lowercase()
    };
    let mut matches = Vec::new();

    for (page_index, maybe_text) in pages.iter().enumerate() {
        let Some(page_text) = maybe_text else {
            continue;
        };
        if page_text.text.is_empty() {
            continue;
        }

        if case_sensitive {
            let mut offset = 0;
            while let Some(pos) = page_text.text[offset..].find(&needle) {
                let byte_start = offset + pos;
                let byte_end = byte_start + needle.len();
                let rects = page_text.rects_for_byte_range(byte_start, byte_end);
                let snippet = build_snippet(&page_text.text, byte_start, byte_end);
                matches.push(SearchMatch {
                    page_index,
                    rects,
                    snippet,
                });
                offset = byte_end;
            }
        } else {
            // Build lowercase text with byte-offset mapping back to the original UTF-8 text.
            let (lower, byte_map) = lowercase_with_map(&page_text.text);
            let mut offset = 0;
            while let Some(pos) = lower[offset..].find(&needle) {
                let lo_start = offset + pos;
                let lo_end = lo_start + needle.len();
                let orig_start = byte_map[lo_start];
                let orig_end = byte_map[lo_end];
                let rects = page_text.rects_for_byte_range(orig_start, orig_end);
                let snippet = build_snippet(&page_text.text, orig_start, orig_end);
                matches.push(SearchMatch {
                    page_index,
                    rects,
                    snippet,
                });
                offset = lo_end;
            }
        }
    }

    matches
}

fn lowercase_with_map(src: &str) -> (String, Vec<usize>) {
    let mut lower = String::with_capacity(src.len());
    let mut map = Vec::with_capacity(src.len() + 1);
    for (orig_idx, ch) in src.char_indices() {
        for lc in ch.to_lowercase() {
            let mut buf = [0u8; 4];
            let encoded = lc.encode_utf8(&mut buf);
            for _ in 0..encoded.len() {
                map.push(orig_idx);
            }
            lower.push_str(encoded);
        }
    }
    map.push(src.len());
    (lower, map)
}

fn build_snippet(text: &str, byte_start: usize, byte_end: usize) -> String {
    let mut start = byte_start.saturating_sub(28);
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (byte_end + 36).min(text.len());
    while end < text.len() && !text.is_char_boundary(end) {
        end += 1;
    }
    let core: String = text[start..end]
        .chars()
        .map(|c| if c.is_whitespace() { ' ' } else { c })
        .collect();
    let prefix = if start > 0 { "…" } else { "" };
    let suffix = if end < text.len() { "…" } else { "" };
    format!("{prefix}{}{suffix}", core.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_page_text() -> PageText {
        let mut dev = TextExtractorDevice::default();
        // Line 0: "Hello World"
        for (i, ch) in "Hello".chars().enumerate() {
            dev.push_glyph(&ch.to_string(), 10.0 + i as f32 * 8.0, 20.0, 8.0, 12.0);
        }
        // Gap > 12 * 0.22 inserts a space automatically
        for (i, ch) in "World".chars().enumerate() {
            dev.push_glyph(&ch.to_string(), 60.0 + i as f32 * 8.0, 20.0, 8.0, 12.0);
        }
        // Line 1: "rust pdf"
        for (i, ch) in "rust".chars().enumerate() {
            dev.push_glyph(&ch.to_string(), 10.0 + i as f32 * 8.0, 40.0, 8.0, 12.0);
        }
        dev.finish()
    }

    #[test]
    fn inserts_spaces_and_newlines() {
        let pt = sample_page_text();
        assert_eq!(pt.text, "Hello World\nrust");
    }

    #[test]
    fn searches_case_insensitively_and_sensitively() {
        let pages = vec![Some(sample_page_text())];
        let insens = search_pages(&pages, "world", false);
        assert_eq!(insens.len(), 1);
        assert_eq!(insens[0].page_index, 0);
        assert!(!insens[0].rects.is_empty());

        let sens = search_pages(&pages, "world", true);
        assert!(sens.is_empty());

        let sens_hit = search_pages(&pages, "World", true);
        assert_eq!(sens_hit.len(), 1);
    }

    #[test]
    fn word_and_line_selection_bounds() {
        let pt = sample_page_text();
        let hit = pt.hit_test(18.0, 16.0).unwrap();
        let (ws, we) = pt.word_bounds(hit).unwrap();
        let (word, rects) = pt.selection_slice(ws, we);
        assert_eq!(word, "Hello");
        assert_eq!(rects.len(), 1);

        let (ls, le) = pt.line_bounds(hit).unwrap();
        let (line, _) = pt.selection_slice(ls, le);
        assert_eq!(line, "Hello World");
    }
}
