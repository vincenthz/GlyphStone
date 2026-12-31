use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::read_pdf::{ReadingTheme, Rotation};

const MAX_RECENT_FILES: usize = 12;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayoutMode {
    #[default]
    Single,
    Continuous,
    TwoPage,
}

impl LayoutMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Single => "Single",
            Self::Continuous => "Scroll",
            Self::TwoPage => "2-Page",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Single => Self::Continuous,
            Self::Continuous => Self::TwoPage,
            Self::TwoPage => Self::Single,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum ZoomMode {
    #[default]
    FitPage,
    FitWidth,
    Custom(f32),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedTab {
    pub path: PathBuf,
    pub page_index: usize,
    pub zoom_mode: ZoomMode,
    pub rotation: Rotation,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AppSession {
    #[serde(default)]
    pub recent_files: Vec<PathBuf>,
    #[serde(default)]
    pub tabs: Vec<SavedTab>,
    #[serde(default)]
    pub active_tab: usize,
    #[serde(default)]
    pub theme: ReadingTheme,
    #[serde(default = "default_true")]
    pub preserve_images_in_dark: bool,
    #[serde(default)]
    pub layout_mode: LayoutMode,
    #[serde(default = "default_true")]
    pub auto_reload: bool,
    #[serde(default = "default_true")]
    pub two_page_cover: bool,
    #[serde(default)]
    pub ai_model: Option<String>,
    #[serde(default = "default_true")]
    pub ai_thinking: bool,
    #[serde(default)]
    pub ai_use_cpu: bool,
}

fn default_true() -> bool {
    true
}

impl Default for AppSession {
    fn default() -> Self {
        Self {
            recent_files: Vec::new(),
            tabs: Vec::new(),
            active_tab: 0,
            theme: ReadingTheme::Light,
            preserve_images_in_dark: true,
            layout_mode: LayoutMode::Single,
            auto_reload: true,
            two_page_cover: true,
            ai_model: None,
            ai_thinking: true,
            ai_use_cpu: false,
        }
    }
}

impl AppSession {
    pub fn load() -> Self {
        let path = session_file_path()
            .filter(|p| p.exists())
            .or_else(legacy_session_file_path);
        let Some(path) = path else {
            return Self::default();
        };
        let Ok(contents) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        serde_json::from_str(&contents).unwrap_or_default()
    }

    pub fn save(&self) {
        let Some(path) = session_file_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, json);
        }
    }

    pub fn record_recent(&mut self, path: &Path) {
        self.recent_files.retain(|p| p != path);
        self.recent_files.insert(0, path.to_path_buf());
        self.recent_files.truncate(MAX_RECENT_FILES);
    }
}

fn session_file_path() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join("glyphstone").join("session.json"))
}

fn legacy_session_file_path() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join("gpui-hayro").join("session.json"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_files_deduplicates_and_caps_at_limit() {
        let mut session = AppSession::default();
        for i in 0..15 {
            session.record_recent(&PathBuf::from(format!("/tmp/doc-{i}.pdf")));
        }
        assert_eq!(session.recent_files.len(), MAX_RECENT_FILES);
        assert_eq!(session.recent_files[0], PathBuf::from("/tmp/doc-14.pdf"));

        // Re-opening an older file moves it to the front without duplicating.
        session.record_recent(&PathBuf::from("/tmp/doc-10.pdf"));
        assert_eq!(session.recent_files.len(), MAX_RECENT_FILES);
        assert_eq!(session.recent_files[0], PathBuf::from("/tmp/doc-10.pdf"));
    }

    #[test]
    fn session_round_trips_through_json() {
        let mut session = AppSession {
            theme: ReadingTheme::Dark,
            layout_mode: LayoutMode::Continuous,
            ..Default::default()
        };
        session.tabs.push(SavedTab {
            path: PathBuf::from("/tmp/sample.pdf"),
            page_index: 3,
            zoom_mode: ZoomMode::FitWidth,
            rotation: Rotation::Deg90,
        });
        let json = serde_json::to_string(&session).unwrap();
        let decoded: AppSession = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.theme, ReadingTheme::Dark);
        assert_eq!(decoded.layout_mode, LayoutMode::Continuous);
        assert_eq!(decoded.tabs.len(), 1);
        assert_eq!(decoded.tabs[0].page_index, 3);
        assert_eq!(decoded.tabs[0].rotation, Rotation::Deg90);
    }
}
