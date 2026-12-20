//! Socket messages. One JSON object per line in each direction.

use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Request {
    Ping,
    Status,
    UpsertNote {
        id: String,
        title: String,
        #[serde(default)]
        path: Option<String>,
        text: String,
    },
    DeleteNote {
        id: String,
    },
    RenameNote {
        old_id: String,
        new_id: String,
        title: String,
        #[serde(default)]
        path: Option<String>,
    },
    /// Remove every Note whose ID is not in `keep` (tabs closed while Sublime was off).
    Prune {
        keep: Vec<String>,
    },
    Search {
        query: String,
        #[serde(default = "default_k")]
        k: usize,
        #[serde(default)]
        flush: bool,
    },
    Related {
        text: String,
        #[serde(default)]
        note_id: Option<String>,
        #[serde(default = "default_related_k")]
        k: usize,
    },
    Ask {
        question: String,
    },
    ModelStatus,
    StartModelDownload,
    PauseModelDownload,
    DeleteModel,
    Shutdown,
}

fn default_k() -> usize {
    10
}

fn default_related_k() -> usize {
    5
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub note_id: String,
    pub title: String,
    pub path: Option<String>,
    /// Zero-based line of the best-matching line inside the Chunk.
    pub line: u32,
    /// The best-matching line, for display.
    pub preview: String,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Source {
    pub n: usize,
    pub note_id: String,
    pub title: String,
    pub path: Option<String>,
    pub line: u32,
    pub cited: bool,
}

/// Streamed Ask Mode events.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AskEvent {
    Searching,
    #[allow(dead_code)]
    Loading,
    Token { text: String },
    Done { sources: Vec<Source>, not_found: bool },
    Error { message: String, code: String },
}
