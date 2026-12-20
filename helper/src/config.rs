//! Runtime configuration and on-disk locations.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Pinned Answerer file. The SHA-256 and size are checked after download,
/// so a mirror can never hand us different bytes.
pub const ANSWERER_FILE: &str = "answerer.gguf";
pub const ANSWERER_SHA256: &str = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223";
pub const ANSWERER_BYTES: u64 = 1_280_835_840;
pub const ANSWERER_URLS: &[&str] = &[
    "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
    "https://huggingface.co/volantis-labs/qwen3.5-2b/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
];

/// Embedding width of bge-small-en-v1.5.
pub const EMBED_DIM: usize = 384;

/// Instruction prefix bge models expect on search queries (not on passages).
pub const QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Seconds without a ping from the plugin before the helper exits.
    pub orphan_timeout_secs: u64,
    /// Seconds without use before the Embedder is unloaded.
    pub embedder_idle_secs: u64,
    /// Seconds without a question before the Answerer is unloaded.
    pub answerer_idle_secs: u64,
    /// Minimum cosine similarity of the best Chunk for Ask Mode to answer.
    pub answer_min_similarity: f32,
    /// Vector hits below this cosine similarity are dropped from search results.
    pub search_min_similarity: f32,
    /// Number of Chunks given to the Answerer.
    pub context_chunks: usize,
    /// Maximum tokens the Answerer may generate.
    pub max_answer_tokens: usize,
    /// Answerer context window.
    pub answer_ctx: u32,
    /// Pause the model download below this battery percent when unplugged.
    pub min_battery_percent: u8,
    /// Download URLs, tried in order. Empty means the built-in list.
    pub answerer_urls: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            orphan_timeout_secs: 60,
            embedder_idle_secs: 300,
            answerer_idle_secs: 300,
            answer_min_similarity: 0.60,
            search_min_similarity: 0.50,
            context_chunks: 6,
            max_answer_tokens: 600,
            answer_ctx: 4096,
            min_battery_percent: 20,
            answerer_urls: Vec::new(),
        }
    }
}

impl Config {
    pub fn load(home: &Path) -> Self {
        let path = home.join("config.json");
        match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
                eprintln!("recall: ignoring invalid {}: {e}", path.display());
                Config::default()
            }),
            Err(_) => Config::default(),
        }
    }

    pub fn urls(&self) -> Vec<String> {
        if self.answerer_urls.is_empty() {
            ANSWERER_URLS.iter().map(|s| s.to_string()).collect()
        } else {
            self.answerer_urls.clone()
        }
    }
}

/// All paths the helper touches.
#[derive(Debug, Clone)]
pub struct Paths {
    pub home: PathBuf,
    pub socket: PathBuf,
    pub lock: PathBuf,
    pub index: PathBuf,
    pub models: PathBuf,
    pub model_state: PathBuf,
    pub embedder: Option<PathBuf>,
}

impl Paths {
    pub fn new(home: PathBuf, embedder: Option<PathBuf>) -> Self {
        Self {
            socket: home.join("recall.sock"),
            lock: home.join("recall.lock"),
            index: home.join("index.db"),
            models: home.join("models"),
            model_state: home.join("model_state.json"),
            home,
            embedder,
        }
    }

    pub fn answerer(&self) -> PathBuf {
        self.models.join(ANSWERER_FILE)
    }

    pub fn answerer_partial(&self) -> PathBuf {
        self.models.join(format!("{ANSWERER_FILE}.partial"))
    }

    /// `~/Library/Application Support/Recall` on macOS, `~/.local/share/recall` elsewhere.
    pub fn default_home() -> PathBuf {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
        if cfg!(target_os = "macos") {
            home.join("Library/Application Support/Recall")
        } else {
            home.join(".local/share/recall")
        }
    }
}
