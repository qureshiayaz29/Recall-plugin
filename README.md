# Recall for Sublime Text

Search and ask questions across every open tab in Sublime Text, saved or unsaved. Everything runs offline on your Mac.

- **Search by meaning and by exact words.** "order retries" finds the paragraph that says "resubmit failed orders", and `INC-4521` finds the ticket number.
- **Related notes.** See which other tabs talk about the paragraph under your cursor.
- **Ask your tabs.** Get answers written only from your notes, with sources you can open.

Sublime stays the editor, so typing speed is exactly Sublime's. The heavy work runs in a small Rust background process.

| Shortcut | Command | What it does |
|---|---|---|
| `ctrl+option+F` | Recall: Search | Hybrid search across all tabs |
| `ctrl+option+R` | Recall: Related | Notes related to the paragraph under the cursor |
| `ctrl+option+A` | Recall: Ask | Answer a question from your tabs |

More commands are in the Command Palette under **Recall:** (Download Model, Pause Download, Delete Model, Status, Re-index Open Tabs, Open Log).

## Install

Requires Sublime Text 4 (build 4107 or later) on macOS 12+.

**From a release**

1. Download `Recall-<version>-macos.zip` from [Releases](https://github.com/qureshiayaz29/Recall-plugin/releases).
2. In Sublime: **Preferences → Browse Packages…**
3. Unzip so you get a `Recall` folder inside `Packages`.

**With Package Control (custom repository)**

1. Command Palette → **Package Control: Add Repository** →
   `https://raw.githubusercontent.com/qureshiayaz29/Recall-plugin/main/repository.json`
2. Command Palette → **Package Control: Install Package** → **Recall**

On first start Recall indexes your open tabs and offers to download the Ask Mode model (about 1.3 GB, once). Search works without it.

## How it works

```
Sublime Text (editor, tabs, hot exit)
   │  recall.py plugin: sends tab text on change, save and close
   ▼  Unix socket, JSON lines
recall-helper (Rust, background)
   Index: SQLite + FTS5 (keywords) + sqlite-vec (vectors)
   Embedder: bge-small-en-v1.5 (Q8_0, bundled, 37 MB)
   Answerer: Qwen3.5-2B (Q4_K_M, 1.3 GB, downloaded on demand)
   llama.cpp with Metal for both models
```

- Each tab is a **Note**. Saved tabs use their file path as ID. Unsaved tabs get a UUID stored in the tab's settings, which Sublime's hot exit keeps across restarts.
- Notes are split into paragraphs (**Chunks**). Only changed paragraphs are re-embedded, so edits are cheap.
- Search runs keyword (BM25) and vector queries and merges them with Reciprocal Rank Fusion.
- Ask Mode sends the six best Chunks and your question to the local model, which must answer only from them and cite them. If nothing relevant is found it says so instead of guessing.
- Closing a saved file keeps it searchable. Closing and discarding an unsaved tab removes it.

### Memory use

| State | RAM (helper) |
|---|---|
| Idle (models unloaded after 5 min) | ~30 MB |
| Search / Related (embedder loaded) | ~100–200 MB |
| Ask Mode (answerer loaded) | ~1.8 GB |

### Your data

Everything lives in `~/Library/Application Support/Recall/`:

| File | What |
|---|---|
| `index.db` | The search index |
| `models/answerer.gguf` | Ask Mode model (after download) |
| `model_state.json` | Download progress |
| `helper.log` | Helper log |
| `config.json` | Optional advanced settings (see below) |

Nothing is sent anywhere. The only network use is the one-time model download from Hugging Face, which is checked against a pinned SHA-256 before use.

## Settings

**Preferences → Package Settings → Recall → Settings**

| Setting | Default | |
|---|---|---|
| `home` | `""` | Data folder. Empty means `~/Library/Application Support/Recall` |
| `sync_delay_ms` | `2000` | Wait after the last keystroke before re-indexing a tab |
| `max_note_bytes` | `1000000` | Larger tabs are not indexed |
| `offer_model_download` | `true` | Offer the model download on first start |

Advanced helper settings go in `config.json` in the data folder (all optional):

```json
{
  "embedder_idle_secs": 300,
  "answerer_idle_secs": 300,
  "search_min_similarity": 0.5,
  "answer_min_similarity": 0.6,
  "context_chunks": 6,
  "max_answer_tokens": 600,
  "min_battery_percent": 20,
  "answerer_urls": []
}
```

## Build from source

Needs Rust (stable), Xcode command line tools and Python 3.

```sh
# Fast local build for Apple Silicon, then install into Sublime
ARCHS=aarch64 scripts/build-macos.sh
scripts/install-local.sh

# Universal build (Apple Silicon + Intel), as used for releases
scripts/build-macos.sh

# Signed and notarized
DEVELOPER_ID="Developer ID Application: Your Name (TEAMID)" NOTARY_PROFILE=recall scripts/build-macos.sh
```

### Tests

```sh
cd helper && cargo test --no-default-features && cargo build --no-default-features && cd ..
python3 -m pytest tests                      # unit + end-to-end against the helper

# With the real models (macOS)
scripts/fetch-models.sh --answerer
RECALL_HELPER=dist/Recall/bin/recall-helper \
RECALL_EMBEDDER=.models/bge-small-en-v1.5-q8_0.gguf \
RECALL_ANSWERER=.models/answerer.gguf \
python3 -m pytest tests -s
```

`--no-default-features` builds the helper without llama.cpp. It uses a keyword-hashing embedder and has no Ask Mode, which keeps the test loop fast.

### Releasing

1. Bump `version` in `helper/Cargo.toml` and add a `CHANGELOG.md` entry.
2. Tag and push: `git tag v0.1.0 && git push origin v0.1.0`.
3. The Release workflow builds the universal package and attaches `Recall.sublime-package` and `Recall-<version>-macos.zip` to the GitHub release.

### Layout

```
helper/     Rust helper (index, embedder, search, ask, download, socket server)
package/    The Sublime package (copied into dist/Recall with the helper binary)
scripts/    Build, model fetch and local install scripts
tests/      Python unit and end-to-end tests
```

## Troubleshooting

- **Nothing happens on the shortcuts.** Run **Recall: Status**. If the helper isn't running, run **Recall: Open Log**.
- **"keywords only" in Status.** The bundled embedder is missing; reinstall the package.
- **macOS blocks `recall-helper`.** Unsigned builds downloaded through a browser get quarantined. Run
  `xattr -dr com.apple.quarantine ~/Library/Application\ Support/Sublime\ Text/Packages/Recall`.
- **Start fresh.** Quit Sublime and delete `~/Library/Application Support/Recall/index.db*`. Open tabs are re-indexed on next start.

## License

MIT. Model licenses: bge-small-en-v1.5 (MIT), Qwen3.5-2B (Apache 2.0).
