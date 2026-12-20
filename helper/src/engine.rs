//! The Engine ties the Index, Embedder, Answerer and Downloader together.

use crate::config::{Config, Paths, QUERY_PREFIX};
use crate::download::Downloader;
use crate::embed::{Embedder, HashEmbedder};
use crate::index::{ChunkRow, Index, UpsertStats};
use crate::protocol::{AskEvent, Hit};
#[cfg(feature = "llama")]
use crate::protocol::Source;
#[cfg(feature = "llama")]
use crate::search::{ContextItem, ThinkFilter};
use crate::search::{self, RRF_K};
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

const EMBED_BATCH: usize = 16;
const CANDIDATES: usize = 20;

struct EmbedSlot {
    embedder: Option<Box<dyn Embedder>>,
    last_used: Instant,
}

#[cfg(feature = "llama")]
struct AnswerSlot {
    answerer: Option<crate::llm::LlamaAnswerer>,
    last_used: Instant,
}

pub struct Engine {
    pub paths: Paths,
    pub config: Config,
    index: Mutex<Index>,
    embed: Mutex<EmbedSlot>,
    /// Serialises embedding passes so the worker and a search flush don't duplicate work.
    embed_run: Mutex<()>,
    embed_wake: (Mutex<bool>, Condvar),
    #[cfg(feature = "llama")]
    answer: Mutex<AnswerSlot>,
    pub downloader: Downloader,
    last_ping: Mutex<Instant>,
    pub shutdown: AtomicBool,
    semantic: bool,
}

impl Engine {
    pub fn new(paths: Paths, config: Config) -> Result<Self> {
        std::fs::create_dir_all(&paths.home)?;
        let mut index = Index::open(&paths.index)?;
        let semantic = cfg!(feature = "llama") && paths.embedder.as_ref().is_some_and(|p| p.exists());
        let name = if semantic { "bge-small-en-v1.5" } else { "hash" };
        if index.ensure_embedder(name)? {
            eprintln!("recall: embedder changed to {name}; re-embedding all chunks");
        }
        let downloader = Downloader::new(paths.clone(), config.urls(), config.min_battery_percent);
        Ok(Self {
            index: Mutex::new(index),
            embed: Mutex::new(EmbedSlot { embedder: None, last_used: Instant::now() }),
            embed_run: Mutex::new(()),
            embed_wake: (Mutex::new(false), Condvar::new()),
            #[cfg(feature = "llama")]
            answer: Mutex::new(AnswerSlot { answerer: None, last_used: Instant::now() }),
            downloader,
            last_ping: Mutex::new(Instant::now()),
            shutdown: AtomicBool::new(false),
            semantic,
            paths,
            config,
        })
    }

    pub fn ping(&self) {
        *self.last_ping.lock().unwrap() = Instant::now();
    }

    pub fn since_ping(&self) -> Duration {
        self.last_ping.lock().unwrap().elapsed()
    }

    // ---------- Notes ----------

    pub fn upsert(&self, id: &str, title: &str, path: Option<&str>, text: &str) -> Result<UpsertStats> {
        let stats = self.index.lock().unwrap().upsert_note(id, title, path, text)?;
        if stats.added > 0 {
            self.wake_embedder();
        }
        Ok(stats)
    }

    pub fn delete(&self, id: &str) -> Result<usize> {
        self.index.lock().unwrap().delete_note(id)
    }

    pub fn rename(&self, old: &str, new: &str, title: &str, path: Option<&str>) -> Result<bool> {
        self.index.lock().unwrap().rename_note(old, new, title, path)
    }

    pub fn prune(&self, keep: &[String]) -> Result<usize> {
        let keep: HashSet<&str> = keep.iter().map(String::as_str).collect();
        let mut index = self.index.lock().unwrap();
        let mut removed = 0;
        for id in index.unsaved_note_ids()? {
            if !keep.contains(id.as_str()) {
                index.delete_note(&id)?;
                removed += 1;
            }
        }
        Ok(removed)
    }

    // ---------- Embedding ----------

    pub fn wake_embedder(&self) {
        let (lock, cv) = &self.embed_wake;
        *lock.lock().unwrap() = true;
        cv.notify_one();
    }

    /// Background loop: embed pending Chunks whenever woken.
    pub fn embed_worker(&self) {
        let (lock, cv) = &self.embed_wake;
        while !self.shutdown.load(Ordering::SeqCst) {
            {
                let mut woken = lock.lock().unwrap();
                if !*woken {
                    woken = cv.wait_timeout(woken, Duration::from_secs(5)).unwrap().0;
                }
                *woken = false;
            }
            if let Err(e) = self.embed_pending(None) {
                eprintln!("recall: embedding failed: {e:#}");
                std::thread::sleep(Duration::from_secs(5));
            }
        }
    }

    /// Embed pending Chunks until none are left or `deadline` passes.
    pub fn embed_pending(&self, deadline: Option<Instant>) -> Result<usize> {
        let mut done = 0;
        loop {
            if deadline.is_some_and(|d| Instant::now() >= d) || self.shutdown.load(Ordering::SeqCst) {
                return Ok(done);
            }
            let _run = self.embed_run.lock().unwrap();
            let batch = self.index.lock().unwrap().pending(EMBED_BATCH)?;
            if batch.is_empty() {
                return Ok(done);
            }
            let texts: Vec<&str> = batch.iter().map(|(_, t)| t.as_str()).collect();
            let vectors = self.with_embedder(|e| e.embed(&texts))?;
            let items: Vec<(i64, Vec<f32>)> = batch.iter().map(|(id, _)| *id).zip(vectors).collect();
            self.index.lock().unwrap().set_vectors(&items)?;
            done += items.len();
        }
    }

    fn with_embedder<T>(&self, f: impl FnOnce(&mut dyn Embedder) -> Result<T>) -> Result<T> {
        let mut slot = self.embed.lock().unwrap();
        if slot.embedder.is_none() {
            slot.embedder = Some(self.load_embedder()?);
        }
        slot.last_used = Instant::now();
        f(slot.embedder.as_deref_mut().unwrap())
    }

    fn load_embedder(&self) -> Result<Box<dyn Embedder>> {
        #[cfg(feature = "llama")]
        if self.semantic {
            let path = self.paths.embedder.as_ref().unwrap();
            let t = Instant::now();
            let e = crate::llm::LlamaEmbedder::load(path)?;
            eprintln!("recall: embedder loaded in {} ms", t.elapsed().as_millis());
            return Ok(Box::new(e));
        }
        Ok(Box::new(HashEmbedder))
    }

    fn embed_query(&self, text: &str, as_query: bool) -> Result<Vec<f32>> {
        let input = if as_query && self.semantic { format!("{QUERY_PREFIX}{text}") } else { text.to_string() };
        let mut v = self.with_embedder(|e| e.embed(&[input.as_str()]))?;
        Ok(v.remove(0))
    }

    // ---------- Search ----------

    /// Hybrid Search. Returns merged Chunk rows and the best vector similarity.
    fn hybrid(&self, query: &str, k: usize, exclude: Option<&str>) -> Result<(Vec<ChunkRow>, f32)> {
        let qv = self.embed_query(query, true)?;
        let index = self.index.lock().unwrap();
        let fts = index.fts_search(query, CANDIDATES, exclude)?;
        let vec = index.vec_search(&qv, CANDIDATES, exclude)?;
        let best_sim = vec.first().map(|x| x.1).unwrap_or(0.0);
        // The lexical fallback embedder scores lower than real embeddings, so it gets a lower floor.
        let floor = if self.semantic { self.config.search_min_similarity } else { 0.15 };
        let vec_ids: Vec<i64> = vec.iter().filter(|x| x.1 >= floor).map(|x| x.0).collect();
        let merged = search::rrf(&[fts, vec_ids], RRF_K);
        let ids: Vec<i64> = merged.iter().take(k).map(|x| x.0).collect();
        let rows = index.chunk_rows(&ids)?;
        Ok((rows, best_sim))
    }

    pub fn search(&self, query: &str, k: usize, flush: bool) -> Result<Vec<Hit>> {
        let query = query.trim();
        if query.is_empty() {
            return Ok(Vec::new());
        }
        if flush {
            self.embed_pending(Some(Instant::now() + Duration::from_secs(3)))?;
        }
        let t = Instant::now();
        let (rows, _) = self.hybrid(query, k, None)?;
        eprintln!("recall: search {:?} -> {} hits in {} ms", query, rows.len(), t.elapsed().as_millis());
        let n = rows.len().max(1) as f32;
        Ok(rows
            .into_iter()
            .enumerate()
            .map(|(i, r)| to_hit(r, query, 1.0 - i as f32 / n))
            .collect())
    }

    pub fn related(&self, text: &str, note_id: Option<&str>, k: usize) -> Result<Vec<Hit>> {
        let text = text.trim();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let v = self.embed_query(text, false)?;
        let index = self.index.lock().unwrap();
        let hits = index.vec_search(&v, k, note_id)?;
        let ids: Vec<i64> = hits.iter().map(|x| x.0).collect();
        let rows = index.chunk_rows(&ids)?;
        Ok(rows.into_iter().zip(hits).map(|(r, (_, sim))| to_hit(r, text, sim)).collect())
    }

    // ---------- Ask Mode ----------

    pub fn ask(&self, question: &str, emit: &mut dyn FnMut(AskEvent) -> bool) -> Result<()> {
        let question = question.trim();
        if question.is_empty() {
            emit(AskEvent::Error { message: "Empty question".into(), code: "empty".into() });
            return Ok(());
        }
        if !self.downloader.is_ready() {
            let s = self.downloader.status();
            emit(AskEvent::Error {
                message: format!("Model not ready: {}%", s.percent()),
                code: "model_not_ready".into(),
            });
            return Ok(());
        }
        emit(AskEvent::Searching);
        self.embed_pending(Some(Instant::now() + Duration::from_secs(3)))?;
        let (rows, best_sim) = self.hybrid(question, self.config.context_chunks, None)?;
        let relevant = if self.semantic { best_sim >= self.config.answer_min_similarity } else { !rows.is_empty() };
        if rows.is_empty() || !relevant {
            emit(AskEvent::Token { text: "Not found in your tabs.".into() });
            emit(AskEvent::Done { sources: Vec::new(), not_found: true });
            return Ok(());
        }
        self.answer_with(question, &rows, emit)
    }

    #[cfg(not(feature = "llama"))]
    fn answer_with(&self, _q: &str, _rows: &[ChunkRow], emit: &mut dyn FnMut(AskEvent) -> bool) -> Result<()> {
        emit(AskEvent::Error { message: "This build has no Answerer".into(), code: "unsupported".into() });
        Ok(())
    }

    #[cfg(feature = "llama")]
    fn answer_with(&self, question: &str, rows: &[ChunkRow], emit: &mut dyn FnMut(AskEvent) -> bool) -> Result<()> {
        // Rough token budget: ~3.5 chars per token, leaving room for the answer.
        let reserve = self.config.max_answer_tokens + 400;
        let char_budget = (self.config.answer_ctx as usize).saturating_sub(reserve) * 7 / 2;
        let mut used = 0;
        let mut kept: Vec<&ChunkRow> = Vec::new();
        for r in rows {
            if used + r.text.len() > char_budget && !kept.is_empty() {
                break;
            }
            used += r.text.len();
            kept.push(r);
        }
        let items: Vec<ContextItem> = kept.iter().map(|r| ContextItem { title: &r.title, text: &r.text }).collect();
        let prompt = search::build_prompt(question, &items);

        let mut slot = self.answer.lock().unwrap();
        if slot.answerer.is_none() {
            emit(AskEvent::Loading);
            let t = Instant::now();
            slot.answerer = Some(crate::llm::LlamaAnswerer::load(&self.paths.answerer(), self.config.answer_ctx)?);
            eprintln!("recall: answerer loaded in {} ms", t.elapsed().as_millis());
        }
        slot.last_used = Instant::now();
        let answerer = slot.answerer.as_mut().unwrap();

        let mut filter = ThinkFilter::default();
        let mut answer = String::new();
        let mut client_gone = false;
        let t = Instant::now();
        answerer.generate(&prompt, self.config.max_answer_tokens, |piece| {
            let text = filter.push(piece);
            if !text.is_empty() {
                answer.push_str(&text);
                if !emit(AskEvent::Token { text }) {
                    client_gone = true;
                    return false;
                }
            }
            true
        })?;
        let rest = filter.finish();
        if !rest.is_empty() && !client_gone {
            answer.push_str(&rest);
            emit(AskEvent::Token { text: rest });
        }
        slot.last_used = Instant::now();
        eprintln!("recall: answered in {} ms", t.elapsed().as_millis());

        let not_found = answer.trim().trim_end_matches('.').eq_ignore_ascii_case("not found in your tabs");
        let cited = search::cited_numbers(&answer, kept.len());
        let sources = if not_found {
            Vec::new()
        } else {
            kept.iter()
                .enumerate()
                .map(|(i, r)| Source {
                    n: i + 1,
                    note_id: r.note_id.clone(),
                    title: r.title.clone(),
                    path: r.path.clone(),
                    line: r.line,
                    cited: cited.contains(&(i + 1)),
                })
                .collect()
        };
        emit(AskEvent::Done { sources, not_found });
        Ok(())
    }

    // ---------- Housekeeping ----------

    /// Unload idle models. Called periodically.
    pub fn unload_idle(&self) {
        if let Ok(mut slot) = self.embed.try_lock() {
            if slot.embedder.is_some() && slot.last_used.elapsed() >= Duration::from_secs(self.config.embedder_idle_secs) {
                slot.embedder = None;
                eprintln!("recall: embedder unloaded (idle)");
            }
        }
        #[cfg(feature = "llama")]
        if let Ok(mut slot) = self.answer.try_lock() {
            if slot.answerer.is_some() && slot.last_used.elapsed() >= Duration::from_secs(self.config.answerer_idle_secs) {
                slot.answerer = None;
                eprintln!("recall: answerer unloaded (idle)");
            }
        }
    }

    pub fn unload_answerer(&self) {
        #[cfg(feature = "llama")]
        {
            self.answer.lock().unwrap().answerer = None;
        }
    }

    pub fn delete_model(&self) -> Result<()> {
        self.unload_answerer();
        self.downloader.delete()
    }

    pub fn model_status(&self) -> Value {
        let s = self.downloader.status();
        json!({
            "state": s.state,
            "percent": s.percent(),
            "downloaded": s.downloaded,
            "total": s.total,
            "bytes_per_sec": s.bytes_per_sec,
            "paused_reason": s.paused_reason,
            "error": s.error,
        })
    }

    pub fn status(&self) -> Result<Value> {
        let (notes, chunks, pending) = {
            let index = self.index.lock().unwrap();
            let (n, c) = index.counts()?;
            (n, c, index.pending_count()?)
        };
        let embedder_loaded = self.embed.try_lock().map(|s| s.embedder.is_some()).unwrap_or(true);
        #[cfg(feature = "llama")]
        let answerer_loaded = self.answer.try_lock().map(|s| s.answerer.is_some()).unwrap_or(true);
        #[cfg(not(feature = "llama"))]
        let answerer_loaded = false;
        Ok(json!({
            "version": env!("CARGO_PKG_VERSION"),
            "notes": notes,
            "chunks": chunks,
            "pending": pending,
            "semantic": self.semantic,
            "embedder_loaded": embedder_loaded,
            "answerer_loaded": answerer_loaded,
            "ask_supported": cfg!(feature = "llama"),
            "model": self.model_status(),
        }))
    }
}

/// Pick the line inside the Chunk that shares the most words with the query.
fn to_hit(row: ChunkRow, query: &str, score: f32) -> Hit {
    let words: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1)
        .map(str::to_lowercase)
        .collect();
    let mut best = (0usize, 0usize);
    for (i, line) in row.text.lines().enumerate() {
        let lower = line.to_lowercase();
        let n = words.iter().filter(|w| lower.contains(w.as_str())).count();
        if n > best.1 {
            best = (i, n);
        }
    }
    let preview: String = row.text.lines().nth(best.0).unwrap_or("").trim().chars().take(160).collect();
    Hit {
        note_id: row.note_id,
        title: row.title,
        path: row.path,
        line: row.line + best.0 as u32,
        preview,
        score,
    }
}
