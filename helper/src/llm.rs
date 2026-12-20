//! llama.cpp-backed Embedder and Answerer.

use crate::config::EMBED_DIM;
use crate::embed::{normalize, Embedder};
use anyhow::{anyhow, bail, Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::OnceLock;

static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();

fn backend() -> &'static LlamaBackend {
    BACKEND.get_or_init(|| {
        let mut b = LlamaBackend::init().expect("llama backend init");
        b.void_logs();
        b
    })
}

fn threads() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8) as i32)
        .unwrap_or(4)
}

fn model_params() -> LlamaModelParams {
    // llama.cpp builds with Metal on macOS: offload every layer to the GPU there.
    let gpu = cfg!(target_os = "macos") || cfg!(feature = "metal");
    LlamaModelParams::default().with_n_gpu_layers(if gpu { 999 } else { 0 })
}

const EMBED_CTX: u32 = 512;

pub struct LlamaEmbedder {
    model: LlamaModel,
}

impl LlamaEmbedder {
    pub fn load(path: &Path) -> Result<Self> {
        let model = LlamaModel::load_from_file(backend(), path, &model_params())
            .with_context(|| format!("loading embedder {}", path.display()))?;
        let dim = model.n_embd() as usize;
        if dim != EMBED_DIM {
            bail!("embedder has {dim} dimensions, expected {EMBED_DIM}");
        }
        Ok(Self { model })
    }
}

impl Embedder for LlamaEmbedder {
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(EMBED_CTX))
            .with_n_batch(EMBED_CTX)
            .with_n_ubatch(EMBED_CTX)
            .with_embeddings(true)
            .with_n_threads(threads())
            .with_n_threads_batch(threads());
        let mut ctx = self.model.new_context(backend(), params)?;
        let vocab = self.model.vocab();
        let mut out = Vec::with_capacity(texts.len());
        let mut batch = LlamaBatch::new(EMBED_CTX as usize, 1);
        for text in texts {
            let mut tokens = vocab.tokenize(text.as_bytes(), true, false);
            if tokens.is_empty() {
                out.push(vec![0.0; EMBED_DIM]);
                continue;
            }
            if tokens.len() > EMBED_CTX as usize {
                // Keep the final SEP token so pooling sees a well-formed input.
                let last = *tokens.last().unwrap();
                tokens.truncate(EMBED_CTX as usize - 1);
                tokens.push(last);
            }
            batch.clear();
            batch.add_sequence(&tokens, 0, true)?;
            ctx.clear_kv_cache();
            ctx.decode(&mut batch)?;
            let mut v = ctx
                .embeddings_seq_ith(0)
                .map_err(|_| anyhow!("embedder returned no pooled embedding"))?
                .to_vec();
            normalize(&mut v);
            out.push(v);
        }
        Ok(out)
    }

    fn name(&self) -> &'static str {
        "bge-small-en-v1.5"
    }
}

pub struct LlamaAnswerer {
    model: LlamaModel,
    n_ctx: u32,
}

impl LlamaAnswerer {
    pub fn load(path: &Path, n_ctx: u32) -> Result<Self> {
        let model = LlamaModel::load_from_file(backend(), path, &model_params())
            .with_context(|| format!("loading answerer {}", path.display()))?;
        Ok(Self { model, n_ctx })
    }

    /// Generate a completion for `prompt`, calling `on_text` with each decoded
    /// piece. Generation stops at end-of-generation, `max_tokens`, or when
    /// `on_text` returns false.
    pub fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<()> {
        let vocab = self.model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), false, true);
        let budget = self.n_ctx as usize;
        if tokens.len() + 16 >= budget {
            bail!("prompt is {} tokens, context is {budget}", tokens.len());
        }
        let max_tokens = max_tokens.min(budget - tokens.len() - 1);

        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.n_ctx))
            .with_n_batch(self.n_ctx)
            .with_n_threads(threads())
            .with_n_threads_batch(threads());
        let mut ctx = self.model.new_context(backend(), params)?;

        let mut batch = LlamaBatch::new(self.n_ctx as usize, 1);
        batch.add_sequence(&tokens, 0, false)?;
        ctx.decode(&mut batch)?;

        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(42);
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::top_k(20),
            LlamaSampler::top_p(0.9, 1),
            LlamaSampler::min_p(0.05, 1),
            LlamaSampler::temp(0.4),
            LlamaSampler::dist(seed),
        ]);

        let mut utf8 = Utf8Stream::default();
        for pos in (tokens.len() as i32..).take(max_tokens) {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            if vocab.is_eog(token) {
                break;
            }
            let bytes = vocab.token_to_piece(token, false, None);
            if let Some(text) = utf8.push(&bytes) {
                if !on_text(&text) {
                    return Ok(());
                }
            }
            batch.clear();
            batch.add(token, pos, &[0], true)?;
            ctx.decode(&mut batch)?;
        }
        if let Some(rest) = utf8.finish() {
            on_text(&rest);
        }
        Ok(())
    }
}

/// Reassembles UTF-8 characters split across tokens.
#[derive(Default)]
struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    fn push(&mut self, bytes: &[u8]) -> Option<String> {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                Some(s)
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if e.error_len().is_some() {
                    // Invalid bytes, not just incomplete: emit lossily.
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return Some(s);
                }
                if valid == 0 {
                    return None;
                }
                let s = std::str::from_utf8(&self.pending[..valid]).unwrap().to_string();
                self.pending.drain(..valid);
                Some(s)
            }
        }
    }

    fn finish(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            None
        } else {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            Some(s)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Utf8Stream;

    #[test]
    fn utf8_stream_joins_split_characters() {
        let bytes = "héllo".as_bytes();
        let mut s = Utf8Stream::default();
        let mut out = String::new();
        for b in bytes {
            if let Some(t) = s.push(&[*b]) {
                out.push_str(&t);
            }
        }
        assert_eq!(out, "héllo");
    }
}
