//! Embedders turn text into unit-length Vectors.

use crate::config::EMBED_DIM;
use anyhow::Result;

pub trait Embedder: Send {
    /// Embed each text. Every returned Vector has `EMBED_DIM` floats and unit length.
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
    #[allow(dead_code)]
    fn name(&self) -> &'static str;
}

pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Deterministic lexical embedder (hashed word unigrams + char trigrams).
/// Used when the real model is missing and in tests. It finds overlapping
/// words, not meaning, so the helper reports `semantic: false` when it is active.
pub struct HashEmbedder;

impl Embedder for HashEmbedder {
    fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| hash_embed(t)).collect())
    }
    fn name(&self) -> &'static str {
        "hash"
    }
}

fn hash_embed(text: &str) -> Vec<f32> {
    use xxhash_rust::xxh3::xxh3_64;
    let mut v = vec![0f32; EMBED_DIM];
    let lower = text.to_lowercase();
    for word in lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
        let h = xxh3_64(word.as_bytes());
        v[(h % EMBED_DIM as u64) as usize] += 1.0;
        let chars: Vec<char> = format!("#{word}#").chars().collect();
        for w in chars.windows(3) {
            let s: String = w.iter().collect();
            let h = xxh3_64(s.as_bytes());
            let sign = if h & (1 << 63) == 0 { 1.0 } else { -1.0 };
            v[(h % EMBED_DIM as u64) as usize] += 0.3 * sign;
        }
    }
    normalize(&mut v);
    v
}

/// Cosine similarity of two unit Vectors from a sqlite-vec L2 distance.
pub fn l2_to_cosine(distance: f32) -> f32 {
    1.0 - (distance * distance) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_embedder_is_unit_length_and_deterministic() {
        let mut e = HashEmbedder;
        let a = e.embed(&["order retries", "order retries"]).unwrap();
        assert_eq!(a[0].len(), EMBED_DIM);
        assert_eq!(a[0], a[1]);
        let n: f32 = a[0].iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-4);
    }

    #[test]
    fn cosine_from_distance() {
        assert!((l2_to_cosine(0.0) - 1.0).abs() < 1e-6);
        assert!((l2_to_cosine(2f32.sqrt()) - 0.0).abs() < 1e-5);
    }
}
