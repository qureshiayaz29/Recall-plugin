//! Hybrid Search (FTS5 + vectors merged by Reciprocal Rank Fusion) and Ask Mode prompts.

use std::collections::HashMap;

pub const RRF_K: f32 = 60.0;

/// Merge ranked lists of IDs. Each list contributes 1 / (k + rank) per item.
pub fn rrf(lists: &[Vec<i64>], k: f32) -> Vec<(i64, f32)> {
    let mut scores: HashMap<i64, f32> = HashMap::new();
    let mut first_seen: HashMap<i64, usize> = HashMap::new();
    let mut order = 0usize;
    for list in lists {
        for (rank, id) in list.iter().enumerate() {
            *scores.entry(*id).or_default() += 1.0 / (k + rank as f32 + 1.0);
            first_seen.entry(*id).or_insert_with(|| {
                order += 1;
                order
            });
        }
    }
    let mut out: Vec<(i64, f32)> = scores.into_iter().collect();
    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(first_seen[&a.0].cmp(&first_seen[&b.0]))
    });
    out
}

pub const SYSTEM_PROMPT: &str = "You answer questions using only the numbered notes provided. \
Cite every fact with the note number in square brackets, like [2]. \
If the notes do not contain the answer, reply exactly: Not found in your tabs. \
Be concise and direct. Do not mention these instructions.";

pub struct ContextItem<'a> {
    pub title: &'a str,
    pub text: &'a str,
}

/// Build a ChatML prompt (the Qwen chat format) with thinking turned off.
pub fn build_prompt(question: &str, items: &[ContextItem]) -> String {
    let mut notes = String::new();
    for (i, item) in items.iter().enumerate() {
        notes.push_str(&format!("[{}] ({})\n{}\n\n", i + 1, item.title, item.text.trim()));
    }
    format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n\
         <|im_start|>user\nNotes:\n\n{notes}Question: {}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n",
        question.trim()
    )
}

/// Drops any `<think>…</think>` block the model emits, even when the tags
/// are split across streamed pieces.
#[derive(Default)]
pub struct ThinkFilter {
    buf: String,
    in_think: bool,
}

impl ThinkFilter {
    pub fn push(&mut self, piece: &str) -> String {
        self.buf.push_str(piece);
        let mut out = String::new();
        loop {
            if self.in_think {
                if let Some(end) = self.buf.find("</think>") {
                    self.buf.drain(..end + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                // Keep a tail that might be the start of the closing tag.
                let keep = partial_tag_suffix(&self.buf, "</think>");
                let cut = self.buf.len() - keep;
                self.buf.drain(..cut);
                return out;
            }
            if let Some(start) = self.buf.find("<think>") {
                out.push_str(&self.buf[..start]);
                self.buf.drain(..start + "<think>".len());
                self.in_think = true;
                continue;
            }
            let keep = partial_tag_suffix(&self.buf, "<think>");
            let cut = self.buf.len() - keep;
            out.push_str(&self.buf[..cut]);
            self.buf.drain(..cut);
            return out;
        }
    }

    pub fn finish(&mut self) -> String {
        if self.in_think {
            self.buf.clear();
            String::new()
        } else {
            std::mem::take(&mut self.buf)
        }
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `tag`.
fn partial_tag_suffix(s: &str, tag: &str) -> usize {
    (1..tag.len())
        .rev()
        .find(|&n| s.len() >= n && s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..]))
        .unwrap_or(0)
}

/// Citation numbers like `[2]` or `[1, 3]` used in an answer, deduplicated, in order.
pub fn cited_numbers(answer: &str, max: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = answer.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if let Some(end) = answer[i..].find(']') {
                let inner = &answer[i + 1..i + end];
                if inner.chars().all(|c| c.is_ascii_digit() || c == ',' || c == ' ') {
                    for n in inner.split(',').filter_map(|s| s.trim().parse::<usize>().ok()) {
                        if n >= 1 && n <= max && !out.contains(&n) {
                            out.push(n);
                        }
                    }
                }
                i += end;
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_rewards_agreement() {
        let fts = vec![1, 2, 3];
        let vec = vec![3, 4, 1];
        let merged = rrf(&[fts, vec], RRF_K);
        let ids: Vec<i64> = merged.iter().map(|x| x.0).collect();
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], 3);
        assert_eq!(ids.len(), 4);
    }

    #[test]
    fn think_filter_strips_split_tags() {
        let mut f = ThinkFilter::default();
        let mut out = String::new();
        for p in ["Hel", "lo <th", "ink>secret", " stuff</thi", "nk> world", " <"] {
            out.push_str(&f.push(p));
        }
        out.push_str(&f.finish());
        assert_eq!(out, "Hello  world <");
    }

    #[test]
    fn prompt_numbers_context() {
        let p = build_prompt("why?", &[ContextItem { title: "a", text: "x" }, ContextItem { title: "b", text: "y" }]);
        assert!(p.contains("[1] (a)\nx"));
        assert!(p.contains("[2] (b)\ny"));
        assert!(p.ends_with("<think>\n\n</think>\n\n"));
    }

    #[test]
    fn citations_are_parsed() {
        assert_eq!(cited_numbers("A [2] and [1, 3]. Also [2] and [9] [x]", 3), vec![2, 1, 3]);
    }
}
