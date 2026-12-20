//! Splitting a Note into Chunks (paragraphs separated by blank lines).

use xxhash_rust::xxh3::xxh3_64;

/// Paragraphs longer than this are split further at line, then char, boundaries.
pub const MAX_CHUNK_CHARS: usize = 1200;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    /// Zero-based line where the Chunk starts in the Note.
    pub line: u32,
    pub text: String,
    pub hash: u64,
}

impl Chunk {
    fn new(line: u32, text: String) -> Self {
        let hash = xxh3_64(text.as_bytes());
        Self { line, text, hash }
    }
}

/// Split `text` into Chunks. Blank lines separate paragraphs; whitespace-only
/// paragraphs are dropped. Each Chunk keeps the line it starts on.
pub fn split(text: &str) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut para: Vec<&str> = Vec::new();
    let mut start: u32 = 0;

    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            flush(&mut chunks, &mut para, start);
        } else {
            if para.is_empty() {
                start = i as u32;
            }
            para.push(line);
        }
    }
    flush(&mut chunks, &mut para, start);
    chunks
}

fn flush(out: &mut Vec<Chunk>, para: &mut Vec<&str>, start: u32) {
    if para.is_empty() {
        return;
    }
    let mut buf = String::new();
    let mut buf_line = start;
    for (offset, line) in para.iter().enumerate() {
        let line_no = start + offset as u32;
        if !buf.is_empty() && buf.len() + 1 + line.len() > MAX_CHUNK_CHARS {
            out.push(Chunk::new(buf_line, std::mem::take(&mut buf)));
        }
        if buf.is_empty() {
            buf_line = line_no;
        }
        if line.len() > MAX_CHUNK_CHARS {
            // One very long line: hard-split on char boundaries.
            let mut rest: &str = line;
            while !rest.is_empty() {
                let cut = floor_char_boundary(rest, MAX_CHUNK_CHARS);
                let (head, tail) = rest.split_at(cut);
                out.push(Chunk::new(line_no, head.to_string()));
                rest = tail;
            }
            continue;
        }
        if !buf.is_empty() {
            buf.push('\n');
        }
        buf.push_str(line);
    }
    if !buf.trim().is_empty() {
        out.push(Chunk::new(buf_line, buf));
    }
    para.clear();
}

fn floor_char_boundary(s: &str, max: usize) -> usize {
    if s.len() <= max {
        return s.len();
    }
    let mut i = max;
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_blank_lines_and_keeps_line_numbers() {
        let text = "first para\nstill first\n\n\nsecond\n   \nthird";
        let c = split(text);
        assert_eq!(c.len(), 3);
        assert_eq!(c[0].text, "first para\nstill first");
        assert_eq!(c[0].line, 0);
        assert_eq!(c[1].text, "second");
        assert_eq!(c[1].line, 4);
        assert_eq!(c[2].line, 6);
    }

    #[test]
    fn empty_and_whitespace_only_give_no_chunks() {
        assert!(split("").is_empty());
        assert!(split("\n\n   \n\t\n").is_empty());
    }

    #[test]
    fn same_text_same_hash() {
        let a = split("hello world");
        let b = split("\n\nhello world\n");
        assert_eq!(a[0].hash, b[0].hash);
        assert_ne!(a[0].line, b[0].line);
    }

    #[test]
    fn long_paragraph_is_split() {
        let line = "word ".repeat(100); // 500 chars
        let text = [line.as_str(); 6].join("\n");
        let c = split(&text);
        assert!(c.len() >= 2);
        assert!(c.iter().all(|c| c.text.len() <= MAX_CHUNK_CHARS));
        assert_eq!(c[0].line, 0);
        assert!(c[1].line > 0);
    }

    #[test]
    fn very_long_single_line_hard_split_utf8_safe() {
        let line = "é".repeat(2000); // 4000 bytes
        let c = split(&line);
        assert!(c.len() >= 4);
        assert!(c.iter().all(|c| c.text.len() <= MAX_CHUNK_CHARS));
        let joined: String = c.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(joined, line);
    }
}
