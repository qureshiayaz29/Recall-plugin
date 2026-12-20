//! The Index: Notes, Chunks, full-text (FTS5) and vector (sqlite-vec) tables.

use crate::chunk::{self, Chunk};
use crate::config::EMBED_DIM;
use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Once;

const SCHEMA_VERSION: i64 = 1;

static VEC_INIT: Once = Once::new();

fn register_sqlite_vec() {
    VEC_INIT.call_once(|| unsafe {
        #[allow(clippy::missing_transmute_annotations)]
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    });
}

#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize)]
pub struct UpsertStats {
    pub added: usize,
    pub removed: usize,
    pub kept: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ChunkRow {
    pub chunk_id: i64,
    pub note_id: String,
    pub title: String,
    pub path: Option<String>,
    pub line: u32,
    pub text: String,
}

pub struct Index {
    conn: Connection,
}

impl Index {
    pub fn open(path: &Path) -> Result<Self> {
        register_sqlite_vec();
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::init(conn)
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self> {
        register_sqlite_vec();
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA foreign_keys=ON;
             PRAGMA busy_timeout=5000;",
        )?;
        conn.execute_batch(&format!(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS notes (
                 id TEXT PRIMARY KEY,
                 title TEXT NOT NULL,
                 path TEXT,
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS chunks (
                 id INTEGER PRIMARY KEY,
                 note_id TEXT NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
                 line INTEGER NOT NULL,
                 hash INTEGER NOT NULL,
                 text TEXT NOT NULL,
                 embedded INTEGER NOT NULL DEFAULT 0
             );
             CREATE INDEX IF NOT EXISTS chunks_note ON chunks(note_id);
             CREATE INDEX IF NOT EXISTS chunks_pending ON chunks(embedded) WHERE embedded = 0;
             CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                 text, tokenize = 'unicode61 remove_diacritics 2'
             );
             CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(embedding float[{EMBED_DIM}]);"
        ))?;
        let version: Option<i64> = conn
            .query_row("SELECT value FROM meta WHERE key='schema'", [], |r| {
                r.get::<_, String>(0).map(|s| s.parse().unwrap_or(0))
            })
            .optional()?;
        if version.is_none() {
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('schema', ?1)",
                [SCHEMA_VERSION.to_string()],
            )?;
        }
        Ok(Self { conn })
    }

    /// Drop all Vectors when the embedding model changes, so old and new are never mixed.
    pub fn ensure_embedder(&mut self, name: &str) -> Result<bool> {
        let current: Option<String> = self
            .conn
            .query_row("SELECT value FROM meta WHERE key='embedder'", [], |r| r.get(0))
            .optional()?;
        if current.as_deref() == Some(name) {
            return Ok(false);
        }
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM chunks_vec", [])?;
        tx.execute("UPDATE chunks SET embedded = 0", [])?;
        tx.execute(
            "INSERT INTO meta(key, value) VALUES ('embedder', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [name],
        )?;
        tx.commit()?;
        Ok(current.is_some())
    }

    /// Replace a Note's text. Unchanged Chunks (same hash) keep their Vectors.
    pub fn upsert_note(
        &mut self,
        id: &str,
        title: &str,
        path: Option<&str>,
        text: &str,
    ) -> Result<UpsertStats> {
        let chunks = chunk::split(text);
        let now = now_secs();
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO notes(id, title, path, updated_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(id) DO UPDATE SET title = excluded.title, path = excluded.path,
                                           updated_at = excluded.updated_at",
            params![id, title, path, now],
        )?;

        let mut existing: HashMap<i64, Vec<(i64, u32)>> = HashMap::new();
        {
            let mut stmt = tx.prepare("SELECT id, hash, line FROM chunks WHERE note_id = ?1")?;
            let rows = stmt.query_map([id], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, u32>(2)?)))?;
            for row in rows {
                let (cid, hash, line) = row?;
                existing.entry(hash).or_default().push((cid, line));
            }
        }

        let mut stats = UpsertStats::default();
        for Chunk { line, text, hash } in &chunks {
            let key = *hash as i64;
            if let Some(list) = existing.get_mut(&key) {
                if let Some((cid, old_line)) = list.pop() {
                    if old_line != *line {
                        tx.execute("UPDATE chunks SET line = ?1 WHERE id = ?2", params![line, cid])?;
                    }
                    stats.kept += 1;
                    continue;
                }
            }
            tx.execute(
                "INSERT INTO chunks(note_id, line, hash, text) VALUES (?1, ?2, ?3, ?4)",
                params![id, line, key, text],
            )?;
            let cid = tx.last_insert_rowid();
            tx.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?1, ?2)", params![cid, text])?;
            stats.added += 1;
        }
        for (cid, _) in existing.into_values().flatten() {
            delete_chunk(&tx, cid)?;
            stats.removed += 1;
        }
        tx.commit()?;
        Ok(stats)
    }

    pub fn delete_note(&mut self, id: &str) -> Result<usize> {
        let tx = self.conn.transaction()?;
        let ids: Vec<i64> = {
            let mut stmt = tx.prepare("SELECT id FROM chunks WHERE note_id = ?1")?;
            let v = stmt.query_map([id], |r| r.get(0))?.collect::<Result<_, _>>()?;
            v
        };
        for cid in &ids {
            delete_chunk(&tx, *cid)?;
        }
        tx.execute("DELETE FROM notes WHERE id = ?1", [id])?;
        tx.commit()?;
        Ok(ids.len())
    }

    /// Move a Note to a new ID (an unsaved tab was saved to a file). Keeps Vectors.
    pub fn rename_note(&mut self, old: &str, new: &str, title: &str, path: Option<&str>) -> Result<bool> {
        let tx = self.conn.transaction()?;
        let exists: bool = tx
            .query_row("SELECT 1 FROM notes WHERE id = ?1", [old], |_| Ok(()))
            .optional()?
            .is_some();
        if !exists {
            return Ok(false);
        }
        // If the target already exists, it is replaced by the renamed Note.
        let target_ids: Vec<i64> = {
            let mut stmt = tx.prepare("SELECT id FROM chunks WHERE note_id = ?1")?;
            let v = stmt.query_map([new], |r| r.get(0))?.collect::<Result<_, _>>()?;
            v
        };
        for cid in target_ids {
            delete_chunk(&tx, cid)?;
        }
        tx.execute("DELETE FROM notes WHERE id = ?1", [new])?;
        tx.execute(
            "INSERT INTO notes(id, title, path, updated_at) VALUES (?1, ?2, ?3, ?4)",
            params![new, title, path, now_secs()],
        )?;
        tx.execute("UPDATE chunks SET note_id = ?1 WHERE note_id = ?2", params![new, old])?;
        tx.execute("DELETE FROM notes WHERE id = ?1", [old])?;
        tx.commit()?;
        Ok(true)
    }

    #[cfg(test)]
    pub fn note_ids(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT id FROM notes")?;
        let v = stmt.query_map([], |r| r.get(0))?.collect::<Result<_, _>>()?;
        Ok(v)
    }

    /// IDs of Notes that have no file (unsaved tabs).
    pub fn unsaved_note_ids(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT id FROM notes WHERE path IS NULL")?;
        let v = stmt.query_map([], |r| r.get(0))?.collect::<Result<_, _>>()?;
        Ok(v)
    }

    pub fn pending(&self, limit: usize) -> Result<Vec<(i64, String)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, text FROM chunks WHERE embedded = 0 ORDER BY id LIMIT ?1")?;
        let v = stmt
            .query_map([limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<Result<_, _>>()?;
        Ok(v)
    }

    pub fn pending_count(&self) -> Result<usize> {
        Ok(self
            .conn
            .query_row("SELECT count(*) FROM chunks WHERE embedded = 0", [], |r| r.get::<_, i64>(0))?
            as usize)
    }

    /// Store Vectors. Chunks deleted meanwhile are skipped.
    pub fn set_vectors(&mut self, items: &[(i64, Vec<f32>)]) -> Result<()> {
        let tx = self.conn.transaction()?;
        for (cid, v) in items {
            let alive = tx
                .query_row("SELECT 1 FROM chunks WHERE id = ?1", [cid], |_| Ok(()))
                .optional()?
                .is_some();
            if !alive {
                continue;
            }
            tx.execute("DELETE FROM chunks_vec WHERE rowid = ?1", [cid])?;
            tx.execute(
                "INSERT INTO chunks_vec(rowid, embedding) VALUES (?1, ?2)",
                params![cid, f32_bytes(v)],
            )?;
            tx.execute("UPDATE chunks SET embedded = 1 WHERE id = ?1", [cid])?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Full-text search. Returns chunk IDs, best first.
    pub fn fts_search(&self, query: &str, k: usize, exclude_note: Option<&str>) -> Result<Vec<i64>> {
        let Some(q) = fts_query(query) else { return Ok(Vec::new()) };
        let mut stmt = self.conn.prepare(
            "SELECT f.rowid FROM chunks_fts f JOIN chunks c ON c.id = f.rowid
             WHERE chunks_fts MATCH ?1 AND (?2 IS NULL OR c.note_id != ?2)
             ORDER BY bm25(chunks_fts) LIMIT ?3",
        )?;
        let v = stmt
            .query_map(params![q, exclude_note, k as i64], |r| r.get(0))?
            .collect::<Result<_, _>>()?;
        Ok(v)
    }

    /// Nearest Chunks by Vector. Returns (chunk ID, cosine similarity), best first.
    pub fn vec_search(&self, v: &[f32], k: usize, exclude_note: Option<&str>) -> Result<Vec<(i64, f32)>> {
        // Over-fetch so excluded-note hits don't starve the result.
        let fetch = if exclude_note.is_some() { k * 4 } else { k };
        let mut stmt = self.conn.prepare(
            "SELECT v.rowid, v.distance, c.note_id FROM chunks_vec v JOIN chunks c ON c.id = v.rowid
             WHERE v.embedding MATCH ?1 AND k = ?2 ORDER BY v.distance",
        )?;
        let rows = stmt.query_map(params![f32_bytes(v), fetch as i64], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f32>(1)?, r.get::<_, String>(2)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (cid, dist, note) = row?;
            if exclude_note == Some(note.as_str()) {
                continue;
            }
            out.push((cid, crate::embed::l2_to_cosine(dist)));
            if out.len() == k {
                break;
            }
        }
        Ok(out)
    }

    pub fn chunk_rows(&self, ids: &[i64]) -> Result<Vec<ChunkRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.note_id, n.title, n.path, c.line, c.text
             FROM chunks c JOIN notes n ON n.id = c.note_id WHERE c.id = ?1",
        )?;
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(row) = stmt
                .query_row([id], |r| {
                    Ok(ChunkRow {
                        chunk_id: r.get(0)?,
                        note_id: r.get(1)?,
                        title: r.get(2)?,
                        path: r.get(3)?,
                        line: r.get(4)?,
                        text: r.get(5)?,
                    })
                })
                .optional()?
            {
                out.push(row);
            }
        }
        Ok(out)
    }

    pub fn counts(&self) -> Result<(usize, usize)> {
        let notes: i64 = self.conn.query_row("SELECT count(*) FROM notes", [], |r| r.get(0))?;
        let chunks: i64 = self.conn.query_row("SELECT count(*) FROM chunks", [], |r| r.get(0))?;
        Ok((notes as usize, chunks as usize))
    }
}

fn delete_chunk(tx: &rusqlite::Transaction, cid: i64) -> Result<()> {
    tx.execute("DELETE FROM chunks_fts WHERE rowid = ?1", [cid])?;
    tx.execute("DELETE FROM chunks_vec WHERE rowid = ?1", [cid])?;
    tx.execute("DELETE FROM chunks WHERE id = ?1", [cid])?;
    Ok(())
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Turn free text into a safe FTS5 query: every word becomes a quoted
/// phrase, OR-ed together, so punctuation like `INC-4521` can't break syntax.
pub fn fts_query(input: &str) -> Option<String> {
    let terms: Vec<String> = input
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(|w| format!("\"{}\"", w.replace('"', "")))
        .collect();
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" OR "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{Embedder, HashEmbedder};

    fn embed_all(idx: &mut Index) {
        let mut e = HashEmbedder;
        let pending = idx.pending(1000).unwrap();
        let texts: Vec<&str> = pending.iter().map(|(_, t)| t.as_str()).collect();
        let vs = e.embed(&texts).unwrap();
        let items: Vec<(i64, Vec<f32>)> = pending.iter().map(|(id, _)| *id).zip(vs).collect();
        idx.set_vectors(&items).unwrap();
    }

    #[test]
    fn upsert_keeps_unchanged_chunks() {
        let mut idx = Index::open_in_memory().unwrap();
        let s = idx.upsert_note("a", "A", None, "one\n\ntwo\n\nthree").unwrap();
        assert_eq!(s, UpsertStats { added: 3, removed: 0, kept: 0 });
        embed_all(&mut idx);
        assert_eq!(idx.pending_count().unwrap(), 0);

        let s = idx.upsert_note("a", "A", None, "zero\n\none\n\nthree").unwrap();
        assert_eq!(s, UpsertStats { added: 1, removed: 1, kept: 2 });
        assert_eq!(idx.pending_count().unwrap(), 1);
        // Line numbers follow the edit.
        let hits = idx.fts_search("three", 5, None).unwrap();
        let rows = idx.chunk_rows(&hits).unwrap();
        assert_eq!(rows[0].line, 4);
    }

    #[test]
    fn duplicate_paragraphs_are_counted_separately() {
        let mut idx = Index::open_in_memory().unwrap();
        idx.upsert_note("a", "A", None, "same\n\nsame").unwrap();
        let s = idx.upsert_note("a", "A", None, "same").unwrap();
        assert_eq!(s, UpsertStats { added: 0, removed: 1, kept: 1 });
    }

    #[test]
    fn fts_handles_punctuation() {
        let mut idx = Index::open_in_memory().unwrap();
        idx.upsert_note("a", "A", None, "Ticket INC-4521 is open").unwrap();
        idx.upsert_note("b", "B", None, "Nothing here").unwrap();
        let hits = idx.fts_search("INC-4521", 5, None).unwrap();
        let rows = idx.chunk_rows(&hits).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].note_id, "a");
        assert!(idx.fts_search("\"\"' ) AND", 5, None).unwrap().is_empty());
    }

    #[test]
    fn vector_search_and_exclusion() {
        let mut idx = Index::open_in_memory().unwrap();
        idx.upsert_note("a", "A", None, "resubmit failed orders automatically").unwrap();
        idx.upsert_note("b", "B", None, "grocery list: milk eggs bread").unwrap();
        embed_all(&mut idx);
        let q = HashEmbedder.embed(&["failed orders"]).unwrap().remove(0);
        let hits = idx.vec_search(&q, 2, None).unwrap();
        let rows = idx.chunk_rows(&[hits[0].0]).unwrap();
        assert_eq!(rows[0].note_id, "a");
        let hits = idx.vec_search(&q, 2, Some("a")).unwrap();
        assert!(hits.iter().all(|(id, _)| idx.chunk_rows(&[*id]).unwrap()[0].note_id != "a"));
    }

    #[test]
    fn delete_and_rename() {
        let mut idx = Index::open_in_memory().unwrap();
        idx.upsert_note("tmp-uuid", "Untitled", None, "alpha\n\nbeta").unwrap();
        embed_all(&mut idx);
        assert!(idx.rename_note("tmp-uuid", "/x/a.md", "a.md", Some("/x/a.md")).unwrap());
        assert_eq!(idx.pending_count().unwrap(), 0, "rename keeps vectors");
        assert_eq!(idx.note_ids().unwrap(), vec!["/x/a.md".to_string()]);
        assert_eq!(idx.delete_note("/x/a.md").unwrap(), 2);
        assert_eq!(idx.counts().unwrap(), (0, 0));
        assert!(idx.fts_search("alpha", 5, None).unwrap().is_empty());
    }

    #[test]
    fn embedder_change_resets_vectors() {
        let mut idx = Index::open_in_memory().unwrap();
        assert!(!idx.ensure_embedder("hash").unwrap());
        idx.upsert_note("a", "A", None, "x").unwrap();
        embed_all(&mut idx);
        assert!(!idx.ensure_embedder("hash").unwrap());
        assert!(idx.ensure_embedder("bge").unwrap());
        assert_eq!(idx.pending_count().unwrap(), 1);
    }
}
