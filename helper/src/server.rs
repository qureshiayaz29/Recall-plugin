//! Unix socket server: one request per connection, JSON lines.

use crate::engine::Engine;
use crate::protocol::{AskEvent, Request};
use anyhow::Result;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

/// Largest accepted request line (a 1 MB note can double in size when JSON-escaped).
const MAX_REQUEST: u64 = 8 * 1024 * 1024;

pub fn serve(engine: Arc<Engine>, listener: UnixListener) -> Result<()> {
    let _ = std::fs::set_permissions(&engine.paths.socket, std::fs::Permissions::from_mode(0o600));
    for stream in listener.incoming() {
        if engine.shutdown.load(Ordering::SeqCst) {
            break;
        }
        match stream {
            Ok(stream) => {
                let engine = Arc::clone(&engine);
                std::thread::Builder::new()
                    .name("conn".into())
                    .spawn(move || {
                        if let Err(e) = handle(&engine, stream) {
                            eprintln!("recall: connection error: {e:#}");
                        }
                    })
                    .ok();
            }
            Err(e) => eprintln!("recall: accept failed: {e}"),
        }
    }
    Ok(())
}

fn handle(engine: &Engine, stream: UnixStream) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut reader = BufReader::new(stream.try_clone()?.take(MAX_REQUEST));
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut out = stream;
    if line.trim().is_empty() {
        return Ok(());
    }
    engine.ping();
    let req: Request = match serde_json::from_str(&line) {
        Ok(r) => r,
        Err(e) => return write_line(&mut out, &json!({"ok": false, "error": format!("bad request: {e}")})),
    };

    if let Request::Ask { question } = req {
        let mut emit = |ev: AskEvent| -> bool {
            let v = serde_json::to_value(&ev).unwrap_or(Value::Null);
            write_line(&mut out, &v).is_ok()
        };
        if let Err(e) = engine.ask(&question, &mut emit) {
            emit(AskEvent::Error { message: format!("{e:#}"), code: "internal".into() });
        }
        return Ok(());
    }

    let reply = match dispatch(engine, req) {
        Ok(mut v) => {
            if let Value::Object(ref mut m) = v {
                m.insert("ok".into(), Value::Bool(true));
            }
            v
        }
        Err(e) => json!({"ok": false, "error": format!("{e:#}")}),
    };
    write_line(&mut out, &reply)
}

fn dispatch(engine: &Engine, req: Request) -> Result<Value> {
    Ok(match req {
        Request::Ping => json!({"pong": true}),
        Request::Status => engine.status()?,
        Request::UpsertNote { id, title, path, text } => {
            let s = engine.upsert(&id, &title, path.as_deref(), &text)?;
            json!({"stats": s})
        }
        Request::DeleteNote { id } => json!({"removed": engine.delete(&id)?}),
        Request::RenameNote { old_id, new_id, title, path } => {
            json!({"renamed": engine.rename(&old_id, &new_id, &title, path.as_deref())?})
        }
        Request::Prune { keep } => json!({"removed": engine.prune(&keep)?}),
        Request::Search { query, k, flush } => json!({"hits": engine.search(&query, k.clamp(1, 50), flush)?}),
        Request::Related { text, note_id, k } => {
            json!({"hits": engine.related(&text, note_id.as_deref(), k.clamp(1, 20))?})
        }
        Request::ModelStatus => json!({"model": engine.model_status()}),
        Request::StartModelDownload => {
            engine.downloader.start();
            json!({"model": engine.model_status()})
        }
        Request::PauseModelDownload => {
            engine.downloader.pause();
            json!({"model": engine.model_status()})
        }
        Request::DeleteModel => {
            engine.delete_model()?;
            json!({"model": engine.model_status()})
        }
        Request::Shutdown => {
            engine.shutdown.store(true, Ordering::SeqCst);
            json!({"bye": true})
        }
        Request::Ask { .. } => unreachable!("handled by caller"),
    })
}

fn write_line(out: &mut UnixStream, v: &Value) -> Result<()> {
    let mut s = serde_json::to_string(v)?;
    s.push('\n');
    out.write_all(s.as_bytes())?;
    out.flush()?;
    Ok(())
}
