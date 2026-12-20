//! recall-helper: background indexing, search and question answering for the
//! Recall Sublime Text plugin. The plugin starts it and talks to it over a
//! Unix socket; see `protocol.rs` for the messages.

// Ask Mode code is unused in builds without llama.cpp (the fast test build).
#![cfg_attr(not(feature = "llama"), allow(dead_code))]

mod chunk;
mod config;
mod download;
mod embed;
mod engine;
mod index;
#[cfg(feature = "llama")]
mod llm;
mod protocol;
mod search;
mod server;

use anyhow::{bail, Context, Result};
use config::{Config, Paths};
use engine::Engine;
use std::fs::OpenOptions;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

const USAGE: &str = "usage: recall-helper serve [--home DIR] [--embedder MODEL.gguf]
       recall-helper version";

fn main() {
    if let Err(e) = run() {
        eprintln!("recall-helper: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_default();
    match cmd.as_str() {
        "version" | "--version" => {
            println!("recall-helper {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "serve" => {
            let mut home = None;
            let mut embedder = None;
            while let Some(a) = args.next() {
                match a.as_str() {
                    "--home" => home = args.next().map(PathBuf::from),
                    "--embedder" => embedder = args.next().map(PathBuf::from),
                    other => bail!("unknown argument {other}\n{USAGE}"),
                }
            }
            let home = home.or_else(|| std::env::var_os("RECALL_HOME").map(PathBuf::from)).unwrap_or_else(Paths::default_home);
            serve(Paths::new(home, embedder))
        }
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    }
}

fn serve(paths: Paths) -> Result<()> {
    std::fs::create_dir_all(&paths.home).with_context(|| format!("creating {}", paths.home.display()))?;

    // One helper per home folder. The lock is released by the OS when we exit.
    let lock = OpenOptions::new().create(true).truncate(false).write(true).open(&paths.lock)?;
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        eprintln!("recall-helper: already running for {}", paths.home.display());
        return Ok(());
    }
    if paths.socket.exists() {
        if UnixStream::connect(&paths.socket).is_ok() {
            eprintln!("recall-helper: socket already in use");
            return Ok(());
        }
        std::fs::remove_file(&paths.socket).ok();
    }
    if let Some(e) = &paths.embedder {
        if !e.exists() {
            eprintln!("recall-helper: embedder {} not found; using keyword-only search", e.display());
        }
    }

    let config = Config::load(&paths.home);
    let engine = Arc::new(Engine::new(paths.clone(), config)?);
    let listener = UnixListener::bind(&paths.socket).with_context(|| format!("binding {}", paths.socket.display()))?;
    eprintln!(
        "recall-helper {} listening on {} (pid {})",
        env!("CARGO_PKG_VERSION"),
        paths.socket.display(),
        std::process::id()
    );

    {
        let e = Arc::clone(&engine);
        std::thread::Builder::new().name("embed".into()).spawn(move || e.embed_worker())?;
    }
    {
        let e = Arc::clone(&engine);
        std::thread::Builder::new().name("housekeeping".into()).spawn(move || housekeeping(&e))?;
    }
    engine.downloader.resume_if_interrupted();
    engine.wake_embedder();

    server::serve(Arc::clone(&engine), listener)?;
    exit(&engine, 0)
}

fn housekeeping(engine: &Engine) {
    let orphan = Duration::from_secs(engine.config.orphan_timeout_secs);
    loop {
        std::thread::sleep(Duration::from_secs(1));
        if engine.shutdown.load(Ordering::SeqCst) {
            eprintln!("recall-helper: shutdown requested");
            let _ = exit(engine, 0);
        }
        if engine.since_ping() > orphan {
            eprintln!("recall-helper: no ping for {}s, exiting", orphan.as_secs());
            let _ = exit(engine, 0);
        }
        engine.unload_idle();
    }
}

fn exit(engine: &Engine, code: i32) -> Result<()> {
    engine.shutdown.store(true, Ordering::SeqCst);
    let _ = std::fs::remove_file(&engine.paths.socket);
    std::process::exit(code);
}
