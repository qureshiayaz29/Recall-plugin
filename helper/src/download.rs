//! Resumable, verified download of the Answerer model.

use crate::config::{Paths, ANSWERER_BYTES, ANSWERER_SHA256};
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    NotStarted,
    Downloading,
    Paused,
    Verifying,
    Ready,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Status {
    pub state: State,
    pub downloaded: u64,
    pub total: u64,
    #[serde(default)]
    pub bytes_per_sec: u64,
    /// "user" or "battery" when paused.
    #[serde(default)]
    pub paused_reason: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
}

impl Default for Status {
    fn default() -> Self {
        Self {
            state: State::NotStarted,
            downloaded: 0,
            total: ANSWERER_BYTES,
            bytes_per_sec: 0,
            paused_reason: None,
            error: None,
        }
    }
}

impl Status {
    pub fn percent(&self) -> u32 {
        if self.total == 0 {
            0
        } else {
            ((self.downloaded as f64 / self.total as f64) * 100.0).floor().min(100.0) as u32
        }
    }
}

pub struct Downloader {
    paths: Paths,
    urls: Vec<String>,
    min_battery: u8,
    status: Arc<Mutex<Status>>,
    running: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
}

impl Downloader {
    pub fn new(paths: Paths, urls: Vec<String>, min_battery: u8) -> Self {
        let mut status: Status = fs::read_to_string(&paths.model_state)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        // Trust the filesystem over the state file.
        if paths.answerer().exists() {
            status.state = State::Ready;
            status.downloaded = status.total;
        } else {
            if status.state == State::Ready || status.state == State::Verifying {
                status.state = State::NotStarted;
            }
            status.downloaded = fs::metadata(paths.answerer_partial()).map(|m| m.len()).unwrap_or(0);
        }
        status.bytes_per_sec = 0;
        Self {
            paths,
            urls,
            min_battery,
            status: Arc::new(Mutex::new(status)),
            running: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn status(&self) -> Status {
        self.status.lock().unwrap().clone()
    }

    pub fn is_ready(&self) -> bool {
        self.status().state == State::Ready && self.paths.answerer().exists()
    }

    /// Resume after a restart if a download was in progress (not if the user paused it).
    pub fn resume_if_interrupted(&self) {
        let s = self.status();
        let interrupted = matches!(s.state, State::Downloading | State::Verifying)
            || (s.state == State::Paused && s.paused_reason.as_deref() == Some("battery"));
        if interrupted {
            self.start();
        }
    }

    pub fn start(&self) {
        if self.is_ready() || self.running.swap(true, Ordering::SeqCst) {
            return;
        }
        self.pause.store(false, Ordering::SeqCst);
        let paths = self.paths.clone();
        let urls = self.urls.clone();
        let status = Arc::clone(&self.status);
        let running = Arc::clone(&self.running);
        let pause = Arc::clone(&self.pause);
        let min_battery = self.min_battery;
        std::thread::Builder::new()
            .name("download".into())
            .spawn(move || {
                let job = Job { paths, urls, status: Arc::clone(&status), pause, min_battery };
                if let Err(e) = job.run() {
                    let mut s = status.lock().unwrap();
                    if s.state != State::Paused {
                        s.state = State::Failed;
                        s.error = Some(format!("{e:#}"));
                    }
                    s.bytes_per_sec = 0;
                    save(&job.paths.model_state, &s);
                }
                running.store(false, Ordering::SeqCst);
            })
            .expect("spawn download thread");
    }

    pub fn pause(&self) {
        if self.running.load(Ordering::SeqCst) {
            self.pause.store(true, Ordering::SeqCst);
        }
    }

    /// Delete the model and any partial download. The caller must unload the Answerer first.
    pub fn delete(&self) -> Result<()> {
        self.pause();
        for _ in 0..50 {
            if !self.running.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        for p in [self.paths.answerer(), self.paths.answerer_partial()] {
            if p.exists() {
                fs::remove_file(&p)?;
            }
        }
        let mut s = self.status.lock().unwrap();
        *s = Status::default();
        save(&self.paths.model_state, &s);
        Ok(())
    }
}

struct Job {
    paths: Paths,
    urls: Vec<String>,
    status: Arc<Mutex<Status>>,
    pause: Arc<AtomicBool>,
    min_battery: u8,
}

enum Outcome {
    Complete,
    Paused,
}

impl Job {
    fn set(&self, f: impl FnOnce(&mut Status)) {
        let mut s = self.status.lock().unwrap();
        f(&mut s);
        save(&self.paths.model_state, &s);
    }

    fn run(&self) -> Result<()> {
        fs::create_dir_all(&self.paths.models)?;
        self.set(|s| {
            s.state = State::Downloading;
            s.error = None;
            s.paused_reason = None;
        });

        let mut last_err = anyhow!("no download URL configured");
        'urls: for url in &self.urls {
            for attempt in 0..3u32 {
                if attempt > 0 {
                    std::thread::sleep(Duration::from_secs(2u64.pow(attempt)));
                }
                match self.fetch(url) {
                    Ok(Outcome::Complete) => break 'urls,
                    Ok(Outcome::Paused) => return Ok(()),
                    Err(e) => {
                        eprintln!("recall: download from {url} failed (attempt {}): {e:#}", attempt + 1);
                        last_err = e;
                    }
                }
            }
        }
        let partial = self.paths.answerer_partial();
        let have = fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
        if have < ANSWERER_BYTES {
            return Err(last_err);
        }
        self.verify_and_install(&partial)
    }

    fn verify_and_install(&self, partial: &Path) -> Result<()> {
        self.set(|s| {
            s.state = State::Verifying;
            s.bytes_per_sec = 0;
        });
        let size = fs::metadata(partial)?.len();
        let hash = sha256_file(partial)?;
        if size != ANSWERER_BYTES || hash != ANSWERER_SHA256 {
            let _ = fs::remove_file(partial);
            self.set(|s| s.downloaded = 0);
            bail!("checksum mismatch (got {hash}, {size} bytes); the file was deleted, please retry");
        }
        fs::rename(partial, self.paths.answerer())?;
        self.set(|s| {
            s.state = State::Ready;
            s.downloaded = ANSWERER_BYTES;
            s.error = None;
        });
        Ok(())
    }

    fn fetch(&self, url: &str) -> Result<Outcome> {
        let partial = self.paths.answerer_partial();
        let mut offset = fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
        if offset > ANSWERER_BYTES {
            fs::remove_file(&partial)?;
            offset = 0;
        }
        if offset == ANSWERER_BYTES {
            return Ok(Outcome::Complete);
        }
        if let Some(o) = self.wait_for_battery()? {
            return Ok(o);
        }

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(20))
            .timeout_read(Duration::from_secs(60))
            .user_agent(concat!("recall-helper/", env!("CARGO_PKG_VERSION")))
            .build();
        let resp = match agent.get(url).set("Range", &format!("bytes={offset}-")).call() {
            Ok(r) => r,
            Err(ureq::Error::Status(416, _)) => return Ok(Outcome::Complete),
            Err(e) => return Err(e.into()),
        };
        let mut file = if resp.status() == 206 {
            OpenOptions::new().append(true).create(true).open(&partial)?
        } else {
            // Server ignored the range: start over.
            offset = 0;
            File::create(&partial)?
        };

        let mut reader = resp.into_reader();
        let mut buf = vec![0u8; 256 * 1024];
        let mut since_check = 0u64;
        let mut last_report = Instant::now();
        let mut bytes_at_report = offset;
        let mut written = offset;
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            written += n as u64;
            since_check += n as u64;
            if since_check >= 8 * 1024 * 1024 {
                since_check = 0;
                file.flush()?;
                if self.pause.load(Ordering::SeqCst) {
                    self.set(|s| {
                        s.state = State::Paused;
                        s.paused_reason = Some("user".into());
                        s.downloaded = written;
                        s.bytes_per_sec = 0;
                    });
                    return Ok(Outcome::Paused);
                }
                if let Some(o) = self.wait_for_battery()? {
                    return Ok(o);
                }
            }
            if last_report.elapsed() >= Duration::from_millis(500) {
                let secs = last_report.elapsed().as_secs_f64();
                let rate = ((written - bytes_at_report) as f64 / secs) as u64;
                bytes_at_report = written;
                last_report = Instant::now();
                let mut s = self.status.lock().unwrap();
                s.downloaded = written;
                s.bytes_per_sec = rate;
                s.state = State::Downloading;
                s.paused_reason = None;
            }
        }
        file.flush()?;
        file.sync_all()?;
        self.set(|s| s.downloaded = written);
        if written < ANSWERER_BYTES {
            bail!("connection closed at {written} of {ANSWERER_BYTES} bytes");
        }
        Ok(Outcome::Complete)
    }

    /// Block while on battery below the limit. Returns `Some(Paused)` if the user paused meanwhile.
    fn wait_for_battery(&self) -> Result<Option<Outcome>> {
        let mut announced = false;
        loop {
            if self.pause.load(Ordering::SeqCst) {
                self.set(|s| {
                    s.state = State::Paused;
                    s.paused_reason = Some("user".into());
                    s.bytes_per_sec = 0;
                });
                return Ok(Some(Outcome::Paused));
            }
            match battery() {
                Some((percent, on_battery)) if on_battery && percent < self.min_battery => {
                    if !announced {
                        self.set(|s| {
                            s.state = State::Paused;
                            s.paused_reason = Some("battery".into());
                            s.bytes_per_sec = 0;
                        });
                        announced = true;
                    }
                    std::thread::sleep(Duration::from_secs(30));
                }
                _ => {
                    if announced {
                        self.set(|s| {
                            s.state = State::Downloading;
                            s.paused_reason = None;
                        });
                    }
                    return Ok(None);
                }
            }
        }
    }
}

fn save(path: &Path, status: &Status) {
    if let Ok(json) = serde_json::to_string_pretty(status) {
        let tmp = path.with_extension("json.tmp");
        if fs::write(&tmp, json).is_ok() {
            let _ = fs::rename(&tmp, path);
        }
    }
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// (percent, running on battery). `None` when unknown or not a laptop.
fn battery() -> Option<(u8, bool)> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let out = std::process::Command::new("/usr/bin/pmset").args(["-g", "batt"]).output().ok()?;
    parse_pmset(&String::from_utf8_lossy(&out.stdout))
}

pub fn parse_pmset(text: &str) -> Option<(u8, bool)> {
    let on_battery = text.contains("'Battery Power'");
    let pct_end = text.find('%')?;
    let start = text[..pct_end].rfind(|c: char| !c.is_ascii_digit())? + 1;
    let percent = text[start..pct_end].parse().ok()?;
    Some((percent, on_battery))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pmset() {
        let t = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1234)\t17%; discharging; 1:02 remaining present: true";
        assert_eq!(parse_pmset(t), Some((17, true)));
        let t = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged;";
        assert_eq!(parse_pmset(t), Some((100, false)));
        assert_eq!(parse_pmset("Now drawing from 'AC Power'"), None);
    }

    #[test]
    fn status_survives_restart_and_trusts_files() {
        let dir = tempfile::tempdir().unwrap();
        let paths = Paths::new(dir.path().to_path_buf(), None);
        fs::create_dir_all(&paths.models).unwrap();
        fs::write(paths.answerer_partial(), vec![0u8; 1000]).unwrap();
        let s = Status { state: State::Downloading, downloaded: 5, ..Status::default() };
        save(&paths.model_state, &s);
        let d = Downloader::new(paths.clone(), vec![], 20);
        assert_eq!(d.status().state, State::Downloading);
        assert_eq!(d.status().downloaded, 1000);
        fs::write(paths.answerer(), b"x").unwrap();
        let d = Downloader::new(paths, vec![], 20);
        assert_eq!(d.status().state, State::Ready);
    }

    #[test]
    fn sha256_matches_known_value() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("f");
        fs::write(&p, b"abc").unwrap();
        assert_eq!(
            sha256_file(&p).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
