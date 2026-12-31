//! Fetches model files over HTTP, several parts at a time.
//!
//! A file is written to `<name>.part`, with `<name>.part.json` recording how far each
//! segment got. An interrupted download carries on from there. The file only takes its
//! real name after its size and SHA-256 check out.

use crate::{Result, StoreError, hub::checked, paths};
use futures_util::{StreamExt, TryStreamExt, stream};
use reqwest::{StatusCode, header};
use runner_protocol::manage::{DownloadProgress, DownloadState};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::fs::{File, OpenOptions};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use url::Url;

#[derive(Debug, Clone)]
pub struct PlannedFile {
    /// Where it can be had, best first. Several need a checksum, which tells that all of them
    /// have the same bytes.
    pub urls: Vec<Url>,
    /// Path below the destination directory. It is checked before use.
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DownloadPlan {
    pub id: String,
    pub model_id: String,
    pub directory: PathBuf,
    pub files: Vec<PlannedFile>,
    /// A token, and the only server that gets it.
    pub bearer: Option<(url::Origin, String)>,
}

#[derive(Debug, Clone)]
pub struct DownloadOptions {
    /// Connections open at once, across all files.
    pub connections: usize,
    pub segment_bytes: u64,
    /// Attempts per segment. An attempt that makes progress starts the count over.
    pub attempts: u32,
    pub retry_delay: Duration,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self { connections: 6, segment_bytes: 64 << 20, attempts: 6, retry_delay: Duration::from_millis(500) }
    }
}

/// Attempts per segment before the next address of a file gets its turn.
const ATTEMPTS_BEFORE_NEXT: u32 = 2;

/// Fetches everything in `plan`, reporting to `progress` until it finishes or `cancel` fires.
///
/// Cancelling keeps the partial files, so the same plan can be resumed later.
pub async fn run(
    http: &reqwest::Client,
    plan: &DownloadPlan,
    options: &DownloadOptions,
    progress: &watch::Sender<DownloadProgress>,
    cancel: &CancellationToken,
) -> Result<()> {
    let result = transfer(http, plan, options, progress, cancel).await;
    conclude(progress, &result);
    result
}

/// Reports how a download has ended. After this, others may rely on the result.
pub(crate) fn conclude<T>(progress: &watch::Sender<DownloadProgress>, result: &Result<T>) {
    progress.send_modify(|p| {
        (p.state, p.error) = match result {
            Ok(_) => (DownloadState::Completed, None),
            Err(StoreError::Cancelled) => (DownloadState::Cancelled, None),
            Err(error) => (DownloadState::Failed, Some(error.to_string())),
        };
    });
}

/// Like [`run`], but leaves it to the caller to report the end, after whatever else has to be done.
pub(crate) async fn transfer(
    http: &reqwest::Client,
    plan: &DownloadPlan,
    options: &DownloadOptions,
    progress: &watch::Sender<DownloadProgress>,
    cancel: &CancellationToken,
) -> Result<()> {
    let counters = Counters::default();
    let result = tokio::select! {
        biased;
        () = cancel.cancelled() => Err(StoreError::Cancelled),
        result = fetch_all(http, plan, options, progress, &counters) => result,
        () = report(progress, &counters) => unreachable!("reporting never ends on its own"),
    };
    progress.send_modify(|p| {
        p.downloaded_bytes = counters.bytes.load(Ordering::Relaxed);
        p.files_done = counters.files.load(Ordering::Relaxed);
        p.bytes_per_second = 0.0;
    });
    result
}

/// The progress value a download starts from.
pub fn initial_progress(plan: &DownloadPlan) -> DownloadProgress {
    DownloadProgress {
        id: plan.id.clone(),
        model_id: plan.model_id.clone(),
        state: DownloadState::Queued,
        total_bytes: plan.files.iter().map(|f| f.size).sum(),
        downloaded_bytes: 0,
        bytes_per_second: 0.0,
        files_total: plan.files.len() as u32,
        files_done: 0,
        error: None,
    }
}

#[derive(Default)]
struct Counters {
    /// Bytes on disk, including those from earlier attempts.
    bytes: AtomicU64,
    /// Bytes received by this run. Speed is measured from these.
    received: AtomicU64,
    files: AtomicU32,
}

async fn report(progress: &watch::Sender<DownloadProgress>, counters: &Counters) {
    let mut ticks = tokio::time::interval(Duration::from_millis(200));
    let mut last = (Instant::now(), 0u64);
    let mut speed = 0.0f64;
    loop {
        ticks.tick().await;
        let received = counters.received.load(Ordering::Relaxed);
        let elapsed = last.0.elapsed().as_secs_f64();
        if elapsed > 0.0 {
            let current = (received - last.1) as f64 / elapsed;
            speed = if speed == 0.0 { current } else { speed * 0.8 + current * 0.2 };
        }
        last = (Instant::now(), received);
        progress.send_modify(|p| {
            p.downloaded_bytes = counters.bytes.load(Ordering::Relaxed);
            p.files_done = counters.files.load(Ordering::Relaxed);
            p.bytes_per_second = speed;
        });
    }
}

async fn fetch_all(
    http: &reqwest::Client,
    plan: &DownloadPlan,
    options: &DownloadOptions,
    progress: &watch::Sender<DownloadProgress>,
    counters: &Counters,
) -> Result<()> {
    tokio::fs::create_dir_all(&plan.directory).await.map_err(StoreError::io(&plan.directory))?;
    // Check every name before the first byte is written.
    let mut work = Vec::new();
    for file in &plan.files {
        if paths::is_python(&file.name) {
            tracing::info!(file = %file.name, "skipping a Python file");
            counters.files.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if !paths::is_model_data(&file.name) {
            return Err(StoreError::Executable(file.name.clone()));
        }
        work.push((file, paths::safe_join(&plan.directory, &file.name)?));
    }
    progress.send_modify(|p| p.state = DownloadState::Downloading);

    let mut jobs = Vec::new();
    for (file, target) in &work {
        if let Some(parent) = target.parent() {
            tokio::fs::create_dir_all(parent).await.map_err(StoreError::io(parent))?;
        }
        if is_complete(target, file).await? {
            counters.bytes.fetch_add(file.size, Ordering::Relaxed);
            counters.files.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let part = PartFile::open(target, file, options.segment_bytes).await?;
        counters.bytes.fetch_add(part.done(), Ordering::Relaxed);
        jobs.push((*file, target, Arc::new(part)));
    }
    let missing: u64 = jobs.iter().map(|(file, _, part)| file.size - part.done()).sum();
    ensure_room(&plan.directory, missing)?;

    let segments: Vec<_> =
        jobs.iter().flat_map(|(file, _, part)| (0..part.segments()).map(move |n| (*file, part.clone(), n))).collect();
    stream::iter(segments.into_iter().map(Ok::<_, StoreError>))
        .try_for_each_concurrent(options.connections.max(1), |(file, part, segment)| {
            fetch_segment(http, plan.bearer.as_ref(), file, part, segment, options, counters)
        })
        .await?;

    progress.send_modify(|p| p.state = DownloadState::Verifying);
    stream::iter(jobs.into_iter().map(Ok::<_, StoreError>))
        .try_for_each_concurrent(2, |(file, target, part)| async move {
            part.finish(file, target).await?;
            counters.files.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .await
}

/// True if an earlier run already finished this file.
async fn is_complete(target: &Path, file: &PlannedFile) -> Result<bool> {
    match tokio::fs::metadata(target).await {
        Ok(found) if found.len() == file.size => {}
        _ => return Ok(false),
    }
    match &file.sha256 {
        Some(expected) => Ok(sha256_of(target).await?.eq_ignore_ascii_case(expected)),
        None => Ok(true),
    }
}

async fn sha256_of(path: &Path) -> Result<String> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || hash_file(&path)).await.expect("hashing does not panic")
}

/// Fails if the volume of `directory` has no room for so many more bytes. A volume that does not
/// say how much is free gets the benefit of the doubt.
pub fn ensure_room(directory: &Path, needed: u64) -> Result<()> {
    let Some(free) = runner_hardware::storage_for(directory).map(|volume| volume.free_bytes) else { return Ok(()) };
    if needed > free { Err(StoreError::DiskFull { needed, free }) } else { Ok(()) }
}

/// The hex SHA-256 of a file.
pub fn hash_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path).map_err(StoreError::io(path))?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        match file.read(&mut buffer).map_err(StoreError::io(path))? {
            0 => return Ok(hex::encode(hash.finalize())),
            n => hash.update(&buffer[..n]),
        }
    }
}

/// What `<name>.part.json` holds.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct PartState {
    size: u64,
    sha256: Option<String>,
    segment_bytes: u64,
    etag: Option<String>,
    /// Bytes written so far in each segment.
    done: Vec<u64>,
}

struct PartFile {
    data: PathBuf,
    record: PathBuf,
    state: Mutex<PartState>,
    /// Which address of the file is in use.
    source: AtomicUsize,
    /// Held while the record is written, so that an older state never replaces a newer one.
    saving: tokio::sync::Mutex<()>,
}

/// Gives a file its real name without holding up other tasks.
async fn replace(from: &Path, to: &Path) -> Result<()> {
    let (source, target) = (from.to_path_buf(), to.to_path_buf());
    let renamed = tokio::task::spawn_blocking(move || runner_hardware::replace_file(&source, &target)).await;
    renamed.expect("renaming does not panic").map_err(StoreError::io(to))
}

impl PartFile {
    async fn open(target: &Path, file: &PlannedFile, segment_bytes: u64) -> Result<Self> {
        let with = |suffix: &str| {
            let mut name = target.as_os_str().to_owned();
            name.push(suffix);
            PathBuf::from(name)
        };
        let (data, record) = (with(".part"), with(".part.json"));
        let segment_bytes = segment_bytes.max(1);
        let count = file.size.div_ceil(segment_bytes) as usize;
        let fresh =
            PartState { size: file.size, sha256: file.sha256.clone(), segment_bytes, etag: None, done: vec![0; count] };
        let earlier = async {
            let state: PartState = serde_json::from_slice(&tokio::fs::read(&record).await.ok()?).ok()?;
            let same_file = state.size == fresh.size && state.sha256 == fresh.sha256;
            let same_layout = state.segment_bytes == segment_bytes && state.done.len() == count;
            // Without a checksum or a tag, nothing would notice a mix of two versions.
            let can_verify = state.sha256.is_some() || state.etag.is_some();
            let intact = tokio::fs::metadata(&data).await.is_ok_and(|m| m.len() == fresh.size);
            let in_range = (0..count).all(|n| state.done.get(n).is_some_and(|d| *d <= span(&state, n).1));
            (same_file && same_layout && can_verify && intact && in_range).then_some(state)
        }
        .await;
        let resumed = earlier.is_some();
        let state = Mutex::new(earlier.unwrap_or(fresh));
        let part = Self { data, record, state, source: AtomicUsize::new(0), saving: tokio::sync::Mutex::default() };
        if !resumed {
            let created = File::create(&part.data).await.map_err(StoreError::io(&part.data))?;
            created.set_len(file.size).await.map_err(StoreError::io(&part.data))?;
            part.save().await?;
        }
        Ok(part)
    }

    fn with<T>(&self, change: impl FnOnce(&mut PartState) -> T) -> T {
        change(&mut self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    fn done(&self) -> u64 {
        self.with(|s| s.done.iter().sum())
    }

    fn segments(&self) -> usize {
        self.with(|s| s.done.len())
    }

    async fn save(&self) -> Result<()> {
        let _turn = self.saving.lock().await;
        let bytes = self.with(|s| serde_json::to_vec(s)).expect("the record is plain data");
        // A download that was just stopped may still be writing its last record.
        static SAVES: AtomicU64 = AtomicU64::new(0);
        let temporary = self.record.with_extension(format!("tmp{}", SAVES.fetch_add(1, Ordering::Relaxed)));
        tokio::fs::write(&temporary, bytes).await.map_err(StoreError::io(&temporary))?;
        replace(&temporary, &self.record).await
    }

    async fn remove(&self) {
        let _ = tokio::fs::remove_file(&self.data).await;
        let _ = tokio::fs::remove_file(&self.record).await;
    }

    async fn finish(&self, file: &PlannedFile, target: &Path) -> Result<()> {
        let handle = OpenOptions::new().write(true).open(&self.data).await.map_err(StoreError::io(&self.data))?;
        handle.sync_all().await.map_err(StoreError::io(&self.data))?;
        // Windows refuses to rename a file that is open.
        drop(handle);
        if let Some(expected) = &file.sha256 {
            let found = sha256_of(&self.data).await?;
            if !found.eq_ignore_ascii_case(expected) {
                self.remove().await;
                return Err(StoreError::ChecksumMismatch {
                    file: file.name.clone(),
                    expected: expected.clone(),
                    found,
                });
            }
        }
        replace(&self.data, target).await?;
        let _ = tokio::fs::remove_file(&self.record).await;
        Ok(())
    }
}

/// Start and length of segment `n`.
fn span(state: &PartState, n: usize) -> (u64, u64) {
    let start = n as u64 * state.segment_bytes;
    (start, state.segment_bytes.min(state.size.saturating_sub(start)))
}

async fn fetch_segment(
    http: &reqwest::Client,
    bearer: Option<&(url::Origin, String)>,
    file: &PlannedFile,
    part: Arc<PartFile>,
    segment: usize,
    options: &DownloadOptions,
    counters: &Counters,
) -> Result<()> {
    let mut failures = 0;
    loop {
        let before = part.with(|s| s.done[segment]);
        let source = part.source.load(Ordering::Relaxed);
        let url = file.urls.get(source).ok_or_else(|| StoreError::BadReply(format!("{} has no address", file.name)))?;
        let result = fetch_once(http, bearer, file, url, &part, segment, counters).await;
        // Also after a failure, so that a later run keeps what this attempt received.
        part.save().await?;
        let error = match result {
            Ok(()) => return Ok(()),
            Err(error) => error,
        };
        let permanent = match &error {
            StoreError::Network(_) => false,
            StoreError::HttpStatus { status, .. } => !matches!(status, 408 | 429 | 500..=599),
            _ => true,
        };
        failures = if part.with(|s| s.done[segment]) > before { 1 } else { failures + 1 };
        let other = file.sha256.is_some() && source + 1 < file.urls.len();
        if other && (permanent || failures >= ATTEMPTS_BEFORE_NEXT) {
            tracing::info!(file = %file.name, %error, "trying the next address");
            // Another segment may have found out at the same time.
            let _ = part.source.compare_exchange(source, source + 1, Ordering::Relaxed, Ordering::Relaxed);
            failures = 0;
            continue;
        }
        if permanent || failures >= options.attempts {
            return Err(error);
        }
        tracing::debug!(file = %file.name, segment, %error, "retrying");
        tokio::time::sleep(options.retry_delay * 2u32.pow(failures.min(6) - 1)).await;
    }
}

async fn fetch_once(
    http: &reqwest::Client,
    bearer: Option<&(url::Origin, String)>,
    file: &PlannedFile,
    url: &Url,
    part: &PartFile,
    segment: usize,
    counters: &Counters,
) -> Result<()> {
    let (start, len, mut done, single, etag) = part.with(|s| {
        let (start, len) = span(s, segment);
        (start, len, s.done[segment], s.done.len() == 1, s.etag.clone())
    });
    if done == len {
        return Ok(());
    }
    let mut request = http.get(url.clone());
    if let Some((_, token)) = bearer.filter(|(origin, _)| *origin == url.origin()) {
        request = request.bearer_auth(token);
    }
    let whole_file = single && done == 0;
    if !whole_file {
        request = request.header(header::RANGE, format!("bytes={}-{}", start + done, start + len - 1));
    }
    let reply = checked(request.send().await?)?;

    // A changed tag means the bytes on disk belong to another version of the file.
    let tag = reply.headers().get(header::ETAG).and_then(|v| v.to_str().ok()).map(str::to_owned);
    if let (Some(old), Some(new)) = (&etag, &tag)
        && old != new
        && file.sha256.is_none()
    {
        part.remove().await;
        return Err(StoreError::BadReply(format!("{} changed on the server; start the download again", file.name)));
    }
    part.with(|s| s.etag = s.etag.take().or(tag));

    if !whole_file {
        if reply.status() != StatusCode::PARTIAL_CONTENT {
            if !single {
                return Err(StoreError::BadReply("the server does not support partial downloads".into()));
            }
            // The server ignored the range and is sending everything: start over.
            counters.bytes.fetch_sub(done, Ordering::Relaxed);
            part.with(|s| s.done[segment] = 0);
            done = 0;
        } else if range_start(&reply) != Some(start + done) {
            return Err(StoreError::BadReply("the server returned a different range".into()));
        }
    }

    let mut out = OpenOptions::new().write(true).open(&part.data).await.map_err(StoreError::io(&part.data))?;
    out.seek(SeekFrom::Start(start + done)).await.map_err(StoreError::io(&part.data))?;
    let mut body = reply.bytes_stream();
    let mut unsaved = 0u64;
    loop {
        let chunk = match body.next().await {
            Some(Ok(chunk)) => chunk,
            other => {
                // Count only bytes that reached the file.
                out.flush().await.map_err(StoreError::io(&part.data))?;
                part.with(|s| s.done[segment] = done);
                return match other {
                    Some(Err(error)) => Err(error.into()),
                    _ if done == len => Ok(()),
                    _ => Err(StoreError::HttpStatus { status: 599, url: format!("{} (reply ended early)", file.name) }),
                };
            }
        };
        let n = chunk.len() as u64;
        if done + n > len {
            return Err(StoreError::SizeMismatch { file: file.name.clone(), expected: len, found: done + n });
        }
        out.write_all(&chunk).await.map_err(StoreError::io(&part.data))?;
        done += n;
        unsaved += n;
        counters.bytes.fetch_add(n, Ordering::Relaxed);
        counters.received.fetch_add(n, Ordering::Relaxed);
        if unsaved >= 8 << 20 {
            unsaved = 0;
            out.flush().await.map_err(StoreError::io(&part.data))?;
            part.with(|s| s.done[segment] = done);
            part.save().await?;
        }
    }
}

fn range_start(reply: &reqwest::Response) -> Option<u64> {
    let value = reply.headers().get(header::CONTENT_RANGE)?.to_str().ok()?;
    value.strip_prefix("bytes ")?.split_once('-')?.0.parse().ok()
}

#[cfg(test)]
mod tests;
