//! Copies installed models from one computer to another.
//!
//! The sender first offers the model with the SHA-256 of every file. The receiver answers how
//! much of each file it has from an earlier try, and gets the rest. It installs the model only
//! after it has checked every hash itself.

use crate::node::Link;
use crate::wire::{self, Accepted, Offer};
use crate::{ClusterError, Result, at};
use axum::body::Body;
use futures_util::{StreamExt, TryStreamExt};
use runner_protocol::manage::{DownloadState, InstalledModel, ModelSource, RemoteFile, TransferProgress};
use runner_store::StoreError;
use runner_store::download::{ensure_room, hash_file};
use runner_store::hub::ModelRef;
use runner_store::library::{ModelLibrary, file_of};
use runner_store::paths::{is_model_data, safe_join};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio::sync::watch;
use tokio_util::io::ReaderStream;
use tokio_util::sync::CancellationToken;

/// Holds unfinished models. The library ignores it, since it has no description in it.
const INCOMING: &str = ".incoming";
const CHUNK: usize = 1 << 20;
const MAX_FILES: usize = 4096;
/// How often a broken connection is made again before the sender gives up.
const RETRIES: u32 = 5;

/// Models that other computers are sending here.
pub(crate) struct Inbox {
    library: ModelLibrary,
    open: Mutex<HashMap<String, Arc<Incoming>>>,
}

struct Incoming {
    model: InstalledModel,
    dir: PathBuf,
    /// Held by whoever writes or checks files.
    busy: tokio::sync::Mutex<()>,
}

fn invalid(reason: impl Into<String>) -> ClusterError {
    ClusterError::Invalid(reason.into())
}

/// Refuses everything that could end up outside the model's folder, or that is no model data.
fn check(model: &InstalledModel, dir: &Path) -> Result<()> {
    if model.id.len() > 256 || model.id.parse::<ModelRef>().is_err() {
        return Err(StoreError::BadReference(model.id.clone()).into());
    }
    if model.files.is_empty() || model.files.len() > MAX_FILES {
        return Err(invalid("a model has between 1 and 4096 files"));
    }
    let mut names = HashSet::new();
    for file in &model.files {
        if !is_model_data(&file.name) {
            return Err(StoreError::Executable(file.name.clone()).into());
        }
        safe_join(dir, &file.name)?;
        if !names.insert(file.name.to_lowercase()) {
            return Err(invalid(format!("`{}` was offered twice", file.name)));
        }
        let hashed = |hash: &String| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit());
        if !file.sha256.as_ref().is_some_and(hashed) {
            return Err(invalid(format!("`{}` was offered without its SHA-256", file.name)));
        }
    }
    Ok(())
}

fn total(files: &[RemoteFile]) -> u64 {
    files.iter().fold(0, |sum, file| sum.saturating_add(file.size))
}

impl Inbox {
    pub fn new(library: ModelLibrary) -> Self {
        Self { library, open: Mutex::default() }
    }

    fn open(&self) -> MutexGuard<'_, HashMap<String, Arc<Incoming>>> {
        self.open.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn incoming(&self, transfer: &str) -> Result<Arc<Incoming>> {
        self.open().get(transfer).cloned().ok_or_else(|| invalid("this transfer does not exist; offer the model again"))
    }

    pub async fn offer(&self, offer: Offer, sender: &str) -> Result<Accepted> {
        let mut model = offer.model;
        check(&model, self.library.root())?;
        model.total_bytes = total(&model.files);
        if let Some(present) = self.library.find(&model.id, Some(model.format))? {
            let facts = |m: &InstalledModel| {
                let mut files: Vec<_> = m.files.iter().map(|f| (f.name.clone(), f.size)).collect();
                files.sort();
                (m.quantization.clone(), files)
            };
            if facts(&present) != facts(&model) {
                return Err(StoreError::AlreadyInstalled(model.id).into());
            }
            return Ok(Accepted { transfer: String::new(), received: Vec::new(), installed: true });
        }
        let content = serde_json::to_vec(&(&model.id, model.format, &model.quantization, &model.files));
        let transfer = hex::encode(&Sha256::digest(content.expect("the offer is plain data"))[..16]);
        let dir = self.library.root().join(INCOMING).join(&transfer);
        tokio::fs::create_dir_all(&dir).await.map_err(at(&dir))?;
        if let ModelSource::Import { .. } = model.source {
            model.source = ModelSource::Import { origin: format!("sent by {sender}"), linked: false };
        }
        let mut received = Vec::with_capacity(model.files.len());
        for file in &model.files {
            let found = tokio::fs::metadata(safe_join(&dir, &file.name)?).await.map_or(0, |found| found.len());
            received.push(found.min(file.size));
        }
        ensure_room(&dir, model.total_bytes - received.iter().sum::<u64>())?;
        let incoming = || Arc::new(Incoming { model, dir, busy: tokio::sync::Mutex::default() });
        self.open().entry(transfer.clone()).or_insert_with(incoming);
        Ok(Accepted { transfer, received, installed: false })
    }

    /// Adds to a file. `offset` must be its present size.
    pub async fn write(&self, transfer: &str, index: usize, offset: u64, body: Body) -> Result<u64> {
        let incoming = self.incoming(transfer)?;
        let _busy = incoming.busy.lock().await;
        let file = incoming.model.files.get(index).ok_or_else(|| invalid("the model has no such file"))?;
        let path = safe_join(&incoming.dir, &file.name)?;
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await.map_err(at(parent))?;
        }
        let mut target =
            tokio::fs::OpenOptions::new().create(true).append(true).open(&path).await.map_err(at(&path))?;
        let mut size = target.metadata().await.map_err(at(&path))?.len();
        if size != offset {
            return Err(invalid(format!("the file has {size} bytes, not {offset}")));
        }
        let mut body = body.into_data_stream();
        while let Some(chunk) = body.next().await {
            // What has arrived stays, so the next try continues after it.
            let Ok(chunk) = chunk else { break };
            if size + chunk.len() as u64 > file.size {
                return Err(StoreError::SizeMismatch {
                    file: file.name.clone(),
                    expected: file.size,
                    found: size + chunk.len() as u64,
                }
                .into());
            }
            target.write_all(&chunk).await.map_err(at(&path))?;
            size += chunk.len() as u64;
        }
        target.flush().await.map_err(at(&path))?;
        Ok(size)
    }

    /// Checks all files and installs the model.
    pub async fn finish(&self, transfer: &str) -> Result<InstalledModel> {
        let incoming = self.incoming(transfer)?;
        let _busy = incoming.busy.lock().await;
        let library = self.library.clone();
        let held = incoming.clone();
        let installed = tokio::task::spawn_blocking(move || install(&library, &held)).await;
        let installed = installed.map_err(|e| invalid(e.to_string()))??;
        self.open().remove(transfer);
        Ok(installed)
    }
}

fn install(library: &ModelLibrary, incoming: &Incoming) -> Result<InstalledModel> {
    let mut model = incoming.model.clone();
    for file in &model.files {
        let path = safe_join(&incoming.dir, &file.name)?;
        // An empty file was never sent.
        if file.size == 0 && !path.exists() {
            std::fs::File::create(&path).map_err(at(&path))?;
        }
        let found = std::fs::metadata(&path).map_or(0, |found| found.len());
        if found != file.size {
            return Err(StoreError::SizeMismatch { file: file.name.clone(), expected: file.size, found }.into());
        }
        let (hash, expected) = (hash_file(&path)?, file.sha256.clone().unwrap_or_default());
        if !hash.eq_ignore_ascii_case(&expected) {
            // The next try starts this file again.
            let _ = std::fs::remove_file(&path);
            return Err(StoreError::ChecksumMismatch { file: file.name.clone(), expected, found: hash }.into());
        }
    }
    let target = library.directory_for(&model.id, model.format, &model.quantization);
    std::fs::create_dir_all(&target).map_err(at(&target))?;
    for file in &model.files {
        let (from, to) = (safe_join(&incoming.dir, &file.name)?, safe_join(&target, &file.name)?);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent).map_err(at(parent))?;
        }
        runner_hardware::replace_file(&from, &to).map_err(at(&to))?;
    }
    model.path = target.display().to_string();
    model.installed_at_ms = crate::now_ms();
    library.register(&model)?;
    // Only empty folders are left in there.
    let _ = std::fs::remove_dir_all(&incoming.dir);
    Ok(model)
}

/// Sends a model and reports how far it is. The last report says how it ended.
pub(crate) async fn send(
    link: Arc<Link>,
    model: InstalledModel,
    progress: watch::Sender<TransferProgress>,
    cancel: CancellationToken,
) {
    let result = tokio::select! {
        result = try_send(&link, model, &progress) => result,
        () = cancel.cancelled() => Err(StoreError::Cancelled.into()),
    };
    progress.send_modify(|p| {
        p.bytes_per_second = 0.0;
        match result {
            Ok(()) => (p.state, p.sent_bytes) = (DownloadState::Completed, p.total_bytes),
            Err(ClusterError::Store(StoreError::Cancelled)) => p.state = DownloadState::Cancelled,
            Err(error) => (p.state, p.error) = (DownloadState::Failed, Some(error.to_string())),
        }
    });
}

async fn try_send(
    link: &Arc<Link>,
    mut model: InstalledModel,
    progress: &watch::Sender<TransferProgress>,
) -> Result<()> {
    progress.send_modify(|p| p.state = DownloadState::Verifying);
    let mut paths = Vec::with_capacity(model.files.len());
    for index in 0..model.files.len() {
        let path = file_of(&model, &model.files[index].name)?;
        if model.files[index].sha256.is_none() {
            let hashed = path.clone();
            let hash = tokio::task::spawn_blocking(move || hash_file(&hashed)).await;
            model.files[index].sha256 = Some(hash.map_err(|e| invalid(e.to_string()))??);
        }
        model.files[index].size = tokio::fs::metadata(&path).await.map_err(at(&path))?.len();
        paths.push(path);
    }
    // The other computer does not need to know where the files are here.
    model.path = String::new();
    if let ModelSource::Import { origin, linked } = &mut model.source {
        (*origin, *linked) = (String::new(), false);
    }
    progress.send_modify(|p| (p.state, p.total_bytes) = (DownloadState::Downloading, total(&model.files)));

    let offer = Offer { model };
    let mut failures = 0;
    loop {
        match push(link, &offer, &paths, progress).await {
            Err(ClusterError::Connect { .. }) if failures < RETRIES => {
                failures += 1;
                tokio::time::sleep(Duration::from_secs(u64::from(failures))).await;
            }
            result => return result,
        }
    }
}

async fn push(link: &Link, offer: &Offer, paths: &[PathBuf], progress: &watch::Sender<TransferProgress>) -> Result<()> {
    let accepted: Accepted = link.ask(wire::MODELS, |request| request.json(offer)).await?;
    if accepted.installed {
        return Ok(());
    }
    let before: u64 = accepted.received.iter().sum();
    let (sent, began) = (Arc::new(AtomicU64::new(before)), Instant::now());
    let report = || {
        let sent = sent.load(Ordering::Relaxed);
        progress.send_modify(|p| {
            p.sent_bytes = sent;
            p.bytes_per_second = (sent - before) as f64 / began.elapsed().as_secs_f64().max(0.001);
        });
    };
    for (index, (path, file)) in paths.iter().zip(&offer.model.files).enumerate() {
        let offset = accepted.received.get(index).copied().unwrap_or(0);
        if offset >= file.size {
            continue;
        }
        let mut source = tokio::fs::File::open(path).await.map_err(at(path))?;
        source.seek(std::io::SeekFrom::Start(offset)).await.map_err(at(path))?;
        let counter = sent.clone();
        let count = move |chunk: &axum::body::Bytes| {
            counter.fetch_add(chunk.len() as u64, Ordering::Relaxed);
        };
        let body = reqwest::Body::wrap_stream(ReaderStream::with_capacity(source, CHUNK).inspect_ok(count));
        let url = format!("{}/{}/files/{index}", wire::MODELS, accepted.transfer);
        let mut upload = std::pin::pin!(link.ask_with::<u64>(reqwest::Method::PUT, &url, |request| {
            request.query(&[("offset", offset)]).body(body)
        }));
        let mut tick = tokio::time::interval(Duration::from_millis(250));
        let size = loop {
            tokio::select! {
                size = &mut upload => break size?,
                _ = tick.tick() => report(),
            }
        };
        report();
        if size != file.size {
            // The other side saw the connection break. Continue from there.
            return Err(ClusterError::Connect { address: link.name(), reason: "the connection broke".into() });
        }
    }
    progress.send_modify(|p| p.state = DownloadState::Verifying);
    let url = format!("{}/{}/finish", wire::MODELS, accepted.transfer);
    link.ask::<InstalledModel>(&url, |request| request).await.map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_protocol::manage::{Capabilities, ModelFormat};

    fn offered(files: &[(&str, &[u8])]) -> InstalledModel {
        let file = |(name, bytes): &(&str, &[u8])| RemoteFile {
            name: (*name).into(),
            size: bytes.len() as u64,
            sha256: Some(hex::encode(Sha256::digest(bytes))),
        };
        InstalledModel {
            id: "tiny:1".into(),
            format: ModelFormat::Mlx,
            quantization: "4bit".into(),
            architecture: "qwen3".into(),
            path: "/etc".into(),
            files: files.iter().map(file).collect(),
            total_bytes: 0,
            source: ModelSource::Import { origin: "/secret/place".into(), linked: true },
            installed_at_ms: 0,
            capabilities: Capabilities::default(),
            context_length: None,
        }
    }

    fn inbox() -> (tempfile::TempDir, Inbox) {
        let dir = tempfile::tempdir().unwrap();
        let library = ModelLibrary::open(dir.path().join("models")).unwrap();
        (dir, Inbox::new(library))
    }

    #[tokio::test]
    async fn a_transfer_continues_where_it_stopped_and_checks_every_hash() {
        let (_dir, inbox) = inbox();
        let files: [(&str, &[u8]); 3] =
            [("config.json", b"{}"), ("sub/model.safetensors", b"weights!"), ("empty.txt", b"")];
        let offer = || Offer { model: offered(&files) };
        let first = inbox.offer(offer(), "studio").await.unwrap();
        assert_eq!(inbox.write(&first.transfer, 0, 0, Body::from("{}")).await.unwrap(), 2);
        assert_eq!(inbox.write(&first.transfer, 1, 0, Body::from("wei")).await.unwrap(), 3);
        assert!(matches!(
            inbox.finish(&first.transfer).await,
            Err(ClusterError::Store(StoreError::SizeMismatch { .. }))
        ));
        assert!(inbox.library.list().unwrap().is_empty());

        let again = inbox.offer(offer(), "studio").await.unwrap();
        assert_eq!((again.transfer.as_str(), again.received), (first.transfer.as_str(), vec![2, 3, 0]));
        assert!(inbox.write(&again.transfer, 1, 5, Body::from("x")).await.is_err());
        // The right length, but the wrong bytes: that file starts again.
        inbox.write(&again.transfer, 1, 3, Body::from("XXXXX")).await.unwrap();
        assert!(matches!(
            inbox.finish(&again.transfer).await,
            Err(ClusterError::Store(StoreError::ChecksumMismatch { .. }))
        ));
        assert_eq!(inbox.offer(offer(), "studio").await.unwrap().received, [2, 0, 0]);
        assert!(inbox.write(&again.transfer, 1, 0, Body::from("much too long")).await.is_err());
        inbox.write(&again.transfer, 1, 0, Body::from("weights!")).await.unwrap();
        let model = inbox.finish(&again.transfer).await.unwrap();
        assert_eq!(inbox.library.list().unwrap(), std::slice::from_ref(&model));
        assert_eq!(std::fs::read(Path::new(&model.path).join("sub/model.safetensors")).unwrap(), b"weights!");
        assert_eq!(model.source, ModelSource::Import { origin: "sent by studio".into(), linked: false });
        assert!(inbox.offer(offer(), "studio").await.unwrap().installed);
        let changed = Offer { model: offered(&[("config.json", b"other")]) };
        assert!(matches!(
            inbox.offer(changed, "studio").await,
            Err(ClusterError::Store(StoreError::AlreadyInstalled(_)))
        ));
    }

    #[tokio::test]
    async fn an_offer_cannot_reach_other_files_or_bring_programs() {
        let (_dir, inbox) = inbox();
        for name in ["../x.json", "/etc/x.json", "a/../../x.json", "modeling.py", "run.sh", "x.bin", ".x.json", ""] {
            let offer = Offer { model: offered(&[(name, b"x")]) };
            assert!(inbox.offer(offer, "s").await.is_err(), "{name:?}");
        }
        assert!(inbox.offer(Offer { model: offered(&[("a.json", b"1"), ("A.json", b"2")]) }, "s").await.is_err());
        assert!(inbox.offer(Offer { model: offered(&[]) }, "s").await.is_err());
        let mut unhashed = offered(&[("a.json", b"1")]);
        unhashed.files[0].sha256 = None;
        assert!(inbox.offer(Offer { model: unhashed }, "s").await.is_err());
        let mut huge = offered(&[("a.json", b"1")]);
        huge.files[0].size = u64::MAX;
        assert!(matches!(
            inbox.offer(Offer { model: huge }, "s").await,
            Err(ClusterError::Store(StoreError::DiskFull { .. }))
        ));
        assert!(!inbox.library.root().join("x.json").exists());
    }
}
