//! Downloads models by name and keeps track of every download in progress.

use crate::download::{self, DownloadOptions, DownloadPlan, PlannedFile};
use crate::hub::{self, HubClient, ModelRef, ResolvedModel};
use crate::library::ModelLibrary;
use crate::{Result, StoreError, import, now_ms};
use runner_protocol::manage::{DownloadProgress, InstalledModel, ModelFormat, ModelSource};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, Default)]
pub struct PullOptions {
    pub format: Option<ModelFormat>,
    /// Take the MLX files when the native engine can run them.
    pub prefer_mlx: bool,
}

struct Tracked {
    progress: watch::Receiver<DownloadProgress>,
    cancel: CancellationToken,
    key: String,
}

pub struct ModelPuller {
    hub: HubClient,
    library: ModelLibrary,
    options: DownloadOptions,
    downloads: Mutex<BTreeMap<u64, Tracked>>,
    next_id: AtomicU64,
}

/// A download in progress. Dropping the handle does not stop it.
pub struct PullHandle {
    pub id: String,
    pub progress: watch::Receiver<DownloadProgress>,
    pub cancel: CancellationToken,
    pub task: JoinHandle<Result<InstalledModel>>,
}

impl ModelPuller {
    pub fn new(hub: HubClient, library: ModelLibrary, options: DownloadOptions) -> Self {
        Self { hub, library, options, downloads: Mutex::default(), next_id: AtomicU64::new(1) }
    }

    pub fn library(&self) -> &ModelLibrary {
        &self.library
    }

    pub fn hub(&self) -> &HubClient {
        &self.hub
    }

    fn downloads(&self) -> MutexGuard<'_, BTreeMap<u64, Tracked>> {
        self.downloads.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Looks up `reference` and starts fetching it in the background.
    pub async fn start(self: &Arc<Self>, reference: &str, options: PullOptions) -> Result<PullHandle> {
        let reference: ModelRef = reference.parse()?;
        let model = self.hub.resolve(&reference, options.format, options.prefer_mlx).await?;
        if self.library.find(&model.id, Some(model.format))?.is_some() {
            return Err(StoreError::AlreadyInstalled(model.id));
        }
        let directory = self.library.directory_for(&model.id, model.format, &model.quantization);
        let key = directory.display().to_string();
        let number = self.next_id.fetch_add(1, Ordering::Relaxed);
        let plan = DownloadPlan {
            id: format!("dl-{number}"),
            model_id: model.id.clone(),
            files: model
                .files
                .iter()
                .enumerate()
                .map(|(index, file)| {
                    // What the hub has a copy of is also where that copy was made from.
                    let origin = self.hub.file_url(&model.repo, &model.revision, &file.name)?;
                    let mut urls = vec![origin];
                    if let Some(link) = model.links.get(index).filter(|link| **link != urls[0]) {
                        // Someone who has set another address for the weights wants it to be used.
                        let is_copy = !hub::is_default_weights(link);
                        urls.insert(usize::from(!is_copy), link.clone());
                    }
                    Ok(PlannedFile { urls, name: file.name.clone(), size: file.size, sha256: file.sha256.clone() })
                })
                .collect::<Result<_>>()?,
            directory,
            bearer: self.hub.weights_origin().zip(self.hub.token().map(str::to_owned)),
        };
        let (sender, progress) = watch::channel(download::initial_progress(&plan));
        let cancel = CancellationToken::new();
        {
            let mut downloads = self.downloads();
            // Two writers would corrupt the same partial files.
            if downloads.values().any(|d| d.key == key && !d.progress.borrow().state.is_final()) {
                return Err(StoreError::AlreadyDownloading(model.id));
            }
            downloads.insert(number, Tracked { progress: progress.clone(), cancel: cancel.clone(), key });
        }
        let id = plan.id.clone();
        let puller = Arc::clone(self);
        let token = cancel.clone();
        let task = tokio::spawn(async move {
            let moved = download::transfer(puller.hub.http(), &plan, &puller.options, &sender, &token).await;
            // Whoever sees that the download is complete may use the model at once.
            let installed = moved.and_then(|()| puller.finish(&plan.directory, model));
            download::conclude(&sender, &installed);
            installed
        });
        Ok(PullHandle { id, progress, cancel, task })
    }

    fn finish(&self, directory: &Path, model: ResolvedModel) -> Result<InstalledModel> {
        let names: Vec<String> = model.files.iter().map(|f| f.name.clone()).collect();
        // Catalog entries already say all of this, but models pulled by address do not.
        let facts = import::inspect(directory, &names)?;
        let quantization = match model.quantization.as_str() {
            "unknown" => facts.quantization.unwrap_or_else(|| "unknown".to_owned()),
            known => known.to_owned(),
        };
        let installed = InstalledModel {
            total_bytes: model.total_bytes(),
            id: model.id,
            format: model.format,
            quantization,
            architecture: if model.architecture.is_empty() { facts.architecture } else { model.architecture },
            path: directory.display().to_string(),
            files: model.files,
            source: ModelSource::Hub { repo: model.repo, revision: model.revision },
            installed_at_ms: now_ms(),
            capabilities: model.capabilities.unwrap_or(facts.capabilities),
            context_length: model.context_length.or(facts.context_length),
        };
        self.library.register(&installed)?;
        Ok(installed)
    }

    /// Every download since the runner started, oldest first.
    pub fn list(&self) -> Vec<DownloadProgress> {
        self.downloads().values().map(|d| d.progress.borrow().clone()).collect()
    }

    /// Stops a download and keeps its partial files. Returns false for an unknown id.
    pub fn cancel(&self, id: &str) -> bool {
        let Some(number) = id.strip_prefix("dl-").and_then(|n| n.parse().ok()) else { return false };
        match self.downloads().get(&number) {
            Some(download) => {
                download.cancel.cancel();
                true
            }
            None => false,
        }
    }
}
