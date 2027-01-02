//! Everything that the routes share.

use crate::auth::Auth;
use crate::error::Problem;
use crate::node::{Node, find_name, now_ms};
use crate::settings::Overrides;
use crate::{Result, ServerConfig, ServerError};
use futures_util::{Stream, StreamExt};
use runner_cache::{CacheConfig, PrefixCache};
use runner_cluster::cloud::{CloudConfig, CloudTunnel};
use runner_cluster::{Cluster, ClusterConfig};
use runner_engine::{
    EmbedRequest, Embeddings, EngineManager, GenerateRequest, GgmlConfig, GgmlEngine, InferenceEngine, KeepLoaded,
    ManagedStream, ManagerConfig, MlxConfig, MlxEngine, RackConfig, RackEngine, WorkerConfig, WorkerSource,
};
use runner_protocol::manage::{CacheStats, EngineKind, GpuBackend, ModelFormat, Settings};
use runner_store::activity::ActivityLedger;
use runner_store::download::DownloadOptions;
use runner_store::hub::HubClient;
use runner_store::library::ModelLibrary;
use runner_store::pull::{ModelPuller, PullOptions};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};
use tokio_util::sync::{CancellationToken, DropGuard};

/// Requests older than this say little about how the runner is used now.
const KEEP_ACTIVITY_MS: i64 = 90 * 24 * 3600 * 1000;

pub(crate) struct App {
    pub config: ServerConfig,
    pub auth: Auth,
    pub node: Arc<Node>,
    pub puller: Arc<ModelPuller>,
    pub cache: Option<Arc<PrefixCache>>,
    pub cluster: Arc<Cluster>,
    pub cloud: OnceLock<Arc<CloudTunnel>>,
    pub address: SocketAddr,
    pub started: Instant,
    pub started_at_ms: i64,
    pub stop: CancellationToken,
    /// The models that the runner starts with are loaded.
    pub ready: AtomicBool,
    /// Two benchmarks at once would measure each other.
    pub bench: tokio::sync::Mutex<()>,
    /// What was set in the file and what is set for this run only.
    settings: Mutex<(Overrides, Overrides)>,
    pub in_flight: AtomicU32,
    pub last_active_ms: AtomicI64,
}

/// A request that has started: its first event is here, so it will most likely succeed.
pub(crate) struct Started {
    pub model: String,
    pub events: ManagedStream,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub guard: DropGuard,
}

impl App {
    pub async fn open(config: ServerConfig, auth: Auth, address: SocketAddr) -> Result<Arc<Self>> {
        let saved = Overrides::load(&config.home.join("settings.json"))?;
        let library = ModelLibrary::open(&config.models_dir)?;
        let ledger = Arc::new(ActivityLedger::open(&config.home.join("activity.db"))?);
        let _ = ledger.delete_before(now_ms() - KEEP_ACTIVITY_MS);

        let hardware = runner_hardware::detect(&config.models_dir);
        let settings = saved.clone().with(config.overrides.clone()).resolve(&hardware, &config.hub.hub_url);
        let cache = CacheConfig {
            dir: config.home.join("cache/kv"),
            ram_budget_bytes: settings.ram_cache_bytes,
            ssd_budget_bytes: settings.ssd_cache_bytes,
        };
        // Everything also works without a cache, only slower.
        let cache = PrefixCache::open(cache).map(Arc::new);
        let cache = cache.inspect_err(|error| tracing::warn!(%error, "prompts are not cached")).ok();

        let ggml = GgmlConfig { cache: cache.clone(), ..config.ggml.clone() };
        let mlx = MlxConfig { cache: cache.clone(), ..config.mlx.clone() };
        let rack = Arc::new(RackEngine::new(rack_config(&config, &settings, cache.clone())));
        let gpus = hardware.gpus.iter().filter(|gpu| gpu.backend == GpuBackend::Cuda).count();
        let gpu_memory: u64 = hardware.gpus.iter().map(|gpu| gpu.memory_total_bytes).sum();
        let memory = if gpu_memory > 0 && !hardware.memory.unified {
            // Keep resident models inside VRAM so idle ones are evicted before a new load spills
            // onto host RAM. A single model larger than VRAM still loads once idle ones are gone.
            gpu_memory / 10 * 9
        } else if gpu_memory > 0 {
            gpu_memory
        } else {
            hardware.memory.total_bytes / 4 * 3
        };
        let manager = ManagerConfig {
            choice: settings.engine,
            prefer_rack: gpus > 1,
            keep_alive: settings.keep_alive_seconds.map(Duration::from_secs),
            memory_limit: Some(memory),
            activity: Some(ledger.clone()),
            ..ManagerConfig::default()
        };
        let engines: Vec<Arc<dyn InferenceEngine>> =
            vec![Arc::new(MlxEngine::new(mlx)), Arc::new(GgmlEngine::new(ggml)), rack.clone()];
        let manager = EngineManager::with_engines(manager, engines);
        let node = Arc::new(Node::new(manager, rack, library.clone(), ledger.clone()));
        node.refresh_worker().await;

        let hub = HubClient::new(config.hub.clone())?;
        hub.set_hub_url(&settings.hub_url).await?;
        let cluster = ClusterConfig {
            listen: config.cluster.listen,
            discovery: config.cluster.discovery,
            worker_port: config.cluster.worker_port,
            activity: Some(ledger),
            ..ClusterConfig::new(config.home.join("cluster"), config.cluster.name.clone(), config.program.clone())
        };
        let cluster = Cluster::open(cluster, node.clone()).await?;
        Ok(Arc::new(Self {
            puller: Arc::new(ModelPuller::new(hub, library, DownloadOptions::default())),
            settings: Mutex::new((saved, config.overrides.clone())),
            ready: AtomicBool::new(config.preload.is_empty()),
            config,
            auth,
            node,
            cache,
            cluster,
            cloud: OnceLock::new(),
            address,
            started: Instant::now(),
            started_at_ms: now_ms(),
            stop: CancellationToken::new(),
            bench: tokio::sync::Mutex::default(),
            in_flight: AtomicU32::new(0),
            last_active_ms: AtomicI64::new(now_ms()),
        }))
    }

    /// Connects to the cloud. That needs a server which already accepts requests.
    pub fn open_cloud(&self) -> Result<()> {
        let config = CloudConfig {
            file: self.config.home.join("cloud.json"),
            local: format!("http://{}", self.local_address()),
            token: self.auth.token().to_owned(),
            name: self.config.cluster.name.clone(),
            version: env!("CARGO_PKG_VERSION").into(),
        };
        let _ = self.cloud.set(CloudTunnel::open(config)?);
        Ok(())
    }

    pub fn cloud(&self) -> Result<&Arc<CloudTunnel>, Problem> {
        self.cloud.get().ok_or_else(|| Problem::bad("the cloud connection is not ready yet"))
    }

    /// Where programs on this computer reach the server.
    pub fn local_address(&self) -> SocketAddr {
        let mut address = self.address;
        if address.ip().is_unspecified() {
            address.set_ip(if address.is_ipv4() {
                [127, 0, 0, 1].into()
            } else {
                std::net::Ipv6Addr::LOCALHOST.into()
            });
        }
        address
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache.as_ref().map(|cache| cache.stats()).unwrap_or_default()
    }

    // ------------------------------------------------------------ settings

    pub fn settings(&self) -> Settings {
        let settings = self.settings.lock().unwrap_or_else(PoisonError::into_inner).clone();
        settings.0.with(settings.1).resolve(&self.node.hardware.profile(), &self.config.hub.hub_url)
    }

    /// Applies new settings at once and keeps them. They also win over the flags that the
    /// runner was started with, until it starts again.
    pub async fn change_settings(&self, change: Overrides) -> Result<Settings, Problem> {
        change.check()?;
        let before = self.settings();
        let mut rack = None;
        if change.worker_url.is_some() {
            let after = Overrides::default().with(change.clone()).resolve(&self.node.hardware.profile(), "");
            let config = rack_config(&self.config, &after, self.cache.clone());
            let new = Arc::new(RackEngine::new(config));
            if after.worker_url.is_some() {
                // Refuses addresses that lead to other computers, and those where nothing answers.
                new.worker_models().await?;
            }
            rack = Some(new);
        }
        // The last thing that can be refused, so that a mistake changes nothing.
        if let Some(url) = change.hub_url.as_deref() {
            self.puller.hub().set_hub_url(url).await?;
        }
        if let Some(rack) = rack {
            self.node.manager.replace_engine(rack.clone());
            *self.node.rack.write().unwrap_or_else(PoisonError::into_inner) = rack;
            self.node.refresh_worker().await;
        }
        {
            let mut settings = self.settings.lock().unwrap_or_else(PoisonError::into_inner);
            settings.0 = settings.0.clone().with(change.clone());
            settings.1 = settings.1.clone().with(change);
            settings.0.save(&self.config.home.join("settings.json"))?;
        }
        let after = self.settings();
        if after.engine != before.engine {
            self.node.manager.set_choice(after.engine);
        }
        self.node.manager.set_keep_alive(after.keep_alive_seconds.map(Duration::from_secs));
        if let Some(cache) = self.cache.clone() {
            let work = move || cache.set_budgets(after.ram_cache_bytes, after.ssd_cache_bytes);
            // This may write or delete many files.
            let _ = tokio::task::spawn_blocking(work).await;
        }
        Ok(self.settings())
    }

    // ------------------------------------------------------------ models

    /// The full name of a model that this computer or a peer has.
    pub fn resolve(&self, model: &str) -> Result<String, Problem> {
        if model.is_empty() {
            return Err(Problem::bad("the request does not name a model"));
        }
        if let Some(name) = self.node.local_name(model) {
            return Ok(name);
        }
        let remote: Vec<String> = self.cluster.remote_models().into_iter().map(|(model, _)| model.id).collect();
        find_name(model, &remote).ok_or_else(|| Problem::unknown_model(model))
    }

    /// How to pull a model that comes in several formats.
    pub fn pull_options(&self, format: Option<ModelFormat>) -> PullOptions {
        let engines = self.node.manager.engines();
        let mlx = engines.iter().any(|engine| engine.kind == EngineKind::Mlx && engine.available);
        let choice = self.node.manager.choice().fixed();
        PullOptions { format, prefer_mlx: mlx && choice.is_none_or(|kind| kind == EngineKind::Mlx) }
    }

    /// Starts a request, here or on another computer, and waits for its first event.
    pub async fn generate(&self, model: &str, request: GenerateRequest, keep: KeepLoaded) -> Result<Started, Problem> {
        let model = self.resolve(model)?;
        let cancel = CancellationToken::new();
        let guard = cancel.clone().drop_guard();
        let mut events = self.cluster.generate(&model, request, cancel, keep).await?;
        match events.next().await {
            Some(Ok(runner_engine::EngineEvent::Started { prompt_tokens, cached_tokens })) => {
                Ok(Started { model, events, prompt_tokens, cached_tokens, guard })
            }
            Some(Err(error)) => Err(error.into()),
            _ => Err(runner_engine::EngineError::Runtime("the engine did not begin".into()).into()),
        }
    }

    pub async fn embed(&self, model: &str, request: EmbedRequest) -> Result<(String, Embeddings), Problem> {
        let model = self.resolve(model)?;
        let vectors = self.cluster.embed(&model, request, KeepLoaded::Unchanged).await?;
        Ok((model, vectors))
    }

    /// Marks the server as busy for as long as the result exists.
    pub fn busy(self: &Arc<Self>) -> Busy {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        self.last_active_ms.store(now_ms(), Ordering::Relaxed);
        Busy(self.clone())
    }

    /// Ends everything in an order that loses nothing.
    pub async fn shut_down(&self) {
        if let Some(cloud) = self.cloud.get() {
            cloud.shut_down();
        }
        self.node.manager.shut_down().await;
        self.cluster.shut_down().await;
        if let Some(cache) = self.cache.clone() {
            let _ = tokio::task::spawn_blocking(move || cache.flush()).await;
        }
    }
}

pub(crate) struct Busy(Arc<App>);

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.last_active_ms.store(now_ms(), Ordering::Relaxed);
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A stream that keeps something alive until it ends.
pub(crate) struct Holding<S, T> {
    pub stream: S,
    pub _held: T,
}

impl<S: Stream + Unpin, T: Unpin> Stream for Holding<S, T> {
    type Item = S::Item;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<S::Item>> {
        self.stream.poll_next_unpin(context)
    }
}

fn rack_config(config: &ServerConfig, settings: &Settings, cache: Option<Arc<PrefixCache>>) -> RackConfig {
    let worker = match (&settings.worker_url, &config.worker.launch) {
        (Some(url), _) => Some(WorkerSource::Attach { url: url.clone(), key: config.worker.key.clone() }),
        (None, Some(launch)) => Some(WorkerSource::Launch(launch.clone())),
        (None, None) => None,
    };
    RackConfig {
        native: GgmlConfig { cache, ..config.rack.clone() },
        worker: worker.map(|source| WorkerConfig { kind: config.worker.kind, source }),
    }
}

/// Removes the file that tells other programs where the server is.
pub(crate) struct Announcement(pub PathBuf);

impl Drop for Announcement {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl From<ServerError> for Problem {
    fn from(error: ServerError) -> Self {
        Self::new(axum::http::StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
    }
}
