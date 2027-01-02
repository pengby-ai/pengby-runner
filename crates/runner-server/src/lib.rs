//! The HTTP server of the runner: APIs for programs, and a dashboard for people.
//!
//! It listens on this computer only unless told otherwise, and every request needs the token
//! from `<home>/token`. Prompts and answers are never written to disk or to the log.

mod answer;
mod anthropic;
mod app;
mod auth;
mod bench;
mod error;
mod manage;
mod metrics;
mod node;
mod ollama;
mod openai;
mod responses;
mod settings;
mod slots;
mod ui;

pub use auth::load_token;
pub use settings::Overrides;

use app::{Announcement, App};
use auth::Auth;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::StatusCode;
use axum::middleware::{Next, from_fn, from_fn_with_state};
use axum::response::{Redirect, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use error::Problem;
use runner_cluster::{ChildProgram, Cluster, ClusterError};
use runner_engine::{GgmlConfig, LaunchConfig, MlxConfig, RackConfig, RunOptions, WorkerKind};
use runner_store::StoreError;
use runner_store::hub::HubConfig;
use serde::{Deserialize, Serialize};
use std::fs::TryLockError;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

pub const DEFAULT_PORT: u16 = 11440;
/// Requests can contain images.
const MAX_BODY: usize = 64 << 20;
/// How long requests may take to end when the server stops.
const GRACE: Duration = Duration::from_secs(10);

#[derive(Debug, thiserror::Error)]
pub enum ServerError {
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("could not listen at {address}: {source}")]
    Listen { address: SocketAddr, source: std::io::Error },
    #[error("a runner is already using {home}{}", at.as_ref().map(|url| format!("; it is at {url}")).unwrap_or_default())]
    AlreadyRunning { home: PathBuf, at: Option<String> },
    #[error("{path} cannot be locked: {source}; choose a home folder on a disk of this computer")]
    NoLock { path: PathBuf, source: std::io::Error },
    #[error("a server without a token can only listen on this computer, not at {0}")]
    OpenToAll(IpAddr),
    #[error("the model `{model}` could not be loaded at the start: {reason}")]
    Preload { model: String, reason: String },
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Cluster(#[from] ClusterError),
}

pub type Result<T, E = ServerError> = std::result::Result<T, E>;

/// How other computers see this one, once the cluster is turned on.
#[derive(Debug, Clone)]
pub struct ClusterOptions {
    pub name: String,
    pub listen: SocketAddr,
    pub discovery: bool,
    pub worker_port: u16,
}

/// A vLLM or SGLang server. Its address is one of the settings.
#[derive(Debug, Clone, Default)]
pub struct WorkerOptions {
    pub kind: WorkerKind,
    pub key: Option<String>,
    /// Starts a server for each model if there is no address.
    pub launch: Option<LaunchConfig>,
}

#[derive(Clone)]
pub struct ServerConfig {
    pub home: PathBuf,
    pub models_dir: PathBuf,
    pub listen: SocketAddr,
    pub require_token: bool,
    /// Names besides that of the computer under which browsers may open the dashboard.
    pub names: Vec<String>,
    pub hub: HubConfig,
    /// Settings for this run. They win over those in the file.
    pub overrides: Overrides,
    pub worker: WorkerOptions,
    pub ggml: GgmlConfig,
    pub mlx: MlxConfig,
    /// For GGUF files that the rack engine runs itself.
    pub rack: GgmlConfig,
    pub cluster: ClusterOptions,
    /// How to start the processes for models that span several computers.
    pub program: ChildProgram,
    /// Ends the server when nobody has used it for this long. Zero never does.
    pub idle_exit: Option<Duration>,
    /// Models to load at the start. The server is not ready before, and ends if one fails.
    pub preload: Vec<String>,
}

/// The name of this computer, without its domain.
pub fn computer_name() -> String {
    #[cfg(unix)]
    let name = rustix::system::uname().nodename().to_string_lossy().into_owned();
    #[cfg(not(unix))]
    let name = std::env::var("COMPUTERNAME").unwrap_or_default();
    let short = name.split('.').next().unwrap_or_default().trim();
    if short.is_empty() { "computer".to_owned() } else { short.to_owned() }
}

impl ServerConfig {
    pub fn new(home: PathBuf, program: ChildProgram) -> Self {
        Self {
            models_dir: home.join("models"),
            home,
            listen: SocketAddr::from((Ipv4Addr::LOCALHOST, DEFAULT_PORT)),
            require_token: true,
            names: Vec::new(),
            hub: HubConfig::from_env(),
            overrides: Overrides::default(),
            worker: WorkerOptions::default(),
            ggml: GgmlConfig::default(),
            mlx: MlxConfig::default(),
            rack: RackConfig::default().native,
            cluster: ClusterOptions {
                name: computer_name(),
                listen: SocketAddr::from((Ipv4Addr::UNSPECIFIED, runner_cluster::DEFAULT_CLUSTER_PORT)),
                discovery: true,
                worker_port: runner_cluster::DEFAULT_WORKER_PORT,
            },
            program,
            idle_exit: None,
            preload: Vec::new(),
        }
    }
}

/// Tells other programs of the same user where the server is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunningServer {
    pub pid: u32,
    pub url: String,
    pub version: String,
    pub started_at_ms: i64,
}

impl RunningServer {
    fn path(home: &Path) -> PathBuf {
        home.join("runner.json")
    }

    /// What the last server has written. It may have ended without removing it.
    fn read(home: &Path) -> Option<Self> {
        serde_json::from_slice(&std::fs::read(Self::path(home)).ok()?).ok()
    }

    /// The server that uses this home folder now. After a crash, some other program could have
    /// its address, and must not be sent the token. So this looks at the lock too.
    pub fn find(home: &Path) -> Option<Self> {
        is_in_use(home).then(|| Self::read(home)).flatten()
    }
}

/// Whether a server uses this home folder, even if it does not answer yet, or no longer.
pub fn is_in_use(home: &Path) -> bool {
    let Ok(file) = std::fs::File::open(home.join("runner.lock")) else { return false };
    matches!(file.try_lock_shared(), Err(TryLockError::WouldBlock))
}

pub struct Server {
    address: SocketAddr,
    cluster: Arc<Cluster>,
    stop: CancellationToken,
    task: JoinHandle<Result<()>>,
}

/// Makes sure that only one server uses a home folder. The system releases the lock when the
/// process ends, however it ends.
fn lock(home: &Path) -> Result<std::fs::File> {
    let path = home.join("runner.lock");
    let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&path)?;
    // Whoever looks for a running server holds the lock for a moment.
    for attempt in 0.. {
        match file.try_lock() {
            Ok(()) => break,
            Err(TryLockError::Error(source)) => return Err(ServerError::NoLock { path, source }),
            Err(TryLockError::WouldBlock) if attempt == 5 => {
                let at = RunningServer::read(home).map(|running| running.url);
                return Err(ServerError::AlreadyRunning { home: home.to_path_buf(), at });
            }
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(20)),
        }
    }
    // A server that crashed has left its address behind. From here on the folder is in use, so
    // others would believe it, and another program may have that address now.
    match std::fs::remove_file(RunningServer::path(home)) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.into()),
        _ => Ok(file),
    }
}

fn private_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

impl Server {
    /// Starts to listen. When this returns, requests are answered. Models that are to be loaded at
    /// the start may still take a while.
    pub async fn start(config: ServerConfig) -> Result<Self> {
        if !config.require_token && !config.listen.ip().is_loopback() {
            return Err(ServerError::OpenToAll(config.listen.ip()));
        }
        private_dir(&config.home)?;
        let lock = lock(&config.home)?;
        let token = load_token(&config.home.join("token"))?;
        let listen_failed = |source| ServerError::Listen { address: config.listen, source };
        let listener = TcpListener::bind(config.listen).await.map_err(listen_failed)?;
        let address = listener.local_addr().map_err(listen_failed)?;
        let computer = computer_name();
        let mut names = vec![computer.clone(), format!("{computer}.local")];
        names.extend(config.names.iter().cloned());
        let auth = Auth::new(token, config.require_token, names);
        let app = App::open(config, auth, address).await?;
        let stop = app.stop.clone();

        let running = RunningServer {
            pid: std::process::id(),
            url: format!("http://{}", app.local_address()),
            version: env!("CARGO_PKG_VERSION").into(),
            started_at_ms: app.started_at_ms,
        };
        let path = RunningServer::path(&app.config.home);
        std::fs::write(&path, serde_json::to_vec_pretty(&running).expect("this is plain data"))?;
        let announcement = Announcement(path);

        // Before anything runs in the background, because an error here ends the start.
        app.open_cloud()?;
        let service = router(app.clone());
        let stopping = stop.clone();
        let serving = tokio::spawn(async move {
            let served = axum::serve(listener, service).with_graceful_shutdown(stopping.cancelled_owned()).await;
            if let Err(error) = served {
                tracing::error!(%error, "the server has failed");
            }
        });
        if let Some(idle) = app.config.idle_exit.filter(|idle| !idle.is_zero()) {
            tokio::spawn(exit_when_idle(app.clone(), idle));
        }
        let loading = (!app.config.preload.is_empty()).then(|| tokio::spawn(preload(app.clone())));
        let cluster = app.cluster.clone();
        let (stopping, abort) = (stop.clone(), serving.abort_handle());
        let task = tokio::spawn(async move {
            let mut serving = serving;
            // Without connections both can be true at once, and a finished task must not be awaited again.
            let served = tokio::select! {
                () = stopping.cancelled() => false,
                _ = &mut serving => true,
            };
            stopping.cancel();
            // Unloading ends all answers, so the connections can close.
            app.shut_down().await;
            if !served && tokio::time::timeout(GRACE, serving).await.is_err() {
                abort.abort();
            }
            drop(announcement);
            drop(lock);
            match loading {
                Some(loading) => finished(loading).await,
                None => Ok(()),
            }
        });
        Ok(Self { address, cluster, stop, task })
    }

    pub fn address(&self) -> SocketAddr {
        self.address
    }

    /// Where other computers of the cluster connect to, if it is on.
    pub fn cluster_address(&self) -> Option<SocketAddr> {
        self.cluster.address()
    }

    /// Stops the server once it is triggered.
    pub fn stopper(&self) -> CancellationToken {
        self.stop.clone()
    }

    /// Waits until the server has stopped and everything is saved. Fails if it has stopped because
    /// a model for the start could not be loaded.
    pub async fn wait(self) -> Result<()> {
        finished(self.task).await
    }

    pub async fn stop(self) {
        self.stop.cancel();
        let _ = self.wait().await;
    }
}

/// What a task came to. A panic in it goes on here, so that it never passes for success.
async fn finished(task: JoinHandle<Result<()>>) -> Result<()> {
    match task.await {
        Ok(result) => result,
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        // Only a runtime that shuts down cancels it.
        Err(_) => Ok(()),
    }
}

/// Loads the models that the server starts with, one after the other.
async fn preload(app: Arc<App>) -> Result<()> {
    let _busy = app.busy();
    // However this ends early, a server that can never become ready must not stay.
    let stops = app.stop.clone().drop_guard();
    for model in &app.config.preload {
        let load = async {
            let name = app.node.local_name(model).ok_or_else(|| Problem::unknown_model(model))?;
            Ok::<_, Problem>(app.node.manager.preload(&app.node.spec(&name)?, RunOptions::default()).await?)
        };
        let loaded = tokio::select! {
            // Whoever stops the server now has not found a mistake.
            biased;
            () = app.stop.cancelled() => return Ok(()),
            loaded = load => loaded,
        };
        match loaded {
            Ok(took) => tracing::info!(model, seconds = took.as_secs_f64(), "a model for the start is loaded"),
            Err(Problem { message: reason, .. }) => {
                tracing::error!(model, reason, "a model for the start could not be loaded, so the runner stops");
                return Err(ServerError::Preload { model: model.clone(), reason });
            }
        }
    }
    stops.disarm();
    app.ready.store(true, Ordering::Release);
    Ok(())
}

async fn exit_when_idle(app: Arc<App>, idle: Duration) {
    loop {
        tokio::time::sleep(Duration::from_secs(1).min(idle)).await;
        if app.stop.is_cancelled() {
            return;
        }
        let working = app.in_flight.load(Ordering::Relaxed) > 0
            || app.node.manager.load() != (0, 0)
            || app.puller.list().iter().any(|download| !download.state.is_final())
            // Others may need this computer at any time.
            || app.cluster.address().is_some()
            || app.cloud.get().is_some_and(|cloud| cloud.status().endpoint_id.is_some());
        if working {
            app.last_active_ms.store(node::now_ms(), Ordering::Relaxed);
        }
        let quiet = node::now_ms() - app.last_active_ms.load(Ordering::Relaxed);
        if quiet >= idle.as_millis() as i64 {
            tracing::info!("nobody has used the runner for a while, so it stops");
            app.stop.cancel();
            return;
        }
    }
}

async fn note_use(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    // Some requests take a while, such as an import. The server must not stop meanwhile.
    let _busy = app.busy();
    next.run(request).await
}

async fn healthy() -> Json<serde_json::Value> {
    Json(serde_json::json!({"status": "ok"}))
}

/// Unlike [`healthy`], this also asks whether the models for the start are loaded.
async fn ready(State(app): State<Arc<App>>) -> (StatusCode, Json<serde_json::Value>) {
    if app.ready.load(Ordering::Acquire) {
        (StatusCode::OK, healthy().await)
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, Json(serde_json::json!({"status": "loading"})))
    }
}

async fn unknown_route(request: Request) -> Response {
    let message = format!("there is no route {} {}", request.method(), request.uri().path());
    Problem::new(StatusCode::NOT_FOUND, message).for_path(request.uri().path())
}

async fn wrong_method(request: Request) -> Response {
    let message = format!("{} does not accept {}", request.uri().path(), request.method());
    Problem::new(StatusCode::METHOD_NOT_ALLOWED, message).for_path(request.uri().path())
}

fn router(app: Arc<App>) -> Router {
    let programs = Router::new()
        .route("/v1/models", get(openai::models))
        .route("/v1/chat/completions", post(openai::chat))
        .route("/v1/completions", post(openai::completions))
        .route("/v1/embeddings", post(openai::embeddings))
        .route("/v1/responses", post(responses::responses))
        .route("/v1/messages", post(anthropic::messages))
        .route("/api/version", get(ollama::version))
        .route("/api/tags", get(ollama::tags))
        .route("/api/show", post(ollama::show))
        .route("/api/ps", get(ollama::ps))
        .route("/api/pull", post(ollama::pull))
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate));
    let management = Router::new()
        .route("/status", get(manage::status))
        .route("/hardware", get(manage::hardware))
        .route("/catalog", get(manage::catalog))
        .route("/models", get(manage::models))
        .route("/models/pull", post(manage::pull))
        .route("/models/import", post(manage::import_model))
        .route("/models/{id}", delete(manage::delete_model))
        .route("/models/{id}/unload", post(manage::unload))
        .route("/downloads", get(manage::downloads))
        .route("/downloads/{id}", delete(manage::cancel_download))
        .route("/engines", get(manage::engines).post(manage::choose_engine))
        .route("/activity", get(manage::activity).delete(manage::clear_activity))
        .route("/cache", get(manage::cache).delete(manage::clear_cache))
        .route("/settings", get(manage::settings).post(manage::change_settings))
        .route("/bench", post(bench::bench))
        .route("/token", get(manage::token))
        .route("/ui/ticket", post(manage::ticket))
        .route("/shutdown", post(manage::shut_down))
        .route("/cluster/state", get(manage::cluster_state))
        .route("/cluster/enable", post(manage::cluster_enable))
        .route("/cluster/disable", post(manage::cluster_disable))
        .route("/cluster/discover", get(manage::cluster_discover))
        .route("/cluster/pair", post(manage::cluster_pair))
        .route("/cluster/unpair", post(manage::cluster_unpair))
        .route("/cluster/placement", post(manage::cluster_placement))
        .route("/cluster/send", post(manage::cluster_send))
        .route("/cloud/status", get(manage::cloud_status))
        .route("/cloud/join", post(manage::cloud_join))
        .route("/cloud/leave", post(manage::cloud_leave))
        .route("/cloud/pause", post(manage::cloud_pause))
        .route("/cloud/resume", post(manage::cloud_resume));
    let guarded = programs
        .nest("/api/v1", management)
        .route("/metrics", get(metrics::metrics))
        .route("/props", get(slots::props))
        .route("/slots", get(slots::slots))
        .method_not_allowed_fallback(wrong_method)
        .layer(from_fn_with_state(app.clone(), note_use))
        .layer(from_fn_with_state(app.clone(), auth::guard));
    let dashboard = Router::new()
        .route("/", get(|| async { Redirect::to("/ui") }))
        .route("/ui", get(ui::page))
        .route("/ui/", get(|| async { Redirect::to("/ui") }))
        .route("/ui/app.css", get(ui::style))
        .route("/ui/app.js", get(ui::script))
        .route("/ui/icon.svg", get(ui::icon))
        .route("/ui/session", get(ui::redeem).post(ui::login))
        .layer(from_fn_with_state(app.clone(), ui::own_name_only));
    Router::new()
        .merge(guarded)
        .merge(dashboard)
        .route("/healthz", get(healthy))
        .route("/health", get(ready))
        .fallback(unknown_route)
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(from_fn(auth::secure))
        .with_state(app)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_home_folder_has_one_server_at_a_time() {
        let home = tempfile::tempdir().unwrap();
        assert!(!is_in_use(home.path()), "nothing has ever run here");
        let held = lock(home.path()).unwrap();
        assert!(is_in_use(home.path()));
        assert!(matches!(lock(home.path()), Err(ServerError::AlreadyRunning { at: None, .. })));
        drop(held);
        assert!(!is_in_use(home.path()));
        // Two who only look do not get in each other's way.
        let looking = std::fs::File::open(home.path().join("runner.lock")).unwrap();
        looking.try_lock_shared().unwrap();
        assert!(!is_in_use(home.path()));
        drop(looking);
        lock(home.path()).unwrap();
    }

    #[test]
    fn the_address_of_a_crashed_server_is_forgotten() {
        let home = tempfile::tempdir().unwrap();
        let crashed = RunningServer { pid: 1, url: "http://127.0.0.1:1".into(), version: "0".into(), started_at_ms: 0 };
        std::fs::write(RunningServer::path(home.path()), serde_json::to_vec(&crashed).unwrap()).unwrap();
        assert_eq!(RunningServer::find(home.path()), None, "nobody holds the lock");
        // The next server is about to start, and has no address yet.
        let _held = lock(home.path()).unwrap();
        assert_eq!(RunningServer::find(home.path()), None);
    }
}
