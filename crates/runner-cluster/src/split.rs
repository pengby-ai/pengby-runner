//! Runs one model on several computers.
//!
//! The computer that got the request leads. It has the weights and reads them, and every
//! computer keeps a part of them in its memory. A peer takes part through a worker, which is a
//! process of its own that computes what it is told. ggml's protocol for that has no protection
//! of its own, so the worker only listens on its own computer, and what it is told arrives
//! through a TLS connection between the two runners:
//!
//! ```text
//! engine process -> local port -> this runner ==TLS==> peer's runner -> local port -> worker
//! ```
//!
//! Each model has its own worker on every peer. A worker lives as long as the connection that
//! asked for it, so nothing stays behind when the leading computer goes away.

use crate::identity::Identity;
use crate::node::Link;
use crate::wire::{WorkerHello, WorkerReady};
use crate::{ClusterError, Result, tls};
use async_trait::async_trait;
use runner_engine::{
    EmbedRequest, Embeddings, EngineError, EventStream, GenerateRequest, GgmlConfig, InferenceEngine, IsolatedEngine,
    ModelSession, ModelSpec, SessionInfo, SplitMode,
};
use runner_protocol::manage::{EngineKind, EngineStatus, SplitKind};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::{Child, ChildStdin};
use tokio_util::sync::{CancellationToken, DropGuard};

/// A new worker compiles its GPU programs first, which can take a while.
const START_TIMEOUT: Duration = Duration::from_secs(180);
const MAX_LINE: usize = 1024;

/// How this runner starts processes of its own.
#[derive(Debug, Clone)]
pub struct ChildProgram {
    pub program: PathBuf,
    /// Shares the devices of this computer at the address that follows these arguments, until
    /// its standard input ends. That also happens if this process is killed.
    pub worker_args: Vec<String>,
    /// Runs a model that it is told on its standard input.
    pub engine_args: Vec<String>,
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

async fn send_line(stream: &mut (impl AsyncWrite + Unpin), message: &impl Serialize) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(message)?;
    line.push(b'\n');
    stream.write_all(&line).await?;
    stream.flush().await
}

/// Reads up to the end of the line and not a byte more, since other data follows.
async fn receive_line<T: DeserializeOwned>(stream: &mut (impl AsyncRead + Unpin)) -> std::io::Result<T> {
    let mut line = Vec::new();
    loop {
        match stream.read_u8().await? {
            b'\n' => return Ok(serde_json::from_slice(&line)?),
            _ if line.len() >= MAX_LINE => return Err(std::io::Error::other("the line is too long")),
            byte => line.push(byte),
        }
    }
}

// ---------------------------------------------------------------- the peer's side

/// The workers that compute for other computers.
pub(crate) struct WorkerPool {
    program: ChildProgram,
    /// Used if it is free. Several workers at once need more than one.
    port: u16,
    ports: Mutex<HashMap<(String, String), u16>>,
}

impl WorkerPool {
    pub fn new(program: ChildProgram, port: u16) -> Self {
        Self { program, port, ports: Mutex::default() }
    }

    /// Serves one connection of the peer with this certificate. The first one of a session
    /// starts the worker and ends it, and the others carry the data.
    pub async fn serve(&self, mut stream: impl AsyncRead + AsyncWrite + Unpin, peer: &str) -> std::io::Result<()> {
        let hello: WorkerHello = tokio::time::timeout(Duration::from_secs(10), receive_line(&mut stream)).await??;
        // A session belongs to the peer that began it.
        let key = (peer.to_owned(), hello.session);
        let port = locked(&self.ports).get(&key).copied();
        if let Some(port) = port {
            let mut worker = TcpStream::connect(("127.0.0.1", port)).await?;
            let _ = worker.set_nodelay(true);
            send_line(&mut stream, &WorkerReady { error: None }).await?;
            tokio::io::copy_bidirectional(&mut stream, &mut worker).await?;
            return Ok(());
        }
        let started = tokio::select! {
            started = self.start() => started,
            _ = stream.read_u8() => return Ok(()),
        };
        let ((mut worker, _input), port) = match started {
            Ok(started) => started,
            Err(error) => return send_line(&mut stream, &WorkerReady { error: Some(error.to_string()) }).await,
        };
        locked(&self.ports).insert(key.clone(), port);
        let _registered = Registered { ports: &self.ports, key };
        tracing::info!(port, "a worker shares this computer's devices with a peer");
        send_line(&mut stream, &WorkerReady { error: None }).await?;
        tokio::select! {
            // Nothing is sent here any more. The connection ends with the model.
            _ = stream.read_u8() => {}
            status = worker.wait() => tracing::warn!(?status, "a worker ended by itself"),
        }
        let _ = worker.kill().await;
        Ok(())
    }

    async fn start(&self) -> std::io::Result<((Child, Option<ChildStdin>), u16)> {
        let port = {
            let preferred = TcpListener::bind(("127.0.0.1", self.port)).await;
            let free = match preferred {
                Ok(listener) => listener,
                Err(_) => TcpListener::bind(("127.0.0.1", 0)).await?,
            };
            free.local_addr()?.port()
        };
        let mut command = tokio::process::Command::new(&self.program.program);
        command.args(&self.program.worker_args).arg(format!("127.0.0.1:{port}"));
        command.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).kill_on_drop(true);
        runner_hardware::hide_window(command.as_std_mut());
        let mut worker = command.spawn()?;
        let last_line = Arc::new(Mutex::new(String::new()));
        if let Some(errors) = worker.stderr.take() {
            let last_line = last_line.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(errors).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(target: "worker", "{line}");
                    *locked(&last_line) = line;
                }
            });
        }
        let ready = async {
            loop {
                if let Some(status) = worker.try_wait()? {
                    return Err(std::io::Error::other(format!(
                        "the worker ended with {status}: {}",
                        locked(&last_line)
                    )));
                }
                if TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        };
        tokio::time::timeout(START_TIMEOUT, ready).await??;
        // Waiting for the process would otherwise close it.
        let input = worker.stdin.take();
        Ok(((worker, input), port))
    }
}

struct Registered<'a> {
    ports: &'a Mutex<HashMap<(String, String), u16>>,
    key: (String, String),
}

impl Drop for Registered<'_> {
    fn drop(&mut self) {
        locked(self.ports).remove(&self.key);
    }
}

// ---------------------------------------------------------------- the leading side

/// Runs models on this computer and on all `peers` together.
pub(crate) struct SplitEngine {
    pub identity: Identity,
    pub program: ChildProgram,
    pub kind: SplitKind,
    pub peers: Vec<Arc<Link>>,
    /// The part of the model that this computer takes, from 0 to 1.
    pub local_share: f64,
}

/// Knows which peer was lost first. That is the reason for whatever goes wrong after it.
#[derive(Default)]
pub(crate) struct Losses(Mutex<Option<EngineError>>);

impl Losses {
    pub fn note(&self, peer: &str, reason: &str) {
        let lost = || EngineError::PeerLost { peer: peer.to_owned(), reason: reason.to_owned() };
        locked(&self.0).get_or_insert_with(lost);
    }

    pub fn first(&self) -> Option<EngineError> {
        locked(&self.0).clone()
    }
}

/// One peer's part in a running model.
struct Tunnel {
    link: Arc<Link>,
    identity: Identity,
    session: String,
    losses: Arc<Losses>,
    /// The model was unloaded.
    done: CancellationToken,
    /// The peer is gone.
    broken: CancellationToken,
}

impl Tunnel {
    async fn open(&self) -> Result<tokio_rustls::client::TlsStream<TcpStream>> {
        let name = self.link.name();
        let address = self
            .link
            .address()
            .ok_or_else(|| ClusterError::Connect { address: name.clone(), reason: "it is offline".into() })?;
        let config = tls::client_config(&self.identity, tls::only(&self.link.fingerprint), tls::WORKER)?;
        let mut stream = tls::connect(&address, config).await?;
        let failed = |reason: String| ClusterError::Peer { peer: name.clone(), reason };
        send_line(&mut stream, &WorkerHello { session: self.session.clone() })
            .await
            .map_err(|e| failed(e.to_string()))?;
        let ready = tokio::time::timeout(START_TIMEOUT, receive_line::<WorkerReady>(&mut stream)).await;
        let ready =
            ready.map_err(|_| failed("its worker did not start in time".into()))?.map_err(|e| failed(e.to_string()))?;
        match ready.error {
            Some(reason) => Err(failed(reason)),
            None => Ok(stream),
        }
    }

    /// Starts the peer's worker, and returns the local address that leads to it.
    async fn start(self) -> Result<String> {
        let mut lease = self.open().await?;
        let invalid = |e: std::io::Error| ClusterError::Invalid(e.to_string());
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.map_err(invalid)?;
        let address = listener.local_addr().map_err(invalid)?.to_string();
        let shared = Arc::new(self);
        let watched = shared.clone();
        let gone = shared.link.gone();
        tokio::spawn(async move {
            let reason = tokio::select! {
                () = watched.done.cancelled() => {
                    let _ = lease.shutdown().await;
                    return;
                }
                () = gone.cancelled() => "it does not answer any more",
                _ = lease.read_u8() => "its worker has ended",
            };
            watched.lose(reason);
        });
        tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    accepted = listener.accept() => accepted,
                    () = shared.done.cancelled() => return,
                    () = shared.broken.cancelled() => return,
                };
                let Ok((local, _)) = accepted else { return };
                let tunnel = shared.clone();
                tokio::spawn(async move { tunnel.carry(local).await });
            }
        });
        Ok(address)
    }

    fn lose(&self, reason: &str) {
        self.losses.note(&self.link.name(), reason);
        self.broken.cancel();
    }

    /// Joins a connection of the engine with one to the worker.
    async fn carry(&self, mut local: TcpStream) {
        let _ = local.set_nodelay(true);
        let mut remote = match self.open().await {
            Ok(remote) => remote,
            Err(error) => return self.lose(&error.to_string()),
        };
        let (mut local_read, mut local_write) = local.split();
        let (mut remote_read, mut remote_write) = tokio::io::split(&mut remote);
        // The engine ends a connection when it is done. If the peer is first, it was lost.
        tokio::select! {
            _ = tokio::io::copy(&mut local_read, &mut remote_write) => {}
            _ = tokio::io::copy(&mut remote_read, &mut local_write) => {
                if !self.done.is_cancelled() {
                    self.lose("its connection broke");
                }
            }
            () = self.broken.cancelled() => {}
        }
        let _ = remote.shutdown().await;
    }
}

#[async_trait]
impl InferenceEngine for SplitEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Ggml
    }

    fn status(&self) -> EngineStatus {
        let names: Vec<String> = self.peers.iter().map(|peer| peer.name()).collect();
        EngineStatus {
            kind: EngineKind::Ggml,
            available: true,
            detail: format!("llama.cpp together with {}", names.join(", ")),
            version: None,
            devices: names,
        }
    }

    fn check(&self, model: &ModelSpec) -> Result<(), EngineError> {
        runner_engine::GgmlEngine::new(GgmlConfig::default()).check(model)
    }

    async fn memory_needed(&self, model: &ModelSpec) -> u64 {
        let weights = model.weight_bytes() as f64;
        (weights * 1.2 * self.local_share) as u64
    }

    async fn load(&self, model: &ModelSpec) -> Result<Arc<dyn ModelSession>, EngineError> {
        self.check(model)?;
        let done = CancellationToken::new();
        let guard = done.clone().drop_guard();
        let losses = Arc::new(Losses::default());
        let session = uuid::Uuid::new_v4().to_string();
        let starts = self.peers.iter().map(|link| {
            let tunnel = Tunnel {
                link: link.clone(),
                identity: self.identity.clone(),
                session: session.clone(),
                losses: losses.clone(),
                done: done.clone(),
                broken: CancellationToken::new(),
            };
            async move {
                let lost = |error: ClusterError| EngineError::PeerLost { peer: link.name(), reason: error.to_string() };
                tunnel.start().await.map_err(lost)
            }
        });
        let rpc_servers = futures_util::future::try_join_all(starts).await?;
        let split_mode = match self.kind {
            SplitKind::Pipeline => SplitMode::Layers,
            SplitKind::Tensor => SplitMode::Tensors,
        };
        let explain = losses.clone();
        let engine = IsolatedEngine {
            config: GgmlConfig { rpc_servers: rpc_servers.clone(), split_mode, ..GgmlConfig::default() },
            program: self.program.program.clone(),
            args: self.program.engine_args.clone(),
            explain: Some(Arc::new(move || explain.first())),
        };
        let inner = engine.load(model).await.map_err(|error| losses.first().unwrap_or(error))?;
        for (link, address) in self.peers.iter().zip(rpc_servers) {
            link.set_worker(Some(address));
        }
        let peers = self.peers.clone();
        Ok(Arc::new(SplitSession {
            inner,
            losses,
            peers,
            local_share: self.local_share,
            guard: Mutex::new(Some(guard)),
        }))
    }
}

struct SplitSession {
    inner: Arc<dyn ModelSession>,
    losses: Arc<Losses>,
    peers: Vec<Arc<Link>>,
    local_share: f64,
    /// Ends the workers.
    guard: Mutex<Option<DropGuard>>,
}

#[async_trait]
impl ModelSession for SplitSession {
    fn info(&self) -> SessionInfo {
        let info = self.inner.info();
        SessionInfo { memory_bytes: (info.memory_bytes as f64 * self.local_share) as u64, ..info }
    }

    async fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<EventStream, EngineError> {
        if let Some(error) = self.losses.first() {
            return Err(error);
        }
        self.inner.generate(request, cancel).await
    }

    async fn embed(&self, request: EmbedRequest) -> Result<Embeddings, EngineError> {
        self.inner.embed(request).await
    }

    fn is_usable(&self) -> bool {
        self.losses.first().is_none() && self.inner.is_usable()
    }

    async fn unload(&self) {
        self.inner.unload().await;
        locked(&self.guard).take();
        self.peers.iter().for_each(|link| link.set_worker(None));
    }
}

impl Drop for SplitSession {
    fn drop(&mut self) {
        self.peers.iter().for_each(|link| link.set_worker(None));
    }
}
