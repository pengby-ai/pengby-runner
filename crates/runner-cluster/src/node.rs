//! This computer as a member of a cluster.
//!
//! Every runner is connected to every other one that it trusts, and there is no leader. Each
//! asks the others twice a second how they are. A peer that does not answer three times is
//! offline, and whatever it was working on fails at once with its name.
//!
//! A request that arrives from a peer is always answered here and never passed on. So requests
//! cannot run in circles.

use crate::discovery::{Discovery, own_addresses, plausible, rank_of};
use crate::identity::{Identity, fingerprint_of, node_id_of};
use crate::pairing::{self, PairingDesk};
use crate::pipeline::{MlxSplitEngine, StageInfo, StagePool};
use crate::route::{self, Affinity, Candidate, PromptKey, Route};
use crate::split::{ChildProgram, SplitEngine, WorkerPool};
use crate::transfer::{self, Inbox};
use crate::trust::{TrustStore, TrustedPeer, is_address, same_name};
use crate::wire::{self, Embed, Generate, Introduction, Line, Offer, Refusal, State as PeerState};
use crate::{ClusterError, DEFAULT_CLUSTER_PORT, Result, now_ms, tls};
use async_trait::async_trait;
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Extension, Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{post, put};
use axum::{Json, Router};
use futures_util::{Stream, StreamExt};
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use runner_engine::{
    ActivitySink, EmbedRequest, Embeddings, EngineError, EngineEvent, EventStream, GenerateRequest, KeepLoaded,
    ManagedStream, Place, RunOptions,
};
use runner_mlx::config::Architecture;
use runner_protocol::manage::{
    ClusterPeer, ClusterState, DiscoveredNode, DownloadState, EngineKind, InstalledModel, ModelFormat, PairingWindow,
    PeerHealth, Placement, SplitKind, TransferProgress,
};
use runner_store::library::ModelLibrary;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, Semaphore, watch};
use tokio_rustls::LazyConfigAcceptor;
use tokio_util::sync::{CancellationToken, DropGuard};

/// How long a peer may take to say how it is.
const STATE_TIMEOUT: Duration = Duration::from_secs(1);
/// Answers that a peer may miss before it counts as offline.
const MISSES: u32 = 3;
/// A connection that is this slow is worth a warning.
const SLOW: Duration = Duration::from_millis(250);
/// After so many answers from a peer, this computer looks for a faster way to it.
const PROBE_BEATS: u32 = 10;
/// How old the list of this computer's own addresses may be.
const ADDRESSES_AGE: Duration = Duration::from_secs(5);
/// A cable that connects two computers directly answers at once, or not at all.
const DIRECT_TIMEOUT: Duration = Duration::from_secs(1);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
/// Strangers that may shake hands at the same time.
const MAX_HANDSHAKES: usize = 64;
/// Requests can contain images.
const MAX_REQUEST: usize = 256 << 20;
const MAX_TRANSFERS: usize = 32;
const ENGINE_HEADER: &str = "x-runner-engine";

/// What a computer reports about one of its models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelBrief {
    pub id: String,
    pub format: Option<ModelFormat>,
    pub total_bytes: u64,
    /// Weights and context together.
    pub needed_bytes: u64,
    /// Whether the computer has enough memory for all of it.
    pub fits: bool,
    pub loaded: bool,
    pub slots: u32,
    pub active: u32,
    /// As it was measured there.
    pub decode_tps: Option<f64>,
    #[serde(default)]
    pub prefill_tps: Option<f64>,
    #[serde(default)]
    pub embeddings: bool,
}

/// What a computer reports about itself.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct NodeSnapshot {
    pub version: String,
    pub hardware: String,
    pub free_memory_bytes: u64,
    pub total_memory_bytes: u64,
    pub models: Vec<ModelBrief>,
    pub active_requests: u32,
    /// Whether the computer can run layers of an MLX model.
    #[serde(default)]
    pub mlx_available: bool,
}

impl NodeSnapshot {
    fn model(&self, id: &str) -> Option<&ModelBrief> {
        self.models.iter().find(|model| model.id.eq_ignore_ascii_case(id))
    }
}

/// The runner that the cluster works for.
#[async_trait]
pub trait NodeHost: Send + Sync + 'static {
    /// Called several times a second, so it has to be quick.
    fn snapshot(&self) -> NodeSnapshot;

    /// Recomputes the snapshot immediately when routing sees a model that was just installed.
    fn fresh_snapshot(&self) -> NodeSnapshot {
        self.snapshot()
    }

    fn library(&self) -> &ModelLibrary;

    fn installed(&self, model: &str) -> Option<InstalledModel>;

    /// Answers a request on this computer.
    async fn generate(
        &self,
        model: &str,
        request: GenerateRequest,
        cancel: CancellationToken,
        options: RunOptions,
    ) -> Result<ManagedStream, EngineError>;

    async fn embed(&self, model: &str, request: EmbedRequest, options: RunOptions) -> Result<Embeddings, EngineError>;
}

#[derive(Clone)]
pub struct ClusterConfig {
    /// Holds the identity and the list of trusted computers.
    pub dir: PathBuf,
    /// What people call this computer.
    pub name: String,
    pub listen: SocketAddr,
    /// Whether to announce this computer in the local network.
    pub discovery: bool,
    pub worker_port: u16,
    pub program: ChildProgram,
    /// The time between two questions to the same peer.
    pub heartbeat: Duration,
    /// Gets a record of each request that a peer has answered.
    pub activity: Option<Arc<dyn ActivitySink>>,
}

impl ClusterConfig {
    pub fn new(dir: PathBuf, name: String, program: ChildProgram) -> Self {
        Self {
            dir,
            name,
            listen: SocketAddr::from(([0, 0, 0, 0], DEFAULT_CLUSTER_PORT)),
            discovery: true,
            worker_port: crate::DEFAULT_WORKER_PORT,
            program,
            heartbeat: Duration::from_millis(500),
            activity: None,
        }
    }
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------- a peer

/// The connection to one trusted computer.
pub(crate) struct Link {
    pub fingerprint: String,
    http: reqwest::Client,
    facts: Mutex<Facts>,
    /// Requests that this computer has sent there and that are not finished.
    running: AtomicU32,
    /// Ask again now.
    wake: Notify,
    /// The peer was removed, or the cluster was turned off.
    closed: CancellationToken,
}

struct Facts {
    name: String,
    address: Option<String>,
    /// Where the peer says that it can be reached.
    advertised: Vec<String>,
    health: PeerHealth,
    misses: u32,
    round_trip: Option<Duration>,
    last_seen_ms: i64,
    snapshot: NodeSnapshot,
    /// Triggered when the peer goes offline. Each time online has its own.
    gone: CancellationToken,
    worker: Option<String>,
}

impl Link {
    fn new(identity: &Identity, peer: &TrustedPeer, closed: CancellationToken) -> Result<Self> {
        let config = tls::client_config(identity, tls::only(&peer.fingerprint), tls::CONTROL)?;
        let http = reqwest::Client::builder()
            .tls_backend_preconfigured(config)
            .http1_only()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(3))
            .tcp_nodelay(true)
            .build()
            .map_err(|e| ClusterError::Identity(e.to_string()))?;
        Ok(Self {
            fingerprint: peer.fingerprint.clone(),
            http,
            facts: Mutex::new(Facts {
                name: peer.name.clone(),
                address: None,
                advertised: Vec::new(),
                health: PeerHealth::Offline,
                misses: MISSES,
                round_trip: None,
                last_seen_ms: 0,
                snapshot: NodeSnapshot::default(),
                gone: CancellationToken::new(),
                worker: None,
            }),
            running: AtomicU32::new(0),
            wake: Notify::new(),
            closed,
        })
    }

    pub fn name(&self) -> String {
        locked(&self.facts).name.clone()
    }

    /// Where the peer is, if it is online.
    pub fn address(&self) -> Option<String> {
        let facts = locked(&self.facts);
        facts.address.clone().filter(|_| facts.health != PeerHealth::Offline)
    }

    /// Triggered once the peer is offline.
    pub fn gone(&self) -> CancellationToken {
        locked(&self.facts).gone.clone()
    }

    pub fn set_worker(&self, address: Option<String>) {
        locked(&self.facts).worker = address;
    }

    /// Forgets the worker, unless there is another one by now.
    pub fn clear_worker(&self, address: &str) {
        let mut facts = locked(&self.facts);
        facts.worker.take_if(|worker| worker == address);
    }

    /// As the peer has reported it last.
    pub fn free_memory(&self) -> u64 {
        locked(&self.facts).snapshot.free_memory_bytes
    }

    fn is_online(&self) -> bool {
        self.address().is_some()
    }

    fn went_offline(&self) {
        let mut facts = locked(&self.facts);
        if facts.health != PeerHealth::Offline {
            tracing::warn!(peer = %facts.name, "a peer is offline");
        }
        facts.health = PeerHealth::Offline;
        facts.worker = None;
        facts.round_trip = None;
        facts.gone.cancel();
    }

    pub async fn ask<T: DeserializeOwned>(
        &self,
        path: &str,
        with: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
    ) -> Result<T> {
        self.ask_with(reqwest::Method::POST, path, with).await
    }

    pub async fn ask_with<T: DeserializeOwned>(
        &self,
        method: reqwest::Method,
        path: &str,
        with: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
    ) -> Result<T> {
        let response = self.request(method, path, with).await?;
        response.json().await.map_err(|e| self.broken(&e))
    }

    fn broken(&self, error: &reqwest::Error) -> ClusterError {
        ClusterError::Connect { address: self.name(), reason: deepest(error) }
    }

    /// Sends a request. It ends early if the peer goes offline.
    async fn request(
        &self,
        method: reqwest::Method,
        path: &str,
        with: impl FnOnce(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
    ) -> Result<reqwest::Response> {
        let offline = || ClusterError::Connect { address: self.name(), reason: "it is offline".into() };
        let (gone, address) = (self.gone(), self.address().ok_or_else(offline)?);
        let request = with(self.http.request(method, format!("https://{address}{path}")));
        let response = tokio::select! {
            response = request.send() => response.map_err(|e| self.broken(&e))?,
            () = gone.cancelled() => return Err(offline()),
        };
        if response.status().is_success() {
            return Ok(response);
        }
        let status = response.status();
        let refusal: Refusal = response
            .json()
            .await
            .unwrap_or_else(|_| Refusal { message: format!("it answered with status {status}"), error: None });
        Err(match refusal.error {
            Some(error) => error.into(),
            None => ClusterError::Peer { peer: self.name(), reason: refusal.message },
        })
    }

    /// Asks the peer at one address how it is.
    async fn exchange(&self, address: &str, state: &PeerState) -> Result<PeerState> {
        let url = format!("https://{address}{}", wire::STATE);
        let response = self.http.post(url).json(state).timeout(STATE_TIMEOUT).send().await;
        let response = response.and_then(reqwest::Response::error_for_status).map_err(|e| self.broken(&e))?;
        response.json().await.map_err(|e| self.broken(&e))
    }

    /// How long the peer takes to answer at an address, once there is a connection.
    async fn measure(&self, address: &str, state: &PeerState) -> Option<Duration> {
        self.exchange(address, state).await.ok()?;
        let mut best = Duration::MAX;
        for _ in 0..3 {
            let began = Instant::now();
            self.exchange(address, state).await.ok()?;
            best = best.min(began.elapsed());
        }
        Some(best)
    }

    /// Goes over to the first of these addresses that is faster than the present one.
    async fn prefer_faster(&self, addresses: &[String], state: &PeerState) {
        let Some(current) = self.address() else { return };
        for address in addresses {
            let Some(time) = self.measure(address, state).await else { continue };
            let present = self.measure(&current, state).await;
            if present.is_some_and(|present| present <= time) {
                continue;
            }
            let mut facts = locked(&self.facts);
            // The peer may have gone, or moved, in the meantime.
            if facts.health != PeerHealth::Offline && facts.address.as_ref() == Some(&current) {
                tracing::info!(peer = %facts.name, from = %current, to = %address, "there is a faster way to a peer");
                (facts.address, facts.round_trip) = (Some(address.clone()), Some(time));
            }
            return;
        }
    }
}

/// The reason at the bottom of an error. Those above it only say that a request has failed.
fn deepest(error: &dyn std::error::Error) -> String {
    let mut current = error;
    while let Some(source) = current.source() {
        current = source;
    }
    current.to_string()
}

/// Counts a request for as long as it exists.
struct Running(Arc<Link>);

impl Running {
    fn new(link: &Arc<Link>) -> Self {
        link.running.fetch_add(1, Ordering::Relaxed);
        Self(link.clone())
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.0.running.fetch_sub(1, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------- the cluster

/// Everything that only exists while the cluster is turned on.
struct Session {
    address: SocketAddr,
    own_addresses: Mutex<(Instant, Vec<String>)>,
    links: RwLock<HashMap<String, Arc<Link>>>,
    discovery: Option<Discovery>,
    workers: WorkerPool,
    stages: StagePool,
    inbox: Inbox,
    tls: Protocols,
    stop: CancellationToken,
}

struct Protocols {
    control: Arc<rustls::ServerConfig>,
    worker: Arc<rustls::ServerConfig>,
    stage: Arc<rustls::ServerConfig>,
    pairing: Arc<rustls::ServerConfig>,
}

struct Transfer {
    progress: watch::Receiver<TransferProgress>,
    cancel: CancellationToken,
}

pub struct Cluster {
    config: ClusterConfig,
    identity: Identity,
    trust: Arc<TrustStore>,
    host: Arc<dyn NodeHost>,
    desk: PairingDesk,
    affinity: Affinity,
    session: RwLock<Option<Arc<Session>>>,
    /// Held while the cluster is turned on or off.
    switching: tokio::sync::Mutex<()>,
    transfers: Mutex<Vec<Transfer>>,
}

/// The address that others can use for one at which this computer listens.
fn reachable(listen: SocketAddr) -> SocketAddr {
    if !listen.ip().is_unspecified() {
        return listen;
    }
    // Choosing the way to an address sends nothing. This one is reserved for documentation.
    let way = std::net::UdpSocket::bind("0.0.0.0:0").and_then(|socket| {
        socket.connect("192.0.2.1:9")?;
        socket.local_addr()
    });
    way.map_or(listen, |own| SocketAddr::new(own.ip(), listen.port()))
}

impl Cluster {
    /// Opens the cluster of this computer. It connects right away if it was on before.
    pub async fn open(config: ClusterConfig, host: Arc<dyn NodeHost>) -> Result<Arc<Self>> {
        let identity = Identity::load_or_create(&config.dir)?;
        let trust = Arc::new(TrustStore::open(&config.dir)?);
        let cluster = Arc::new(Self {
            config,
            identity,
            trust,
            host,
            desk: PairingDesk::default(),
            affinity: Affinity::default(),
            session: RwLock::new(None),
            switching: tokio::sync::Mutex::default(),
            transfers: Mutex::default(),
        });
        if cluster.trust.is_enabled()
            && let Err(error) = cluster.connect().await
        {
            // The runner is still of use without its cluster.
            tracing::error!(%error, "the cluster could not start");
        }
        Ok(cluster)
    }

    fn session(&self) -> Option<Arc<Session>> {
        self.session.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn active(&self) -> Result<Arc<Session>> {
        self.session().ok_or_else(|| ClusterError::Invalid("the cluster is turned off on this computer".into()))
    }

    /// Where other computers reach this one, while the cluster is on.
    pub fn address(&self) -> Option<SocketAddr> {
        self.session().map(|session| session.address)
    }

    pub fn identity(&self) -> &Identity {
        &self.identity
    }

    /// Turns the cluster on, now and after every restart.
    pub async fn enable(self: &Arc<Self>) -> Result<()> {
        self.connect().await?;
        self.trust.set_enabled(true)
    }

    /// Turns the cluster off. The paired computers are kept.
    pub async fn disable(&self) -> Result<()> {
        self.shut_down().await;
        self.trust.set_enabled(false)
    }

    /// Ends all connections until the next start.
    pub async fn shut_down(&self) {
        let _switching = self.switching.lock().await;
        self.desk.close();
        let session = self.session.write().unwrap_or_else(PoisonError::into_inner).take();
        locked(&self.transfers).iter().for_each(|transfer| transfer.cancel.cancel());
        if let Some(session) = session {
            session.stop.cancel();
            session.links().iter().for_each(|link| link.went_offline());
        }
    }

    async fn connect(self: &Arc<Self>) -> Result<()> {
        let _switching = self.switching.lock().await;
        if self.session().is_some() {
            return Ok(());
        }
        let wanted = self.config.listen;
        let listen_failed = |source| ClusterError::Listen { address: wanted.to_string(), source };
        let listener = TcpListener::bind(wanted).await.map_err(listen_failed)?;
        let address = listener.local_addr().map_err(listen_failed)?;
        let trusted: tls::Trusted = {
            let trust = self.trust.clone();
            Arc::new(move |fingerprint| trust.trusts(fingerprint))
        };
        let server = |trusted, protocol| tls::server_config(&self.identity, trusted, protocol).map(Arc::new);
        let discovery =
            self.config.discovery.then(|| Discovery::start(&self.identity.node_id(), &self.config.name, address));
        let session = Arc::new(Session {
            address,
            own_addresses: Mutex::new((Instant::now(), own_addresses(address))),
            links: RwLock::default(),
            // Pairing by address still works.
            discovery: discovery.and_then(|started| started.inspect_err(|error| tracing::warn!(%error)).ok()),
            workers: WorkerPool::new(self.config.program.clone(), self.config.worker_port),
            stages: StagePool::new(self.config.dir.join("stages"), self.host.library().clone()),
            inbox: Inbox::new(self.host.library().clone()),
            tls: Protocols {
                control: server(trusted.clone(), tls::CONTROL)?,
                worker: server(trusted.clone(), tls::WORKER)?,
                stage: server(trusted, tls::STAGE)?,
                pairing: server(Arc::new(|_| true), tls::PAIRING)?,
            },
            stop: CancellationToken::new(),
        });
        *self.session.write().unwrap_or_else(PoisonError::into_inner) = Some(session.clone());
        for peer in self.trust.peers() {
            self.link(&session, &peer)?;
        }
        tokio::spawn(accept(self.clone(), session, listener));
        Ok(())
    }

    /// Connects to a trusted computer, unless that has happened already.
    fn link(self: &Arc<Self>, session: &Arc<Session>, peer: &TrustedPeer) -> Result<Arc<Link>> {
        let mut links = session.links.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(link) = links.get(&peer.fingerprint) {
            return Ok(link.clone());
        }
        let link = Arc::new(Link::new(&self.identity, peer, session.stop.child_token())?);
        links.insert(peer.fingerprint.clone(), link.clone());
        tokio::spawn(watch_peer(self.clone(), session.clone(), link.clone()));
        Ok(link)
    }

    fn own_state(&self, session: &Session, asker: &str) -> PeerState {
        let introduce = |peer: TrustedPeer| Introduction {
            fingerprint: peer.fingerprint,
            name: peer.name,
            addresses: peer.addresses,
        };
        PeerState {
            name: self.config.name.clone(),
            port: session.address.port(),
            addresses: session.own_addresses(),
            snapshot: self.host.snapshot(),
            peers: self.trust.peers().into_iter().filter(|peer| peer.fingerprint != asker).map(introduce).collect(),
        }
    }

    /// Takes in what a peer said about itself and about others.
    fn learn(self: &Arc<Self>, session: &Arc<Session>, link: &Link, state: PeerState, address: &str, works: bool) {
        let result = (|| {
            self.trust.note(&link.fingerprint, &state.name, address, works)?;
            let known = self.trust.peers();
            let Some(sender) = known.iter().find(|peer| peer.fingerprint == link.fingerprint) else { return Ok(()) };
            for other in &state.peers {
                let new = other.fingerprint != self.identity.fingerprint
                    && self.trust.introduce(sender, &other.fingerprint, &other.name, &other.addresses)?;
                if new {
                    tracing::info!(peer = %other.name, by = %sender.name, "a peer has introduced another computer");
                    let peers = self.trust.peers();
                    if let Some(peer) = peers.iter().find(|peer| peer.fingerprint == other.fingerprint) {
                        self.link(session, peer)?;
                    }
                }
            }
            Ok::<_, ClusterError>(())
        })();
        if let Err(error) = result {
            tracing::warn!(%error, "what a peer has reported could not be stored");
        }
        let mut facts = locked(&link.facts);
        facts.name = crate::trust::clean_name(&state.name);
        facts.advertised = plausible(&state.addresses);
        facts.snapshot = state.snapshot;
    }

    // ------------------------------------------------------------ pairing

    /// Shows a PIN that another computer can pair with for two minutes.
    pub fn open_pairing(&self) -> Result<PairingWindow> {
        self.active()?;
        self.desk.open()
    }

    pub fn close_pairing(&self) {
        self.desk.close();
    }

    /// Pairs with a computer that shows a PIN. `target` is an address, or the name or id of a
    /// computer that was found in the network.
    pub async fn pair(self: &Arc<Self>, target: &str, pin: &str) -> Result<TrustedPeer> {
        let session = self.active()?;
        let found = session.discovery.as_ref().map(Discovery::found).unwrap_or_default();
        let found = found.into_iter().find(|node| node.node_id == target || same_name(&node.name, target));
        let with_port = format!("{target}:{DEFAULT_CLUSTER_PORT}");
        let addresses = match found {
            Some(node) => node.addresses,
            None if is_address(target) => vec![target.to_owned()],
            None if is_address(&with_port) => vec![with_port],
            None => {
                return Err(ClusterError::Invalid(format!("`{target}` is no address, and no such computer was found")));
            }
        };
        let mut failure = ClusterError::Connect { address: target.to_owned(), reason: "it has no address".into() };
        let several = addresses.len() > 1;
        for address in addresses {
            // Most computers have no cable between them, and the others are not kept waiting.
            if several && rank_of(&address) == 0 {
                let answers = tokio::time::timeout(DIRECT_TIMEOUT, TcpStream::connect(&address)).await;
                if !matches!(answers, Ok(Ok(_))) {
                    continue;
                }
            }
            match pairing::join(&address, pin, &self.identity, &self.config.name, session.address.port()).await {
                Ok(partner) => {
                    let peer = self.trust.add(&partner.fingerprint, &partner.name, &address)?;
                    self.link(&session, &peer)?.wake.notify_one();
                    return Ok(peer);
                }
                // Another address of the same computer may work.
                Err(error @ ClusterError::Connect { .. }) => failure = error,
                Err(error) => return Err(error),
            }
        }
        Err(failure)
    }

    /// Ends the trust in a computer, and tells it so if it is online.
    pub async fn unpair(&self, name: &str) -> Result<TrustedPeer> {
        let peer = self.trust.find(name)?;
        let link = self.session().and_then(|session| session.link(&peer.fingerprint));
        if let Some(link) = link {
            let told = link.ask::<()>(wire::GOODBYE, |request| request.timeout(STATE_TIMEOUT)).await;
            if let Err(error) = told {
                tracing::debug!(%error, "the peer does not know yet that it was removed");
            }
        }
        self.remove(&peer.fingerprint)?;
        Ok(peer)
    }

    fn remove(&self, fingerprint: &str) -> Result<()> {
        self.trust.remove(fingerprint)?;
        self.affinity.forget(fingerprint);
        if let Some(session) = self.session() {
            let link = session.links.write().unwrap_or_else(PoisonError::into_inner).remove(fingerprint);
            if let Some(link) = link {
                link.closed.cancel();
                link.went_offline();
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ state

    pub fn state(&self) -> ClusterState {
        let session = self.session();
        let trusted = self.trust.peers();
        let discovered = session.as_ref().and_then(|session| session.discovery.as_ref()).map(Discovery::found);
        let is_paired = |id: &str| trusted.iter().any(|peer| peer.node_id() == id);
        let discovered = discovered.unwrap_or_default().into_iter().map(|node| DiscoveredNode {
            paired: is_paired(&node.node_id),
            address: node.addresses.first().cloned().unwrap_or_default(),
            node_id: node.node_id,
            name: node.name,
        });
        ClusterState {
            enabled: session.is_some(),
            address: session.as_ref().map(|session| reachable(session.address).to_string()),
            node_id: self.identity.node_id(),
            node_name: self.config.name.clone(),
            fingerprint: self.identity.fingerprint.clone(),
            discovered: discovered.collect(),
            pairing: self.desk.window(),
            placements: self.placements(),
            transfers: self.transfers(),
            peers: trusted
                .iter()
                .map(|peer| describe(peer, session.as_ref().and_then(|s| s.link(&peer.fingerprint))))
                .collect(),
        }
    }

    pub fn placements(&self) -> BTreeMap<String, Placement> {
        self.trust.placements()
    }

    pub fn set_placement(&self, model: &str, placement: Placement) -> Result<()> {
        self.trust.set_placement(model, placement)
    }

    /// Free memory of all peers that are online.
    pub fn free_bytes(&self) -> u64 {
        self.online().iter().map(|link| locked(&link.facts).snapshot.free_memory_bytes).sum()
    }

    /// The memory that peers offer for MLX models. Zero if this computer cannot run them itself.
    pub fn free_mlx_bytes(&self) -> u64 {
        if !self.host.snapshot().mlx_available {
            return 0;
        }
        self.online_for(ModelFormat::Mlx).iter().map(|link| link.free_memory()).sum()
    }

    /// The parts of models that this computer runs for others.
    pub fn stages(&self) -> Vec<StageInfo> {
        self.session().map(|session| session.stages.list()).unwrap_or_default()
    }

    /// The models that peers have, with the names of those peers.
    pub fn remote_models(&self) -> Vec<(ModelBrief, String)> {
        let mut models = Vec::new();
        for link in self.online() {
            let facts = locked(&link.facts);
            models.extend(facts.snapshot.models.iter().map(|model| (model.clone(), facts.name.clone())));
        }
        models
    }

    fn online(&self) -> Vec<Arc<Link>> {
        let links = self.session().map(|session| session.links()).unwrap_or_default();
        links.into_iter().filter(|link| link.is_online()).collect()
    }

    /// The peers that can take a part of a model in this format.
    fn online_for(&self, format: ModelFormat) -> Vec<Arc<Link>> {
        let mut links = self.online();
        links.retain(|link| format == ModelFormat::Gguf || locked(&link.facts).snapshot.mlx_available);
        links
    }

    // ------------------------------------------------------------ requests

    /// Where a request for this model goes now.
    pub fn route(&self, model: &str, key: &PromptKey, without: &[String]) -> Result<Route, EngineError> {
        let mut snapshot = self.host.snapshot();
        let mut own = snapshot.model(model).cloned();
        if own.is_none() && self.host.installed(model).is_some() {
            snapshot = self.host.fresh_snapshot();
            own = snapshot.model(model).cloned();
        }
        let placement = self.trust.placement(model);
        let mut online = self.online();
        online.retain(|link| !without.contains(&link.fingerprint));
        if placement == Placement::LocalOnly || online.is_empty() {
            return Ok(Route::Local);
        }
        if let Placement::Split { mode } = placement {
            return match self.obstacle_to_split(&snapshot, own.as_ref(), mode, &online) {
                None => Ok(Route::Split(mode)),
                Some((engine, reason)) => {
                    Err(EngineError::UnsupportedModel { engine, model: model.to_owned(), reason: reason.into() })
                }
            };
        }
        let mut candidates = Vec::new();
        if let Some(own) = &own {
            candidates.push(Candidate { node: None, active: own.active, model: own.clone(), round_trip_ms: 0.0 });
        }
        let mut free = snapshot.free_memory_bytes;
        for link in &online {
            let facts = locked(&link.facts);
            let is_mlx = own.as_ref().is_some_and(|own| own.format == Some(ModelFormat::Mlx));
            if !is_mlx || facts.snapshot.mlx_available {
                free = free.saturating_add(facts.snapshot.free_memory_bytes);
            }
            let Some(brief) = facts.snapshot.model(model) else { continue };
            candidates.push(Candidate {
                node: Some(link.fingerprint.clone()),
                active: brief.active.max(link.running.load(Ordering::Relaxed)),
                model: brief.clone(),
                round_trip_ms: facts.round_trip.map_or(0.0, |time| time.as_secs_f64() * 1e3),
            });
        }
        if let Some(best) = route::choose(&candidates, &self.affinity, key) {
            return Ok(best.node.clone().map_or(Route::Local, Route::Peer));
        }
        match own {
            Some(own)
                if own.needed_bytes <= free
                    && self.obstacle_to_split(&snapshot, Some(&own), SplitKind::Pipeline, &online).is_none() =>
            {
                Ok(Route::Split(SplitKind::Pipeline))
            }
            // This computer gives the best reason why it does not work, or runs it slowly.
            Some(_) => Ok(Route::Local),
            // A peer may still be able to, even if it is a tight fit.
            None => Ok(candidates.first().and_then(|c| c.node.clone()).map_or(Route::Local, Route::Peer)),
        }
    }

    /// Why a model cannot run on several computers, and the engine that would have to do it.
    fn obstacle_to_split(
        &self,
        snapshot: &NodeSnapshot,
        own: Option<&ModelBrief>,
        mode: SplitKind,
        online: &[Arc<Link>],
    ) -> Option<(EngineKind, &'static str)> {
        let Some((own, format)) = own.and_then(|own| Some((own, own.format?))) else {
            return Some((EngineKind::Ggml, "only a model that is installed on this computer can be split"));
        };
        let engine = if format == ModelFormat::Mlx { EngineKind::Mlx } else { EngineKind::Ggml };
        if own.embeddings {
            return Some((engine, "models that turn text into vectors cannot be split"));
        }
        if format == ModelFormat::Gguf {
            return None;
        }
        let supported = |model: InstalledModel| Architecture::is_supported(&model.architecture);
        let reason = if mode == SplitKind::Tensor {
            "MLX models are split by layers only, so place it with `split-pipeline`; GGUF models can also be split \
             with `split-tensor`"
        } else if !snapshot.mlx_available {
            "this computer cannot run MLX models itself; it has to be an Apple silicon Mac with `mlx-c` installed, or \
             use the GGUF variant, which can be split among any computers"
        } else if !self.host.installed(&own.id).is_some_and(supported) {
            "this architecture has no native version yet; use the GGUF variant"
        } else if !online.iter().any(|link| locked(&link.facts).snapshot.mlx_available) {
            "at least one paired Apple silicon Mac with `mlx-c` installed has to be online; the GGUF variant can be \
             split among computers of any kind"
        } else {
            return None;
        };
        Some((engine, reason))
    }

    /// Answers a request on the computer that is best for it. If a peer fails before it has
    /// begun to answer, the next best takes over.
    pub async fn generate(
        &self,
        model: &str,
        request: GenerateRequest,
        cancel: CancellationToken,
        keep: KeepLoaded,
    ) -> Result<ManagedStream, EngineError> {
        let key = self.affinity.key(model, &request.prompt);
        let mut failed = Vec::new();
        loop {
            let options = RunOptions { keep, place: None };
            match self.route(model, &key, &failed)? {
                Route::Local => {
                    let stream = self.host.generate(model, request, cancel, options).await?;
                    self.affinity.remember(model, None, &key);
                    return Ok(stream);
                }
                Route::Split(kind) => {
                    let is_mlx = self.host.installed(model).is_some_and(|model| model.format == ModelFormat::Mlx);
                    let format = if is_mlx { ModelFormat::Mlx } else { ModelFormat::Gguf };
                    let place = Some(self.split_place(kind, format));
                    return self.host.generate(model, request, cancel, RunOptions { keep, place }).await;
                }
                Route::Peer(fingerprint) => {
                    let link = self.session().and_then(|session| session.link(&fingerprint));
                    let Some(link) = link else {
                        failed.push(fingerprint);
                        continue;
                    };
                    match self.generate_there(&link, model, &request, &cancel).await {
                        Ok(stream) => {
                            self.affinity.remember(model, Some(&fingerprint), &key);
                            return Ok(stream);
                        }
                        Err(error) if is_worth_a_retry(&error) => {
                            tracing::warn!(peer = %link.name(), %error, "a peer did not take a request");
                            let others = self.host.installed(model).is_some()
                                || self.online().iter().any(|other| {
                                    other.fingerprint != fingerprint
                                        && !failed.contains(&other.fingerprint)
                                        && locked(&other.facts).snapshot.model(model).is_some()
                                });
                            if !others {
                                return Err(error);
                            }
                            failed.push(fingerprint);
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
        }
    }

    /// The engine that spans this computer and all peers that are online and can take part.
    fn split_place(&self, kind: SplitKind, format: ModelFormat) -> Place {
        let mut peers = self.online_for(format);
        peers.sort_by(|a, b| a.fingerprint.cmp(&b.fingerprint));
        let ids: Vec<String> = peers.iter().map(|peer| node_id_of(&peer.fingerprint)).collect();
        let free_bytes = self.host.snapshot().free_memory_bytes;
        let mode = Placement::Split { mode: kind };
        let label = format!("{mode}:{}", ids.join("+"));
        if format == ModelFormat::Mlx {
            let engine = MlxSplitEngine { identity: self.identity.clone(), peers, free_bytes };
            return Place { label, engine: Arc::new(engine) };
        }
        let local = free_bytes as f64;
        Place {
            label,
            engine: Arc::new(SplitEngine {
                identity: self.identity.clone(),
                program: self.config.program.clone(),
                kind,
                peers,
                local_share: (local / (local + self.free_bytes() as f64)).clamp(0.05, 1.0),
            }),
        }
    }

    async fn generate_there(
        &self,
        link: &Arc<Link>,
        model: &str,
        request: &GenerateRequest,
        cancel: &CancellationToken,
    ) -> Result<ManagedStream, EngineError> {
        let running = Running::new(link);
        let gone = link.gone();
        let body = Generate { model: model.to_owned(), request: request.clone(), call_parts: true };
        let sent = link.request(reqwest::Method::POST, wire::GENERATE, |http| http.json(&body));
        let response = tokio::select! {
            response = sent => response.map_err(|error| as_engine_error(link, error))?,
            () = cancel.cancelled() => return Err(EngineError::Cancelled),
        };
        let engine = response.headers().get(ENGINE_HEADER).and_then(|value| value.to_str().ok());
        let engine = match engine {
            Some("mlx") => EngineKind::Mlx,
            Some("rack") => EngineKind::Rack,
            _ => EngineKind::Ggml,
        };
        let mut events = answer(link.name(), response, gone, cancel.clone(), running);
        // Up to its first event, another computer can still take over.
        let first = events.next().await.unwrap_or(Err(EngineError::Cancelled))?;
        let events = Box::pin(futures_util::stream::iter([Ok(first)]).chain(events));
        Ok(ManagedStream::from_peer(events, model, engine, &link.name(), self.config.activity.clone()))
    }

    pub async fn embed(&self, model: &str, request: EmbedRequest, keep: KeepLoaded) -> Result<Embeddings, EngineError> {
        let mut failed = Vec::new();
        loop {
            let options = RunOptions { keep, place: None };
            // Vectors are computed in one step, so there is no prefix to look for.
            let Route::Peer(fingerprint) = self.route(model, &PromptKey::default(), &failed)? else {
                return self.host.embed(model, request, options).await;
            };
            if let Some(link) = self.session().and_then(|session| session.link(&fingerprint)) {
                let _running = Running::new(&link);
                let body = Embed { model: model.to_owned(), request: request.clone() };
                match link.ask(wire::EMBED, |http| http.json(&body)).await {
                    Ok(vectors) => return Ok(vectors),
                    Err(error) => {
                        let error = as_engine_error(&link, error);
                        if !is_worth_a_retry(&error) || self.host.installed(model).is_none() {
                            return Err(error);
                        }
                    }
                }
            }
            failed.push(fingerprint);
        }
    }

    // ------------------------------------------------------------ transfers

    /// Begins to copy an installed model to a peer.
    pub fn send(&self, model: &str, peer: &str) -> Result<TransferProgress> {
        let session = self.active()?;
        let peer = self.trust.find(peer)?;
        let link = session.link(&peer.fingerprint).filter(|link| link.is_online());
        let link =
            link.ok_or_else(|| ClusterError::Connect { address: peer.name.clone(), reason: "it is offline".into() })?;
        let installed = self.host.installed(model);
        let installed =
            installed.ok_or_else(|| ClusterError::Invalid(format!("`{model}` is not installed on this computer")))?;
        let start = TransferProgress {
            id: uuid::Uuid::new_v4().simple().to_string(),
            model_id: installed.id.clone(),
            peer: peer.name,
            state: DownloadState::Queued,
            total_bytes: installed.total_bytes,
            sent_bytes: 0,
            bytes_per_second: 0.0,
            error: None,
        };
        let (sender, progress) = watch::channel(start.clone());
        let cancel = CancellationToken::new();
        tokio::spawn(transfer::send(link, installed, sender, cancel.clone()));
        let mut transfers = locked(&self.transfers);
        if transfers.len() >= MAX_TRANSFERS
            && let Some(old) = transfers.iter().position(|t| t.progress.borrow().state.is_final())
        {
            transfers.remove(old);
        }
        transfers.push(Transfer { progress, cancel });
        Ok(start)
    }

    pub fn transfers(&self) -> Vec<TransferProgress> {
        locked(&self.transfers).iter().map(|transfer| transfer.progress.borrow().clone()).collect()
    }

    /// Returns false if there is no such transfer. What has arrived stays there for a next try.
    pub fn cancel_transfer(&self, id: &str) -> bool {
        let transfers = locked(&self.transfers);
        let found = transfers.iter().find(|transfer| transfer.progress.borrow().id == id);
        found.inspect(|transfer| transfer.cancel.cancel()).is_some()
    }
}

impl Session {
    /// The addresses change when a cable is plugged in.
    fn own_addresses(&self) -> Vec<String> {
        let mut known = locked(&self.own_addresses);
        if known.0.elapsed() > ADDRESSES_AGE {
            *known = (Instant::now(), own_addresses(self.address));
        }
        known.1.clone()
    }

    fn link(&self, fingerprint: &str) -> Option<Arc<Link>> {
        self.links.read().unwrap_or_else(PoisonError::into_inner).get(fingerprint).cloned()
    }

    fn links(&self) -> Vec<Arc<Link>> {
        self.links.read().unwrap_or_else(PoisonError::into_inner).values().cloned().collect()
    }
}

fn describe(peer: &TrustedPeer, link: Option<Arc<Link>>) -> ClusterPeer {
    let mut out = ClusterPeer {
        node_id: peer.node_id(),
        name: peer.name.clone(),
        address: peer.addresses.first().cloned().unwrap_or_default(),
        fingerprint: peer.fingerprint.clone(),
        health: PeerHealth::Offline,
        round_trip_ms: None,
        free_memory_bytes: 0,
        total_memory_bytes: 0,
        installed_models: Vec::new(),
        loaded_models: Vec::new(),
        active_requests: 0,
        decode_tps: None,
        worker_address: None,
        last_seen_ms: 0,
    };
    let Some(link) = link else { return out };
    let facts = locked(&link.facts);
    let models = &facts.snapshot.models;
    out.address = facts.address.clone().unwrap_or(out.address);
    out.health = facts.health;
    out.round_trip_ms = facts.round_trip.map(|time| time.as_secs_f64() * 1e3);
    out.free_memory_bytes = facts.snapshot.free_memory_bytes;
    out.total_memory_bytes = facts.snapshot.total_memory_bytes;
    out.installed_models = models.iter().map(|model| model.id.clone()).collect();
    out.loaded_models = models.iter().filter(|model| model.loaded).map(|model| model.id.clone()).collect();
    out.active_requests = facts.snapshot.active_requests;
    out.decode_tps = models.iter().filter(|model| model.loaded).find_map(|model| model.decode_tps);
    out.worker_address = facts.worker.clone();
    out.last_seen_ms = facts.last_seen_ms;
    out
}

/// Another computer may do better.
fn is_worth_a_retry(error: &EngineError) -> bool {
    use EngineError as E;
    matches!(
        error,
        E::PeerLost { .. }
            | E::Overloaded
            | E::Unloaded
            | E::Load { .. }
            | E::Unavailable { .. }
            | E::Runtime(_)
            | E::Worker(_)
    )
}

fn as_engine_error(link: &Link, error: ClusterError) -> EngineError {
    match error {
        ClusterError::Engine(error) => error,
        ClusterError::Connect { reason, .. } | ClusterError::Peer { reason, .. } => {
            EngineError::PeerLost { peer: link.name(), reason }
        }
        other => EngineError::PeerLost { peer: link.name(), reason: other.to_string() },
    }
}

/// Reads a peer's answer. It ends with the last event, or with an error that says why there is
/// none. It never just stops.
fn answer(
    peer: String,
    response: reqwest::Response,
    gone: CancellationToken,
    cancel: CancellationToken,
    running: Running,
) -> EventStream {
    struct Reading {
        bytes: Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>>,
        buffer: Vec<u8>,
        /// How much of the buffer has no line break.
        searched: usize,
        done: bool,
        _running: Running,
    }
    let bytes = Box::pin(response.bytes_stream());
    let start = Reading { bytes, buffer: Vec::new(), searched: 0, done: false, _running: running };
    Box::pin(futures_util::stream::unfold(start, move |mut state| {
        let (peer, gone, cancel) = (peer.clone(), gone.clone(), cancel.clone());
        async move {
            if state.done {
                return None;
            }
            let lost = |reason: String| Err(EngineError::PeerLost { peer: peer.clone(), reason });
            let item = loop {
                if let Some(end) = state.buffer[state.searched..].iter().position(|byte| *byte == b'\n') {
                    let line: Vec<u8> = state.buffer.drain(..=state.searched + end).collect();
                    state.searched = 0;
                    break match serde_json::from_slice(&line) {
                        Ok(Line::Event(event)) => Ok(event),
                        Ok(Line::Error(error)) => Err(error),
                        Err(_) => lost("it sent something that is no event".into()),
                    };
                }
                state.searched = state.buffer.len();
                if state.buffer.len() > MAX_REQUEST {
                    break lost("it sent an endless line".into());
                }
                let next = tokio::select! {
                    biased;
                    () = cancel.cancelled() => break Err(EngineError::Cancelled),
                    next = state.bytes.next() => next,
                    () = gone.cancelled() => break lost("it does not answer any more".into()),
                };
                match next {
                    Some(Ok(chunk)) => state.buffer.extend_from_slice(&chunk),
                    Some(Err(error)) => break lost(format!("the connection broke: {}", deepest(&error))),
                    None => break lost("it ended the connection in the middle of the answer".into()),
                }
            };
            state.done = matches!(item, Err(_) | Ok(EngineEvent::Finished(_)));
            Some((item, state))
        }
    }))
}

// ---------------------------------------------------------------- the connections

/// Asks one peer how it is until it is removed.
async fn watch_peer(cluster: Arc<Cluster>, session: Arc<Session>, link: Arc<Link>) {
    let heartbeat = cluster.config.heartbeat;
    let known = || {
        let peer = cluster.trust.peers().into_iter().find(|peer| peer.fingerprint == link.fingerprint);
        let mut addresses = peer.map(|peer| peer.addresses).unwrap_or_default();
        for address in &locked(&link.facts).advertised {
            if !addresses.contains(address) {
                addresses.push(address.clone());
            }
        }
        addresses
    };
    let mut answers = 0;
    let mut probe: Option<tokio::task::JoinHandle<()>> = None;
    loop {
        let state = cluster.own_state(&session, &link.fingerprint);
        let current = link.address();
        let ask_at = async |address: String| {
            let began = Instant::now();
            link.exchange(&address, &state).await.map(|state| (state, address, began.elapsed()))
        };
        let ask = async {
            let mut addresses = known();
            // The others only matter once this one has failed. If it just did, they are asked at
            // once, for example because a cable was pulled.
            if let Some(current) = &current
                && locked(&link.facts).misses == 0
            {
                if let Ok(answer) = ask_at(current.clone()).await {
                    return Some(answer);
                }
                addresses.retain(|address| address != current);
            }
            let tries: Vec<_> = addresses.into_iter().map(|address| Box::pin(ask_at(address))).collect();
            if tries.is_empty() { None } else { futures_util::future::select_ok(tries).await.ok().map(|(a, _)| a) }
        };
        let answered = tokio::select! {
            answered = ask => answered,
            () = link.closed.cancelled() => return,
        };
        let offline = match answered {
            Some((theirs, address, time)) => {
                cluster.learn(&session, &link, theirs, &address, true);
                {
                    let mut facts = locked(&link.facts);
                    if facts.health == PeerHealth::Offline {
                        tracing::info!(peer = %facts.name, %address, "a peer is online");
                        facts.gone = CancellationToken::new();
                        answers = 0;
                    }
                    facts.health = if time > SLOW { PeerHealth::Degraded } else { PeerHealth::Online };
                    // A faster way may have been found while the peer was asked at the old one.
                    if facts.address == current || current.as_ref() != Some(&address) {
                        (facts.address, facts.round_trip) = (Some(address.clone()), Some(time));
                    }
                    facts.misses = 0;
                    facts.last_seen_ms = now_ms();
                }
                if answers % PROBE_BEATS == 0 && probe.as_ref().is_none_or(|probe| probe.is_finished()) {
                    let mut better = known();
                    better.retain(|other| rank_of(other) < rank_of(&address));
                    better.sort_by_key(|other| rank_of(other));
                    let link = link.clone();
                    // An address that does not answer must not delay the next question.
                    probe = (!better.is_empty()).then(|| {
                        tokio::spawn(async move {
                            tokio::select! {
                                () = link.prefer_faster(&better, &state) => {}
                                () = link.closed.cancelled() => {}
                            }
                        })
                    });
                }
                answers += 1;
                false
            }
            None => {
                let mut facts = locked(&link.facts);
                facts.misses = (facts.misses + 1).min(MISSES);
                let lost = facts.misses == MISSES;
                if !lost {
                    facts.health = PeerHealth::Degraded;
                }
                drop(facts);
                if lost {
                    link.went_offline();
                }
                lost
            }
        };
        let pause = if offline { heartbeat * 4 } else { heartbeat };
        tokio::select! {
            () = tokio::time::sleep(pause) => {}
            () = link.wake.notified() => {}
            () = link.closed.cancelled() => return,
        }
    }
}

async fn accept(cluster: Arc<Cluster>, session: Arc<Session>, listener: TcpListener) {
    let handshakes = Arc::new(Semaphore::new(MAX_HANDSHAKES));
    loop {
        let accepted = tokio::select! {
            accepted = listener.accept() => accepted,
            () = session.stop.cancelled() => return,
        };
        let (stream, remote) = match accepted {
            Ok(accepted) => accepted,
            Err(error) => {
                // For example too many open files. Trying again at once would only make it worse.
                tracing::warn!(%error, "a connection could not be accepted");
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let Ok(permit) = handshakes.clone().try_acquire_owned() else { continue };
        let (cluster, session) = (cluster.clone(), session.clone());
        tokio::spawn(async move {
            let stop = session.stop.clone();
            tokio::select! {
                result = serve(cluster, session, stream, remote, permit) => {
                    if let Err(error) = result {
                        tracing::debug!(%error, %remote, "a connection has failed");
                    }
                }
                () = stop.cancelled() => {}
            }
        });
    }
}

async fn serve(
    cluster: Arc<Cluster>,
    session: Arc<Session>,
    stream: TcpStream,
    remote: SocketAddr,
    handshake: tokio::sync::OwnedSemaphorePermit,
) -> Result<()> {
    let refused = |reason: String| ClusterError::Connect { address: remote.to_string(), reason };
    let _ = stream.set_nodelay(true);
    tls::keep_alive(&stream);
    let shake = async {
        let start = LazyConfigAcceptor::new(rustls::server::Acceptor::default(), stream).await?;
        let protocol = start.client_hello().alpn().and_then(|mut offered| offered.next().map(<[u8]>::to_vec));
        let config = match protocol.as_deref() {
            Some(tls::CONTROL) => &session.tls.control,
            Some(tls::WORKER) => &session.tls.worker,
            Some(tls::STAGE) => &session.tls.stage,
            Some(tls::PAIRING) => &session.tls.pairing,
            _ => return Err(std::io::Error::other("it speaks another protocol")),
        };
        Ok((start.into_stream(config.clone()).await?, protocol))
    };
    let shaken = tokio::time::timeout(HANDSHAKE_TIMEOUT, shake).await;
    let (mut stream, protocol) = shaken.map_err(|e| refused(e.to_string()))?.map_err(|e| refused(e.to_string()))?;
    let theirs = stream.get_ref().1.peer_certificates().and_then(|chain| chain.first()).map(fingerprint_of);
    let theirs = theirs.ok_or_else(|| refused("it has no certificate".into()))?;

    if protocol.as_deref() == Some(tls::PAIRING) {
        let (name, port) = (&cluster.config.name, session.address.port());
        let partner = cluster.desk.host(&mut stream, name, port, &cluster.identity.fingerprint, &theirs).await?;
        let address = SocketAddr::new(remote.ip(), partner.port).to_string();
        let peer = cluster.trust.add(&partner.fingerprint, &partner.name, &address)?;
        tracing::info!(peer = %peer.name, "paired with another computer");
        cluster.link(&session, &peer)?.wake.notify_one();
        return Ok(());
    }

    // TLS has checked that the peer is trusted, but it may have been removed since.
    let peer = cluster.trust.peers().into_iter().find(|peer| peer.fingerprint == theirs);
    let link = cluster.link(&session, &peer.ok_or_else(|| refused("it is not paired".into()))?)?;
    drop(handshake);
    if protocol.as_deref() == Some(tls::WORKER) {
        return tokio::select! {
            result = session.workers.serve(stream, &theirs) => result.map_err(|e| refused(e.to_string())),
            () = link.closed.cancelled() => Ok(()),
        };
    }
    if protocol.as_deref() == Some(tls::STAGE) {
        return tokio::select! {
            result = session.stages.serve(stream, link.name()) => result.map_err(|e| refused(e.to_string())),
            () = link.closed.cancelled() => Ok(()),
        };
    }
    let caller = Caller { link: link.clone(), session };
    let service = router(cluster).layer(Extension(caller)).layer(Extension(ConnectInfo(remote)));
    let connection = hyper::server::conn::http1::Builder::new()
        .serve_connection(TokioIo::new(stream), TowerToHyperService::new(service));
    tokio::select! {
        result = connection => result.map_err(|e| refused(e.to_string())),
        () = link.closed.cancelled() => Ok(()),
    }
}

// ---------------------------------------------------------------- what peers can ask

#[derive(Clone)]
struct Caller {
    link: Arc<Link>,
    session: Arc<Session>,
}

fn router(cluster: Arc<Cluster>) -> Router {
    Router::new()
        .route(wire::STATE, post(state))
        .route(wire::GENERATE, post(generate))
        .route(wire::EMBED, post(embed))
        .route(wire::GOODBYE, post(goodbye))
        .route(wire::MODELS, post(offer))
        .route(&format!("{}/{{transfer}}/files/{{index}}", wire::MODELS), put(receive_file))
        .route(&format!("{}/{{transfer}}/finish", wire::MODELS), post(finish))
        .layer(DefaultBodyLimit::max(MAX_REQUEST))
        .layer(middleware::from_fn_with_state(cluster.clone(), still_trusted))
        .with_state(cluster)
}

/// A connection can outlive the trust in the computer at its other end.
async fn still_trusted(
    State(cluster): State<Arc<Cluster>>,
    Extension(caller): Extension<Caller>,
    request: Request,
    next: Next,
) -> Response {
    if cluster.trust.trusts(&caller.link.fingerprint) {
        return next.run(request).await;
    }
    refuse(StatusCode::FORBIDDEN, "this computer is not paired any more".into(), None)
}

fn refuse(status: StatusCode, message: String, error: Option<EngineError>) -> Response {
    (status, Json(Refusal { message, error })).into_response()
}

fn refuse_engine(error: EngineError) -> Response {
    refuse(StatusCode::UNPROCESSABLE_ENTITY, error.to_string(), Some(error))
}

fn or_refuse<T: Serialize>(result: Result<T>) -> Response {
    match result {
        Ok(value) => Json(value).into_response(),
        Err(error) => refuse(StatusCode::UNPROCESSABLE_ENTITY, error.to_string(), None),
    }
}

async fn state(
    State(cluster): State<Arc<Cluster>>,
    Extension(caller): Extension<Caller>,
    Extension(ConnectInfo(remote)): Extension<ConnectInfo<SocketAddr>>,
    Json(theirs): Json<PeerState>,
) -> Json<PeerState> {
    let address = SocketAddr::new(remote.ip(), theirs.port).to_string();
    cluster.learn(&caller.session, &caller.link, theirs, &address, false);
    if !caller.link.is_online() {
        // It is there, so there is no need to wait for the next question.
        caller.link.wake.notify_one();
    }
    Json(cluster.own_state(&caller.session, &caller.link.fingerprint))
}

async fn generate(State(cluster): State<Arc<Cluster>>, Json(body): Json<Generate>) -> Response {
    let cancel = CancellationToken::new();
    // Dropping the response cancels the request, for example when the peer disconnects.
    let guard = cancel.clone().drop_guard();
    match cluster.host.generate(&body.model, body.request, cancel, RunOptions::default()).await {
        Ok(stream) => {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, header::HeaderValue::from_static("application/x-ndjson"));
            headers.insert(ENGINE_HEADER, header::HeaderValue::from_static(stream.engine().as_str()));
            (headers, Body::from_stream(Lines { stream, call_parts: body.call_parts, _guard: guard })).into_response()
        }
        Err(error) => refuse_engine(error),
    }
}

/// The events of a request, one in each line.
struct Lines {
    stream: ManagedStream,
    call_parts: bool,
    _guard: DropGuard,
}

impl Stream for Lines {
    type Item = Result<Bytes, std::convert::Infallible>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        loop {
            let line = match std::task::ready!(self.stream.poll_next_unpin(context)) {
                None => return std::task::Poll::Ready(None),
                Some(Ok(EngineEvent::ToolCallStart { .. } | EngineEvent::ToolCallDelta { .. })) if !self.call_parts => {
                    continue;
                }
                Some(Ok(event)) => Line::Event(event),
                Some(Err(error)) => Line::Error(error),
            };
            let mut bytes = serde_json::to_vec(&line).expect("events are plain data");
            bytes.push(b'\n');
            return std::task::Poll::Ready(Some(Ok(bytes.into())));
        }
    }
}

async fn embed(State(cluster): State<Arc<Cluster>>, Json(body): Json<Embed>) -> Response {
    match cluster.host.embed(&body.model, body.request, RunOptions::default()).await {
        Ok(vectors) => Json(vectors).into_response(),
        Err(error) => refuse_engine(error),
    }
}

async fn goodbye(State(cluster): State<Arc<Cluster>>, Extension(caller): Extension<Caller>) -> Response {
    tracing::info!(peer = %caller.link.name(), "a peer has ended the pairing");
    // The answer has to leave before the connection is closed.
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        if let Err(error) = cluster.remove(&caller.link.fingerprint) {
            tracing::warn!(%error, "a peer could not be removed");
        }
    });
    Json(()).into_response()
}

async fn offer(Extension(caller): Extension<Caller>, Json(offer): Json<Offer>) -> Response {
    or_refuse(caller.session.inbox.offer(offer, &caller.link.name()).await)
}

#[derive(Deserialize)]
struct Offset {
    offset: u64,
}

async fn receive_file(
    Extension(caller): Extension<Caller>,
    Path((transfer, index)): Path<(String, usize)>,
    Query(Offset { offset }): Query<Offset>,
    body: Body,
) -> Response {
    or_refuse(caller.session.inbox.write(&transfer, index, offset, body).await)
}

async fn finish(Extension(caller): Extension<Caller>, Path(transfer): Path<String>) -> Response {
    or_refuse(caller.session.inbox.finish(&transfer).await)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_engine::Prompt;
    use runner_engine::output::ToolInvocation;

    struct Idle(ModelLibrary);

    #[async_trait]
    impl NodeHost for Idle {
        fn snapshot(&self) -> NodeSnapshot {
            NodeSnapshot::default()
        }

        fn library(&self) -> &ModelLibrary {
            &self.0
        }

        fn installed(&self, _: &str) -> Option<InstalledModel> {
            None
        }

        async fn generate(
            &self,
            _: &str,
            _: GenerateRequest,
            _: CancellationToken,
            _: RunOptions,
        ) -> Result<ManagedStream, EngineError> {
            Err(EngineError::Overloaded)
        }

        async fn embed(&self, _: &str, _: EmbedRequest, _: RunOptions) -> Result<Embeddings, EngineError> {
            Err(EngineError::Overloaded)
        }
    }

    async fn start(name: &str) -> (tempfile::TempDir, Arc<Cluster>) {
        let dir = tempfile::tempdir().unwrap();
        let library = ModelLibrary::open(dir.path().join("models")).unwrap();
        let program = ChildProgram { program: PathBuf::new(), worker_args: Vec::new(), engine_args: Vec::new() };
        let config = ClusterConfig {
            listen: SocketAddr::from(([127, 0, 0, 1], 0)),
            discovery: false,
            ..ClusterConfig::new(dir.path().join("cluster"), name.into(), program)
        };
        let cluster = Cluster::open(config, Arc::new(Idle(library))).await.unwrap();
        cluster.enable().await.unwrap();
        (dir, cluster)
    }

    /// A detour to an address, which takes this much longer in each direction.
    async fn detour(target: String, delay: Duration) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            while let Ok((near, _)) = listener.accept().await {
                let Ok(far) = TcpStream::connect(&target).await else { return };
                let ((mut a, mut b), (mut c, mut d)) = (near.into_split(), far.into_split());
                let slowly = async move |from: &mut tokio::net::tcp::OwnedReadHalf,
                                         to: &mut tokio::net::tcp::OwnedWriteHalf| {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buffer = vec![0; 1 << 16];
                    while let Ok(n @ 1..) = from.read(&mut buffer).await {
                        tokio::time::sleep(delay).await;
                        if to.write_all(&buffer[..n]).await.is_err() {
                            return;
                        }
                    }
                };
                tokio::spawn(async move { slowly(&mut a, &mut d).await });
                tokio::spawn(async move { slowly(&mut c, &mut b).await });
            }
        });
        address
    }

    #[tokio::test]
    async fn a_peer_is_asked_at_a_better_address_only_if_it_is_faster_there() {
        let ((_a_dir, a), (_b_dir, b)) = tokio::join!(start("alpha"), start("beta"));
        let direct = b.address().unwrap().to_string();
        let slow = detour(direct.clone(), Duration::from_millis(100)).await;
        let pin = b.open_pairing().unwrap().pin;
        a.pair(&slow, &pin).await.unwrap();
        let session = a.active().unwrap();
        let link = session.links().remove(0);
        for _ in 0..200 {
            if link.is_online() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        // Without its own questions, only this test decides where the peer is.
        link.closed.cancel();
        let use_address = |address: &str| {
            let mut facts = locked(&link.facts);
            (facts.address, facts.health) = (Some(address.to_owned()), PeerHealth::Online);
        };
        let state = a.own_state(&session, &link.fingerprint);
        use_address(&slow);
        // Nobody is at the first one, which is no reason to give up.
        let nobody = "127.0.0.1:9".to_owned();
        link.prefer_faster(&[nobody.clone(), direct.clone()], &state).await;
        assert_eq!(link.address(), Some(direct.clone()));
        link.prefer_faster(&[nobody, slow], &state).await;
        assert_eq!(link.address(), Some(direct));
    }

    #[tokio::test]
    async fn older_runners_and_newer_ones_understand_each_other() {
        // What a runner sends that knows neither addresses nor MLX.
        let old = r#"{"name":"x","port":1,"snapshot":{"version":"","hardware":"","free_memory_bytes":1,
            "total_memory_bytes":2,"models":[],"active_requests":0},"peers":[]}"#;
        let state: PeerState = serde_json::from_str(old).unwrap();
        assert!(state.addresses.is_empty() && !state.snapshot.mlx_available);
        // Its requests say nothing about the parts of a call either.
        let asked =
            Generate { model: "m".into(), request: GenerateRequest::new(Prompt::Text("x".into())), call_parts: true };
        let mut old = serde_json::to_value(asked).unwrap();
        old.as_object_mut().unwrap().remove("call_parts").unwrap();
        assert!(!serde_json::from_value::<Generate>(old).unwrap().call_parts);
    }

    #[tokio::test]
    async fn only_who_understands_the_parts_of_a_call_gets_them() {
        let events = [
            EngineEvent::Started { prompt_tokens: 1, cached_tokens: 0 },
            EngineEvent::ToolCallStart { index: 0, id: "1".into(), name: "f".into() },
            EngineEvent::ToolCallDelta { index: 0, arguments: "{}".into() },
            EngineEvent::ToolCall(ToolInvocation::new("f", serde_json::Map::new())),
        ];
        for (call_parts, expected) in [(true, 4), (false, 2)] {
            let events = Box::pin(futures_util::stream::iter(events.clone().map(Ok)));
            let stream = ManagedStream::from_peer(events, "m", EngineKind::Ggml, "p", None);
            let lines = Lines { stream, call_parts, _guard: CancellationToken::new().drop_guard() };
            let lines: Vec<_> = lines.map(|line| String::from_utf8(line.unwrap().to_vec()).unwrap()).collect().await;
            assert_eq!(lines.len(), expected);
            assert!(lines[0].contains("started") && lines[expected - 1].contains("\"tool_call\""), "{lines:?}");
        }
    }
}
