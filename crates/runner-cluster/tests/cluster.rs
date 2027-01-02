//! Several nodes in one process, connected through real sockets and running a real model.

#[path = "../../runner-engine/tests/common/mod.rs"]
mod common;

use async_trait::async_trait;
use common::{Answer, collect, continue_text, write_gguf, write_mlx_layers};
use futures_util::StreamExt;
use runner_cluster::identity::Identity;
use runner_cluster::{
    ChildProgram, Cluster, ClusterConfig, ClusterError, ModelBrief, NodeHost, NodeSnapshot, PromptKey, Route,
    StageInfo, tls,
};
use runner_engine::*;
use runner_protocol::manage::*;
use runner_store::activity::ActivityLedger;
use runner_store::import::{ImportOptions, import};
use runner_store::library::ModelLibrary;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

const PROMPT: &str = "The computers in this room ";

/// What a test pretends about a node, so that the choice between nodes is known.
#[derive(Clone, Copy)]
struct Traits {
    decode_tps: f64,
    fits: bool,
    mlx: bool,
}

struct Host {
    library: ModelLibrary,
    manager: EngineManager,
    traits: Mutex<Traits>,
    answered: AtomicU32,
}

#[async_trait]
impl NodeHost for Host {
    fn snapshot(&self) -> NodeSnapshot {
        let traits = *self.traits.lock().unwrap();
        let loaded = self.manager.loaded();
        let brief = |model: InstalledModel| ModelBrief {
            loaded: true,
            slots: 2,
            active: loaded.iter().find(|m| m.id == model.id).map_or(0, |m| m.active_requests),
            decode_tps: Some(traits.decode_tps),
            prefill_tps: None,
            fits: traits.fits,
            needed_bytes: model.total_bytes,
            total_bytes: model.total_bytes,
            format: Some(model.format),
            embeddings: false,
            id: model.id,
        };
        NodeSnapshot {
            version: "test".into(),
            hardware: "test".into(),
            free_memory_bytes: 8 << 30,
            total_memory_bytes: 16 << 30,
            models: self.library.list().unwrap().into_iter().map(brief).collect(),
            active_requests: self.manager.load().0,
            mlx_available: traits.mlx,
        }
    }

    fn library(&self) -> &ModelLibrary {
        &self.library
    }

    fn installed(&self, model: &str) -> Option<InstalledModel> {
        self.library.find(model, None).unwrap()
    }

    async fn generate(
        &self,
        model: &str,
        request: GenerateRequest,
        cancel: CancellationToken,
        options: RunOptions,
    ) -> Result<ManagedStream, EngineError> {
        self.answered.fetch_add(1, Ordering::SeqCst);
        let model = self.installed(model).ok_or_else(|| EngineError::InvalidRequest("no such model".into()))?;
        self.manager.generate(&ModelSpec::from_installed(&model)?, request, cancel, options).await
    }

    async fn embed(&self, model: &str, request: EmbedRequest, options: RunOptions) -> Result<Embeddings, EngineError> {
        let model = self.installed(model).ok_or_else(|| EngineError::InvalidRequest("no such model".into()))?;
        self.manager.embed(&ModelSpec::from_installed(&model)?, request, options).await
    }
}

struct Node {
    dir: tempfile::TempDir,
    host: Arc<Host>,
    cluster: Arc<Cluster>,
    ledger: Arc<ActivityLedger>,
}

/// Whether tests run MLX models. On an Apple silicon Mac without the library they fail, because
/// they would check nothing.
const CAN_RUN_MLX: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));

/// The last argument of a process that runs a model.
const ENGINE: &str = "run-a-model-for-another-process";

/// Starts this test program again, as a worker or as an engine. The test harness takes the last
/// argument, which for a worker is its address, for the name of one more test, and finds none.
fn program() -> ChildProgram {
    let only = |test: &str| ["--ignored", "--exact", "--nocapture", test].map(str::to_owned).to_vec();
    let engine_args = [only("engine_process"), vec![ENGINE.to_owned()]].concat();
    ChildProgram { program: std::env::current_exe().unwrap(), worker_args: only("worker_process"), engine_args }
}

#[test]
#[ignore = "started by the split test, in a process of its own"]
fn worker_process() {
    let address = std::env::args().next_back().filter(|last| last.parse::<SocketAddr>().is_ok());
    if let Some(address) = address {
        panic!("{}", ggml::share_devices(&address).unwrap_err());
    }
}

#[tokio::test]
#[ignore = "started by the split test, in a process of its own"]
async fn engine_process() {
    if std::env::args().any(|arg| arg == ENGINE) {
        isolated::serve(tokio::io::stdin(), tokio::io::stdout()).await;
    }
}

impl Node {
    async fn start(name: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let library = ModelLibrary::open(dir.path().join("models")).unwrap();
        let ledger = Arc::new(ActivityLedger::in_memory().unwrap());
        let config = GgmlConfig { slots: 2, ..Default::default() };
        let engines: Vec<Arc<dyn InferenceEngine>> =
            vec![Arc::new(GgmlEngine::new(config)), Arc::new(MlxEngine::new(MlxConfig::default()))];
        let manager = EngineManager::with_engines(ManagerConfig::default(), engines);
        let traits = Mutex::new(Traits { decode_tps: 50.0, fits: true, mlx: mlx::is_available() });
        let host = Arc::new(Host { library, manager, traits, answered: AtomicU32::new(0) });
        let config = ClusterConfig {
            listen: SocketAddr::from(([127, 0, 0, 1], 0)),
            discovery: false,
            heartbeat: Duration::from_millis(100),
            activity: Some(ledger.clone()),
            worker_port: 0,
            ..ClusterConfig::new(dir.path().join("cluster"), name.into(), program())
        };
        let cluster = Cluster::open(config, host.clone()).await.unwrap();
        cluster.enable().await.unwrap();
        Self { dir, host, cluster, ledger }
    }

    fn install(&self, id: &str, seed: u64) {
        let path = self.dir.path().join(format!("{seed}.gguf"));
        write_gguf(&path, seed);
        import(&self.host.library, &path, &ImportOptions { id: Some(id.into()), link: false, mmproj: None }).unwrap();
    }

    fn install_mlx(&self, id: &str, seed: u64, layers: usize) {
        let path = self.dir.path().join(format!("{seed}-mlx"));
        std::fs::create_dir_all(&path).unwrap();
        write_mlx_layers(&path, seed, layers);
        import(&self.host.library, &path, &ImportOptions { id: Some(id.into()), link: false, mmproj: None }).unwrap();
    }

    fn address(&self) -> String {
        self.cluster.address().unwrap().to_string()
    }

    fn describe(&self, name: &str) -> Option<ClusterPeer> {
        self.cluster.state().peers.into_iter().find(|peer| peer.name == name)
    }

    fn is_online(&self, name: &str) -> bool {
        self.describe(name).is_some_and(|peer| peer.health != PeerHealth::Offline)
    }

    fn sees(&self, name: &str, model: &str) -> bool {
        self.describe(name).is_some_and(|peer| peer.installed_models.iter().any(|id| id == model))
    }

    fn set(&self, decode_tps: f64, fits: bool) {
        let mut traits = self.host.traits.lock().unwrap();
        (traits.decode_tps, traits.fits) = (decode_tps, fits);
    }

    fn set_mlx(&self, available: bool) {
        self.host.traits.lock().unwrap().mlx = available;
    }

    fn split(&self, model: &str, mode: SplitKind) {
        self.cluster.set_placement(model, Placement::Split { mode }).unwrap();
    }

    fn worker(&self, peer: &str) -> Option<String> {
        self.describe(peer)?.worker_address
    }

    /// Weights that another computer has sent and that are still on the disk.
    fn leftovers(&self) -> usize {
        std::fs::read_dir(self.dir.path().join("cluster/stages")).map_or(0, Iterator::count)
    }

    async fn run(&self, model: &str, prompt: &str, tokens: u32) -> Result<Answer, EngineError> {
        let request = continue_text(prompt, tokens);
        let stream = self.cluster.generate(model, request, CancellationToken::new(), KeepLoaded::Unchanged).await?;
        collect(Box::pin(stream)).await
    }

    fn answered(&self) -> u32 {
        self.host.answered.load(Ordering::SeqCst)
    }

    async fn ask(&self, model: &str, prompt: &str, tokens: u32) -> Result<(String, Option<String>), EngineError> {
        let request = continue_text(prompt, tokens);
        let stream = self.cluster.generate(model, request, CancellationToken::new(), KeepLoaded::Unchanged).await?;
        let peer = stream.peer().map(str::to_owned);
        Ok((collect(Box::pin(stream)).await?.text, peer))
    }
}

async fn until(what: &str, condition: impl Fn() -> bool) {
    let began = Instant::now();
    while !condition() {
        assert!(began.elapsed() < Duration::from_secs(20), "this never happened: {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn pair(host: &Node, guest: &Node) {
    let pin = host.cluster.open_pairing().unwrap().pin;
    guest.cluster.pair(&host.address(), &pin).await.unwrap();
}

async fn two_nodes() -> (Node, Node) {
    let (a, b) = tokio::join!(Node::start("alpha"), Node::start("beta"));
    pair(&a, &b).await;
    until("both are online", || a.is_online("beta") && b.is_online("alpha")).await;
    (a, b)
}

#[tokio::test]
async fn two_nodes_pair_with_a_pin_and_part_again() {
    let (a, b) = tokio::join!(Node::start("alpha"), Node::start("beta"));
    assert!(matches!(b.cluster.pair(&a.address(), "123456").await, Err(ClusterError::NotPairing)));
    let pin = a.cluster.open_pairing().unwrap().pin;
    let wrong = format!("{:06}", (pin.parse::<u32>().unwrap() + 1) % 1_000_000);
    assert!(matches!(b.cluster.pair(&a.address(), &wrong).await, Err(ClusterError::WrongPin)));
    assert!(a.cluster.state().peers.is_empty() && b.cluster.state().peers.is_empty());
    assert!(matches!(a.cluster.pair(&a.address(), &pin).await, Err(ClusterError::Invalid(_))));

    let peer = b.cluster.pair(&a.address(), &pin).await.unwrap();
    assert_eq!((peer.name.as_str(), &peer.fingerprint), ("alpha", &a.cluster.identity().fingerprint));
    until("both are online", || a.is_online("beta") && b.is_online("alpha")).await;
    let seen = a.describe("beta").unwrap();
    assert_eq!((seen.free_memory_bytes, seen.total_memory_bytes), (8 << 30, 16 << 30));
    assert!(seen.round_trip_ms.unwrap() > 0.0 && seen.last_seen_ms > 0);
    assert!(a.cluster.state().pairing.is_none());

    // It is still known after a restart.
    b.cluster.shut_down().await;
    until("alpha notices", || !a.is_online("beta")).await;
    b.cluster.enable().await.unwrap();
    until("beta finds alpha again", || b.is_online("alpha")).await;

    b.cluster.unpair("alpha").await.unwrap();
    until("alpha was told", || a.cluster.state().peers.is_empty()).await;
    assert!(b.cluster.state().peers.is_empty());
}

#[tokio::test]
async fn a_computer_that_is_not_paired_gets_nothing() {
    let (a, b) = two_nodes().await;
    let stranger = Identity::load_or_create(&a.dir.path().join("stranger")).unwrap();
    let url = format!("https://{}/peer/v1/state", a.address());
    let client = |identity: &Identity| {
        let expected = tls::only(&a.cluster.identity().fingerprint);
        let config = tls::client_config(identity, expected, b"http/1.1").unwrap();
        reqwest::Client::builder().tls_backend_preconfigured(config).no_proxy().build().unwrap()
    };
    let known = client(b.cluster.identity());
    // The same request is understood if it comes from a paired computer.
    assert_eq!(known.post(&url).body("{}").send().await.unwrap().status(), 415);
    assert!(client(&stranger).post(&url).body("{}").send().await.is_err());
    // Without TLS there is no answer at all.
    let plain = reqwest::Client::builder().no_proxy().build().unwrap();
    assert!(plain.post(url.replace("https", "http")).send().await.is_err());

    // The connection of a removed peer is of no use to it any more.
    a.cluster.unpair("beta").await.unwrap();
    let after = known.post(&url).body("{}").send().await;
    assert!(after.is_err() || after.unwrap().status() == 403);
}

#[tokio::test]
async fn peers_introduce_each_other_but_not_those_who_were_removed() {
    let (a, b) = two_nodes().await;
    let c = Node::start("gamma").await;
    pair(&b, &c).await;
    until("alpha and gamma know each other", || a.is_online("gamma") && c.is_online("alpha")).await;
    let trusted = |node: &Node| node.cluster.state().peers.len();
    assert_eq!((trusted(&a), trusted(&b), trusted(&c)), (2, 2, 2));

    a.cluster.unpair("gamma").await.unwrap();
    until("gamma was told", || trusted(&c) == 1).await;
    // Beta still knows both, and goes on to mention them.
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!((trusted(&a), trusted(&b), trusted(&c)), (1, 2, 1));
}

#[tokio::test]
async fn requests_go_to_the_faster_peer_and_conversations_stay_there() {
    let (a, b) = two_nodes().await;
    a.install("tiny:1", 7);
    b.install("tiny:1", 7);
    b.install("remote:1", 8);
    b.set(500.0, true);
    until("alpha sees the models", || {
        a.sees("beta", "remote:1") && a.describe("beta").unwrap().decode_tps == Some(500.0)
    })
    .await;

    let (text, peer) = a.ask("tiny:1", PROMPT, 20).await.unwrap();
    assert_eq!((text.len(), peer.as_deref(), a.answered(), b.answered()), (20, Some("beta"), 0, 1));
    // Whoever asks beta gets the answer from beta.
    assert_eq!(b.ask("tiny:1", PROMPT, 20).await.unwrap(), (text.clone(), None));
    let records = a.ledger.summary(0, 10).unwrap().recent;
    assert_eq!((records.len(), records[0].peer_node.as_deref(), records[0].completion_tokens), (1, Some("beta"), 20));

    // A model that is only there works too, and so do errors.
    assert_eq!(a.ask("remote:1", PROMPT, 5).await.unwrap().1.as_deref(), Some("beta"));
    assert!(matches!(a.ask("remote:1", "", 5).await, Err(EngineError::InvalidRequest(_))));

    a.cluster.set_placement("tiny:1", Placement::LocalOnly).unwrap();
    assert_eq!(a.ask("tiny:1", PROMPT, 20).await.unwrap(), (text, None));
    a.cluster.set_placement("tiny:1", Placement::Auto).unwrap();

    // Both are equally fast now, so the prefix decides.
    let long = "What was said before in a long conversation. ".repeat(12);
    assert_eq!(a.ask("tiny:1", &long, 5).await.unwrap().1.as_deref(), Some("beta"));
    b.set(50.0, true);
    until("alpha sees the new speed", || a.describe("beta").unwrap().decode_tps == Some(50.0)).await;
    assert_eq!(a.ask("tiny:1", &format!("{long} And then"), 5).await.unwrap().1.as_deref(), Some("beta"));
    assert_eq!(a.ask("tiny:1", &"Something else entirely. ".repeat(12), 5).await.unwrap().1, None);

    // Whoever stops reading stops the peer.
    let request = continue_text(PROMPT, 1500);
    let mut stream =
        a.cluster.generate("remote:1", request, CancellationToken::new(), KeepLoaded::Unchanged).await.unwrap();
    while !matches!(stream.next().await, Some(Ok(EngineEvent::Content(_)))) {}
    drop(stream);
    until("beta is idle", || b.host.manager.load() == (0, 0)).await;
}

#[tokio::test]
async fn a_lost_peer_ends_the_answer_with_its_name_and_others_take_over() {
    let (a, b) = two_nodes().await;
    a.install("tiny:1", 7);
    b.install("tiny:1", 7);
    b.set(500.0, true);
    until("alpha sees the model", || a.sees("beta", "tiny:1") && a.describe("beta").unwrap().decode_tps == Some(500.0))
        .await;
    let request = continue_text(PROMPT, 1900);
    let mut stream =
        a.cluster.generate("tiny:1", request, CancellationToken::new(), KeepLoaded::Unchanged).await.unwrap();
    assert_eq!(stream.peer(), Some("beta"));
    while !matches!(stream.next().await, Some(Ok(EngineEvent::Content(_)))) {}
    b.cluster.shut_down().await;
    let error = tokio::time::timeout(Duration::from_secs(10), collect(Box::pin(stream))).await.unwrap().unwrap_err();
    assert!(matches!(&error, EngineError::PeerLost { peer, .. } if peer == "beta"), "{error}");
    assert_eq!(a.ledger.summary(0, 10).unwrap().errors, 1);
    // The next request does not wait for the peer.
    assert_eq!(a.ask("tiny:1", PROMPT, 5).await.unwrap().1, None);
    until("beta counts as offline", || !a.is_online("beta")).await;
}

#[tokio::test]
async fn a_model_is_sent_to_a_peer_and_works_there() {
    let (a, b) = two_nodes().await;
    a.install("tiny:1", 7);
    let started = a.cluster.send("tiny:1", "beta").unwrap();
    assert_eq!((started.model_id.as_str(), started.peer.as_str()), ("tiny:1", "beta"));
    until("the model has arrived", || a.cluster.transfers()[0].state.is_final()).await;
    let done = &a.cluster.transfers()[0];
    assert_eq!((done.state, done.sent_bytes, &done.error), (DownloadState::Completed, done.total_bytes, &None));
    let (there, here) = (b.host.installed("tiny:1").unwrap(), a.host.installed("tiny:1").unwrap());
    let bytes = |model: &InstalledModel| std::fs::read(Path::new(&model.path).join(&model.files[0].name)).unwrap();
    assert_eq!(bytes(&there), bytes(&here));
    assert!(there.files[0].sha256.is_some());
    assert_eq!(b.ask("tiny:1", PROMPT, 20).await.unwrap().0, a.ask("tiny:1", PROMPT, 20).await.unwrap().0);
    assert!(matches!(a.cluster.send("none:1", "beta"), Err(ClusterError::Invalid(_))));
    assert!(matches!(a.cluster.send("tiny:1", "nobody"), Err(ClusterError::UnknownPeer(_))));
}

#[tokio::test]
async fn a_split_model_gives_the_same_answer_and_names_a_lost_peer() {
    let (a, b) = two_nodes().await;
    a.install("tiny:1", 7);
    let (expected, _) = a.ask("tiny:1", PROMPT, 40).await.unwrap();
    a.host.manager.unload("tiny:1").await;
    // Automatically, a model is split only if no computer has room for all of it.
    let route = || a.cluster.route("tiny:1", &PromptKey::default(), &[]).unwrap();
    assert_eq!(route(), Route::Local);
    a.set(50.0, false);
    assert_eq!(route(), Route::Split(SplitKind::Pipeline));
    a.cluster.set_placement("tiny:1", Placement::Split { mode: SplitKind::Tensor }).unwrap();
    assert_eq!(route(), Route::Split(SplitKind::Tensor));
    a.cluster.set_placement("tiny:1", Placement::Split { mode: SplitKind::Pipeline }).unwrap();
    assert_eq!(a.ask("tiny:1", PROMPT, 40).await.unwrap().0, expected);
    let worker = a.describe("beta").unwrap().worker_address;
    assert!(worker.is_some_and(|address| address.starts_with("127.0.0.1:")));
    // The model stays loaded, so the second request is quick.
    let loaded = a.host.manager.loaded();
    assert_eq!(a.ask("tiny:1", PROMPT, 40).await.unwrap().0, expected);
    assert_eq!(a.host.manager.loaded()[0].loaded_at_ms, loaded[0].loaded_at_ms);

    let request = continue_text(PROMPT, 1900);
    let mut stream =
        a.cluster.generate("tiny:1", request, CancellationToken::new(), KeepLoaded::Unchanged).await.unwrap();
    while !matches!(stream.next().await, Some(Ok(EngineEvent::Content(_)))) {}
    b.cluster.shut_down().await;
    let error = tokio::time::timeout(Duration::from_secs(20), collect(Box::pin(stream))).await.unwrap().unwrap_err();
    assert!(matches!(&error, EngineError::PeerLost { peer, .. } if peer == "beta"), "{error}");
    // Without its peer the model runs here again.
    until("beta counts as offline", || !a.is_online("beta")).await;
    assert_eq!(a.ask("tiny:1", PROMPT, 40).await.unwrap().0, expected);
}

// ---------------------------------------------------------------- MLX models on several Macs

/// What the model says when one computer has all of it.
async fn alone(node: &Node, model: &str, prompt: &str, tokens: u32) -> String {
    node.cluster.set_placement(model, Placement::LocalOnly).unwrap();
    let text = node.run(model, prompt, tokens).await.unwrap().text;
    node.host.manager.unload(model).await;
    text
}

#[tokio::test]
async fn an_mlx_model_on_two_computers_gives_the_same_answer_with_and_without_a_copy_there() {
    if !CAN_RUN_MLX {
        return;
    }
    let (a, b) = two_nodes().await;
    a.install_mlx("tiny:1", 7, 5);
    let expected = alone(&a, "tiny:1", PROMPT, 60).await;
    a.split("tiny:1", SplitKind::Pipeline);

    // Beta does not have the model, so it gets its layers and deletes them again.
    assert_eq!(a.run("tiny:1", PROMPT, 60).await.unwrap().text, expected);
    let there = b.cluster.stages();
    let [StageInfo { leader, model, layers, memory_bytes, sequences, received }] = &there[..] else {
        panic!("{there:?}")
    };
    assert_eq!((leader.as_str(), model.as_str(), *received, *sequences), ("alpha", "tiny:1", true, 1));
    assert!(layers.start > 0 && layers.end == 5 && *memory_bytes > 0, "{there:?}");
    assert_eq!(a.worker("beta"), Some(format!("mlx:{}..5", layers.start)));
    assert_eq!((a.leftovers(), b.leftovers(), b.host.library.list().unwrap().len()), (0, 0, 0));
    // Each computer counts what it has itself.
    let loaded = &a.host.manager.loaded()[0];
    let weights = std::fs::metadata(a.dir.path().join("7-mlx/model.safetensors")).unwrap().len();
    assert_eq!((loaded.engine, loaded.id.as_str()), (EngineKind::Mlx, "tiny:1"));
    let total = loaded.memory_bytes + memory_bytes;
    assert!(total <= weights && total + 16384 > weights, "{total} of {weights}");

    a.host.manager.unload("tiny:1").await;
    until("beta is free again", || b.cluster.stages().is_empty()).await;
    assert_eq!(a.worker("beta"), None);

    // Under another name and in another folder it is still the same model.
    b.install_mlx("copy:1", 7, 5);
    assert_eq!(a.run("tiny:1", PROMPT, 60).await.unwrap().text, expected);
    assert!(!b.cluster.stages()[0].received);
    a.host.manager.unload("tiny:1").await;
    until("beta is free again", || b.cluster.stages().is_empty()).await;

    // Other weights of the same shape are not.
    b.host.library.remove("copy:1", None).unwrap();
    b.install_mlx("tiny:1", 8, 5);
    assert_eq!(a.run("tiny:1", PROMPT, 60).await.unwrap().text, expected);
    assert!(b.cluster.stages()[0].received);
}

#[tokio::test]
async fn an_mlx_model_on_three_computers_gives_the_same_answer_and_ends_everywhere_with_a_lost_peer() {
    if !CAN_RUN_MLX {
        return;
    }
    let (a, b) = two_nodes().await;
    let c = Node::start("gamma").await;
    pair(&b, &c).await;
    until("all know each other", || a.is_online("gamma") && c.is_online("alpha")).await;
    a.install_mlx("tiny:1", 9, 4);
    b.install_mlx("tiny:1", 9, 4);
    let expected = alone(&a, "tiny:1", PROMPT, 60).await;
    a.split("tiny:1", SplitKind::Pipeline);
    assert_eq!(a.run("tiny:1", PROMPT, 60).await.unwrap().text, expected);
    let (at_b, at_c) = (b.cluster.stages().remove(0), c.cluster.stages().remove(0));
    assert_eq!((at_b.received, at_c.received), (false, true));
    let mut layers = [at_b.layers, at_c.layers];
    layers.sort_by_key(|layers| layers.start);
    assert!(layers[0].start > 0 && layers[0].end == layers[1].start && layers[1].end == 4, "{layers:?}");

    let request = continue_text(PROMPT, 1900);
    let mut stream =
        a.cluster.generate("tiny:1", request, CancellationToken::new(), KeepLoaded::Unchanged).await.unwrap();
    while !matches!(stream.next().await, Some(Ok(EngineEvent::Content(_)))) {}
    b.cluster.shut_down().await;
    let error = tokio::time::timeout(Duration::from_secs(10), collect(Box::pin(stream))).await.unwrap().unwrap_err();
    assert!(matches!(&error, EngineError::PeerLost { peer, .. } if peer == "beta"), "{error}");
    // Gamma did nothing wrong, but its layers are of no use any more.
    until("gamma is free again", || c.cluster.stages().is_empty()).await;
    until("alpha shows no workers", || a.worker("beta").is_none() && a.worker("gamma").is_none()).await;
    until("beta counts as offline", || !a.is_online("beta")).await;
    assert_eq!((b.leftovers(), c.leftovers()), (0, 0));
    // The two that are left can still do it.
    assert_eq!(a.run("tiny:1", PROMPT, 60).await.unwrap().text, expected);
    assert_eq!(c.cluster.stages().len(), 1);
    // And so can one.
    c.cluster.shut_down().await;
    until("gamma counts as offline", || !a.is_online("gamma")).await;
    assert_eq!(a.run("tiny:1", PROMPT, 60).await.unwrap().text, expected);
}

#[tokio::test]
async fn conversations_with_a_split_mlx_model_reuse_what_is_cached_on_all_computers() {
    if !CAN_RUN_MLX {
        return;
    }
    let (a, b) = two_nodes().await;
    a.install_mlx("tiny:1", 11, 4);
    // More than one piece, so that a prompt can be given up in the middle.
    let long = "What was said before in a long conversation. ".repeat(30);
    let mut expected = Vec::new();
    let turns = |first: &str| [long.clone(), format!("{long}{first} And then"), format!("{long}Or not"), "New".into()];
    let first = alone(&a, "tiny:1", &long, 30).await;
    for prompt in turns(&first) {
        expected.push(alone(&a, "tiny:1", &prompt, 30).await);
    }

    a.split("tiny:1", SplitKind::Pipeline);
    let sequences = || b.cluster.stages()[0].sequences;
    let mut cached = Vec::new();
    for (prompt, expected) in turns(&first).iter().zip(&expected) {
        let answer = a.run("tiny:1", prompt, 30).await.unwrap();
        assert_eq!(&answer.text, expected);
        cached.push(answer.cached as usize);
    }
    // The second turn continues the first one, and the third one shares its beginning.
    assert!(cached[0] == 0 && cached[1] >= long.len() + 29 && cached[2] >= long.len(), "{cached:?}");
    assert_eq!((cached[3], sequences()), (0, 3));

    // Someone who stops reading leaves a cache that is still right.
    let stop = CancellationToken::new();
    let request = continue_text(&long, 1900 - long.len() as u32);
    let mut stream = a.cluster.generate("tiny:1", request, stop.clone(), KeepLoaded::Unchanged).await.unwrap();
    while !matches!(stream.next().await, Some(Ok(EngineEvent::Content(_)))) {}
    stop.cancel();
    assert_eq!(collect(Box::pin(stream)).await.unwrap_err(), EngineError::Cancelled);
    assert_eq!(a.run("tiny:1", &long, 30).await.unwrap().text, expected[0]);

    // Several at once take turns, and only as many are kept as there is room for.
    let prompts: Vec<String> = (0..9).map(|n| format!("{n} {PROMPT}")).collect();
    let answers = futures_util::future::join_all(prompts.iter().map(|prompt| a.run("tiny:1", prompt, 20))).await;
    let kept = a.host.manager.loaded()[0].slots as usize;
    until("the peer forgets the others", || sequences() == kept).await;
    a.host.manager.unload("tiny:1").await;
    until("beta is free again", || b.cluster.stages().is_empty()).await;
    for (prompt, answer) in prompts.iter().zip(answers).take(3) {
        assert_eq!(answer.unwrap().text, alone(&a, "tiny:1", prompt, 20).await);
    }
}

/// Stands between two computers. Once it is pulled, connections stay open but carry nothing.
struct Cable {
    address: String,
    pulled: CancellationToken,
}

impl Cable {
    async fn to(target: String) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let pulled = CancellationToken::new();
        let state = pulled.clone();
        tokio::spawn(async move {
            while let Ok((mut near, _)) = listener.accept().await {
                let (target, pulled) = (target.clone(), state.clone());
                tokio::spawn(async move {
                    let mut far = tokio::net::TcpStream::connect(target).await.unwrap();
                    tokio::select! {
                        biased;
                        () = pulled.cancelled() => std::future::pending::<()>().await,
                        _ = tokio::io::copy_bidirectional(&mut near, &mut far) => {}
                    }
                });
            }
        });
        Self { address, pulled }
    }
}

#[tokio::test]
async fn a_pulled_cable_ends_the_answer_although_the_peer_is_still_reachable() {
    if !CAN_RUN_MLX {
        return;
    }
    let (a, b) = tokio::join!(Node::start("alpha"), Node::start("beta"));
    let cable = Cable::to(b.address()).await;
    let pin = b.cluster.open_pairing().unwrap().pin;
    a.cluster.pair(&cable.address, &pin).await.unwrap();
    until("both are online", || a.is_online("beta") && b.is_online("alpha")).await;
    assert_eq!(a.describe("beta").unwrap().address, cable.address);
    a.install_mlx("tiny:1", 13, 3);
    let expected = alone(&a, "tiny:1", PROMPT, 30).await;
    a.split("tiny:1", SplitKind::Pipeline);
    let request = continue_text(PROMPT, 1900);
    let mut stream =
        a.cluster.generate("tiny:1", request, CancellationToken::new(), KeepLoaded::Unchanged).await.unwrap();
    while !matches!(stream.next().await, Some(Ok(EngineEvent::Content(_)))) {}

    cable.pulled.cancel();
    let error = tokio::time::timeout(Duration::from_secs(30), collect(Box::pin(stream))).await.unwrap().unwrap_err();
    assert!(matches!(&error, EngineError::PeerLost { peer, .. } if peer == "beta"), "{error}");
    // Beta notices by itself as well, since nobody can tell it.
    until("beta is free again", || b.cluster.stages().is_empty()).await;
    // The other way to beta still works.
    until("beta is reached directly", || a.describe("beta").unwrap().address == b.address()).await;
    assert_eq!(a.run("tiny:1", PROMPT, 30).await.unwrap().text, expected);
}

#[tokio::test]
async fn an_mlx_model_is_split_only_if_no_computer_has_room_for_it() {
    let (a, b) = two_nodes().await;
    a.install_mlx("tiny:1", 7, 3);
    a.install("words:1", 7);
    let settle = |fits: bool, mlx: bool| {
        a.set(50.0, fits);
        [&a, &b].iter().for_each(|node| node.set_mlx(mlx));
    };
    let route = |model: &str| a.cluster.route(model, &PromptKey::default(), &[]);
    let refused = |model: &str| match route(model) {
        Err(EngineError::UnsupportedModel { engine: EngineKind::Mlx, model, reason }) => {
            assert_eq!(model, "tiny:1");
            reason
        }
        other => panic!("{other:?}"),
    };
    let free = || a.cluster.free_mlx_bytes();
    settle(true, true);
    until("alpha sees that beta has MLX", || free() == 8 << 30).await;
    assert_eq!(route("tiny:1").unwrap(), Route::Local);
    settle(false, true);
    assert_eq!(route("tiny:1").unwrap(), Route::Split(SplitKind::Pipeline));
    // A copy on a computer that has room for all of it is better than any split.
    b.install_mlx("tiny:1", 7, 3);
    until("alpha sees the copy", || a.sees("beta", "tiny:1")).await;
    assert!(matches!(route("tiny:1").unwrap(), Route::Peer(_)));

    a.split("tiny:1", SplitKind::Pipeline);
    assert_eq!(route("tiny:1").unwrap(), Route::Split(SplitKind::Pipeline));
    a.split("tiny:1", SplitKind::Tensor);
    let reason = refused("tiny:1");
    assert!(reason.contains("split-pipeline") && reason.contains("GGUF"), "{reason}");
    for mode in [SplitKind::Tensor, SplitKind::Pipeline] {
        a.split("words:1", mode);
        assert_eq!(route("words:1").unwrap(), Route::Split(mode));
    }

    // Without MLX on the peer, only GGUF models can be split.
    a.split("tiny:1", SplitKind::Pipeline);
    b.set_mlx(false);
    until("alpha sees that beta has no MLX", || free() == 0).await;
    let reason = refused("tiny:1");
    assert!(reason.contains("paired Apple silicon Mac") && reason.contains("mlx-c"), "{reason}");
    assert_eq!(route("words:1").unwrap(), Route::Split(SplitKind::Pipeline));
    b.set(50.0, false);
    a.cluster.set_placement("tiny:1", Placement::Auto).unwrap();
    until("nobody has room", || matches!(route("tiny:1").unwrap(), Route::Local)).await;

    // Nor without it here.
    settle(false, true);
    a.set_mlx(false);
    a.split("tiny:1", SplitKind::Pipeline);
    let reason = refused("tiny:1");
    assert!(reason.contains("this computer") && reason.contains("GGUF"), "{reason}");
}

/// Compares a real model on one and on several computers. Name its folder like this:
/// `RUNNER_MLX_MODEL=/path/to/model cargo test -p runner-cluster --test cluster real_mlx -- --ignored --nocapture`
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs a downloaded model"]
async fn a_real_mlx_model_gives_the_same_answer_on_several_computers() {
    let folder = std::env::var("RUNNER_MLX_MODEL").expect("RUNNER_MLX_MODEL names the folder of an MLX model");
    let (a, b) = two_nodes().await;
    let c = Node::start("gamma").await;
    import(&a.host.library, Path::new(&folder), &ImportOptions { id: Some("real:1".into()), link: true, mmproj: None })
        .unwrap();
    import(&b.host.library, Path::new(&folder), &ImportOptions { id: Some("real:1".into()), link: true, mmproj: None })
        .unwrap();
    let story = "The lighthouse keeper wrote down every ship that passed, and what the weather was like. ".repeat(80);
    let prompts = ["The largest planet that circles the sun is", "def fibonacci(n):\n", &story];

    let measure = async |place: &str| {
        let mut texts = Vec::new();
        for prompt in prompts {
            let answer = a.run("real:1", prompt, 96).await.unwrap();
            let (usage, timings) = (&answer.outcome.usage, &answer.outcome.timings);
            println!("{place}: {} + {} tokens, {timings:?}", usage.prompt_tokens, usage.completion_tokens);
            texts.push(answer.text);
        }
        a.host.manager.unload("real:1").await;
        texts
    };
    a.cluster.set_placement("real:1", Placement::LocalOnly).unwrap();
    let expected = measure("one computer").await;
    println!("{expected:?}");
    a.split("real:1", SplitKind::Pipeline);
    assert_eq!(measure("two computers, both with the model").await, expected);
    pair(&b, &c).await;
    until("all know each other", || a.is_online("gamma") && c.is_online("alpha")).await;
    assert_eq!(measure("three computers, one without the model").await, expected);
    until("the others are free again", || b.cluster.stages().is_empty() && c.cluster.stages().is_empty()).await;
    assert_eq!(c.leftovers(), 0);
}
