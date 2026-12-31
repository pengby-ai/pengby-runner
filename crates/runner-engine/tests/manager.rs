//! Runs the manager with real engines and small random models.

mod common;

use async_trait::async_trait;
use common::*;
use futures_util::StreamExt;
use futures_util::future::join_all;
use runner_engine::*;
use runner_protocol::manage::{EngineChoice, EngineKind, EngineStatus, ModelFormat, RequestStatus};
use runner_store::activity::ActivityLedger;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// The GGUF engine, with a count of how often it loads a model.
struct Counting {
    engine: GgmlEngine,
    loads: AtomicU32,
}

#[async_trait]
impl InferenceEngine for Counting {
    fn kind(&self) -> EngineKind {
        self.engine.kind()
    }
    fn status(&self) -> EngineStatus {
        self.engine.status()
    }
    fn check(&self, model: &ModelSpec) -> Result<()> {
        self.engine.check(model)
    }
    async fn memory_needed(&self, model: &ModelSpec) -> u64 {
        self.engine.memory_needed(model).await
    }
    async fn load(&self, model: &ModelSpec) -> Result<Arc<dyn ModelSession>> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        // Long enough for all requests of a test to arrive.
        tokio::time::sleep(Duration::from_millis(100)).await;
        self.engine.load(model).await
    }
}

fn counting(slots: u32) -> Arc<Counting> {
    Arc::new(Counting { engine: GgmlEngine::new(GgmlConfig { slots, ..Default::default() }), loads: AtomicU32::new(0) })
}

fn model(dir: &Path, id: &str) -> ModelSpec {
    let path = dir.join(format!("{id}.gguf"));
    if !path.exists() {
        write_gguf(&path, 7);
    }
    ModelSpec { id: id.into(), ..spec(ModelFormat::Gguf, path) }
}

fn ids(manager: &EngineManager) -> Vec<String> {
    manager.loaded().into_iter().map(|model| model.id).collect()
}

async fn ask(manager: &EngineManager, model: &ModelSpec, text: &str, tokens: u32) -> Result<Answer> {
    let cancel = CancellationToken::new();
    let stream = manager.generate(model, continue_text(text, tokens), cancel, RunOptions::default()).await?;
    collect(stream.boxed()).await
}

async fn eventually(what: &str, check: impl Fn() -> bool) {
    for _ in 0..200 {
        if check() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("never happened: {what}");
}

#[tokio::test]
async fn requests_at_the_same_time_share_one_load() {
    let dir = tempfile::tempdir().unwrap();
    let engine = counting(2);
    let manager = EngineManager::with_engines(ManagerConfig::default(), vec![engine.clone()]);
    let tiny = model(dir.path(), "tiny");
    let answers = join_all((0..6).map(|_| ask(&manager, &tiny, "the same", 10))).await;
    let first = answers[0].as_ref().unwrap().text.clone();
    assert!(answers.iter().all(|answer| answer.as_ref().unwrap().text == first));
    assert_eq!(engine.loads.load(Ordering::SeqCst), 1);
    assert_eq!((ids(&manager), manager.load()), (vec!["tiny".to_owned()], (0, 0)));

    // The first caller leaves while the model loads. The others still get their answer.
    manager.unload("TINY").await;
    let cancel = CancellationToken::new();
    let leaving = manager.generate(&tiny, continue_text("x", 5), cancel.clone(), RunOptions::default());
    let (left, stayed, ()) = tokio::join!(leaving, ask(&manager, &tiny, "the same", 10), async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel.cancel();
    });
    assert_eq!(left.err(), Some(EngineError::Cancelled));
    assert_eq!(stayed.unwrap().text, first);
    assert_eq!(engine.loads.load(Ordering::SeqCst), 2);

    // A failed load is an error for everyone who waits, and does not stick.
    let broken = ModelSpec { path: dir.path().join("none.gguf"), ..model(dir.path(), "broken") };
    let failed = join_all((0..3).map(|_| ask(&manager, &broken, "x", 1))).await;
    assert!(failed.iter().all(|result| matches!(result, Err(EngineError::Load { .. }))));
    assert_eq!(engine.loads.load(Ordering::SeqCst), 3);
    assert!(ask(&manager, &model(dir.path(), "broken"), "x", 1).await.is_ok());
}

#[tokio::test]
async fn the_least_recently_used_model_makes_room() {
    let dir = tempfile::tempdir().unwrap();
    let size = {
        let session = GgmlEngine::new(GgmlConfig::default()).load(&model(dir.path(), "a")).await.unwrap();
        let bytes = session.info().memory_bytes;
        session.unload().await;
        bytes
    };
    let config = ManagerConfig { memory_limit: Some(size * 2 + size / 2), ..Default::default() };
    let manager = EngineManager::with_engines(config, vec![counting(2)]);
    let [a, b, c] = ["a", "b", "c"].map(|id| model(dir.path(), id));
    ask(&manager, &a, "x", 1).await.unwrap();
    ask(&manager, &b, "x", 1).await.unwrap();
    ask(&manager, &a, "x", 1).await.unwrap();
    ask(&manager, &c, "x", 1).await.unwrap();
    assert_eq!(ids(&manager), ["a", "c"]);

    // A model that is answering stays, although it was used before the other one.
    let mut busy =
        manager.generate(&a, continue_text("x", 1900), CancellationToken::new(), RunOptions::default()).await.unwrap();
    busy.next().await.unwrap().unwrap();
    ask(&manager, &c, "x", 1).await.unwrap();
    assert_eq!(manager.load().0, 1);
    ask(&manager, &b, "x", 1).await.unwrap();
    assert_eq!(ids(&manager), ["a", "b"]);
    drop(busy);
    eventually("the request is over", || manager.load() == (0, 0)).await;
}

#[tokio::test]
async fn a_new_model_waits_until_a_busy_one_is_done() {
    let dir = tempfile::tempdir().unwrap();
    let config = ManagerConfig { max_loaded: Some(1), ..Default::default() };
    let manager = EngineManager::with_engines(config, vec![counting(1)]);
    let (a, b) = (model(dir.path(), "a"), model(dir.path(), "b"));
    let busy =
        manager.generate(&a, continue_text("x", 300), CancellationToken::new(), RunOptions::default()).await.unwrap();
    let (first, second) = tokio::join!(collect(busy.boxed()), ask(&manager, &b, "x", 3));
    assert_eq!((first.unwrap().text.len(), second.unwrap().text.len()), (300, 3));
    assert_eq!(ids(&manager), ["b"]);
}

#[tokio::test]
async fn idle_models_go_after_their_time() {
    let dir = tempfile::tempdir().unwrap();
    let config = ManagerConfig { keep_alive: Some(Duration::from_millis(300)), ..Default::default() };
    let manager = EngineManager::with_engines(config, vec![counting(1)]);
    let (a, b) = (model(dir.path(), "a"), model(dir.path(), "b"));
    ask(&manager, &a, "x", 1).await.unwrap();
    assert!(manager.loaded()[0].expires_at_ms.is_some());
    let forever = RunOptions { keep: KeepLoaded::Forever, ..Default::default() };
    manager.preload(&b, forever).await.unwrap();
    eventually("the idle model goes", || ids(&manager) == ["b"]).await;
    assert_eq!(manager.loaded()[0].expires_at_ms, None);
    // Zero means right after the request.
    let at_once = RunOptions { keep: KeepLoaded::For(Duration::ZERO), ..Default::default() };
    let stream = manager.generate(&b, continue_text("x", 200), CancellationToken::new(), at_once).await.unwrap();
    assert_eq!(collect(stream.boxed()).await.unwrap().text.len(), 200);
    eventually("the model goes after its request", || manager.loaded().is_empty()).await;
}

#[tokio::test]
async fn unloading_ends_requests_and_loads() {
    let dir = tempfile::tempdir().unwrap();
    let manager = EngineManager::with_engines(ManagerConfig::default(), vec![counting(1)]);
    let tiny = model(dir.path(), "tiny");
    let (waiting, found) = tokio::join!(ask(&manager, &tiny, "x", 5), async {
        tokio::time::sleep(Duration::from_millis(30)).await;
        manager.unload("tiny").await
    });
    assert_eq!((waiting, found), (Err(EngineError::Unloaded), true));
    let running = manager
        .generate(&tiny, continue_text("x", 1900), CancellationToken::new(), RunOptions::default())
        .await
        .unwrap();
    assert!(manager.unload("tiny").await);
    assert_eq!(collect(running.boxed()).await, Err(EngineError::Unloaded));
    assert!(!manager.unload("tiny").await);
    manager.shut_down().await;
    assert_eq!(ask(&manager, &tiny, "x", 1).await, Err(EngineError::Unloaded));
}

#[tokio::test]
async fn a_long_queue_turns_requests_away() {
    let dir = tempfile::tempdir().unwrap();
    let config = ManagerConfig { max_waiting: 1, ..Default::default() };
    let manager = EngineManager::with_engines(config, vec![counting(1)]);
    let tiny = model(dir.path(), "tiny");
    manager.preload(&tiny, RunOptions::default()).await.unwrap();
    let start = || manager.generate(&tiny, continue_text("x", 1500), CancellationToken::new(), RunOptions::default());
    let (_working, _waiting) = (start().await.unwrap(), start().await.unwrap());
    assert_eq!(manager.load(), (1, 1));
    assert_eq!(start().await.err(), Some(EngineError::Overloaded));
}

#[tokio::test]
async fn the_format_decides_the_engine_unless_one_is_set() {
    let dir = tempfile::tempdir().unwrap();
    let manager = EngineManager::new(ManagerConfig::default());
    let gguf = model(dir.path(), "tiny");
    let folder = dir.path().join("mlx");
    std::fs::create_dir_all(&folder).unwrap();
    write_mlx(&folder, 7);
    let mlx = ModelSpec { id: "tiny-mlx".into(), ..spec(ModelFormat::Mlx, folder) };
    assert_eq!(manager.engine_for(&gguf), Ok(EngineKind::Ggml));
    let native = manager.engines().iter().any(|engine| engine.kind == EngineKind::Mlx && engine.available);
    if native {
        assert_eq!(manager.engine_for(&mlx), Ok(EngineKind::Mlx));
        // Both engines at once, and both compute the same.
        let (a, b) = tokio::join!(ask(&manager, &gguf, "a story", 20), ask(&manager, &mlx, "a story", 20));
        assert_eq!(a.unwrap().text, b.unwrap().text);
        assert_eq!(manager.loaded().iter().map(|m| m.engine).collect::<Vec<_>>(), [EngineKind::Ggml, EngineKind::Mlx]);
        // Setting an engine lets idle models on others go.
        manager.set_choice(EngineChoice::Ggml);
        eventually("the MLX model goes", || ids(&manager) == ["tiny"]).await;
    }
    manager.set_choice(EngineChoice::Ggml);
    assert!(matches!(manager.engine_for(&mlx), Err(EngineError::UnsupportedModel { .. })));
    manager.set_choice(EngineChoice::Rack);
    assert_eq!(manager.engine_for(&gguf), Ok(EngineKind::Rack));
    manager.set_choice(EngineChoice::Auto);
    assert!(manager.engine_for(&ModelSpec::external("remote")).is_err());

    let server = EngineManager::new(ManagerConfig { prefer_rack: true, ..Default::default() });
    assert_eq!(server.engine_for(&gguf), Ok(EngineKind::Rack));
}

#[tokio::test]
async fn every_request_is_recorded_once_and_without_its_text() {
    let dir = tempfile::tempdir().unwrap();
    let database = dir.path().join("activity.db");
    let ledger = Arc::new(ActivityLedger::open(&database).unwrap());
    let config = ManagerConfig { activity: Some(ledger.clone()), ..Default::default() };
    let manager = EngineManager::with_engines(config, vec![counting(1)]);
    let tiny = model(dir.path(), "tiny");
    let secret = "a very private question";
    let answer = ask(&manager, &tiny, secret, 12).await.unwrap();
    let mut left = manager
        .generate(&tiny, continue_text(secret, 1900), CancellationToken::new(), RunOptions::default())
        .await
        .unwrap();
    while !matches!(left.next().await, Some(Ok(EngineEvent::Content(_)))) {}
    drop(left);
    assert!(ask(&manager, &tiny, "", 1).await.is_err());
    let missing = ModelSpec { path: "/none.gguf".into(), ..ModelSpec { id: "gone".into(), ..tiny.clone() } };
    assert!(ask(&manager, &missing, secret, 1).await.is_err());

    let summary = ledger.summary(0, 10).unwrap();
    let mut seen: Vec<_> = summary.recent.iter().map(|r| (r.model_id.as_str(), r.status)).collect();
    seen.reverse();
    let (ok, cancelled, error) = (RequestStatus::Ok, RequestStatus::Cancelled, RequestStatus::Error);
    assert_eq!(seen, [("tiny", ok), ("tiny", cancelled), ("tiny", error), ("gone", error)]);
    let done = summary.recent.last().unwrap();
    assert_eq!((done.prompt_tokens, done.completion_tokens, done.engine), (secret.len() as u64, 12, EngineKind::Ggml));
    assert!(done.ttft_ms.unwrap() > 0.0 && done.decode_tps.unwrap() > 0.0 && done.total_ms > 0.0);
    let cancelled = &summary.recent[2];
    assert!(cancelled.completion_tokens > 0 && cancelled.prompt_tokens == secret.len() as u64);

    // Neither the question nor the answer is in any file of the database.
    for file in std::fs::read_dir(dir.path())
        .unwrap()
        .flatten()
        .filter(|f| f.file_name().to_string_lossy().starts_with("activity"))
    {
        let bytes = std::fs::read(file.path()).unwrap();
        for text in [secret, &answer.text] {
            assert!(!bytes.windows(text.len()).any(|part| part == text.as_bytes()), "{:?}", file.file_name());
        }
    }
}
