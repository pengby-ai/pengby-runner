//! Picks an engine for each model, and keeps models loaded while they are in use.
//!
//! A model is loaded by its first request. Others that need it wait for the same load. It
//! stays until it was idle for a while, or until another model needs the memory. Then the
//! one that was not used for longest goes first. A model never goes while it is answering,
//! unless someone unloads it by name.

use crate::{
    EmbedRequest, Embeddings, EngineError, EngineEvent, EventStream, GenerateRequest, GgmlConfig, GgmlEngine,
    InferenceEngine, MlxConfig, MlxEngine, ModelSession, ModelSpec, RackConfig, RackEngine, Result, now_ms,
};
use futures_util::Stream;
use runner_protocol::manage::{
    ActivityRecord, EngineChoice, EngineKind, EngineStatus, LoadedModel, ModelFormat, RequestStatus,
};
use runner_store::activity::ActivityLedger;
use std::collections::HashMap;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, watch};
use tokio_util::sync::CancellationToken;

/// How long a request waits for busy models to make room before it is turned away.
const ROOM_TIMEOUT: Duration = Duration::from_secs(120);

/// Gets one record for each request. It has no field for text, so none can leak.
pub trait ActivitySink: Send + Sync {
    fn record(&self, record: ActivityRecord);
}

impl ActivitySink for ActivityLedger {
    fn record(&self, record: ActivityRecord) {
        if let Err(error) = ActivityLedger::record(self, &record) {
            tracing::warn!(%error, "a request could not be added to the activity ledger");
        }
    }
}

#[derive(Clone)]
pub struct ManagerConfig {
    pub choice: EngineChoice,
    pub mlx: MlxConfig,
    pub ggml: GgmlConfig,
    pub rack: RackConfig,
    /// Prefer the rack engine for GGUF models. Right for servers with several GPUs.
    pub prefer_rack: bool,
    /// How long an idle model stays loaded. `None` keeps it until something else needs room.
    pub keep_alive: Option<Duration>,
    /// Bytes that all loaded models may use together. `None` sets no limit.
    pub memory_limit: Option<u64>,
    pub max_loaded: Option<usize>,
    /// Requests that may wait for one model, beyond those that it works on.
    pub max_waiting: u32,
    pub activity: Option<Arc<dyn ActivitySink>>,
}

impl Default for ManagerConfig {
    fn default() -> Self {
        Self {
            choice: EngineChoice::Auto,
            mlx: MlxConfig::default(),
            ggml: GgmlConfig::default(),
            rack: RackConfig::default(),
            prefer_rack: false,
            keep_alive: Some(Duration::from_secs(600)),
            memory_limit: None,
            max_loaded: None,
            max_waiting: 512,
            activity: None,
        }
    }
}

/// How long a model stays after a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeepLoaded {
    /// As it was set for this model before, or else for all.
    #[default]
    Unchanged,
    For(Duration),
    Forever,
}

/// Runs a model with an engine that is not one of the manager's own, such as one that spans
/// several computers.
#[derive(Clone)]
pub struct Place {
    /// Tells the same model in different places apart.
    pub label: String,
    pub engine: Arc<dyn InferenceEngine>,
}

/// What a request asks for besides its content.
#[derive(Clone, Default)]
pub struct RunOptions {
    pub keep: KeepLoaded,
    pub place: Option<Place>,
}

/// The manager's engines, one of each kind at most.
#[derive(Clone)]
struct Engines(Vec<Arc<dyn InferenceEngine>>);

struct Settings {
    choice: EngineChoice,
    prefer_rack: bool,
    keep_alive: Option<Duration>,
    memory_limit: Option<u64>,
    max_loaded: Option<usize>,
}

pub struct EngineManager {
    inner: Arc<Inner>,
}

struct Inner {
    engines: RwLock<Engines>,
    settings: RwLock<Settings>,
    max_waiting: u32,
    activity: Option<Arc<dyn ActivitySink>>,
    state: Mutex<State>,
    /// Only one model loads at a time, so that the free memory is known.
    loading: tokio::sync::Mutex<()>,
    /// Signals that a model became idle, or that a setting has changed.
    changed: Arc<Notify>,
}

#[derive(Default)]
struct State {
    entries: HashMap<Key, Entry>,
    next_id: u64,
    closed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    model: String,
    engine: EngineKind,
    place: String,
}

enum Entry {
    Loading {
        id: u64,
        done: watch::Receiver<Option<Result<Arc<Resident>>>>,
        claims: Arc<AtomicU32>,
        stop: CancellationToken,
    },
    Ready(Arc<Resident>),
}

/// A loaded model.
struct Resident {
    id: u64,
    model: String,
    fingerprint: String,
    engine: EngineKind,
    session: Arc<dyn ModelSession>,
    memory_bytes: u64,
    /// Requests that use the model or are about to.
    claims: Arc<AtomicU32>,
    loaded_at_ms: i64,
    last_used_ms: AtomicI64,
    last_used: Mutex<Instant>,
    keep: Mutex<KeepLoaded>,
}

impl Resident {
    fn is_idle(&self) -> bool {
        self.claims.load(Ordering::SeqCst) == 0
    }

    fn keep_alive(&self, default: Option<Duration>) -> Option<Duration> {
        match *locked(&self.keep) {
            KeepLoaded::Unchanged => default,
            KeepLoaded::For(time) => Some(time),
            KeepLoaded::Forever => None,
        }
    }

    fn touch(&self) {
        *locked(&self.last_used) = Instant::now();
        self.last_used_ms.store(now_ms(), Ordering::Relaxed);
    }
}

/// Keeps a model loaded for as long as it exists.
struct Claim {
    claims: Arc<AtomicU32>,
    resident: Option<Arc<Resident>>,
    changed: Arc<Notify>,
}

impl Claim {
    /// The caller holds the lock of the state, so the model cannot go in between.
    fn new(claims: &Arc<AtomicU32>, changed: &Arc<Notify>) -> Self {
        claims.fetch_add(1, Ordering::SeqCst);
        Self { claims: claims.clone(), resident: None, changed: changed.clone() }
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        if let Some(resident) = &self.resident {
            resident.touch();
        }
        self.claims.fetch_sub(1, Ordering::SeqCst);
        self.changed.notify_waiters();
    }
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl EngineManager {
    /// Must be called on a tokio runtime, which then also runs the idle timer.
    pub fn new(config: ManagerConfig) -> Self {
        let engines: Vec<Arc<dyn InferenceEngine>> = vec![
            Arc::new(MlxEngine::new(config.mlx.clone())),
            Arc::new(GgmlEngine::new(config.ggml.clone())),
            Arc::new(RackEngine::new(config.rack.clone())),
        ];
        Self::with_engines(config, engines)
    }

    /// Uses these engines in place of those that the configuration describes.
    pub fn with_engines(config: ManagerConfig, engines: Vec<Arc<dyn InferenceEngine>>) -> Self {
        let inner = Arc::new(Inner {
            engines: RwLock::new(Engines(engines)),
            settings: RwLock::new(Settings {
                choice: config.choice,
                prefer_rack: config.prefer_rack,
                keep_alive: config.keep_alive,
                memory_limit: config.memory_limit,
                max_loaded: config.max_loaded,
            }),
            max_waiting: config.max_waiting,
            activity: config.activity,
            state: Mutex::default(),
            loading: tokio::sync::Mutex::new(()),
            changed: Arc::new(Notify::new()),
        });
        let (weak, changed) = (Arc::downgrade(&inner), inner.changed.clone());
        tokio::spawn(async move {
            loop {
                let mut signal = pin!(changed.notified());
                signal.as_mut().enable();
                let Some(inner) = weak.upgrade() else { return };
                let next = inner.unload_expired().await;
                drop(inner);
                // The long pause only bounds how long this task outlives its manager.
                let _ = tokio::time::timeout(next.unwrap_or(Duration::from_secs(60)), signal).await;
            }
        });
        Self { inner }
    }

    pub fn choice(&self) -> EngineChoice {
        self.inner.settings().choice
    }

    /// Changes the engine for new requests. Models on another one go when they are idle.
    pub fn set_choice(&self, choice: EngineChoice) {
        self.inner.change_settings(|settings| settings.choice = choice);
        let state = locked(&self.inner.state);
        for (key, entry) in &state.entries {
            if let Entry::Ready(resident) = entry
                && key.place.is_empty()
                && choice.fixed().is_some_and(|kind| kind != resident.engine)
            {
                *locked(&resident.keep) = KeepLoaded::For(Duration::ZERO);
            }
        }
        drop(state);
        self.inner.changed.notify_waiters();
    }

    pub fn keep_alive(&self) -> Option<Duration> {
        self.inner.settings().keep_alive
    }

    pub fn set_keep_alive(&self, keep_alive: Option<Duration>) {
        self.inner.change_settings(|settings| settings.keep_alive = keep_alive);
    }

    /// Replaces the engine of the same kind. Loaded models stay with the old one.
    pub fn replace_engine(&self, engine: Arc<dyn InferenceEngine>) {
        let mut engines = self.inner.engines.write().unwrap_or_else(PoisonError::into_inner);
        engines.0.retain(|old| old.kind() != engine.kind());
        engines.0.push(engine);
    }

    /// The engines and whether they work here. The first call can take a moment.
    pub fn engines(&self) -> Vec<EngineStatus> {
        let mut all: Vec<_> = self.inner.engines().0.iter().map(|engine| engine.status()).collect();
        all.sort_by_key(|status| status.kind);
        all
    }

    /// The engine that would run a model.
    pub fn engine_for(&self, model: &ModelSpec) -> Result<EngineKind> {
        self.inner.select(model).map(|engine| engine.kind())
    }

    /// Starts a request, and loads the model first if necessary.
    pub async fn generate(
        &self,
        model: &ModelSpec,
        request: GenerateRequest,
        cancel: CancellationToken,
        options: RunOptions,
    ) -> Result<ManagedStream> {
        let mut meter = self.meter(model, &options)?;
        let started = async {
            let claim = self.inner.claim(model, &options, &cancel).await?;
            let load_ms = meter.began.elapsed().as_secs_f64() * 1e3;
            let events = claim.1.session.generate(request, cancel).await?;
            Ok((claim, load_ms, events))
        }
        .await;
        match started {
            Ok(((claim, resident), load_ms, events)) => {
                meter.engine = resident.engine;
                Ok(ManagedStream { events, meter, load_ms, _claim: Some(claim) })
            }
            Err(error) => {
                meter.failed(&error);
                Err(error)
            }
        }
    }

    pub async fn embed(&self, model: &ModelSpec, request: EmbedRequest, options: RunOptions) -> Result<Embeddings> {
        let mut meter = self.meter(model, &options)?;
        let result = async {
            // Dropping the future cancels the request.
            let (_claim, resident) = self.inner.claim(model, &options, &CancellationToken::new()).await?;
            meter.engine = resident.engine;
            resident.session.embed(request).await
        }
        .await;
        match &result {
            Ok(vectors) => {
                meter.prompt_tokens = vectors.prompt_tokens;
                meter.end(RequestStatus::Ok);
            }
            Err(error) => meter.failed(error),
        }
        result
    }

    fn meter(&self, model: &ModelSpec, options: &RunOptions) -> Result<Meter> {
        let engine = match &options.place {
            Some(place) => Ok(place.engine.kind()),
            None => self.inner.select(model).map(|engine| engine.kind()),
        };
        let mut meter =
            Meter::new(&model.id, *engine.as_ref().unwrap_or(&EngineKind::Ggml), self.inner.activity.clone());
        engine.inspect_err(|error| meter.failed(error))?;
        Ok(meter)
    }

    /// Loads a model ahead of its first request and returns how long that took.
    pub async fn preload(&self, model: &ModelSpec, options: RunOptions) -> Result<Duration> {
        let began = Instant::now();
        self.inner.claim(model, &options, &CancellationToken::new()).await?;
        Ok(began.elapsed())
    }

    /// Frees a model's memory, also if it is working. Returns false if it was not loaded.
    pub async fn unload(&self, model: &str) -> bool {
        self.inner.remove(|key| key.model.eq_ignore_ascii_case(model)).await
    }

    /// Unloads everything and refuses new requests.
    pub async fn shut_down(&self) {
        locked(&self.inner.state).closed = true;
        self.inner.remove(|_| true).await;
    }

    pub fn loaded(&self) -> Vec<LoadedModel> {
        let default = self.keep_alive();
        let state = locked(&self.inner.state);
        let mut models: Vec<_> = state
            .entries
            .values()
            .filter_map(|entry| if let Entry::Ready(resident) = entry { Some(resident) } else { None })
            .map(|resident| {
                let info = resident.session.info();
                let claims = resident.claims.load(Ordering::SeqCst);
                let last_used_ms = resident.last_used_ms.load(Ordering::Relaxed);
                let keep = resident.keep_alive(default).filter(|_| claims == 0);
                LoadedModel {
                    id: resident.model.clone(),
                    engine: resident.engine,
                    memory_bytes: info.memory_bytes,
                    context_length: info.context_length,
                    slots: info.slots,
                    vision: info.vision,
                    active_requests: claims,
                    loaded_at_ms: resident.loaded_at_ms,
                    last_used_ms,
                    expires_at_ms: keep.map(|time| last_used_ms.saturating_add(time.as_millis() as i64)),
                }
            })
            .collect();
        models.sort_by(|a, b| a.id.cmp(&b.id).then(a.engine.cmp(&b.engine)));
        models
    }

    /// Requests that models work on now, and those that wait for a slot or for a model.
    pub fn load(&self) -> (u32, u32) {
        let state = locked(&self.inner.state);
        state.entries.values().fold((0, 0), |(active, waiting), entry| match entry {
            Entry::Loading { claims, .. } => (active, waiting + claims.load(Ordering::SeqCst)),
            Entry::Ready(resident) => {
                let claims = resident.claims.load(Ordering::SeqCst);
                let working = claims.min(resident.session.info().slots);
                (active + working, waiting + claims - working)
            }
        })
    }
}

impl Inner {
    fn settings(&self) -> std::sync::RwLockReadGuard<'_, Settings> {
        self.settings.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn change_settings(&self, change: impl FnOnce(&mut Settings)) {
        change(&mut self.settings.write().unwrap_or_else(PoisonError::into_inner));
        self.changed.notify_waiters();
    }

    fn engines(&self) -> Engines {
        self.engines.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn select(&self, model: &ModelSpec) -> Result<Arc<dyn InferenceEngine>> {
        let (choice, prefer_rack) = {
            let settings = self.settings();
            (settings.choice, settings.prefer_rack)
        };
        let order: &[EngineKind] = match (choice.fixed(), model.format) {
            (Some(EngineKind::Mlx), _) => &[EngineKind::Mlx],
            (Some(EngineKind::Ggml), _) => &[EngineKind::Ggml],
            (Some(EngineKind::Rack), _) | (None, None) => &[EngineKind::Rack],
            (None, Some(ModelFormat::Mlx)) => &[EngineKind::Mlx, EngineKind::Rack],
            (None, Some(ModelFormat::Gguf)) if prefer_rack => &[EngineKind::Rack, EngineKind::Ggml],
            (None, Some(ModelFormat::Gguf)) => &[EngineKind::Ggml],
        };
        let engines = self.engines();
        let mut first_error = None;
        for kind in order {
            let Some(engine) = engines.0.iter().find(|engine| engine.kind() == *kind) else { continue };
            match engine.check(model) {
                Ok(()) => return Ok(engine.clone()),
                // The best engine for the model has the most useful reason.
                Err(error) => first_error = first_error.or(Some(error)),
            }
        }
        Err(first_error.unwrap_or_else(|| EngineError::Unavailable {
            engine: order[0],
            reason: "it is not part of this runner".into(),
        }))
    }

    /// Waits until the model is loaded, and keeps it loaded until the claim is dropped.
    async fn claim(
        self: &Arc<Self>,
        model: &ModelSpec,
        options: &RunOptions,
        cancel: &CancellationToken,
    ) -> Result<(Claim, Arc<Resident>)> {
        let (engine, place) = match &options.place {
            Some(place) => (place.engine.clone(), place.label.clone()),
            None => (self.select(model)?, String::new()),
        };
        let key = Key { model: model.id.to_ascii_lowercase(), engine: engine.kind(), place };
        let (mut claim, ready) = self.enter(&key, model, engine)?;
        let resident = match ready {
            Ok(resident) => resident,
            Err(mut done) => {
                let finished = tokio::select! {
                    biased;
                    () = cancel.cancelled() => return Err(EngineError::Cancelled),
                    finished = done.wait_for(Option::is_some) => finished,
                };
                let lost = || EngineError::Runtime("the engine failed while loading".into());
                finished.map_err(|_| lost())?.clone().ok_or_else(lost)??
            }
        };
        claim.resident = Some(resident.clone());
        if options.keep != KeepLoaded::Unchanged {
            *locked(&resident.keep) = options.keep;
        }
        Ok((claim, resident))
    }

    /// Finds the model, or starts to load it. The claim holds either way.
    #[allow(clippy::type_complexity)]
    fn enter(
        self: &Arc<Self>,
        key: &Key,
        model: &ModelSpec,
        engine: Arc<dyn InferenceEngine>,
    ) -> Result<(Claim, Result<Arc<Resident>, watch::Receiver<Option<Result<Arc<Resident>>>>>)> {
        let mut state = locked(&self.state);
        if state.closed {
            return Err(EngineError::Unloaded);
        }
        let stale = match state.entries.get(key) {
            Some(Entry::Loading { done, claims, .. }) => {
                if claims.load(Ordering::SeqCst) >= self.max_waiting {
                    return Err(EngineError::Overloaded);
                }
                return Ok((Claim::new(claims, &self.changed), Err(done.clone())));
            }
            Some(Entry::Ready(resident)) => {
                // The weights may have been replaced under the same name.
                if resident.session.is_usable() && resident.fingerprint == model.fingerprint {
                    let limit = resident.session.info().slots.saturating_add(self.max_waiting);
                    if resident.claims.load(Ordering::SeqCst) >= limit {
                        return Err(EngineError::Overloaded);
                    }
                    return Ok((Claim::new(&resident.claims, &self.changed), Ok(resident.clone())));
                }
                Some(resident.clone())
            }
            None => None,
        };
        state.next_id += 1;
        let (id, claims, stop) = (state.next_id, Arc::new(AtomicU32::new(0)), CancellationToken::new());
        let (finished, done) = watch::channel(None);
        let claim = Claim::new(&claims, &self.changed);
        let entry = Entry::Loading { id, done: done.clone(), claims: claims.clone(), stop: stop.clone() };
        state.entries.insert(key.clone(), entry);
        drop(state);
        // A task of its own: the load goes on for others if the first caller leaves.
        let (inner, key, model) = (self.clone(), key.clone(), model.clone());
        tokio::spawn(async move {
            let work = async {
                if let Some(stale) = stale {
                    stale.session.unload().await;
                }
                inner.load(&model, engine, id, claims).await
            };
            let result = tokio::select! {
                biased;
                () = stop.cancelled() => Err(EngineError::Unloaded),
                result = work => result,
            };
            let unwanted = {
                let mut state = locked(&inner.state);
                let current = matches!(state.entries.get(&key), Some(Entry::Loading { id: now, .. }) if *now == id);
                match &result {
                    Ok(resident) if current => {
                        state.entries.insert(key, Entry::Ready(resident.clone()));
                        None
                    }
                    Ok(resident) => Some(resident.clone()),
                    Err(_) if current => {
                        state.entries.remove(&key);
                        None
                    }
                    Err(_) => None,
                }
            };
            let result = match unwanted {
                Some(resident) => {
                    resident.session.unload().await;
                    Err(EngineError::Unloaded)
                }
                None => result,
            };
            let _ = finished.send(Some(result));
            inner.changed.notify_waiters();
        });
        Ok((claim, Err(done)))
    }

    async fn load(
        &self,
        model: &ModelSpec,
        engine: Arc<dyn InferenceEngine>,
        id: u64,
        claims: Arc<AtomicU32>,
    ) -> Result<Arc<Resident>> {
        let _alone = self.loading.lock().await;
        self.make_room(engine.memory_needed(model).await).await?;
        let began = Instant::now();
        let session = engine.load(model).await?;
        let info = session.info();
        tracing::info!(model = %model.id, engine = %engine.kind(), seconds = began.elapsed().as_secs_f32(), "loaded");
        // It may have turned out larger than expected.
        while let Err(Some(oldest)) = self.find_room(info.memory_bytes) {
            self.evict(oldest).await;
        }
        Ok(Arc::new(Resident {
            id,
            model: model.id.clone(),
            fingerprint: model.fingerprint.clone(),
            engine: engine.kind(),
            memory_bytes: info.memory_bytes,
            session,
            claims,
            loaded_at_ms: now_ms(),
            last_used_ms: AtomicI64::new(now_ms()),
            last_used: Mutex::new(Instant::now()),
            keep: Mutex::default(),
        }))
    }

    /// Unloads idle models until there is room for another one. Waits if all are busy.
    async fn make_room(&self, needed: u64) -> Result<()> {
        let deadline = tokio::time::Instant::now() + ROOM_TIMEOUT;
        loop {
            let mut signal = pin!(self.changed.notified());
            signal.as_mut().enable();
            match self.find_room(needed) {
                Ok(()) => return Ok(()),
                Err(Some(oldest)) => self.evict(oldest).await,
                Err(None) => {
                    tokio::time::timeout_at(deadline, signal).await.map_err(|_| EngineError::Overloaded)?;
                }
            }
        }
    }

    /// Checks if there is room for another model. If not, it returns the idle one that has to
    /// go, or `None` if all are busy. The returned one is not in the list any more.
    fn find_room(&self, needed: u64) -> Result<(), Option<Arc<Resident>>> {
        let (memory_limit, max_loaded) = {
            let settings = self.settings();
            (settings.memory_limit.unwrap_or(u64::MAX), settings.max_loaded.unwrap_or(usize::MAX))
        };
        let mut state = locked(&self.state);
        let ready = state.entries.iter();
        let ready = ready.filter_map(|(key, entry)| if let Entry::Ready(r) = entry { Some((key, r)) } else { None });
        let ready: Vec<_> = ready.collect();
        let used: u64 = ready.iter().map(|(_, resident)| resident.memory_bytes).sum();
        // A model that is too large even alone is up to the engine, which can split it between
        // the GPU and the CPU.
        if ready.is_empty() || (used.saturating_add(needed) <= memory_limit && ready.len() < max_loaded) {
            return Ok(());
        }
        let idle = ready.into_iter().filter(|(_, resident)| resident.is_idle());
        let oldest = idle.min_by_key(|(_, resident)| *locked(&resident.last_used)).map(|(key, _)| key.clone());
        match oldest.and_then(|key| state.entries.remove(&key)) {
            Some(Entry::Ready(resident)) => Err(Some(resident)),
            _ => Err(None),
        }
    }

    async fn evict(&self, resident: Arc<Resident>) {
        tracing::info!(model = %resident.model, "unloading to make room");
        resident.session.unload().await;
    }

    /// Unloads what was idle for too long. Returns when the next model is due.
    async fn unload_expired(&self) -> Option<Duration> {
        let default = self.settings().keep_alive;
        let mut next: Option<Duration> = None;
        let expired: Vec<Arc<Resident>> = {
            let mut state = locked(&self.state);
            state
                .entries
                .extract_if(|_, entry| {
                    let Entry::Ready(resident) = entry else { return false };
                    let Some(keep) = resident.keep_alive(default).filter(|_| resident.is_idle()) else { return false };
                    let left = keep.saturating_sub(locked(&resident.last_used).elapsed());
                    if !left.is_zero() {
                        next = Some(next.map_or(left, |next| next.min(left)));
                    }
                    left.is_zero()
                })
                .filter_map(|(_, entry)| if let Entry::Ready(resident) = entry { Some(resident) } else { None })
                .collect()
        };
        for resident in expired {
            tracing::info!(model = %resident.model, id = resident.id, "unloading an idle model");
            resident.session.unload().await;
        }
        next
    }

    async fn remove(&self, matches: impl Fn(&Key) -> bool) -> bool {
        let removed: Vec<Entry> = {
            let mut state = locked(&self.state);
            state.entries.extract_if(|key, _| matches(key)).map(|(_, entry)| entry).collect()
        };
        let found = !removed.is_empty();
        let unloads = removed.into_iter().map(|entry| async move {
            match entry {
                Entry::Ready(resident) => resident.session.unload().await,
                Entry::Loading { stop, .. } => stop.cancel(),
            }
        });
        futures_util::future::join_all(unloads).await;
        self.changed.notify_waiters();
        found
    }
}

/// The events of a request. The model stays loaded until this is dropped, and the request is
/// recorded when it ends, however it ends.
pub struct ManagedStream {
    events: EventStream,
    meter: Meter,
    load_ms: f64,
    _claim: Option<Claim>,
}

impl ManagedStream {
    /// A request that another computer answers. It is recorded like any other.
    pub fn from_peer(
        events: EventStream,
        model: &str,
        engine: EngineKind,
        peer: &str,
        activity: Option<Arc<dyn ActivitySink>>,
    ) -> Self {
        let mut meter = Meter::new(model, engine, activity);
        meter.peer = Some(peer.to_owned());
        Self { events, meter, load_ms: 0.0, _claim: None }
    }

    pub fn engine(&self) -> EngineKind {
        self.meter.engine
    }

    /// The computer that answers, if it is another one.
    pub fn peer(&self) -> Option<&str> {
        self.meter.peer.as_deref()
    }

    /// How long the request waited for its model.
    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }
}

impl Stream for ManagedStream {
    type Item = Result<EngineEvent>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let next = self.events.as_mut().poll_next(context);
        match &next {
            Poll::Ready(Some(Ok(event))) => self.meter.event(event),
            Poll::Ready(Some(Err(error))) => self.meter.failed(error),
            _ => {}
        }
        next
    }
}

/// Measures one request and records it once.
struct Meter {
    model: String,
    engine: EngineKind,
    peer: Option<String>,
    activity: Option<Arc<dyn ActivitySink>>,
    began: Instant,
    began_ms: i64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    ttft_ms: Option<f64>,
    decode_tps: Option<f64>,
}

impl Meter {
    fn new(model: &str, engine: EngineKind, activity: Option<Arc<dyn ActivitySink>>) -> Self {
        Self {
            model: model.to_owned(),
            engine,
            peer: None,
            activity,
            began: Instant::now(),
            began_ms: now_ms(),
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            ttft_ms: None,
            decode_tps: None,
        }
    }

    fn event(&mut self, event: &EngineEvent) {
        match event {
            EngineEvent::Started { prompt_tokens, cached_tokens } => {
                (self.prompt_tokens, self.cached_tokens) = (*prompt_tokens, *cached_tokens);
            }
            EngineEvent::Finished(outcome) => {
                let usage = &outcome.usage;
                (self.prompt_tokens, self.completion_tokens) = (usage.prompt_tokens, usage.completion_tokens);
                self.cached_tokens = usage.prompt_tokens_details.map_or(0, |details| details.cached_tokens);
                self.decode_tps = Some(outcome.timings.decode_tps).filter(|speed| *speed > 0.0);
                self.ttft_ms = Some(outcome.timings.ttft_ms);
                self.end(RequestStatus::Ok);
            }
            _ => {
                // The best guess in case the request never finishes: about one token each.
                self.completion_tokens += 1;
                self.ttft_ms.get_or_insert_with(|| self.began.elapsed().as_secs_f64() * 1e3);
            }
        }
    }

    fn failed(&mut self, error: &EngineError) {
        self.end(if *error == EngineError::Cancelled { RequestStatus::Cancelled } else { RequestStatus::Error });
    }

    fn end(&mut self, status: RequestStatus) {
        let Some(activity) = self.activity.take() else { return };
        activity.record(ActivityRecord {
            timestamp_ms: self.began_ms,
            model_id: self.model.clone(),
            engine: self.engine,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            cached_tokens: self.cached_tokens,
            ttft_ms: self.ttft_ms,
            total_ms: self.began.elapsed().as_secs_f64() * 1e3,
            decode_tps: self.decode_tps,
            status,
            peer_node: self.peer.clone(),
        });
    }
}

impl Drop for Meter {
    fn drop(&mut self) {
        // Nobody read the stream to its end.
        self.end(RequestStatus::Cancelled);
    }
}
