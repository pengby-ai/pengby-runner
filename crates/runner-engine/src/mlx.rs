//! Runs MLX weights natively on Apple silicon.

use crate::prefix::{IDLE, MIN_TOKENS, PrefixStore, common_prefix, is_next_turn};
use crate::prompt::{Input, PromptBuilder};
use crate::turn::{End, Turn};
use crate::worker::{Inbox, Worker};
use crate::{
    EngineError, EventStream, GenerateRequest, InferenceEngine, ModelDefaults, ModelSession, ModelSpec, Result,
    SessionInfo,
};
use async_trait::async_trait;
use runner_cache::{CacheLocation, PrefixCache};
use runner_mlx::chat::ChatTemplate;
use runner_mlx::config::Architecture;
use runner_mlx::pipeline::{MlxPipelineHead, PipelineTail};
use runner_mlx::text::TextDecoder;
use runner_mlx::{Generation, KvCache, MlxModel};
use runner_protocol::manage::{EngineKind, EngineStatus, ModelFormat};
use std::sync::mpsc::{RecvTimeoutError, TryRecvError};
use std::sync::{Arc, OnceLock};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

#[derive(Clone)]
pub struct MlxConfig {
    /// How many requests a model serves in turns.
    pub slots: u32,
    /// Limits the context below what the model supports.
    pub context_length: Option<u32>,
    /// Keeps prompts across requests and restarts.
    pub cache: Option<Arc<PrefixCache>>,
}

impl Default for MlxConfig {
    fn default() -> Self {
        Self { slots: 4, context_length: None, cache: None }
    }
}

/// Whether this computer can run models natively. It does not change while the program runs, so
/// this is quick after the first call.
pub fn is_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| runner_mlx::check_device().is_ok())
}

pub struct MlxEngine {
    config: MlxConfig,
}

/// The layers from `first` on are on other computers, and `tail` leads to them.
struct Elsewhere {
    first: usize,
    tail: Box<dyn PipelineTail + Send>,
}

impl MlxEngine {
    pub fn new(config: MlxConfig) -> Self {
        Self { config }
    }

    /// Loads a model without its layers from `first` on. They run elsewhere, and `tail` passes
    /// the work on. The model is not kept in the prefix cache, since a part of it is missing.
    pub async fn load_head(
        &self,
        model: &ModelSpec,
        first: usize,
        tail: Box<dyn PipelineTail + Send>,
    ) -> Result<Arc<dyn ModelSession>> {
        let engine = Self { config: MlxConfig { cache: None, ..self.config.clone() } };
        engine.start(model, Some(Elsewhere { first, tail })).await
    }

    async fn start(&self, model: &ModelSpec, elsewhere: Option<Elsewhere>) -> Result<Arc<dyn ModelSession>> {
        self.check(model)?;
        let (config, spec) = (self.config.clone(), model.clone());
        let (worker, info) = Worker::start("mlx-engine", move |inbox, ready| {
            run(&config, &spec, elsewhere, &inbox, ready);
            runner_mlx::release_unused_memory();
        })
        .await?;
        Ok(Arc::new(MlxSession { worker, info }))
    }
}

#[async_trait]
impl InferenceEngine for MlxEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Mlx
    }

    fn status(&self) -> EngineStatus {
        let (available, detail) = match runner_mlx::check_device() {
            Ok(()) => (true, "native execution on the Apple GPU".to_owned()),
            Err(error) => (false, error.to_string()),
        };
        EngineStatus {
            kind: EngineKind::Mlx,
            available,
            detail,
            version: runner_mlx::runtime_version(),
            devices: if available { vec!["Apple GPU".into()] } else { Vec::new() },
        }
    }

    fn check(&self, model: &ModelSpec) -> Result<()> {
        let unsupported =
            |reason: String| EngineError::UnsupportedModel { engine: EngineKind::Mlx, model: model.id.clone(), reason };
        if let Err(error) = runner_mlx::check_device() {
            return Err(EngineError::Unavailable { engine: EngineKind::Mlx, reason: error.to_string() });
        }
        if model.format != Some(ModelFormat::Mlx) {
            return Err(unsupported("it needs weights in MLX format".into()));
        }
        if !Architecture::is_supported(&model.architecture) {
            return Err(unsupported(format!(
                "the `{}` architecture has no native version yet; use the GGUF variant",
                model.architecture
            )));
        }
        Ok(())
    }

    async fn load(&self, model: &ModelSpec) -> Result<Arc<dyn ModelSession>> {
        self.start(model, None).await
    }
}

struct Job {
    request: GenerateRequest,
    turn: Turn,
}

struct MlxSession {
    worker: Worker<Job>,
    info: SessionInfo,
}

#[async_trait]
impl ModelSession for MlxSession {
    fn info(&self) -> SessionInfo {
        self.info.clone()
    }

    async fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<EventStream> {
        if request.format.is_some() {
            return Err(EngineError::InvalidRequest(
                "JSON output is enforced by the ggml engine only; use the GGUF variant of this model".into(),
            ));
        }
        let (mut turn, stream) = Turn::new(cancel);
        turn.report_progress(request.progress);
        self.worker.submit(Job { request, turn })?;
        Ok(stream)
    }

    async fn unload(&self) {
        self.worker.shut_down().await;
    }
}

/// A request in progress.
struct Run<'m> {
    turn: Turn,
    generation: Generation<'m>,
    decoder: TextDecoder,
    /// The prompt and every token generated so far.
    tokens: Vec<u32>,
    /// How many of them are the prompt.
    asked: usize,
    /// How often the prefix cache had been emptied when this began.
    clears: u64,
    ignore_end: bool,
}

/// The state of a finished sequence. A later prompt may continue it.
struct Parked {
    tokens: Vec<u32>,
    /// How many of them were the prompt.
    asked: usize,
    /// How often the prefix cache had been emptied when this began.
    clears: u64,
    cache: KvCache,
}

impl From<Run<'_>> for (Turn, Parked) {
    fn from(run: Run<'_>) -> Self {
        let Run { turn, generation, tokens, asked, clears, .. } = run;
        (turn, Parked { tokens, asked, clears, cache: generation.into_cache() })
    }
}

struct Host<'m> {
    model: &'m MlxModel,
    prompts: PromptBuilder,
    defaults: ModelDefaults,
    context: usize,
    store: PrefixStore,
    /// Oldest first.
    parked: Vec<Parked>,
    slots: usize,
}

fn runtime(error: impl std::fmt::Display) -> EngineError {
    EngineError::Runtime(error.to_string())
}

/// The body of a model's thread.
fn run(
    config: &MlxConfig,
    spec: &ModelSpec,
    elsewhere: Option<Elsewhere>,
    inbox: &Inbox<Job>,
    ready: oneshot::Sender<Result<SessionInfo>>,
) {
    let load = || -> Result<_, runner_mlx::MlxError> {
        let model = match elsewhere {
            Some(Elsewhere { first, tail }) => MlxPipelineHead { layers: first, tail }.load(&spec.path)?,
            None => MlxModel::load(&spec.path)?,
        };
        let knows = |token: &str| model.codec().token_id(token).is_some();
        let prompts = PromptBuilder::new(ChatTemplate::from_model_dir(&spec.path, knows)?, knows);
        Ok((model, prompts))
    };
    let (model, prompts) = match load() {
        Ok(loaded) => loaded,
        Err(error) => {
            let _ = ready.send(Err(EngineError::Load { model: spec.id.clone(), reason: error.to_string() }));
            return;
        }
    };
    let supported = model.config().context_length;
    let context = config.context_length.map_or(supported, |wanted| wanted.min(supported));
    let slots = config.slots.max(1);
    let info = SessionInfo { memory_bytes: model.memory_bytes(), context_length: context, slots, vision: false };
    if ready.send(Ok(info)).is_err() {
        return;
    }
    let mut host = Host {
        model: &model,
        prompts,
        defaults: ModelDefaults::of(spec),
        context: context as usize,
        store: PrefixStore::new(config.cache.clone(), spec, "mlx", "v1"),
        parked: Vec::new(),
        slots: slots as usize,
    };
    host.serve(inbox);
}

impl<'m> Host<'m> {
    fn serve(&mut self, inbox: &Inbox<Job>) {
        let mut runs: Vec<Run<'m>> = Vec::new();
        'serve: while !inbox.stop.is_cancelled() {
            while runs.len() < self.slots {
                let job = if runs.is_empty() {
                    match inbox.jobs.recv_timeout(IDLE) {
                        Ok(job) => job,
                        Err(RecvTimeoutError::Timeout) => {
                            self.rest();
                            match inbox.jobs.recv() {
                                Ok(job) => job,
                                Err(_) => break 'serve,
                            }
                        }
                        Err(RecvTimeoutError::Disconnected) => break 'serve,
                    }
                } else {
                    match inbox.jobs.try_recv() {
                        Ok(job) => job,
                        Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                    }
                };
                runs.extend(self.begin(job));
            }
            // Give each request one step in turn: a piece of its prompt or one token.
            let mut index = 0;
            while index < runs.len() {
                match step(&mut runs[index], self.model, self.context) {
                    Ok(None) => index += 1,
                    Ok(Some(end)) => {
                        let (turn, parked) = runs.swap_remove(index).into();
                        self.park(parked);
                        turn.finish(end);
                    }
                    Err(error) => {
                        let (turn, parked) = runs.swap_remove(index).into();
                        if error == EngineError::Cancelled {
                            self.park(parked);
                        }
                        turn.fail(error);
                    }
                }
            }
        }
        for run in runs {
            let (turn, parked) = run.into();
            self.park(parked);
            turn.fail(EngineError::Unloaded);
        }
        while let Ok(job) = inbox.jobs.try_recv() {
            job.turn.fail(EngineError::Unloaded);
        }
        for parked in std::mem::take(&mut self.parked) {
            self.save(&parked);
        }
        self.model.release_buffers();
    }

    /// Starts a request, or reports why that is not possible.
    fn begin(&mut self, job: Job) -> Option<Run<'m>> {
        let Job { request, mut turn } = job;
        if turn.is_cancelled() {
            turn.fail(EngineError::Cancelled);
            return None;
        }
        let mut start = || {
            let prepared = self.prompts.prepare(&request)?;
            let tokens = match prepared.input {
                Input::Tokens(tokens) => tokens,
                Input::Text { text, add_special } => self.model.codec().encode(&text, add_special).map_err(runtime)?,
                // No marker was given for images, so none gets this far.
                Input::Multimodal { .. } => {
                    return Err(EngineError::InvalidRequest("image input is not supported by this model".into()));
                }
            };
            if tokens.is_empty() {
                return Err(EngineError::InvalidRequest("the prompt is empty".into()));
            }
            if tokens.len() >= self.context {
                return Err(EngineError::ContextOverflow { prompt: tokens.len(), limit: self.context });
            }
            let clears = self.store.clears();
            let cache = self.cache_for(&tokens, clears);
            let cached = cache.len();
            let sampling = self.defaults.sampling(&request);
            let generation = self.model.start(cache, &tokens, sampling).map_err(runtime)?;
            let limit = request.max_tokens.map_or(usize::MAX, |n| (n as usize).max(1));
            turn.begin(prepared.parser, tokens.len(), cached, limit);
            Ok((generation, tokens, clears))
        };
        match start() {
            Ok((generation, tokens, clears)) => {
                let (asked, ignore_end) = (tokens.len(), request.ignore_end);
                Some(Run { turn, generation, decoder: self.model.codec().decoder(), tokens, asked, clears, ignore_end })
            }
            Err(error) => {
                turn.fail(error);
                None
            }
        }
    }

    /// The cache that covers most of a prompt: from a recent sequence, from a snapshot, or
    /// an empty one. State from before the prefix cache was last emptied is dropped.
    fn cache_for(&mut self, prompt: &[u32], clears: u64) -> KvCache {
        self.parked.retain(|parked| parked.clears == clears);
        // At least one token has to be computed to get an answer.
        let usable = &prompt[..prompt.len() - 1];
        let shared = |parked: &Parked| common_prefix(&parked.tokens, usable);
        let best = (0..self.parked.len()).max_by_key(|i| shared(&self.parked[*i]));
        let (best, live) = best.map_or((None, 0), |i| (Some(i), shared(&self.parked[i])));

        let mut rejected = false;
        if let Some(hit) = self.store.find(prompt, live) {
            let restored = match &hit.location {
                CacheLocation::Ram(bytes) => self.model.load_cache_bytes(bytes.clone()),
                CacheLocation::Ssd(path) => self.model.load_cache(path),
            };
            match restored {
                Ok(mut cache) => {
                    cache.trim(hit.matched_tokens);
                    return cache;
                }
                Err(error) => {
                    tracing::warn!(%error, "a saved prompt could not be restored");
                    self.store.reject(&hit);
                    rejected = true;
                }
            }
        }
        let Some(index) = best.filter(|_| live > 0) else { return self.fresh_cache(!rejected) };
        let parked = &self.parked[index];
        if is_next_turn(live, parked.tokens.len(), parked.asked) {
            self.store.note_reuse(live);
            let mut cache = self.parked.remove(index).cache;
            cache.trim(live);
            return cache;
        }
        // A branch leaves the sequence it comes from alone.
        if live >= MIN_TOKENS
            && let Ok(cache) = self.model.fork_cache(&parked.cache, live)
        {
            self.store.note_reuse(live);
            // It is in use, so others make room first.
            let origin = self.parked.remove(index);
            self.parked.push(origin);
            return cache;
        }
        self.fresh_cache(!rejected)
    }

    fn fresh_cache(&self, count: bool) -> KvCache {
        if count {
            self.store.note_miss();
        }
        self.model.new_cache()
    }

    /// Keeps the state of a sequence that ended. The oldest one makes room if necessary.
    fn park(&mut self, mut ended: Parked) {
        // The cache may lack the last token, or the rest of a prompt that was cancelled.
        ended.tokens.truncate(ended.cache.len());
        if ended.tokens.is_empty() || ended.clears != self.store.clears() {
            return;
        }
        self.parked.push(ended);
        if self.parked.len() > self.slots {
            let oldest = self.parked.remove(0);
            self.save(&oldest);
        }
    }

    fn rest(&mut self) {
        for parked in &self.parked {
            self.save(parked);
        }
        self.model.release_buffers();
    }

    fn save(&self, parked: &Parked) {
        self.store.save(&parked.tokens, parked.clears, |cache, scope| {
            let path = cache.staging_path("safetensors");
            let saved = self.model.save_cache(&parked.cache, parked.tokens.len(), &path).map_err(|e| e.to_string());
            let stored =
                saved.and_then(|()| cache.insert_file(scope, &parked.tokens, &path, true).map_err(|e| e.to_string()));
            stored.inspect_err(|_| drop(std::fs::remove_file(&path)))
        });
    }
}

/// Processes a piece of the prompt or generates one token. Returns the reason if the
/// request is complete.
fn step(run: &mut Run<'_>, model: &MlxModel, context: usize) -> Result<Option<End>> {
    if run.turn.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    if !run.generation.process_prompt().map_err(runtime)? {
        return Ok(None);
    }
    let token = run.generation.next_token().map_err(runtime)?;
    run.tokens.push(token);
    if !run.ignore_end && model.codec().is_end(token) {
        run.turn.count_token();
        let rest = run.decoder.finish().map_err(runtime)?;
        run.turn.text(&rest);
        return Ok(Some(End::Stop));
    }
    let text = run.decoder.push(token).map_err(runtime)?;
    let mut end = run.turn.token(&text);
    if end.is_none() && run.tokens.len() >= context {
        end = Some(End::Length);
    }
    if end == Some(End::Length) {
        let rest = run.decoder.finish().map_err(runtime)?;
        run.turn.text(&rest);
    }
    Ok(end)
}
