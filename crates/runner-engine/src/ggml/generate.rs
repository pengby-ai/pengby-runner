//! The thread that generates text with one model.
//!
//! Each slot holds one sequence of tokens. All requests in progress are computed together
//! in one batch: one new token for each that is answering, and pieces of new prompts in the
//! room that is left.

use super::checkpoints::{self, Checkpoint};
use super::plan::Plan;
use super::slots::{Candidate, bridges, choose};
use super::tool_grammar::tool_grammar;
use super::vision::{self, Vision};
use super::{GgmlConfig, KvPrecision, Loaded, load, runtime, state};
use crate::output::Utf8Stream;
use crate::prefix::{IDLE, MIN_TOKENS, Pace, PrefixStore, common_prefix, is_next_turn};
use crate::prompt::{ForcedCall, Input, PromptBuilder};
use crate::turn::{End, Turn};
use crate::worker::Inbox;
use crate::{EngineError, GenerateRequest, ModelDefaults, ModelSpec, OutputFormat, Result, SessionInfo};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::session::{LlamaStateSeqFlags, SeqState};
use llama_cpp_2::json_schema_to_grammar;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::mtmd::{MtmdInputChunks, MtmdInputText};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::token::data::LlamaTokenData;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;
use runner_cache::CacheLocation;
use runner_mlx::chat::{ChatTemplate, Family, SpecialTokens};
use runner_mlx::sampler::Sampler;
use runner_mlx::text::MARKERS;
use runner_store::gguf::GgufHeader;
use serde_json::json;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

/// Tokens in one batch. A request can only be cancelled between two batches, so slow
/// devices get smaller ones.
const GPU_BATCH: usize = 2048;
const CPU_BATCH: usize = 256;
/// The part of a batch for new prompts while other requests wait for their next token.
const SHARED_BATCH: usize = 512;

pub(super) struct Job {
    pub request: GenerateRequest,
    pub turn: Turn,
}

/// A request in progress.
struct Run {
    turn: Turn,
    /// Tokens that are not computed yet: the rest of the prompt, or the newest token.
    pending: Vec<u32>,
    sampler: Sampler,
    /// Enforces the output format, or a correct call.
    grammar: Option<LlamaSampler>,
    text: Utf8Stream,
    /// Where the scores for the next token are in the current batch.
    output: Option<i32>,
    ignore_end: bool,
    /// When work on the prompt began, and how many of its tokens were to be computed. `None`
    /// once that is done.
    prompt: Option<(Instant, usize)>,
}

/// What a request starts with once it has a slot.
struct Start {
    index: usize,
    sampler: Sampler,
    grammar: Option<LlamaSampler>,
    pending: Vec<u32>,
    /// The prompt is computed already, and this is where its scores are.
    output: Option<i32>,
}

#[derive(Default)]
struct Slot {
    /// The tokens whose state the context holds. Empty if there are images among them, because
    /// no other prompt can be compared with those.
    tokens: Vec<u32>,
    /// How many of them were the prompt of the last request.
    asked: usize,
    /// Places in the context that are in use: one for each token and each part of an image.
    cells: usize,
    /// The position of the next token. A whole image may take up only a few positions.
    pos: i32,
    has_media: bool,
    /// Where the state can be brought back to, if it cannot be cut. In order.
    checkpoints: Vec<Checkpoint<SeqState>>,
    /// Where to add the next ones while the prompt is computed. In order.
    targets: Vec<usize>,
    /// How often the prefix cache had been emptied when the tokens came here.
    clears: u64,
    run: Option<Run>,
    /// Grows with each use.
    used: u64,
    /// There is state that the prefix cache was not asked to keep yet.
    unsaved: bool,
}

impl Slot {
    /// Notes that the context has these tokens now, and nothing else.
    fn hold(&mut self, tokens: Vec<u32>) {
        (self.cells, self.pos, self.has_media) = (tokens.len(), tokens.len() as i32, false);
        self.tokens = tokens;
    }

    /// Notes that the context has nothing.
    fn empty(&mut self) {
        self.hold(Vec::new());
        self.checkpoints.clear();
        self.targets.clear();
        self.unsaved = false;
    }

    /// Notes one more token.
    fn push(&mut self, token: u32) {
        self.cells += 1;
        self.pos += 1;
        if !self.has_media {
            self.tokens.push(token);
            self.unsaved = true;
        }
    }
}

struct Host<'m> {
    model: &'m LlamaModel,
    context: LlamaContext<'m>,
    vision: Option<Vision>,
    prompts: PromptBuilder,
    defaults: ModelDefaults,
    store: PrefixStore,
    pace: Pace,
    /// The state of one token, in bytes.
    token_bytes: u64,
    slots: Vec<Slot>,
    /// Tokens for each slot.
    limit: usize,
    batch_size: usize,
    /// The state of a sequence can be cut back to a shorter one.
    trimmable: bool,
    /// Memory for the checkpoints of all slots.
    spare: u64,
    /// Set if snapshots do not depend on the number of slots, which is this one.
    portable: Option<usize>,
    /// Another token in a batch costs little compared to another pass over the model.
    bridging: bool,
    /// Idle slots that have one token too many since the last batch was filled.
    bridges: Vec<usize>,
    /// Control tokens that the output parser needs to see. All others are hidden.
    visible: HashSet<u32>,
    clock: u64,
    /// The size of the model and its context.
    memory_bytes: u64,
}

pub(super) fn run(
    config: &GgmlConfig,
    spec: &ModelSpec,
    header: &GgufHeader,
    inbox: &Inbox<Job>,
    ready: oneshot::Sender<Result<SessionInfo>>,
) {
    let slots = config.slots.max(1);
    let loaded = match load(config, spec, header, slots) {
        Ok(loaded) => loaded,
        Err(error) => return drop(ready.send(Err(error))),
    };
    let mut host = match Host::new(config, spec, header, &loaded, slots) {
        Ok(host) => host,
        Err(reason) => return drop(ready.send(Err(EngineError::Load { model: spec.id.clone(), reason }))),
    };
    let info = SessionInfo {
        memory_bytes: host.memory_bytes,
        context_length: host.limit as u32,
        slots,
        vision: host.vision.as_ref().is_some_and(|vision| vision.marker().is_some()),
    };
    if ready.send(Ok(info)).is_ok() {
        host.serve(inbox);
    }
}

impl<'m> Host<'m> {
    fn new(
        config: &GgmlConfig,
        spec: &ModelSpec,
        header: &GgufHeader,
        loaded: &'m Loaded,
        slots: u32,
    ) -> Result<Self, String> {
        let model = &loaded.model;
        let vocab = model.vocab();
        let batch_size = if loaded.on_gpu { GPU_BATCH } else { CPU_BATCH };
        let params = |plan: &Plan| {
            loaded
                .params(plan.precision)
                .with_n_ctx(NonZeroU32::new(plan.context.next_multiple_of(256).saturating_mul(slots)))
                .with_n_batch(batch_size as u32)
                .with_n_ubatch(batch_size.min(512) as u32)
                .with_n_seq_max(slots)
                // Every slot has a part of the context for itself, so none can run out because
                // of another one, and none looks at the tokens of the others. See `slots`.
                .with_kv_unified(false)
                // Models with a sliding window forget earlier tokens otherwise, and a sequence
                // could not be cut back to its start.
                .with_swa_full(true)
        };
        let backend = super::device::backend().map_err(|e| e.to_string())?;
        let mut context = model.new_context(backend, params(&loaded.plan));
        let mut plan = loaded.plan;
        if let (Err(error), Some(exact)) = (&context, loaded.exact) {
            // Only some models support this, and nobody has asked for it.
            tracing::info!(%error, "the KV cache cannot be quantized");
            context = model.new_context(backend, params(&exact));
            plan = exact;
        }
        let limit = plan.context.next_multiple_of(256);
        let context = context.map_err(|e| {
            format!(
                "llama.cpp could not create a context of {limit} tokens in {slots} slots ({e}). A shorter context \
                 needs less memory, and some models do not support a quantized KV cache"
            )
        })?;

        let load_vision = |path: &PathBuf| Vision::load(path, model, loaded.on_gpu, loaded.threads);
        let vision = spec.mmproj.as_ref().map(load_vision).transpose()?;
        let marker = vision.as_ref().and_then(Vision::marker).map(str::to_owned);

        let single = |text: &str| match vocab.tokenize(text.as_bytes(), false, true)[..] {
            [token] => Some(token.0 as u32),
            _ => None,
        };
        // Ordinary text is never a single control token, so this finds special tokens only.
        let special =
            |text: &str| single(text).filter(|t| vocab.token_to_piece(LlamaToken(*t as i32), false, None).is_empty());
        let has_token = |text: &str| single(text).is_some();
        // A model without such a token has -1 here, which llama.cpp must not look up.
        let name = |token: LlamaToken| {
            let text = if token.0 < 0 { None } else { vocab.text(token) };
            text.map(|text| text.to_string_lossy().into_owned()).unwrap_or_default()
        };
        let tokens = SpecialTokens { bos: name(vocab.bos()), eos: name(vocab.eos()) };
        let family = Family::detect(has_token).unwrap_or(Family::ChatMl);
        let template = ChatTemplate::new(header.chat_template(), family, tokens)
            .with_tool_source(header.text("tokenizer.chat_template.tool_use"));

        let precision = match plan.precision {
            KvPrecision::F16 => "f16",
            KvPrecision::Q8 => "q8",
            KvPrecision::Q4 => "q4",
        };
        let flash = config.flash_attention.map_or("auto", |on| if on { "flash" } else { "plain" });
        let trimmable = !model.is_recurrent() && !model.is_hybrid();
        // Models with a sliding window have two lists of cells, one after the other.
        let window = header.architecture().and_then(|a| header.number(&format!("{a}.attention.sliding_window")));
        let portable = (trimmable && window.is_none_or(|n| n == 0)).then_some(slots as usize);
        let layout = match portable {
            Some(_) => format!("v2-{precision}-{flash}"),
            None => format!("v2-{precision}-{flash}-{slots}"),
        };
        Ok(Self {
            model,
            context,
            memory_bytes: model.size() + plan.kv_bytes + vision.as_ref().map_or(0, |vision| vision.bytes),
            vision,
            prompts: PromptBuilder::new(template, has_token).with_media_marker(marker),
            defaults: ModelDefaults::of(spec),
            store: PrefixStore::new(config.cache.clone(), spec, "ggml", &layout),
            pace: Pace::new(loaded.prompt_speed),
            token_bytes: plan.kv_bytes / u64::from(limit.saturating_mul(slots)).max(1),
            slots: (0..slots).map(|_| Slot::default()).collect(),
            limit: limit as usize,
            batch_size,
            trimmable,
            spare: loaded.spare,
            portable,
            bridging: loaded.on_gpu && trimmable,
            bridges: Vec::new(),
            visible: MARKERS.iter().filter_map(|marker| special(marker)).collect(),
            clock: 0,
        })
    }

    fn serve(&mut self, inbox: &Inbox<Job>) {
        let mut batch = LlamaBatch::new(self.batch_size, 1);
        'serve: while !inbox.stop.is_cancelled() {
            while self.slots.iter().any(|slot| slot.run.is_none()) {
                let idle = self.slots.iter().all(|slot| slot.run.is_none());
                let job = if idle { self.rest(inbox) } else { inbox.jobs.try_recv().ok() };
                match job {
                    Some(job) => self.begin(job),
                    None if idle => break 'serve,
                    None => break,
                }
            }
            self.end_cancelled();
            self.fill(&mut batch);
            if batch.n_tokens() == 0 {
                continue;
            }
            if let Err(error) = self.context.decode(&mut batch) {
                // The state of the slots is unknown now.
                tracing::error!(%error, "llama.cpp could not compute a batch");
                self.context.clear_kv_cache();
                self.bridges.clear();
                for slot in &mut self.slots {
                    slot.empty();
                    if let Some(run) = slot.run.take() {
                        run.turn.fail(runtime(&error));
                    }
                }
                continue;
            }
            for index in std::mem::take(&mut self.bridges) {
                let end = self.slots[index].pos;
                if self.context.kv_cache_seq_rm(index as i32, Some(end as u32), None).is_err() {
                    self.clear(index);
                }
            }
            self.keep_checkpoints();
            for index in 0..self.slots.len() {
                self.advance(index);
            }
        }
        for slot in &mut self.slots {
            if let Some(run) = slot.run.take() {
                run.turn.fail(EngineError::Unloaded);
            }
        }
        while let Ok(job) = inbox.jobs.try_recv() {
            job.turn.fail(EngineError::Unloaded);
        }
        for index in 0..self.slots.len() {
            // Memory for more copies may be short, and nobody waits for a request any more.
            while self.store.is_behind() {
                std::thread::sleep(Duration::from_millis(5));
            }
            self.save(index);
        }
    }

    /// Waits for a request while there is nothing to do. After a while, the state of the slots
    /// is saved, one at a time, so that a request which comes then has to wait for one at most.
    fn rest(&mut self, inbox: &Inbox<Job>) -> Option<Job> {
        let mut patience = IDLE;
        while let Some(index) = self.slots.iter().position(|slot| slot.unsaved) {
            match inbox.jobs.recv_timeout(patience) {
                Ok(job) => return Some(job),
                Err(RecvTimeoutError::Disconnected) => return None,
                Err(RecvTimeoutError::Timeout) if self.store.is_behind() => patience = Duration::from_millis(50),
                Err(RecvTimeoutError::Timeout) => {
                    self.save(index);
                    patience = Duration::ZERO;
                }
            }
        }
        inbox.jobs.recv().ok()
    }

    fn end_cancelled(&mut self) {
        for slot in &mut self.slots {
            if let Some(run) = slot.run.take_if(|run| run.turn.is_cancelled()) {
                slot.targets.clear();
                run.turn.fail(EngineError::Cancelled);
            }
        }
    }

    /// Collects the tokens to compute next, in the order of the slots. llama.cpp only computes
    /// slots together that follow each other.
    fn fill(&mut self, batch: &mut LlamaBatch<'_>) {
        batch.clear();
        let pending = |slot: &Slot| slot.run.as_ref().map_or(0, |run| run.pending.len());
        let answering: Vec<usize> = (0..self.slots.len()).filter(|i| pending(&self.slots[*i]) == 1).collect();
        let busy: Vec<usize> = (0..self.slots.len()).filter(|i| pending(&self.slots[*i]) > 0).collect();
        // Answers go first, so that a long prompt does not make them stutter.
        let room = if answering.is_empty() { self.batch_size } else { SHARED_BATCH.min(self.batch_size) };
        let mut room = room.saturating_sub(answering.len());
        if self.bridging && busy.len() > 1 {
            let length = |slot: &Slot| Some(slot.cells).filter(|length| *length < self.limit);
            let lengths: Vec<Option<usize>> = self.slots.iter().map(length).collect();
            self.bridges = bridges(&answering, &busy, &lengths);
        }
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let before = batch.n_tokens();
            let mut add = |token: u32, position: i32, last: bool| {
                let added = batch.add(LlamaToken(token as i32), position, &[index as i32], last);
                debug_assert!(added.is_ok(), "the batch has room for more tokens");
            };
            let Some(run) = &mut slot.run else {
                if self.bridges.contains(&index) {
                    add(0, slot.pos, false);
                }
                continue;
            };
            let count = if run.pending.len() == 1 { 1 } else { run.pending.len().min(room) };
            // The batch has to end where the state is to be copied.
            let count = slot.targets.first().map_or(count, |target| count.min(target - slot.tokens.len()));
            room -= if run.pending.len() == 1 { 0 } else { count };
            let complete = count > 0 && count == run.pending.len();
            if complete {
                run.output = Some(before + count as i32 - 1);
            }
            let tokens: Vec<u32> = run.pending.drain(..count).collect();
            for (i, token) in tokens.into_iter().enumerate() {
                add(token, slot.pos, complete && i + 1 == count);
                slot.push(token);
            }
        }
    }

    /// Picks the next token of a slot from the scores of the last batch.
    fn advance(&mut self, index: usize) {
        let limit = self.limit;
        let slot = &mut self.slots[index];
        let Some(run) = &mut slot.run else { return };
        let Some(output) = run.output.take() else { return };
        let vocab = self.model.vocab();
        let scores = self.context.get_logits_ith(output);
        // The scores are there once everything before them is computed.
        if let Some((began, tokens)) = run.prompt.take() {
            self.pace.computed(tokens, began.elapsed());
        }
        let next = pick(scores, &mut run.sampler, run.grammar.as_mut());
        let end = match next {
            Err(error) => Err(error),
            Ok(token) if !run.ignore_end && vocab.is_eog(LlamaToken(token as i32)) => {
                run.turn.count_token();
                Ok(Some(End::Stop))
            }
            Ok(token) => {
                let special = self.visible.contains(&token);
                let bytes = vocab.token_to_piece(LlamaToken(token as i32), special, None);
                let text = run.text.push(&bytes);
                run.pending.push(token);
                // The new token needs a place in the context too.
                let full = slot.cells >= limit;
                Ok(run.turn.token(&text).or(full.then_some(End::Length)))
            }
        };
        if matches!(end, Ok(None)) {
            return;
        }
        let Some(mut run) = slot.run.take() else { return };
        match end {
            Ok(end) => {
                let rest = run.text.finish();
                run.turn.text(&rest);
                run.turn.finish(end.unwrap_or(End::Stop));
            }
            Err(error) => run.turn.fail(error),
        }
    }

    /// Gives a request a slot, or reports why that is not possible.
    fn begin(&mut self, job: Job) {
        let Job { request, mut turn } = job;
        if turn.is_cancelled() {
            return turn.fail(EngineError::Cancelled);
        }
        match self.start(&request, &mut turn) {
            Ok(Start { index, sampler, grammar, pending, output }) => {
                // An image takes longer than its tokens, and tells nothing about other prompts.
                let prompt = output.is_none().then(|| (Instant::now(), pending.len()));
                let (text, ignore_end) = (Utf8Stream::default(), request.ignore_end);
                let run = Run { turn, pending, sampler, grammar, text, output, ignore_end, prompt };
                self.slots[index].run = Some(run);
                if output.is_some() {
                    // The next batch replaces the scores.
                    self.advance(index);
                }
            }
            Err(error) => turn.fail(error),
        }
    }

    fn start(&mut self, request: &GenerateRequest, turn: &mut Turn) -> Result<Start> {
        let prepared = self.prompts.prepare(request)?;
        let format = request.format.as_ref().filter(|_| prepared.constrain);
        let grammar = || match (format, &prepared.forced) {
            (Some(format), _) => self.grammar(format).map(Some),
            (None, Some(forced)) => Ok(self.call_grammar(forced)),
            (None, None) => Ok(None),
        };
        let limit = request.max_tokens.map_or(usize::MAX, |n| (n as usize).max(1));
        let defaults = self.defaults.sampling(request);
        let tokens = match prepared.input {
            Input::Multimodal { text, add_special, images } => {
                let chunks = self.look(text, add_special, &images)?;
                let grammar = grammar()?;
                let index = self.claim_empty();
                turn.begin(prepared.parser, chunks.total_tokens(), 0, limit);
                self.compute(index, &chunks)?;
                let sampler = Sampler::new(defaults, &vision::text_tokens(&chunks));
                return Ok(Start { index, sampler, grammar, pending: Vec::new(), output: Some(-1) });
            }
            Input::Text { text, add_special } => self.tokenize(&text, add_special),
            Input::Tokens(tokens) => self.known(tokens)?,
        };
        if tokens.is_empty() {
            return Err(EngineError::InvalidRequest("the prompt is empty".into()));
        }
        self.check_length(tokens.len())?;
        let grammar = grammar()?;
        let index = self.claim(&tokens);
        let slot = &mut self.slots[index];
        slot.asked = tokens.len();
        let cached = slot.tokens.len();
        if !self.trimmable {
            let kept = slot.checkpoints.last().map_or(0, |checkpoint| checkpoint.len);
            // What ends an answer also ends the other turns of a conversation.
            let ends_turn = |token: u32| self.model.vocab().is_eog(LlamaToken(token as i32));
            slot.targets = checkpoints::targets(&tokens, cached, kept, ends_turn);
        }
        turn.begin(prepared.parser, tokens.len(), cached, limit);
        let pending = tokens[cached..].to_vec();
        Ok(Start { index, sampler: Sampler::new(defaults, &tokens), grammar, pending, output: None })
    }

    fn known(&self, tokens: Vec<u32>) -> Result<Vec<u32>> {
        let known = self.model.vocab().n_tokens() as u32;
        match tokens.iter().find(|token| **token >= known) {
            Some(token) => Err(EngineError::InvalidRequest(format!("the model has no token {token}"))),
            None => Ok(tokens),
        }
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Vec<u32> {
        let vocab = self.model.vocab();
        let mut tokens = vocab.tokenize(text.as_bytes(), add_special, true);
        // Many templates leave out the token that starts every text.
        if !add_special && vocab.should_add_bos() && tokens.first() != Some(&vocab.bos()) {
            tokens.insert(0, vocab.bos());
        }
        tokens.into_iter().map(|token| token.0 as u32).collect()
    }

    fn check_length(&self, prompt: usize) -> Result<()> {
        if prompt >= self.limit {
            return Err(EngineError::ContextOverflow { prompt, limit: self.limit });
        }
        Ok(())
    }

    /// Prepares a prompt with images.
    fn look(&self, text: String, add_special: bool, images: &[Vec<u8>]) -> Result<MtmdInputChunks> {
        let vision = self.vision.as_ref().ok_or_else(|| {
            // No marker was given for images then, so none gets this far.
            EngineError::InvalidRequest("image input is not supported by this model".into())
        })?;
        let vocab = self.model.vocab();
        let begun = || vocab.tokenize(text.as_bytes(), false, true).first() == Some(&vocab.bos());
        let add_special = add_special || (vocab.should_add_bos() && !begun());
        let input = MtmdInputText { text, add_special, parse_special: true };
        let chunks = vision.read(input, images, self.context.n_ubatch() as usize)?;
        self.check_length(chunks.total_tokens())?;
        Ok(chunks)
    }

    /// Computes a prompt with images in an empty slot, in one go.
    fn compute(&mut self, index: usize, chunks: &MtmdInputChunks) -> Result<()> {
        let Some(vision) = &mut self.vision else { return Ok(()) };
        match vision.compute(chunks, &mut self.context, index as i32, self.batch_size as i32) {
            Ok(pos) => {
                let slot = &mut self.slots[index];
                (slot.cells, slot.pos, slot.has_media) = (chunks.total_tokens(), pos, true);
                Ok(())
            }
            Err(error) => {
                self.clear(index);
                Err(error)
            }
        }
    }

    fn grammar(&self, format: &OutputFormat) -> Result<LlamaSampler> {
        let refused = |e: String| EngineError::InvalidRequest(format!("the JSON schema is not supported: {e}"));
        let schema = match format {
            OutputFormat::Json => json!({"type": "object"}),
            OutputFormat::Schema(schema) => schema.clone(),
        };
        let grammar = json_schema_to_grammar(&schema.to_string()).map_err(|e| refused(e.to_string()))?;
        LlamaSampler::grammar(self.model, &grammar, "root").map_err(|e| refused(e.to_string()))
    }

    /// The model often makes a good call without help, so a schema that is too unusual is no
    /// reason to refuse the request.
    fn call_grammar(&self, forced: &ForcedCall) -> Option<LlamaSampler> {
        let grammar = tool_grammar(forced)?;
        LlamaSampler::grammar(self.model, &grammar, "root")
            .inspect_err(|error| tracing::warn!(%error, "a required call is made without a grammar"))
            .ok()
    }

    /// Picks a free slot for a prompt and brings its state as close to the prompt as
    /// possible. The slot's tokens are then a true prefix of the prompt.
    fn claim(&mut self, prompt: &[u32]) -> usize {
        self.clock += 1;
        let clears = self.store.clears();
        self.forget(clears);
        // At least one token has to be computed to get an answer.
        let usable = &prompt[..prompt.len() - 1];
        // How much of a slot's state another slot can use. All or nothing, if it cannot be cut.
        let whole = |slot: &Slot| match common_prefix(&slot.tokens, usable) {
            _ if slot.clears != clears || slot.has_media => 0,
            shared if self.trimmable || shared == slot.tokens.len() => shared,
            _ => 0,
        };
        // The slot itself can also go back to a checkpoint.
        let shared = |slot: &Slot| match whole(slot) {
            0 if slot.clears == clears && !slot.has_media => {
                let common = common_prefix(&slot.tokens, usable);
                checkpoints::deepest(&slot.checkpoints, common).map_or(0, |checkpoint| checkpoint.len)
            }
            shared => shared,
        };
        let free = || self.free();
        let closest = free().max_by_key(|i| shared(&self.slots[*i]));
        let same = closest.filter(|i| {
            let slot = &self.slots[*i];
            is_next_turn(shared(slot), slot.tokens.len(), slot.asked)
        });
        // A branch leaves the sequence it comes from alone, and gets a copy of the start in
        // another slot. Only if there is no other one, it has to cut that sequence.
        let origin = closest.filter(|i| shared(&self.slots[*i]) >= MIN_TOKENS);
        // No slot can get a copy from a checkpoint of another one. The branch then takes the
        // sequence over if that saves more tokens than are lost.
        let taken = origin.filter(|i| {
            let slot = &self.slots[*i];
            whole(slot) == 0 && slot.tokens.len() - shared(slot) <= shared(slot)
        });
        let candidates = free().filter(|i| Some(*i) != origin).map(|index| self.candidate(index));
        let index = same.or(taken).or_else(|| choose(candidates, &self.busy())).or(origin).unwrap_or(0);
        let here = shared(&self.slots[index]);
        let here = if same.is_some() || here >= MIN_TOKENS { here } else { 0 };
        // Any other slot may share its start with the prompt, even while it is in use.
        let donor = (0..self.slots.len()).filter(|i| *i != index).max_by_key(|i| whole(&self.slots[*i]));
        let there = donor.map_or(0, |i| whole(&self.slots[i]));
        // The whole state of the other slot has to be copied, also if only its start is of use.
        let donor = donor.filter(|i| {
            let bytes = self.state_bytes(self.slots[*i].tokens.len());
            there > here && there >= MIN_TOKENS && self.pace.restoring_pays(there - here, bytes, true)
        });
        let live = if donor.is_some() { there } else { here };
        self.slots[index].used = self.clock;

        if same.is_none() {
            self.make_way(index);
        }
        if let Some(found) = self.store.find_faster(prompt, live, &self.pace) {
            let bytes = match &found.hit.location {
                CacheLocation::Ram(bytes) => Ok(bytes.clone()),
                CacheLocation::Ssd(path) => std::fs::read(path).map(Into::into),
            };
            let restored =
                bytes.is_ok_and(|bytes| state::restore(&mut self.context, index as i32, &bytes, self.portable));
            if restored && self.cut(index, prompt, found.hit.matched_tokens) {
                self.pace.restored(found.bytes, found.in_ram, found.began.elapsed());
                // The snapshot is still there.
                self.slots[index].unsaved = false;
                return index;
            }
            tracing::warn!("a saved prompt could not be restored");
            self.store.reject(&found.hit);
            self.clear(index);
            return index;
        }
        if let Some(donor) = donor {
            let copied = self.context.state_seq_get(donor as i32, LlamaStateSeqFlags::empty());
            let copied = copied.and_then(|state| self.context.state_seq_set(&state, index as i32));
            if copied.is_ok() && self.cut(index, prompt, there) {
                self.store.note_reuse(there);
            } else {
                self.store.note_miss();
                self.clear(index);
            }
            return index;
        }
        if here > 0 && self.go_back(index, here) && self.cut(index, prompt, here) {
            self.store.note_reuse(here);
            return index;
        }
        self.store.note_miss();
        self.clear(index);
        index
    }

    /// Picks a free slot for a prompt that no state can be reused for, and empties it.
    fn claim_empty(&mut self) -> usize {
        self.clock += 1;
        let clears = self.store.clears();
        self.forget(clears);
        let index = choose(self.free().map(|index| self.candidate(index)), &self.busy()).unwrap_or(0);
        self.slots[index].used = self.clock;
        self.make_way(index);
        self.store.note_miss();
        self.clear(index);
        index
    }

    fn free(&self) -> impl Iterator<Item = usize> {
        (0..self.slots.len()).filter(|index| self.slots[*index].run.is_none())
    }

    fn busy(&self) -> Vec<usize> {
        (0..self.slots.len()).filter(|index| self.slots[*index].run.is_some()).collect()
    }

    fn candidate(&self, index: usize) -> Candidate {
        let slot = &self.slots[index];
        let valuable = self.pace.keeping_pays(slot.tokens.len(), self.state_bytes(slot.tokens.len()));
        Candidate { index, occupied: slot.cells > 0, valuable, unsaved: slot.unsaved, used: slot.used }
    }

    fn state_bytes(&self, tokens: usize) -> u64 {
        self.token_bytes.saturating_mul(tokens as u64)
    }

    /// Prepares a slot for another conversation. A request waits for this, so only state that
    /// takes long to compute again is copied, and it is stored while the request goes on.
    fn make_way(&mut self, index: usize) {
        let slot = &self.slots[index];
        let tokens = slot.tokens.len();
        if slot.unsaved && self.pace.keeping_pays(tokens, self.state_bytes(tokens)) && !self.store.is_behind() {
            self.save(index);
        }
        self.slots[index].unsaved = false;
    }

    /// Keeps the first tokens of a sequence, which must be those of the prompt. A state that
    /// cannot be cut must have gone back to them before.
    fn cut(&mut self, index: usize, prompt: &[u32], keep: usize) -> bool {
        let done = self.context.kv_cache_seq_rm(index as i32, Some(keep as u32), None).is_ok();
        if done {
            let slot = &mut self.slots[index];
            // The state may have come from elsewhere, and the slot had another sequence before.
            let known = common_prefix(&slot.tokens, &prompt[..keep]);
            slot.checkpoints.retain(|checkpoint| checkpoint.len <= known);
            slot.hold(prompt[..keep].to_vec());
        }
        done
    }

    /// Brings the part of a slot's state that cannot be cut back to what it was after `len`
    /// tokens. The rest is then ready to be cut.
    fn go_back(&mut self, index: usize, len: usize) -> bool {
        let slot = &self.slots[index];
        if self.trimmable || slot.tokens.len() == len {
            return true;
        }
        let Some(checkpoint) = checkpoints::deepest(&slot.checkpoints, len) else { return false };
        let restored = self.context.state_seq_set(&checkpoint.state, index as i32);
        if let Err(error) = &restored {
            tracing::warn!(%error, "a slot could not go back to an earlier state");
        }
        restored.is_ok()
    }

    /// Copies the state of the slots that have reached a place where it is to be kept.
    fn keep_checkpoints(&mut self) {
        let mut added = false;
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let len = slot.tokens.len();
            if slot.targets.first() != Some(&len) {
                continue;
            }
            slot.targets.remove(0);
            let partial = LlamaStateSeqFlags::PARTIAL_ONLY;
            // Without this the copy would push out all others, and then be dropped itself.
            if self.context.state_seq_get_size_ext(index as i32, partial) as u64 > self.spare {
                continue;
            }
            match self.context.state_seq_get(index as i32, partial) {
                Ok(state) => {
                    slot.checkpoints.push(Checkpoint { len, bytes: state.byte_len() as u64, state });
                    added = true;
                }
                Err(error) => tracing::warn!(%error, "the state of a slot could not be copied"),
            }
        }
        if added {
            let mut slots: Vec<&mut Slot> = self.slots.iter_mut().collect();
            slots.sort_by_key(|slot| slot.used);
            let mut all: Vec<_> = slots.into_iter().map(|slot| &mut slot.checkpoints).collect();
            checkpoints::trim(&mut all, self.spare);
        }
    }

    fn clear(&mut self, index: usize) {
        self.slots[index].empty();
        if self.context.kv_cache_seq_rm(index as i32, None, None).is_err() {
            tracing::warn!("the state of a slot could not be cleared");
        }
    }

    /// Empties the free slots with state from before the prefix cache was last emptied.
    fn forget(&mut self, clears: u64) {
        for index in 0..self.slots.len() {
            if self.slots[index].run.is_none() && self.slots[index].clears != clears {
                self.clear(index);
                self.slots[index].clears = clears;
            }
        }
    }

    /// Copies the state of a slot for the prefix cache, which stores it in the background.
    fn save(&mut self, index: usize) {
        let slot = &mut self.slots[index];
        slot.unsaved = false;
        let copy = || state::save(&self.context, index as i32, self.portable);
        self.store.save_soon(&slot.tokens, slot.clears, self.trimmable, copy);
    }
}

/// Picks a token, and makes sure that the grammar allows it.
fn pick(scores: &[f32], sampler: &mut Sampler, grammar: Option<&mut LlamaSampler>) -> Result<u32> {
    let Some(grammar) = grammar else { return sampler.sample(&mut scores.to_vec()).map_err(runtime) };
    let candidate = |token: usize, score: f32| LlamaTokenData::new(LlamaToken(token as i32), score, 0.0);
    let mut token = sampler.pick(&mut scores.to_vec()).map_err(runtime)?;
    // Checking the whole vocabulary is slow, and most of the time the first choice is fine.
    let mut one = LlamaTokenDataArray::from_iter([candidate(token as usize, 0.0)], false);
    one.apply_sampler(grammar);
    if one.data.first().is_none_or(|data| data.logit() == f32::NEG_INFINITY) {
        let all = scores.iter().enumerate().map(|(token, score)| candidate(token, *score));
        let mut all = LlamaTokenDataArray::from_iter(all, false);
        all.apply_sampler(grammar);
        let mut allowed = vec![f32::NEG_INFINITY; scores.len()];
        for data in &all.data {
            allowed[data.id().0 as usize] = data.logit();
        }
        if allowed.iter().all(|score| *score == f32::NEG_INFINITY) {
            return Err(EngineError::Runtime("no token continues the requested format".into()));
        }
        token = sampler.pick(&mut allowed).map_err(runtime)?;
    }
    grammar.try_accept(LlamaToken(token as i32)).map_err(runtime)?;
    sampler.record(token);
    Ok(token)
}
