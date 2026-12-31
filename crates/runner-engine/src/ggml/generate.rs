//! The thread that generates text with one model.
//!
//! Each slot holds one sequence of tokens. All requests in progress are computed together
//! in one batch: one new token for each that is answering, and pieces of new prompts in the
//! room that is left.

use super::plan::Plan;
use super::slots::{Candidate, bridges, choose};
use super::{GgmlConfig, KvPrecision, Loaded, load, runtime, state};
use crate::output::Utf8Stream;
use crate::prefix::{IDLE, MIN_TOKENS, Pace, PrefixStore, common_prefix, is_next_turn};
use crate::prompt::{Input, PromptBuilder};
use crate::turn::{End, Turn};
use crate::worker::Inbox;
use crate::{EngineError, GenerateRequest, ModelDefaults, ModelSpec, OutputFormat, Result, SessionInfo};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::session::LlamaStateSeqFlags;
use llama_cpp_2::json_schema_to_grammar;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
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
    /// Enforces the output format.
    grammar: Option<LlamaSampler>,
    text: Utf8Stream,
    /// Where the scores for the next token are in the current batch.
    output: Option<i32>,
    ignore_end: bool,
    /// When work on the prompt began, and how many of its tokens were to be computed. `None`
    /// once that is done.
    prompt: Option<(Instant, usize)>,
}

#[derive(Default)]
struct Slot {
    /// The tokens whose state the context holds.
    tokens: Vec<u32>,
    /// How many of them were the prompt of the last request.
    asked: usize,
    /// How often the prefix cache had been emptied when these tokens came here.
    clears: u64,
    run: Option<Run>,
    /// Grows with each use.
    used: u64,
    /// There is state that the prefix cache was not asked to keep yet.
    unsaved: bool,
}

struct Host<'m> {
    model: &'m LlamaModel,
    context: LlamaContext<'m>,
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
    let info = SessionInfo { memory_bytes: host.memory_bytes, context_length: host.limit as u32, slots };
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
            prompts: PromptBuilder::new(template, has_token),
            defaults: ModelDefaults::of(spec),
            store: PrefixStore::new(config.cache.clone(), spec, "ggml", &layout),
            pace: Pace::new(loaded.prompt_speed),
            token_bytes: plan.kv_bytes / u64::from(limit.saturating_mul(slots)).max(1),
            slots: (0..slots).map(|_| Slot::default()).collect(),
            limit: limit as usize,
            batch_size,
            trimmable,
            portable,
            bridging: loaded.on_gpu && trimmable,
            bridges: Vec::new(),
            visible: MARKERS.iter().filter_map(|marker| special(marker)).collect(),
            clock: 0,
            memory_bytes: model.size() + plan.kv_bytes,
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
                    slot.tokens.clear();
                    slot.unsaved = false;
                    if let Some(run) = slot.run.take() {
                        run.turn.fail(runtime(&error));
                    }
                }
                continue;
            }
            for index in std::mem::take(&mut self.bridges) {
                let length = self.slots[index].tokens.len();
                if self.context.kv_cache_seq_rm(index as i32, Some(length as u32), None).is_err() {
                    self.clear(index);
                }
            }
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
            let length = |slot: &Slot| Some(slot.tokens.len()).filter(|length| *length < self.limit);
            let lengths: Vec<Option<usize>> = self.slots.iter().map(length).collect();
            self.bridges = bridges(&answering, &busy, &lengths);
        }
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let mut add = |token: u32, position: usize, last: bool| {
                let added = batch.add(LlamaToken(token as i32), position as i32, &[index as i32], last);
                debug_assert!(added.is_ok(), "the batch has room for more tokens");
            };
            let Some(run) = &mut slot.run else {
                if self.bridges.contains(&index) {
                    add(0, slot.tokens.len(), false);
                }
                continue;
            };
            let count = if run.pending.len() == 1 { 1 } else { run.pending.len().min(room) };
            room -= if run.pending.len() == 1 { 0 } else { count };
            let complete = count > 0 && count == run.pending.len();
            for (i, token) in run.pending.drain(..count).enumerate() {
                let last = complete && i + 1 == count;
                add(token, slot.tokens.len(), last);
                slot.tokens.push(token);
            }
            slot.unsaved |= count > 0;
            if complete {
                run.output = Some(batch.n_tokens() - 1);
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
                let full = slot.tokens.len() >= limit;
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
        let mut start = || {
            let prepared = self.prompts.prepare(&request)?;
            let tokens = self.tokenize(prepared.input)?;
            let grammar = request.format.as_ref().filter(|_| prepared.constrain);
            let grammar = grammar.map(|format| self.grammar(format)).transpose()?;
            let index = self.claim(&tokens);
            let slot = &mut self.slots[index];
            slot.asked = tokens.len();
            let cached = slot.tokens.len();
            let limit = request.max_tokens.map_or(usize::MAX, |n| (n as usize).max(1));
            turn.begin(prepared.parser, tokens.len(), cached, limit);
            Ok((index, Sampler::new(self.defaults.sampling(&request), &tokens), grammar, tokens[cached..].to_vec()))
        };
        match start() {
            Ok((index, sampler, grammar, pending)) => {
                let prompt = Some((Instant::now(), pending.len()));
                let (text, ignore_end) = (Utf8Stream::default(), request.ignore_end);
                let run = Run { turn, pending, sampler, grammar, text, output: None, ignore_end, prompt };
                self.slots[index].run = Some(run);
            }
            Err(error) => turn.fail(error),
        }
    }

    fn tokenize(&self, input: Input) -> Result<Vec<u32>> {
        let vocab = self.model.vocab();
        let tokens: Vec<u32> = match input {
            Input::Tokens(tokens) => {
                let known = vocab.n_tokens() as u32;
                if let Some(token) = tokens.iter().find(|token| **token >= known) {
                    return Err(EngineError::InvalidRequest(format!("the model has no token {token}")));
                }
                tokens
            }
            Input::Text { text, add_special } => {
                let mut tokens = vocab.tokenize(text.as_bytes(), add_special, true);
                // Many templates leave out the token that starts every text.
                if !add_special && vocab.should_add_bos() && tokens.first() != Some(&vocab.bos()) {
                    tokens.insert(0, vocab.bos());
                }
                tokens.into_iter().map(|token| token.0 as u32).collect()
            }
        };
        if tokens.is_empty() {
            return Err(EngineError::InvalidRequest("the prompt is empty".into()));
        }
        if tokens.len() >= self.limit {
            return Err(EngineError::ContextOverflow { prompt: tokens.len(), limit: self.limit });
        }
        Ok(tokens)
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

    /// Picks a free slot for a prompt and brings its state as close to the prompt as
    /// possible. The slot's tokens are then a true prefix of the prompt.
    fn claim(&mut self, prompt: &[u32]) -> usize {
        self.clock += 1;
        let clears = self.store.clears();
        self.forget(clears);
        // At least one token has to be computed to get an answer.
        let usable = &prompt[..prompt.len() - 1];
        // How much of a slot's state is of use. All or nothing, if it cannot be cut.
        let shared = |slot: &Slot| match common_prefix(&slot.tokens, usable) {
            _ if slot.clears != clears => 0,
            shared if self.trimmable || shared == slot.tokens.len() => shared,
            _ => 0,
        };
        let free = || (0..self.slots.len()).filter(|i| self.slots[*i].run.is_none());
        let closest = free().max_by_key(|i| shared(&self.slots[*i]));
        let same = closest.filter(|i| {
            let slot = &self.slots[*i];
            is_next_turn(shared(slot), slot.tokens.len(), slot.asked)
        });
        // A branch leaves the sequence it comes from alone, and gets a copy of the start in
        // another slot. Only if there is no other one, it has to cut that sequence.
        let origin = closest.filter(|i| shared(&self.slots[*i]) >= MIN_TOKENS);
        let candidates = free().filter(|i| Some(*i) != origin).map(|index| {
            let slot = &self.slots[index];
            let occupied = !slot.tokens.is_empty();
            let valuable = self.pace.keeping_pays(slot.tokens.len(), self.state_bytes(slot.tokens.len()));
            Candidate { index, occupied, valuable, unsaved: slot.unsaved, used: slot.used }
        });
        let busy: Vec<usize> = (0..self.slots.len()).filter(|i| self.slots[*i].run.is_some()).collect();
        let index = same.or_else(|| choose(candidates, &busy)).or(origin).unwrap_or(0);
        let here = shared(&self.slots[index]);
        let here = if same.is_some() || here >= MIN_TOKENS { here } else { 0 };
        // Any other slot may share its start with the prompt, even while it is in use.
        let donor = (0..self.slots.len()).filter(|i| *i != index).max_by_key(|i| shared(&self.slots[*i]));
        let there = donor.map_or(0, |i| shared(&self.slots[i]));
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
        if here > 0 && self.cut(index, prompt, here) {
            self.store.note_reuse(here);
            return index;
        }
        self.store.note_miss();
        self.clear(index);
        index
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

    /// Keeps the first tokens of a sequence, which must be those of the prompt.
    fn cut(&mut self, index: usize, prompt: &[u32], keep: usize) -> bool {
        // Sequences that cannot be cut are only ever used whole.
        let done = !self.trimmable || self.context.kv_cache_seq_rm(index as i32, Some(keep as u32), None).is_ok();
        if done {
            self.slots[index].tokens = prompt[..keep].to_vec();
        }
        done
    }

    fn clear(&mut self, index: usize) {
        self.slots[index].tokens.clear();
        self.slots[index].unsaved = false;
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
