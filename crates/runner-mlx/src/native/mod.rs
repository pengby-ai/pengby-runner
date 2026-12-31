//! The native engine: models built from MLX operations and run on the GPU.

mod cache;
mod ffi;
mod layers;
mod stage;
mod weights;

pub use cache::KvCache;
pub use stage::MlxPipelineStage;

use crate::config::ModelConfig;
use crate::pipeline::{MlxPipelineHead, is_in_head};
use crate::safetensors::{check_bytes, check_file};
use crate::sampler::{Sampler, SamplingParams};
use crate::text::TextCodec;
use crate::{MlxError, Result};
use cache::Tail;
use ffi::{MlxArray, MlxDevice, MlxStream};
use layers::{Block, Embedding, Linear, Rope};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use weights::Weights;

/// Prompts are processed in pieces of this many tokens.
const PROMPT_STEP: usize = 512;

/// The version of the MLX library in use. `None` if there is none.
pub fn runtime_version() -> Option<String> {
    ffi::version()
}

/// Fails with the reason if this computer cannot run the engine.
pub fn check_device() -> Result<()> {
    MlxDevice::gpu().map(drop)
}

/// Gives the memory of models that are gone back to the system. MLX would keep it for new ones.
pub fn release_unused_memory() {
    if ffi::is_loaded()
        && let Err(error) = ffi::clear_buffer_cache()
    {
        tracing::warn!(%error, "could not release GPU buffers");
    }
}

/// A language model in GPU memory. It must stay on the thread that loaded it.
pub struct MlxModel {
    config: ModelConfig,
    codec: TextCodec,
    embedding: Embedding,
    /// The layers on this computer.
    blocks: Vec<Block>,
    /// The layers after them, if they are on other computers.
    tail: Option<Rc<Tail>>,
    norm: MlxArray,
    /// `None` if the embedding also serves as the output layer.
    head: Option<Linear>,
    rope: Rope,
    gpu: MlxStream,
    /// MLX reads files on a CPU stream.
    io: MlxStream,
    memory_bytes: u64,
}

impl MlxModel {
    /// Loads a model folder with `config.json`, `tokenizer.json` and safetensors weights.
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_part(dir, None)
    }

    fn load_part(dir: &Path, part: Option<MlxPipelineHead>) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| MlxError::Model { path: path.clone(), reason: e.to_string() })?;
        let config = ModelConfig::parse(&text)?;
        let local = part.as_ref().map_or(config.layers, |part| part.layers);
        if local == 0 || local > config.layers || (part.is_some() && local == config.layers) {
            let reason = format!("it cannot be split after {local} of its {} layers", config.layers);
            return Err(MlxError::Model { path, reason });
        }
        let codec = TextCodec::open(dir, &config.eos_token_ids)?;

        let device = MlxDevice::gpu()?;
        let (gpu, io) = (MlxStream::new(&device)?, MlxStream::new(&MlxDevice::cpu()?)?);
        let mut weights = Weights::open_matching(dir, &io, |name| is_in_head(name, &(local..config.layers)))?;
        weights.discard(|name| name.ends_with(".rotary_emb.inv_freq"));
        let embedding = Embedding::take(&mut weights, &config, "model.embed_tokens")?;
        let blocks = (0..local).map(|i| Block::take(&mut weights, &config, i, i)).collect::<Result<Vec<_>>>()?;
        let norm = weights.take_shaped("model.norm.weight", &[config.hidden_size])?;
        let tied = config.tied_embeddings.unwrap_or_else(|| !weights.contains("lm_head.weight"));
        let head = if tied {
            // Some conversions store the shared matrix a second time.
            weights.discard(|name| name.starts_with("lm_head."));
            None
        } else {
            Some(Linear::take(&mut weights, &config, "lm_head", config.vocab_size, config.hidden_size)?)
        };
        weights.finish()?;
        let rope = Rope::new(&config)?;

        let tail = part.map(|part| Rc::new(Tail::new(part.tail)));
        let mut model = Self { config, codec, embedding, blocks, tail, norm, head, rope, gpu, io, memory_bytes: 0 };
        model.memory_bytes = make_resident(&device, || model.arrays())?;
        Ok(model)
    }

    fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        self.embedding
            .arrays()
            .chain(self.blocks.iter().flat_map(Block::arrays))
            .chain(std::iter::once(&self.norm))
            .chain(self.head.iter().flat_map(Linear::arrays))
            .chain(self.rope.arrays())
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn codec(&self) -> &TextCodec {
        &self.codec
    }

    /// Size of the weights in the memory of this computer.
    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    pub fn new_cache(&self) -> KvCache {
        match &self.tail {
            Some(tail) => KvCache::with_tail(self.blocks.len(), tail),
            None => KvCache::new(self.blocks.len()),
        }
    }

    /// Runs all layers on new tokens, given as an array of shape `[1, n]`.
    fn hidden(&self, cache: &mut KvCache, tokens: &MlxArray) -> Result<MlxArray> {
        let s = &self.gpu;
        let mut x = self.embedding.vectors(tokens, s)?;
        for block in &self.blocks {
            x = block.apply(&x, cache, &self.rope, s)?;
        }
        if let Some(rest) = cache.run_remote(|| x.to_raw_bytes(s)) {
            let rest = rest?;
            if rest.shape != x.shape() {
                return Err(MlxError::Remote(format!("the other layers returned the shape {:?}", rest.shape)));
            }
            x = MlxArray::from_raw_bytes(&rest)?;
        }
        cache.advance(tokens.shape()[1]);
        Ok(x)
    }

    /// Scores for the token after each position of `hidden`.
    fn scores(&self, hidden: &MlxArray) -> Result<MlxArray> {
        let s = &self.gpu;
        let x = ffi::rms_norm(hidden, &self.norm, self.config.norm_eps, s)?;
        match &self.head {
            Some(head) => head.apply(&x, s),
            None => self.embedding.scores(&x, s),
        }
    }

    fn token_array(&self, tokens: &[u32]) -> Result<MlxArray> {
        if let Some(token) = tokens.iter().find(|t| i64::from(**t) >= i64::from(self.config.vocab_size)) {
            return Err(MlxError::Tokenizer(format!("token {token} is outside the model's vocabulary")));
        }
        MlxArray::from_u32(tokens, &[1, tokens.len() as i32])
    }

    /// Adds `tokens` to the cache and returns the scores after each of them.
    pub fn logits(&self, cache: &mut KvCache, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let hidden = self.hidden(cache, &self.token_array(tokens)?)?;
        let flat = self.scores(&hidden)?.to_f32_vec(&self.gpu)?;
        Ok(flat.chunks_exact(self.config.vocab_size as usize).map(<[f32]>::to_vec).collect())
    }

    /// Prepares to continue `prompt`. The cache may already hold the first part of it, but at
    /// least one token must be left to process. No work is done yet.
    pub fn start(&self, cache: KvCache, prompt: &[u32], params: SamplingParams) -> Result<Generation<'_>> {
        let rest = prompt.get(cache.len()..).filter(|rest| !rest.is_empty()).ok_or_else(|| {
            MlxError::Snapshot(format!("{} tokens are cached for a prompt of {}", cache.len(), prompt.len()))
        })?;
        let greedy = params.is_plain_argmax();
        let sampler = Sampler::new(params, prompt);
        Ok(Generation { model: self, cache, sampler, greedy, waiting: rest.to_vec(), ready: None })
    }

    /// Scores after the last position only, with shape `[1, vocabulary]`.
    fn last_scores(&self, hidden: &MlxArray) -> Result<MlxArray> {
        let [_, len, size] = *hidden.shape() else {
            return Err(MlxError::Runtime(format!("unexpected hidden shape {:?}", hidden.shape())));
        };
        let last = hidden.slice(&[0, len - 1, 0], &[1, len, size], &self.gpu)?;
        self.scores(&last)?.reshape(&[1, self.config.vocab_size], &self.gpu)
    }

    /// A cache with the first `keep` tokens of another one, which stays as it is. The two
    /// share memory until the new one grows.
    pub fn fork_cache(&self, cache: &KvCache, keep: usize) -> Result<KvCache> {
        cache.fork(keep, &self.gpu)
    }

    /// Writes the first `tokens` positions of a cache to a new `.safetensors` file.
    pub fn save_cache(&self, cache: &KvCache, tokens: usize, path: &Path) -> Result<()> {
        self.check_whole()?;
        cache.save(tokens, path, &self.gpu)
    }

    pub fn load_cache(&self, path: &Path) -> Result<KvCache> {
        self.check_whole()?;
        check_file(path)?;
        KvCache::load(&self.config, |note| ffi::load_safetensors(path, Some(note), &self.io))
    }

    /// Like [`MlxModel::load_cache`], from a file that is already in memory.
    pub fn load_cache_bytes(&self, bytes: Arc<Vec<u8>>) -> Result<KvCache> {
        self.check_whole()?;
        check_bytes(&bytes)?;
        KvCache::load(&self.config, |note| ffi::load_safetensors_bytes(bytes, Some(note), &self.io))
    }

    /// A file would lack what the other computers have cached.
    fn check_whole(&self) -> Result<()> {
        match self.tail {
            Some(_) => Err(MlxError::Snapshot("the model runs on several computers".into())),
            None => Ok(()),
        }
    }

    /// Returns unused GPU memory to the system. Worth calling when the model goes idle.
    pub fn release_buffers(&self) {
        release_buffers(&self.gpu);
        if let Some(tail) = &self.tail {
            tail.layers.release_buffers();
        }
    }
}

impl MlxPipelineHead {
    /// Loads this computer's part of a model folder. The weights of the other layers are not
    /// read, but all others must be there.
    pub fn load(self, dir: &Path) -> Result<MlxModel> {
        MlxModel::load_part(dir, Some(self))
    }
}

/// Reads the weights into GPU memory and returns their size.
fn make_resident<'a, I: Iterator<Item = &'a MlxArray>>(device: &MlxDevice, weights: impl Fn() -> I) -> Result<u64> {
    // Keep them resident as far as the system allows. Without this, macOS may compress them
    // between requests. Failing to do so costs speed, not correctness.
    if let Err(error) = device.recommended_memory().and_then(ffi::set_wired_limit) {
        tracing::debug!(%error, "the wired memory limit stays as it is");
    }
    ffi::eval(weights())?;
    Ok(weights().map(|a| a.byte_len() as u64).sum())
}

fn release_buffers(gpu: &MlxStream) {
    if let Err(error) = gpu.synchronize().and_then(|()| ffi::clear_buffer_cache()) {
        tracing::warn!(%error, "could not release GPU buffers");
    }
}

/// A sequence that is being continued token by token.
pub struct Generation<'m> {
    model: &'m MlxModel,
    cache: KvCache,
    sampler: Sampler,
    greedy: bool,
    /// The part of the prompt that was not processed yet.
    waiting: Vec<u32>,
    /// The next token if `greedy`, otherwise the scores to draw it from. The GPU computes
    /// this while the caller handles the previous token.
    ready: Option<MlxArray>,
}

impl Generation<'_> {
    /// Processes the next piece of the prompt and returns true once all of it is done.
    /// Callers can cancel, or serve other sequences, between two pieces.
    pub fn process_prompt(&mut self) -> Result<bool> {
        if self.waiting.is_empty() {
            return Ok(true);
        }
        let piece: Vec<u32> = self.waiting.drain(..self.waiting.len().min(PROMPT_STEP)).collect();
        let hidden = self.model.hidden(&mut self.cache, &self.model.token_array(&piece)?)?;
        if self.waiting.is_empty() {
            let next = self.choose(&hidden)?;
            ffi::eval([&next])?;
            self.ready = Some(next);
        } else {
            ffi::eval(self.cache.arrays())?;
            ffi::clear_buffer_cache()?;
        }
        Ok(self.waiting.is_empty())
    }

    /// Returns the next token and starts to compute the one after it.
    pub fn next_token(&mut self) -> Result<u32> {
        while !self.process_prompt()? {}
        let s = &self.model.gpu;
        let ready = self.ready.take().ok_or_else(|| MlxError::Runtime("an earlier step failed".into()))?;
        if self.greedy {
            // Queue the next step before waiting for this one, so that the GPU never idles.
            self.advance(&ready.reshape(&[1, 1], s)?)?;
            return ready.item_u32();
        }
        let token = self.sampler.sample(&mut ready.to_f32_vec(s)?)?;
        self.advance(&self.model.token_array(&[token])?)?;
        Ok(token)
    }

    fn advance(&mut self, token: &MlxArray) -> Result<()> {
        let hidden = self.model.hidden(&mut self.cache, token)?;
        let next = self.choose(&hidden)?;
        ffi::async_eval([&next])?;
        self.ready = Some(next);
        Ok(())
    }

    fn choose(&self, hidden: &MlxArray) -> Result<MlxArray> {
        let scores = self.model.last_scores(hidden)?;
        if self.greedy { scores.argmax_last(&self.model.gpu) } else { Ok(scores) }
    }

    /// Ends the sequence. The cache covers the processed part of the prompt and every token
    /// that was returned.
    pub fn into_cache(self) -> KvCache {
        self.cache
    }
}

#[cfg(test)]
mod tests;
