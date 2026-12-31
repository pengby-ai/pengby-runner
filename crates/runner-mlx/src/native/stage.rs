//! Some layers of a model whose other layers are on other computers.

use super::cache::KvCache;
use super::ffi::{self, MlxArray, MlxDevice, MlxStream};
use super::layers::{Block, Rope};
use super::weights::Weights;
use super::{PROMPT_STEP, make_resident, release_buffers};
use crate::config::ModelConfig;
use crate::pipeline::{Hidden, is_in_stage};
use crate::{MlxError, Result};
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

/// Consecutive layers of a model in GPU memory, and what they have cached of each sequence.
/// Like a model, a stage must stay on the thread that loaded it.
pub struct MlxPipelineStage {
    layers: Range<usize>,
    hidden_size: i32,
    blocks: Vec<Block>,
    rope: Rope,
    caches: HashMap<u64, KvCache>,
    gpu: MlxStream,
    memory_bytes: u64,
}

impl MlxPipelineStage {
    /// Loads the given layers from a folder with safetensors weights. Other weights in there
    /// are not read. The files are not needed anymore once this returns.
    pub fn load(dir: &Path, config: ModelConfig, layers: Range<usize>) -> Result<Self> {
        if layers.is_empty() || layers.end > config.layers {
            let reason = format!("it has {} layers, and not {layers:?}", config.layers);
            return Err(MlxError::Model { path: dir.to_owned(), reason });
        }
        let device = MlxDevice::gpu()?;
        let (gpu, io) = (MlxStream::new(&device)?, MlxStream::new(&MlxDevice::cpu()?)?);
        let mut weights = Weights::open_matching(dir, &io, |name| is_in_stage(name, &layers))?;
        weights.discard(|name| name.ends_with(".rotary_emb.inv_freq"));
        let blocks = layers.clone().enumerate().map(|(slot, layer)| Block::take(&mut weights, &config, layer, slot));
        let blocks = blocks.collect::<Result<Vec<_>>>()?;
        weights.finish()?;
        let rope = Rope::new(&config)?;
        let arrays = || blocks.iter().flat_map(Block::arrays).chain(rope.arrays());
        let memory_bytes = make_resident(&device, arrays)?;
        let hidden_size = config.hidden_size;
        Ok(Self { layers, hidden_size, blocks, rope, caches: HashMap::new(), gpu, memory_bytes })
    }

    /// The layers of the model that are here.
    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// Size of the weights in memory.
    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// How many sequences have something cached.
    pub fn sequences(&self) -> usize {
        self.caches.len()
    }

    /// Runs the layers on new positions of a sequence, of which `cached` positions must be
    /// known. After a failure, the sequence is forgotten.
    pub fn step(&mut self, sequence: u64, cached: usize, hidden: &Hidden) -> Result<Hidden> {
        // It is only put back if everything goes well.
        let known = self.caches.remove(&sequence);
        let mut cache = known.unwrap_or_else(|| KvCache::new(self.blocks.len()));
        if cache.len() != cached {
            let len = cache.len();
            return Err(MlxError::Remote(format!("{cached} positions should be cached, but {len} are")));
        }
        let [batch, len, size] = hidden.shape;
        if batch != 1 || size != self.hidden_size {
            return Err(MlxError::Remote(format!("hidden states of shape {:?} do not fit the model", hidden.shape)));
        }
        let mut x = MlxArray::from_raw_bytes(hidden)?;
        for block in &self.blocks {
            x = block.apply(&x, &mut cache, &self.rope, &self.gpu)?;
        }
        cache.advance(len);
        let out = x.to_raw_bytes(&self.gpu)?;
        if len as usize >= PROMPT_STEP {
            drop(x);
            ffi::clear_buffer_cache()?;
        }
        self.caches.insert(sequence, cache);
        Ok(out)
    }

    /// Forgets everything after the first `keep` positions of a sequence.
    pub fn trim(&mut self, sequence: u64, keep: usize) {
        if let Some(cache) = self.caches.get_mut(&sequence) {
            cache.trim(keep);
        }
    }

    /// Begins the sequence `to` with the first `keep` positions of `from`.
    pub fn fork(&mut self, from: u64, to: u64, keep: usize) -> Result<()> {
        if let Some(cache) = self.caches.get(&from) {
            let copy = cache.fork(keep, &self.gpu)?;
            self.caches.insert(to, copy);
        }
        Ok(())
    }

    /// Frees the memory of a sequence.
    pub fn forget(&mut self, sequence: u64) {
        self.caches.remove(&sequence);
    }

    /// Returns unused GPU memory to the system.
    pub fn release_buffers(&self) {
        release_buffers(&self.gpu);
    }
}
