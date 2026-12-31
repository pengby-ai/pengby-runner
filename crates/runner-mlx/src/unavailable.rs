//! Stands in for the native engine where it cannot run. Nothing here pretends to produce
//! output: a model cannot be loaded, so none of the other types can ever exist.

use crate::config::ModelConfig;
use crate::pipeline::{Hidden, MlxPipelineHead};
use crate::sampler::SamplingParams;
use crate::text::TextCodec;
use crate::{MlxError, Result};
use std::convert::Infallible;
use std::ops::Range;
use std::path::Path;

fn unavailable<T>() -> Result<T> {
    let reason = "the native engine needs an Apple silicon Mac and a build with the `mlx` feature";
    Err(MlxError::Unavailable(reason.into()))
}

pub fn runtime_version() -> Option<String> {
    None
}

pub fn check_device() -> Result<()> {
    unavailable()
}

pub fn release_unused_memory() {}

pub struct MlxModel(Infallible);
pub struct KvCache(Infallible);
pub struct Generation<'m>(Infallible, std::marker::PhantomData<&'m ()>);
pub struct MlxPipelineStage(Infallible);

impl MlxPipelineHead {
    pub fn load(self, _: &Path) -> Result<MlxModel> {
        unavailable()
    }
}

impl MlxPipelineStage {
    pub fn load(_: &Path, _: ModelConfig, _: Range<usize>) -> Result<Self> {
        unavailable()
    }

    pub fn layers(&self) -> Range<usize> {
        match self.0 {}
    }

    pub fn memory_bytes(&self) -> u64 {
        match self.0 {}
    }

    pub fn sequences(&self) -> usize {
        match self.0 {}
    }

    pub fn step(&mut self, _: u64, _: usize, _: &Hidden) -> Result<Hidden> {
        match self.0 {}
    }

    pub fn trim(&mut self, _: u64, _: usize) {
        match self.0 {}
    }

    pub fn fork(&mut self, _: u64, _: u64, _: usize) -> Result<()> {
        match self.0 {}
    }

    pub fn forget(&mut self, _: u64) {
        match self.0 {}
    }

    pub fn release_buffers(&self) {
        match self.0 {}
    }
}

impl MlxModel {
    pub fn load(_: &Path) -> Result<Self> {
        unavailable()
    }

    pub fn config(&self) -> &ModelConfig {
        match self.0 {}
    }

    pub fn codec(&self) -> &TextCodec {
        match self.0 {}
    }

    pub fn memory_bytes(&self) -> u64 {
        match self.0 {}
    }

    pub fn new_cache(&self) -> KvCache {
        match self.0 {}
    }

    pub fn logits(&self, _: &mut KvCache, _: &[u32]) -> Result<Vec<Vec<f32>>> {
        match self.0 {}
    }

    pub fn start(&self, _: KvCache, _: &[u32], _: SamplingParams) -> Result<Generation<'_>> {
        match self.0 {}
    }

    pub fn fork_cache(&self, _: &KvCache, _: usize) -> Result<KvCache> {
        match self.0 {}
    }

    pub fn save_cache(&self, _: &KvCache, _: usize, _: &Path) -> Result<()> {
        match self.0 {}
    }

    pub fn load_cache(&self, _: &Path) -> Result<KvCache> {
        match self.0 {}
    }

    pub fn load_cache_bytes(&self, _: std::sync::Arc<Vec<u8>>) -> Result<KvCache> {
        match self.0 {}
    }

    pub fn release_buffers(&self) {
        match self.0 {}
    }
}

impl KvCache {
    pub fn len(&self) -> usize {
        match self.0 {}
    }

    pub fn is_empty(&self) -> bool {
        match self.0 {}
    }

    pub fn trim(&mut self, _: usize) {
        match self.0 {}
    }

    pub fn memory_bytes(&self) -> u64 {
        match self.0 {}
    }
}

impl Generation<'_> {
    pub fn process_prompt(&mut self) -> Result<bool> {
        match self.0 {}
    }

    pub fn next_token(&mut self) -> Result<u32> {
        match self.0 {}
    }

    pub fn into_cache(self) -> KvCache {
        match self.0 {}
    }
}
