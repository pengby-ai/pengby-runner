//! Keeps the keys and values of tokens the model has seen, so that each is computed once.

use super::ffi::{self, Loaded, MlxArray, MlxStream};
use crate::config::ModelConfig;
use crate::pipeline::{Hidden, PipelineTail};
use crate::{MlxError, Result};
use serde_json::{Value, json};
use std::cell::Cell;
use std::ffi::CStr;
use std::path::Path;
use std::rc::Rc;

/// Buffers grow by at least this many positions, so that most tokens need no new buffer.
const STEP: i32 = 256;

const NOTE: &CStr = c"kv_snapshot";

/// Raised whenever the layout of saved caches changes.
const FORMAT: u64 = 1;

#[derive(Default)]
struct Layer {
    /// Keys and values, both `[1, kv_heads, capacity, head_dim]`. Only the first positions
    /// are in use.
    buffers: Option<(MlxArray, MlxArray)>,
}

/// The layers that run on other computers, and the sequences they know.
pub(super) struct Tail {
    pub layers: Box<dyn PipelineTail>,
    last_sequence: Cell<u64>,
}

impl Tail {
    pub fn new(layers: Box<dyn PipelineTail>) -> Self {
        Self { layers, last_sequence: Cell::new(0) }
    }
}

/// The part of a sequence's cache that other computers have. They do to it what happens to the
/// part that is here, and free it together with this.
struct Remote {
    tail: Rc<Tail>,
    sequence: u64,
}

impl Remote {
    fn new(tail: Rc<Tail>) -> Self {
        let sequence = tail.last_sequence.get() + 1;
        tail.last_sequence.set(sequence);
        Self { tail, sequence }
    }
}

impl Drop for Remote {
    fn drop(&mut self) {
        self.tail.layers.forget(self.sequence);
    }
}

/// The attention cache of one sequence.
pub struct KvCache {
    layers: Vec<Layer>,
    len: i32,
    remote: Option<Remote>,
}

impl KvCache {
    pub(super) fn new(layers: usize) -> Self {
        Self { layers: std::iter::repeat_with(Layer::default).take(layers).collect(), len: 0, remote: None }
    }

    /// A cache for the first `layers` layers of a model, while other computers have the rest.
    pub(super) fn with_tail(layers: usize, tail: &Rc<Tail>) -> Self {
        Self { remote: Some(Remote::new(tail.clone())), ..Self::new(layers) }
    }

    /// Runs the layers on other computers for positions that are yet to be counted by
    /// [`KvCache::advance`]. `None` if there are no such layers.
    pub(super) fn run_remote(&self, hidden: impl FnOnce() -> Result<Hidden>) -> Option<Result<Hidden>> {
        let remote = self.remote.as_ref()?;
        Some(hidden().and_then(|hidden| remote.tail.layers.step(remote.sequence, self.len(), hidden)))
    }

    /// How many tokens are cached.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forgets everything after the first `keep` tokens.
    pub fn trim(&mut self, keep: usize) {
        if keep >= self.len() {
            return;
        }
        self.len = keep as i32;
        if let Some(remote) = &self.remote {
            remote.tail.layers.trim(remote.sequence, keep);
        }
    }

    /// The memory it needs on this computer.
    pub fn memory_bytes(&self) -> u64 {
        self.layers.iter().flat_map(|l| &l.buffers).map(|(k, v)| (k.byte_len() + v.byte_len()) as u64).sum()
    }

    /// The position of the next token.
    pub(super) fn offset(&self) -> i32 {
        self.len
    }

    /// Adds the keys and values of new tokens to one layer, and returns those of the whole
    /// sequence. The tokens count only once [`KvCache::advance`] is called, after all layers.
    pub(super) fn append(
        &mut self,
        layer: usize,
        keys: &MlxArray,
        values: &MlxArray,
        s: &MlxStream,
    ) -> Result<(MlxArray, MlxArray)> {
        let (offset, end) = (self.len, self.len + keys.shape()[2]);
        let layer = &mut self.layers[layer];
        // The buffers leave the cache while they are updated: MLX changes them in place only
        // if there is no second reference.
        let (old_keys, old_values) = match layer.buffers.take() {
            Some((k, v)) => (Some(k), Some(v)),
            None => (None, None),
        };
        let write = |old: Option<MlxArray>, new: &MlxArray| -> Result<(MlxArray, MlxArray)> {
            let shape = new.shape().to_vec();
            let capacity = old.as_ref().map_or(0, |b| b.shape()[2]);
            let buffer = if end <= capacity {
                old
            } else {
                let grow = (end - offset).max(capacity / 8).max(1);
                let free = MlxArray::zeros(&[shape[0], shape[1], round_up(grow), shape[3]], new.dtype(), s)?;
                match old.filter(|_| offset > 0) {
                    Some(old) => {
                        let used = old.slice(&[0; 4], &[shape[0], shape[1], offset, shape[3]], s)?;
                        Some(MlxArray::concat(&[&used, &free], 2, s)?)
                    }
                    None => Some(free),
                }
            };
            let buffer = buffer.expect("a buffer with enough room exists at this point");
            let buffer = buffer.slice_update(new, &[0, 0, offset, 0], &[shape[0], shape[1], end, shape[3]], s)?;
            let used = buffer.slice(&[0; 4], &[shape[0], shape[1], end, shape[3]], s)?;
            Ok((buffer, used))
        };
        let (key_buffer, all_keys) = write(old_keys, keys)?;
        let (value_buffer, all_values) = write(old_values, values)?;
        layer.buffers = Some((key_buffer, value_buffer));
        Ok((all_keys, all_values))
    }

    pub(super) fn advance(&mut self, tokens: i32) {
        self.len += tokens;
    }

    pub(super) fn fork(&self, keep: usize, s: &MlxStream) -> Result<Self> {
        let len = self.len.min(i32::try_from(keep).unwrap_or(i32::MAX));
        let remote = self.remote.as_ref().map(|remote| (Remote::new(remote.tail.clone()), remote.sequence));
        if len == 0 {
            return Ok(Self { remote: remote.map(|(new, _)| new), ..Self::new(self.layers.len()) });
        }
        let part = |buffer: &MlxArray| {
            let shape = buffer.shape();
            buffer.slice(&[0; 4], &[shape[0], shape[1], len, shape[3]], s)
        };
        let copy = |layer: &Layer| {
            let buffers = layer.buffers.as_ref().map(|(k, v)| Ok::<_, MlxError>((part(k)?, part(v)?)));
            Ok(Layer { buffers: buffers.transpose()? })
        };
        let layers = self.layers.iter().map(copy).collect::<Result<_>>()?;
        let remote = remote.map(|(new, from)| {
            new.tail.layers.fork(from, new.sequence, len as usize);
            new
        });
        Ok(Self { layers, len, remote })
    }

    /// The arrays that hold the cache, to evaluate them.
    pub(super) fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        self.layers.iter().flat_map(|l| &l.buffers).flat_map(|(k, v)| [k, v])
    }

    /// Writes the first `len` tokens to a file whose name ends in `.safetensors`.
    pub(super) fn save(&self, len: usize, path: &Path, s: &MlxStream) -> Result<()> {
        let invalid = || MlxError::Snapshot(format!("{len} tokens were requested, but {} are cached", self.len));
        let end = i32::try_from(len).ok().filter(|n| *n > 0 && *n <= self.len).ok_or_else(invalid)?;
        let mut arrays = Vec::with_capacity(self.layers.len() * 2);
        for (index, layer) in self.layers.iter().enumerate() {
            let (keys, values) = layer.buffers.as_ref().ok_or_else(invalid)?;
            for (name, buffer) in [("k", keys), ("v", values)] {
                let shape = buffer.shape();
                let used = buffer.slice(&[0; 4], &[shape[0], shape[1], end, shape[3]], s)?;
                // A slice still refers to the whole buffer. This copies only the part in use.
                arrays.push((format!("{name}.{index}"), used.contiguous(s)?));
            }
        }
        ffi::eval(arrays.iter().map(|(_, a)| a))?;
        let note = json!({"format": FORMAT, "layers": self.layers.len(), "tokens": end}).to_string();
        ffi::save_safetensors(path, &arrays, (NOTE, &note))
    }

    /// Restores a saved cache after checking that it fits the model.
    pub(super) fn load(config: &ModelConfig, read: impl FnOnce(&CStr) -> Result<Loaded>) -> Result<Self> {
        let misfit = |what: String| MlxError::Snapshot(what);
        let mut loaded = read(NOTE)?;
        let note: Value = loaded.note.and_then(|n| serde_json::from_str(&n).ok()).unwrap_or(Value::Null);
        if note["format"] != FORMAT {
            return Err(misfit("it was not written by this version".into()));
        }
        let tokens = note["tokens"].as_i64().and_then(|n| i32::try_from(n).ok()).filter(|n| *n > 0);
        let len = tokens.ok_or_else(|| misfit("it does not say how long it is".into()))?;
        if loaded.arrays.len() != config.layers * 2 {
            return Err(misfit(format!("{} arrays for {} layers", loaded.arrays.len(), config.layers)));
        }
        let shape = [1, config.kv_heads, len, config.head_dim];
        let mut take = |name: String| {
            let array = loaded.arrays.remove(&name).ok_or_else(|| misfit(format!("`{name}` is missing")))?;
            if array.shape() != shape || !array.dtype().is_float() {
                return Err(misfit(format!("`{name}` is {:?} {:?}", array.dtype(), array.shape())));
            }
            Ok(array)
        };
        let layers = (0..config.layers)
            .map(|i| Ok(Layer { buffers: Some((take(format!("k.{i}"))?, take(format!("v.{i}"))?)) }))
            .collect::<Result<Vec<_>>>()?;
        let cache = Self { layers, len, remote: None };
        // Read the data now. The source may be gone by the time the cache is used.
        ffi::eval(cache.arrays())?;
        Ok(cache)
    }
}

fn round_up(positions: i32) -> i32 {
    (positions + STEP - 1) / STEP * STEP
}

#[cfg(test)]
mod tests {
    use super::super::ffi::MlxDevice;
    use super::*;

    fn block(s: &MlxStream, from: i32, len: i32) -> MlxArray {
        let data: Vec<f32> = (from..from + len).flat_map(|p| [p as f32, -p as f32]).collect();
        MlxArray::from_f32(&data, &[1, len, 1, 2]).unwrap().transpose(&[0, 2, 1, 3], s).unwrap()
    }

    #[test]
    fn appended_positions_survive_growth_and_trimming() {
        let s = MlxStream::new(&MlxDevice::gpu().unwrap()).unwrap();
        let mut cache = KvCache::new(1);
        let add = |cache: &mut KvCache, len: i32| {
            let new = block(&s, cache.offset(), len);
            let (keys, values) = cache.append(0, &new, &new, &s).unwrap();
            cache.advance(len);
            let expected: Vec<f32> = (0..cache.offset()).flat_map(|p| [p as f32, -p as f32]).collect();
            assert_eq!(keys.shape(), [1, 1, cache.offset(), 2]);
            assert_eq!(keys.to_f32_vec(&s).unwrap(), expected);
            assert_eq!(values.to_f32_vec(&s).unwrap(), expected);
        };
        for len in [3, 250, 1, 5, 700, 1] {
            add(&mut cache, len);
        }
        cache.trim(5000);
        assert_eq!(cache.len(), 960);
        cache.trim(100);
        add(&mut cache, 4);
        cache.trim(0);
        assert!(cache.is_empty());
        add(&mut cache, 2000);
    }
}
