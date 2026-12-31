//! The building blocks of a transformer, on top of MLX.

use super::cache::KvCache;
use super::ffi::{self, Mask, MlxArray, MlxStream, Quantized, RopeFrequencies};
use super::weights::Weights;
use crate::config::{Architecture, ModelConfig, Quantization, RopeScaling};
use crate::{MlxError, Result};

/// A matrix of weights, stored as numbers or as small integers with a scale per group.
pub struct Matrix {
    weight: MlxArray,
    /// Scales, offsets and layout of a quantized matrix.
    packed: Option<(MlxArray, Option<MlxArray>, Quantization)>,
}

impl Matrix {
    /// Takes the matrix `prefix` with the given size from the weights.
    fn take(weights: &mut Weights, config: &ModelConfig, prefix: &str, rows: i32, columns: i32) -> Result<Self> {
        let name = format!("{prefix}.weight");
        if !weights.contains(&format!("{prefix}.scales")) {
            let weight = weights.take_shaped(&name, &[rows, columns])?;
            if !weight.dtype().is_float() {
                return Err(MlxError::Weights(format!("`{name}` holds {:?} without scales", weight.dtype())));
            }
            return Ok(Self { weight, packed: None });
        }
        let layout = config
            .quantization_for(prefix)
            .ok_or_else(|| MlxError::Weights(format!("`{prefix}` is quantized, but config.json does not say how")))?;
        if columns % layout.group_size != 0 || columns * layout.bits % 32 != 0 {
            return Err(MlxError::Weights(format!("`{prefix}` cannot be split into groups of {}", layout.group_size)));
        }
        let weight = weights.take_shaped(&name, &[rows, columns * layout.bits / 32])?;
        if weight.dtype() != ffi::Dtype::U32 {
            return Err(MlxError::Weights(format!("`{name}` is quantized, but holds {:?}", weight.dtype())));
        }
        let groups = [rows, columns / layout.group_size];
        let scales = weights.take_shaped(&format!("{prefix}.scales"), &groups)?;
        let offsets = weights.take_optional(&format!("{prefix}.biases"), &groups)?;
        Ok(Self { weight, packed: Some((scales, offsets, layout)) })
    }

    fn quantized<'a>(
        weight: &'a MlxArray,
        (scales, offsets, layout): (&'a MlxArray, Option<&'a MlxArray>, Quantization),
    ) -> Quantized<'a> {
        Quantized { weight, scales, biases: offsets, group_size: layout.group_size, bits: layout.bits }
    }

    /// `x · Wᵀ`: one output for each row of the matrix.
    pub fn apply(&self, x: &MlxArray, s: &MlxStream) -> Result<MlxArray> {
        match &self.packed {
            Some((scales, offsets, layout)) => {
                ffi::quantized_matmul(x, &Self::quantized(&self.weight, (scales, offsets.as_ref(), *layout)), s)
            }
            None => x.matmul(&self.weight.transpose(&[1, 0], s)?, s),
        }
    }

    /// The given rows as plain numbers.
    pub fn rows(&self, rows: &MlxArray, s: &MlxStream) -> Result<MlxArray> {
        let weight = self.weight.take_rows(rows, s)?;
        let Some((scales, offsets, layout)) = &self.packed else { return Ok(weight) };
        let scales = scales.take_rows(rows, s)?;
        let offsets = offsets.as_ref().map(|o| o.take_rows(rows, s)).transpose()?;
        ffi::dequantize(&Self::quantized(&weight, (&scales, offsets.as_ref(), *layout)), s)
    }

    fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        let packed = self.packed.iter().flat_map(|(scales, offsets, _)| std::iter::once(scales).chain(offsets));
        std::iter::once(&self.weight).chain(packed)
    }
}

pub struct Linear {
    matrix: Matrix,
    bias: Option<MlxArray>,
}

impl Linear {
    pub fn take(weights: &mut Weights, config: &ModelConfig, prefix: &str, rows: i32, columns: i32) -> Result<Self> {
        let matrix = Matrix::take(weights, config, prefix, rows, columns)?;
        Ok(Self { matrix, bias: weights.take_optional(&format!("{prefix}.bias"), &[rows])? })
    }

    pub fn apply(&self, x: &MlxArray, s: &MlxStream) -> Result<MlxArray> {
        let out = self.matrix.apply(x, s)?;
        match &self.bias {
            Some(bias) => out.add(bias, s),
            None => Ok(out),
        }
    }

    pub fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        self.matrix.arrays().chain(&self.bias)
    }
}

/// Turns tokens into vectors, and with [`Embedding::scores`] vectors into scores.
pub struct Embedding(Matrix);

impl Embedding {
    pub fn take(weights: &mut Weights, config: &ModelConfig, prefix: &str) -> Result<Self> {
        Matrix::take(weights, config, prefix, config.vocab_size, config.hidden_size).map(Self)
    }

    pub fn vectors(&self, tokens: &MlxArray, s: &MlxStream) -> Result<MlxArray> {
        self.0.rows(tokens, s)
    }

    /// Used by models whose output layer shares its weights with the embedding.
    pub fn scores(&self, x: &MlxArray, s: &MlxStream) -> Result<MlxArray> {
        self.0.apply(x, s)
    }

    pub fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        self.0.arrays()
    }
}

/// Rotates queries and keys by an angle that depends on their position.
pub struct Rope {
    dims: i32,
    traditional: bool,
    base: f32,
    wavelengths: Option<MlxArray>,
    scale: f32,
}

impl Rope {
    pub fn new(config: &ModelConfig) -> Result<Self> {
        let wavelengths = config.rope_wavelengths();
        Ok(Self {
            dims: config.head_dim,
            traditional: config.rope_traditional,
            base: config.rope_theta,
            wavelengths: wavelengths.map(|w| MlxArray::from_f32(&w, &[w.len() as i32])).transpose()?,
            scale: match config.rope_scaling {
                RopeScaling::Linear(factor) => 1.0 / factor,
                RopeScaling::None | RopeScaling::Llama3 { .. } => 1.0,
            },
        })
    }

    /// `offset` is the position of the first element along the second to last axis.
    fn apply(&self, x: &MlxArray, offset: i32, s: &MlxStream) -> Result<MlxArray> {
        let frequencies = match &self.wavelengths {
            Some(list) => RopeFrequencies::Wavelengths(list),
            None => RopeFrequencies::Base(self.base),
        };
        ffi::rope(x, self.dims, self.traditional, &frequencies, self.scale, offset, s)
    }

    pub fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        self.wavelengths.iter()
    }
}

struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    /// Qwen3 normalizes each head's queries and keys.
    norms: Option<(MlxArray, MlxArray)>,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    norm_eps: f32,
    window: Option<usize>,
}

impl Attention {
    fn take(weights: &mut Weights, config: &ModelConfig, layer: usize) -> Result<Self> {
        let prefix = format!("model.layers.{layer}.self_attn");
        let (heads, kv_heads, head_dim) = (config.heads, config.kv_heads, config.head_dim);
        let mut linear = |name: &str, rows: i32, columns: i32| {
            Linear::take(weights, config, &format!("{prefix}.{name}"), rows, columns)
        };
        let query = linear("q_proj", heads * head_dim, config.hidden_size)?;
        let key = linear("k_proj", kv_heads * head_dim, config.hidden_size)?;
        let value = linear("v_proj", kv_heads * head_dim, config.hidden_size)?;
        let output = linear("o_proj", config.hidden_size, heads * head_dim)?;
        if config.architecture == Architecture::Qwen2 && [&query, &key, &value].iter().any(|l| l.bias.is_none()) {
            return Err(MlxError::Weights(format!("`{prefix}` lacks the biases of this architecture")));
        }
        let norms = if config.architecture == Architecture::Qwen3 {
            let mut norm = |name: &str| weights.take_shaped(&format!("{prefix}.{name}.weight"), &[head_dim]);
            Some((norm("q_norm")?, norm("k_norm")?))
        } else {
            None
        };
        let window = config.windows[layer];
        Ok(Self { query, key, value, output, norms, heads, kv_heads, head_dim, norm_eps: config.norm_eps, window })
    }

    fn apply(&self, x: &MlxArray, slot: usize, cache: &mut KvCache, rope: &Rope, s: &MlxStream) -> Result<MlxArray> {
        let (batch, len) = (x.shape()[0], x.shape()[1]);
        let offset = cache.offset();
        let split = |x: MlxArray, heads: i32, norm: Option<&MlxArray>| -> Result<MlxArray> {
            let mut x = x.reshape(&[batch, len, heads, self.head_dim], s)?;
            if let Some(weight) = norm {
                x = ffi::rms_norm(&x, weight, self.norm_eps, s)?;
            }
            x.transpose(&[0, 2, 1, 3], s)
        };
        let (query_norm, key_norm) = self.norms.as_ref().map(|(q, k)| (q, k)).unzip();
        let queries = split(self.query.apply(x, s)?, self.heads, query_norm)?;
        let keys = split(self.key.apply(x, s)?, self.kv_heads, key_norm)?;
        let values = split(self.value.apply(x, s)?, self.kv_heads, None)?;

        let queries = rope.apply(&queries, offset, s)?;
        let keys = rope.apply(&keys, offset, s)?;
        let (keys, values) = cache.append(slot, &keys, &values, s)?;

        let limit = window_mask(self.window, offset, len)?;
        let mask = match &limit {
            Some(array) => Mask::Explicit(array),
            None if len > 1 => Mask::Causal,
            None => Mask::None,
        };
        // Shared key/value heads are repeated by the attention function itself.
        let scale = (self.head_dim as f32).sqrt().recip();
        let out = ffi::attention(&queries, &keys, &values, scale, &mask, s)?;
        let out = out.transpose(&[0, 2, 1, 3], s)?.reshape(&[batch, len, self.heads * self.head_dim], s)?;
        self.output.apply(&out, s)
    }

    fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        let norms = self.norms.iter().flat_map(|(q, k)| [q, k]);
        [&self.query, &self.key, &self.value, &self.output].into_iter().flat_map(Linear::arrays).chain(norms)
    }
}

/// The mask for `len` new positions after `offset`, if some of them must not see the start
/// of the sequence. A window of `n` covers a position and the `n - 1` before it.
fn window_mask(window: Option<usize>, offset: i32, len: i32) -> Result<Option<MlxArray>> {
    let total = (offset + len) as usize;
    let Some(window) = window.filter(|w| total > *w) else { return Ok(None) };
    let visible: Vec<bool> = (offset as usize..total)
        .flat_map(|query| (0..total).map(move |key| key <= query && query - key < window))
        .collect();
    MlxArray::from_bool(&visible, &[len, total as i32]).map(Some)
}

/// The gated feed-forward part: `down(silu(gate(x)) * up(x))`.
struct FeedForward {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn take(weights: &mut Weights, config: &ModelConfig, layer: usize) -> Result<Self> {
        let (inner, outer) = (config.intermediate_size, config.hidden_size);
        let mut linear = |name: &str, rows: i32, columns: i32| {
            Linear::take(weights, config, &format!("model.layers.{layer}.mlp.{name}"), rows, columns)
        };
        Ok(Self {
            gate: linear("gate_proj", inner, outer)?,
            up: linear("up_proj", inner, outer)?,
            down: linear("down_proj", outer, inner)?,
        })
    }

    fn apply(&self, x: &MlxArray, s: &MlxStream) -> Result<MlxArray> {
        let gate = self.gate.apply(x, s)?;
        let gate = gate.multiply(&gate.sigmoid(s)?, s)?;
        self.down.apply(&gate.multiply(&self.up.apply(x, s)?, s)?, s)
    }

    fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        [&self.gate, &self.up, &self.down].into_iter().flat_map(Linear::arrays)
    }
}

pub struct Block {
    attention_norm: MlxArray,
    attention: Attention,
    feed_forward_norm: MlxArray,
    feed_forward: FeedForward,
    norm_eps: f32,
    /// Its place in the cache. Differs from the number of the layer if this computer does not
    /// have the first layers of the model.
    slot: usize,
}

impl Block {
    pub fn take(weights: &mut Weights, config: &ModelConfig, layer: usize, slot: usize) -> Result<Self> {
        let norm = |weights: &mut Weights, name: &str| {
            weights.take_shaped(&format!("model.layers.{layer}.{name}.weight"), &[config.hidden_size])
        };
        Ok(Self {
            attention_norm: norm(weights, "input_layernorm")?,
            attention: Attention::take(weights, config, layer)?,
            feed_forward_norm: norm(weights, "post_attention_layernorm")?,
            feed_forward: FeedForward::take(weights, config, layer)?,
            norm_eps: config.norm_eps,
            slot,
        })
    }

    pub fn apply(&self, x: &MlxArray, cache: &mut KvCache, rope: &Rope, s: &MlxStream) -> Result<MlxArray> {
        let normed = ffi::rms_norm(x, &self.attention_norm, self.norm_eps, s)?;
        let x = x.add(&self.attention.apply(&normed, self.slot, cache, rope, s)?, s)?;
        let normed = ffi::rms_norm(&x, &self.feed_forward_norm, self.norm_eps, s)?;
        x.add(&self.feed_forward.apply(&normed, s)?, s)
    }

    pub fn arrays(&self) -> impl Iterator<Item = &MlxArray> {
        [&self.attention_norm, &self.feed_forward_norm]
            .into_iter()
            .chain(self.attention.arrays())
            .chain(self.feed_forward.arrays())
    }
}
