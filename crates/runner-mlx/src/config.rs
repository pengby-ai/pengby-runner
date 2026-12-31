//! Reads `config.json`: the shape of a model and how its weights are stored.

use crate::{MlxError, Result};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    Qwen3,
    Qwen2,
    Llama,
    Mistral,
}

impl Architecture {
    /// True if this crate implements the model type named in `config.json`.
    pub fn is_supported(model_type: &str) -> bool {
        Self::parse(model_type).is_some()
    }

    fn parse(model_type: &str) -> Option<Self> {
        Some(match model_type {
            "qwen3" => Self::Qwen3,
            "qwen2" => Self::Qwen2,
            "llama" => Self::Llama,
            "mistral" => Self::Mistral,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeScaling {
    None,
    /// Positions are divided by this factor.
    Linear(f32),
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_context: f64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub architecture: Architecture,
    pub hidden_size: i32,
    pub layers: usize,
    pub intermediate_size: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub rope_traditional: bool,
    pub rope_scaling: RopeScaling,
    /// `None` when the file does not say. The weights decide in that case.
    pub tied_embeddings: Option<bool>,
    pub context_length: u32,
    /// Attention window of each layer. `None` sees the whole context.
    pub windows: Vec<Option<usize>>,
    pub quantization: Option<Quantization>,
    /// Layers stored differently from the rest. `None` marks a layer that is not quantized.
    pub quantization_overrides: HashMap<String, Option<Quantization>>,
    pub eos_token_ids: Vec<u32>,
}

#[derive(Deserialize)]
struct Raw {
    model_type: String,
    hidden_size: i32,
    num_hidden_layers: usize,
    intermediate_size: i32,
    num_attention_heads: i32,
    num_key_value_heads: Option<i32>,
    head_dim: Option<i32>,
    vocab_size: i32,
    rms_norm_eps: Option<f32>,
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_traditional: bool,
    rope_scaling: Option<Value>,
    /// Newer files keep all rotary settings here instead.
    rope_parameters: Option<Value>,
    tie_word_embeddings: Option<bool>,
    max_position_embeddings: Option<u32>,
    sliding_window: Option<usize>,
    #[serde(default)]
    use_sliding_window: bool,
    max_window_layers: Option<usize>,
    layer_types: Option<Vec<String>>,
    hidden_act: Option<String>,
    quantization: Option<Value>,
    quantization_config: Option<Value>,
    eos_token_id: Option<Value>,
}

impl ModelConfig {
    pub fn parse(text: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(text).map_err(|e| MlxError::UnsupportedConfig(e.to_string()))?;
        // Check the type first: other architectures would fail on some missing field instead.
        let model_type = value["model_type"].as_str().unwrap_or("unknown").to_owned();
        let architecture = Architecture::parse(&model_type).ok_or(MlxError::UnsupportedArchitecture(model_type))?;
        let raw: Raw = serde_json::from_value(value).map_err(|e| MlxError::UnsupportedConfig(e.to_string()))?;
        Self::from_raw(architecture, raw)
    }

    fn from_raw(architecture: Architecture, raw: Raw) -> Result<Self> {
        let unsupported = |what: String| MlxError::UnsupportedConfig(what);
        debug_assert!(Architecture::is_supported(&raw.model_type));
        if let Some(activation) = raw.hidden_act.as_deref().filter(|a| !matches!(*a, "silu" | "swish")) {
            return Err(unsupported(format!("activation `{activation}`")));
        }
        let heads = raw.num_attention_heads;
        let kv_heads = raw.num_key_value_heads.unwrap_or(heads);
        let positive = [raw.hidden_size, raw.intermediate_size, heads, kv_heads, raw.vocab_size];
        if raw.num_hidden_layers == 0 || positive.iter().any(|n| *n <= 0) {
            return Err(unsupported("a size is zero or negative".into()));
        }
        if heads % kv_heads != 0 {
            return Err(unsupported(format!("{heads} attention heads cannot share {kv_heads} key/value heads")));
        }
        let head_dim = match raw.head_dim {
            Some(dim) if dim > 0 => dim,
            Some(dim) => return Err(unsupported(format!("head_dim {dim}"))),
            None if raw.hidden_size % heads == 0 => raw.hidden_size / heads,
            None => return Err(unsupported("hidden_size is not a multiple of the head count".into())),
        };
        if head_dim % 2 != 0 {
            return Err(unsupported(format!("odd head_dim {head_dim}")));
        }

        let rope = raw.rope_parameters.as_ref().or(raw.rope_scaling.as_ref()).unwrap_or(&Value::Null);
        let theta = raw.rope_theta.or_else(|| rope["rope_theta"].as_f64()).unwrap_or(10_000.0);
        let quantization = raw.quantization.or(raw.quantization_config);
        let (quantization, quantization_overrides) = match &quantization {
            Some(value) => parse_quantization(value)?,
            None => (None, HashMap::new()),
        };

        let windows = (0..raw.num_hidden_layers)
            .map(|layer| {
                let window = raw.sliding_window?;
                let windowed = match (&raw.layer_types, architecture) {
                    (Some(types), _) => types.get(layer).is_some_and(|t| t == "sliding_attention"),
                    (None, Architecture::Mistral) => true,
                    (None, Architecture::Qwen2 | Architecture::Qwen3) => {
                        raw.use_sliding_window && layer >= raw.max_window_layers.unwrap_or(0)
                    }
                    (None, Architecture::Llama) => false,
                };
                windowed.then_some(window)
            })
            .collect();

        Ok(Self {
            architecture,
            hidden_size: raw.hidden_size,
            layers: raw.num_hidden_layers,
            intermediate_size: raw.intermediate_size,
            heads,
            kv_heads,
            head_dim,
            vocab_size: raw.vocab_size,
            norm_eps: raw.rms_norm_eps.unwrap_or(1e-6),
            rope_theta: theta as f32,
            rope_traditional: raw.rope_traditional,
            rope_scaling: parse_rope(rope)?,
            tied_embeddings: raw.tie_word_embeddings,
            context_length: raw.max_position_embeddings.unwrap_or(4096),
            windows,
            quantization,
            quantization_overrides,
            eos_token_ids: raw.eos_token_id.as_ref().map(token_ids).unwrap_or_default(),
        })
    }

    /// How the weights below `prefix` are quantized, if they are.
    pub fn quantization_for(&self, prefix: &str) -> Option<Quantization> {
        match self.quantization_overrides.get(prefix) {
            Some(own) => *own,
            None => self.quantization,
        }
    }

    /// Wavelength of each rotary frequency, for models that adjust them one by one.
    pub fn rope_wavelengths(&self) -> Option<Vec<f32>> {
        let RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_context } = self.rope_scaling
        else {
            return None;
        };
        let dims = f64::from(self.head_dim);
        let base = f64::from(self.rope_theta);
        let turn = std::f64::consts::TAU;
        let longest = original_context / low_freq_factor;
        let shortest = original_context / high_freq_factor;
        let adjust = |i: i32| {
            let period = base.powf(f64::from(2 * i) / dims);
            let wavelength = turn * period;
            if wavelength < shortest {
                period
            } else if wavelength > longest {
                period * factor
            } else {
                let blend = (original_context / wavelength - low_freq_factor) / (high_freq_factor - low_freq_factor);
                period / ((1.0 - blend) / factor + blend)
            }
        };
        Some((0..self.head_dim / 2).map(|i| adjust(i) as f32).collect())
    }
}

/// `eos_token_id` is a number in some files and a list in others.
pub(crate) fn token_ids(value: &Value) -> Vec<u32> {
    let one = |v: &Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
    match value {
        Value::Array(items) => items.iter().filter_map(one).collect(),
        other => one(other).into_iter().collect(),
    }
}

fn parse_rope(value: &Value) -> Result<RopeScaling> {
    let kind = value["rope_type"].as_str().or_else(|| value["type"].as_str()).unwrap_or("default");
    let number = |name: &str| {
        value[name]
            .as_f64()
            .filter(|n| *n > 0.0)
            .ok_or_else(|| MlxError::UnsupportedConfig(format!("rope scaling `{kind}` without a valid `{name}`")))
    };
    match kind {
        "default" => Ok(RopeScaling::None),
        "linear" => Ok(RopeScaling::Linear(number("factor")? as f32)),
        "llama3" => Ok(RopeScaling::Llama3 {
            factor: number("factor")?,
            low_freq_factor: number("low_freq_factor")?,
            high_freq_factor: number("high_freq_factor")?,
            original_context: number("original_max_position_embeddings")?,
        }),
        other => Err(MlxError::UnsupportedConfig(format!("rope scaling `{other}`"))),
    }
}

type Quantizations = (Option<Quantization>, HashMap<String, Option<Quantization>>);

fn parse_quantization(value: &Value) -> Result<Quantizations> {
    let bad = |what: &str| MlxError::UnsupportedConfig(format!("quantization {what}"));
    let read = |value: &Value, fallback: Option<Quantization>| -> Result<Quantization> {
        if let Some(mode) = value["mode"].as_str().filter(|m| *m != "affine") {
            return Err(bad(&format!("mode `{mode}`")));
        }
        let number = |name: &str, default: Option<i32>| {
            value[name]
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .or(default)
                .ok_or_else(|| bad(&format!("without `{name}`")))
        };
        let found = Quantization {
            group_size: number("group_size", fallback.map(|q| q.group_size))?,
            bits: number("bits", fallback.map(|q| q.bits))?,
        };
        if !matches!(found.bits, 2..=6 | 8) || found.group_size <= 0 {
            return Err(bad(&format!("with {} bits in groups of {}", found.bits, found.group_size)));
        }
        Ok(found)
    };
    let Some(fields) = value.as_object() else { return Ok((None, HashMap::new())) };
    let main = read(value, None)?;
    let mut overrides = HashMap::new();
    for (name, own) in fields {
        match own {
            Value::Object(_) => {
                overrides.insert(name.clone(), Some(read(own, Some(main))?));
            }
            Value::Bool(false) => {
                overrides.insert(name.clone(), None);
            }
            _ => {}
        }
    }
    Ok((Some(main), overrides))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base(model_type: &str) -> Value {
        json!({
            "model_type": model_type, "hidden_size": 64, "num_hidden_layers": 3, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 100, "rms_norm_eps": 1e-5,
            "rope_theta": 1_000_000.0, "max_position_embeddings": 2048
        })
    }

    fn parse(mut value: Value, extra: Value) -> Result<ModelConfig> {
        value.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        ModelConfig::parse(&value.to_string())
    }

    #[test]
    fn missing_head_dim_is_derived_and_a_given_one_wins() {
        assert_eq!(parse(base("qwen2"), json!({"head_dim": null})).unwrap().head_dim, 16);
        assert_eq!(parse(base("qwen3"), json!({"head_dim": 32})).unwrap().head_dim, 32);
        assert!(parse(base("llama"), json!({"hidden_size": 63})).is_err());
        assert!(parse(base("llama"), json!({"num_key_value_heads": 3})).is_err());
    }

    #[test]
    fn unsupported_models_are_named() {
        let error = parse(base("gemma3"), json!({})).unwrap_err();
        assert!(matches!(error, MlxError::UnsupportedArchitecture(name) if name == "gemma3"));
        for (extra, word) in [
            (json!({"rope_scaling": {"type": "longrope"}}), "longrope"),
            (json!({"quantization": {"bits": 4, "group_size": 32, "mode": "mxfp4"}}), "mxfp4"),
            (json!({"hidden_act": "gelu"}), "gelu"),
        ] {
            assert!(parse(base("llama"), extra).unwrap_err().to_string().contains(word), "{word}");
        }
    }

    #[test]
    fn rotary_settings_are_found_in_both_layouts() {
        let scaling = json!({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                             "original_max_position_embeddings": 8192});
        let old = parse(base("llama"), json!({"rope_scaling": scaling})).unwrap();
        let mut nested = scaling;
        nested["rope_theta"] = json!(1_000_000.0);
        let mut raw = base("llama");
        raw.as_object_mut().unwrap().remove("rope_theta");
        let new = parse(raw, json!({"rope_parameters": nested})).unwrap();
        assert_eq!((old.rope_theta, old.rope_scaling), (new.rope_theta, new.rope_scaling));
        assert!(matches!(old.rope_scaling, RopeScaling::Llama3 { .. }));
        assert_eq!(parse(base("llama"), json!({"rope_scaling": null})).unwrap().rope_wavelengths(), None);
    }

    #[test]
    fn llama3_scaling_leaves_short_waves_alone_and_stretches_long_ones() {
        let config = parse(
            base("llama"),
            json!({"rope_theta": 500_000.0, "head_dim": 128, "rope_scaling": {"rope_type": "llama3", "factor": 32.0,
                   "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}}),
        )
        .unwrap();
        let waves = config.rope_wavelengths().unwrap();
        let plain = |i: i32| 500_000f64.powf(f64::from(2 * i) / 128.0) as f32;
        assert_eq!(waves.len(), 64);
        assert_eq!((waves[0], waves[10]), (plain(0), plain(10)));
        assert!((waves[63] / plain(63) - 32.0).abs() < 1e-4);
        assert!(waves.windows(2).all(|w| w[0] < w[1]), "wavelengths grow without gaps");
    }

    #[test]
    fn layers_can_override_the_quantization() {
        let config = parse(
            base("qwen3"),
            json!({"quantization": {"bits": 4, "group_size": 64, "lm_head": {"bits": 8}, "model.embed_tokens": false}}),
        )
        .unwrap();
        assert_eq!(config.quantization_for("model.norm"), Some(Quantization { group_size: 64, bits: 4 }));
        assert_eq!(config.quantization_for("lm_head"), Some(Quantization { group_size: 64, bits: 8 }));
        assert_eq!(config.quantization_for("model.embed_tokens"), None);
    }

    #[test]
    fn windows_apply_only_where_the_model_uses_them() {
        let windows = |kind: &str, extra: Value| parse(base(kind), extra).unwrap().windows;
        assert_eq!(windows("mistral", json!({"sliding_window": 16})), [Some(16); 3]);
        assert_eq!(windows("mistral", json!({"sliding_window": null})), [None; 3]);
        assert_eq!(windows("qwen2", json!({"sliding_window": 16, "use_sliding_window": false})), [None; 3]);
        assert_eq!(
            windows("qwen2", json!({"sliding_window": 16, "use_sliding_window": true, "max_window_layers": 2})),
            [None, None, Some(16)]
        );
        assert_eq!(windows("llama", json!({"sliding_window": 16})), [None; 3]);
    }

    #[test]
    fn end_tokens_may_be_one_or_many() {
        assert_eq!(parse(base("llama"), json!({"eos_token_id": 7})).unwrap().eos_token_ids, [7]);
        assert_eq!(parse(base("llama"), json!({"eos_token_id": [7, 8]})).unwrap().eos_token_ids, [7, 8]);
    }
}
