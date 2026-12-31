//! A second implementation of the supported models, written from their definition in plain
//! loops over `f64`. It shares no code with the engine: no MLX, no cache, no tricks. It also
//! makes small random models, so that no download is needed to compare the two.

use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone)]
pub struct Spec {
    pub kind: &'static str,
    pub hidden: usize,
    pub layers: usize,
    pub inner: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub theta: f64,
    pub tied: bool,
    /// `rope_scaling` as it appears in config.json.
    pub scaling: Value,
    pub window: Option<usize>,
    /// Group size and bits.
    pub quantization: Option<(usize, usize)>,
    pub shards: usize,
}

impl Spec {
    pub fn new(kind: &'static str) -> Self {
        Self {
            kind,
            hidden: 64,
            layers: 3,
            inner: 96,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            vocab: 300,
            theta: 10_000.0,
            tied: false,
            scaling: Value::Null,
            window: None,
            quantization: None,
            shards: 1,
        }
    }
}

const EPS: f64 = 1e-5;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Evenly spread between `low` and `high`.
    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (self.next() >> 11) as f64 / (1u64 << 53) as f64 * (high - low)
    }
}

/// A matrix by rows, or a vector with one row.
struct Tensor {
    columns: usize,
    data: Vec<f64>,
}

impl Tensor {
    fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.columns..(i + 1) * self.columns]
    }

    /// `W · x`, with an optional bias.
    fn apply(&self, x: &[f64], bias: Option<&Tensor>) -> Vec<f64> {
        assert_eq!(x.len(), self.columns);
        self.data
            .chunks_exact(self.columns)
            .enumerate()
            .map(|(i, row)| row.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() + bias.map_or(0.0, |b| b.data[i]))
            .collect()
    }
}

pub struct Reference {
    spec: Spec,
    tensors: HashMap<String, Tensor>,
}

/// One tensor as stored in a file: name, type, shape and bytes.
type Stored = (String, &'static str, Vec<usize>, Vec<u8>);

impl Reference {
    /// Makes a random model, writes it to `dir`, and returns the same model for comparison.
    pub fn create(spec: &Spec, seed: u64, dir: &Path) -> Self {
        let mut random = Random(seed);
        let mut stored: Vec<Stored> = Vec::new();
        let mut tensors = HashMap::new();
        let floats = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();

        let mut vector =
            |name: String, len: usize, low: f64, high: f64, random: &mut Random, stored: &mut Vec<Stored>| {
                let values: Vec<f32> = (0..len).map(|_| random.between(low, high) as f32).collect();
                stored.push((name.clone(), "F32", vec![len], floats(&values)));
                tensors.insert(name, Tensor { columns: len, data: values.iter().map(|v| f64::from(*v)).collect() });
            };
        for layer in 0..spec.layers {
            for name in ["input_layernorm", "post_attention_layernorm"] {
                let name = format!("model.layers.{layer}.{name}.weight");
                vector(name, spec.hidden, 0.5, 1.5, &mut random, &mut stored);
            }
            if spec.kind == "qwen3" {
                for name in ["q_norm", "k_norm"] {
                    let name = format!("model.layers.{layer}.self_attn.{name}.weight");
                    vector(name, spec.head_dim, 0.5, 1.5, &mut random, &mut stored);
                }
            }
            if spec.kind == "qwen2" {
                for (name, heads) in [("q_proj", spec.heads), ("k_proj", spec.kv_heads), ("v_proj", spec.kv_heads)] {
                    let name = format!("model.layers.{layer}.self_attn.{name}.bias");
                    vector(name, heads * spec.head_dim, -0.5, 0.5, &mut random, &mut stored);
                }
            }
        }
        vector("model.norm.weight".into(), spec.hidden, 0.5, 1.5, &mut random, &mut stored);

        let mut matrices = vec![("model.embed_tokens".to_owned(), spec.vocab, spec.hidden)];
        if !spec.tied {
            matrices.push(("lm_head".to_owned(), spec.vocab, spec.hidden));
        }
        for layer in 0..spec.layers {
            for (name, rows, columns) in [
                ("self_attn.q_proj", spec.heads * spec.head_dim, spec.hidden),
                ("self_attn.k_proj", spec.kv_heads * spec.head_dim, spec.hidden),
                ("self_attn.v_proj", spec.kv_heads * spec.head_dim, spec.hidden),
                ("self_attn.o_proj", spec.hidden, spec.heads * spec.head_dim),
                ("mlp.gate_proj", spec.inner, spec.hidden),
                ("mlp.up_proj", spec.inner, spec.hidden),
                ("mlp.down_proj", spec.hidden, spec.inner),
            ] {
                matrices.push((format!("model.layers.{layer}.{name}"), rows, columns));
            }
        }
        for (prefix, rows, columns) in matrices {
            let mut data = Vec::with_capacity(rows * columns);
            match spec.quantization {
                None => {
                    let values: Vec<f32> = (0..rows * columns).map(|_| random.between(-0.3, 0.3) as f32).collect();
                    data.extend(values.iter().map(|v| f64::from(*v)));
                    stored.push((format!("{prefix}.weight"), "F32", vec![rows, columns], floats(&values)));
                }
                Some((group, bits)) => {
                    let steps = (1u64 << bits) - 1;
                    let (mut scales, mut offsets, mut packed) = (Vec::new(), Vec::new(), Vec::new());
                    for _ in 0..rows {
                        // The integers of a row form one stream of bits, lowest bit first.
                        let mut stream = vec![0u8; columns * bits / 8];
                        for column in 0..columns {
                            if column % group == 0 {
                                scales.push((random.between(0.4, 0.7) / steps as f64) as f32);
                                offsets.push(random.between(-0.4, -0.2) as f32);
                            }
                            let level = random.next() % (steps + 1);
                            for bit in 0..bits {
                                let at = column * bits + bit;
                                stream[at / 8] |= (((level >> bit) & 1) as u8) << (at % 8);
                            }
                            let (scale, offset) = (scales.last().unwrap(), offsets.last().unwrap());
                            data.push(level as f64 * f64::from(*scale) + f64::from(*offset));
                        }
                        packed.extend(stream);
                    }
                    let groups = vec![rows, columns / group];
                    stored.push((format!("{prefix}.weight"), "U32", vec![rows, columns * bits / 32], packed));
                    stored.push((format!("{prefix}.scales"), "F32", groups.clone(), floats(&scales)));
                    stored.push((format!("{prefix}.biases"), "F32", groups, floats(&offsets)));
                }
            }
            tensors.insert(format!("{prefix}.weight"), Tensor { columns, data });
        }

        write_config(spec, dir);
        write_weights(&stored, spec.shards, dir);
        crate::text::tests::write_byte_tokenizer(dir, &["<|im_end|>"]);
        Self { spec: spec.clone(), tensors }
    }

    fn get(&self, name: &str) -> &Tensor {
        self.tensors.get(name).unwrap_or_else(|| panic!("no tensor {name}"))
    }

    /// Scores after each token, computed from scratch.
    pub fn logits(&self, tokens: &[u32]) -> Vec<Vec<f64>> {
        let spec = &self.spec;
        let embedding = self.get("model.embed_tokens.weight");
        let mut x: Vec<Vec<f64>> = tokens.iter().map(|t| embedding.row(*t as usize).to_vec()).collect();
        for layer in 0..spec.layers {
            let name = |part: &str| format!("model.layers.{layer}.{part}.weight");
            let normed: Vec<_> = x.iter().map(|v| rms_norm(v, self.get(&name("input_layernorm")))).collect();
            for (v, change) in x.iter_mut().zip(self.attention(layer, &normed)) {
                add(v, &change);
            }
            for v in &mut x {
                let normed = rms_norm(v, self.get(&name("post_attention_layernorm")));
                let gate = self.get(&name("mlp.gate_proj")).apply(&normed, None);
                let up = self.get(&name("mlp.up_proj")).apply(&normed, None);
                let inner: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                add(v, &self.get(&name("mlp.down_proj")).apply(&inner, None));
            }
        }
        let head = self.get(if spec.tied { "model.embed_tokens.weight" } else { "lm_head.weight" });
        x.iter().map(|v| head.apply(&rms_norm(v, self.get("model.norm.weight")), None)).collect()
    }

    fn attention(&self, layer: usize, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let spec = &self.spec;
        let size = spec.head_dim;
        let project = |part: &str, norm: &str, rotate: bool| -> Vec<Vec<Vec<f64>>> {
            let prefix = format!("model.layers.{layer}.self_attn");
            let bias = self.tensors.get(&format!("{prefix}.{part}.bias"));
            let norm = self.tensors.get(&format!("{prefix}.{norm}.weight"));
            let matrix = self.get(&format!("{prefix}.{part}.weight"));
            x.iter()
                .enumerate()
                .map(|(position, v)| {
                    let all = matrix.apply(v, bias);
                    let heads = all.chunks_exact(size).map(|head| {
                        let head = norm.map_or_else(|| head.to_vec(), |n| rms_norm(head, n));
                        if rotate { self.rotate(&head, position) } else { head }
                    });
                    heads.collect()
                })
                .collect()
        };
        let queries = project("q_proj", "q_norm", true);
        let keys = project("k_proj", "k_norm", true);
        let values = project("v_proj", "", false);
        let output = self.get(&format!("model.layers.{layer}.self_attn.o_proj.weight"));

        let shared = spec.heads / spec.kv_heads;
        (0..x.len())
            .map(|now| {
                let first = spec.window.map_or(0, |w| (now + 1).saturating_sub(w));
                let mut joined = Vec::with_capacity(spec.heads * size);
                for (head, query) in queries[now].iter().enumerate() {
                    let source = head / shared;
                    let match_with = |past: usize| {
                        let dot: f64 = query.iter().zip(&keys[past][source]).map(|(a, b)| a * b).sum();
                        dot / (size as f64).sqrt()
                    };
                    let matches: Vec<f64> = (first..=now).map(match_with).collect();
                    let top = matches.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let total: f64 = matches.iter().map(|m| (m - top).exp()).sum();
                    let mut mixed = vec![0.0; size];
                    for (past, m) in (first..=now).zip(&matches) {
                        let share = (m - top).exp() / total;
                        for (sum, v) in mixed.iter_mut().zip(&values[past][source]) {
                            *sum += share * v;
                        }
                    }
                    joined.extend(mixed);
                }
                output.apply(&joined, None)
            })
            .collect()
    }

    fn rotate(&self, x: &[f64], position: usize) -> Vec<f64> {
        let half = x.len() / 2;
        let mut out = vec![0.0; x.len()];
        for i in 0..half {
            let (sin, cos) = (position as f64 * self.frequency(i)).sin_cos();
            out[i] = x[i] * cos - x[i + half] * sin;
            out[i + half] = x[i] * sin + x[i + half] * cos;
        }
        out
    }

    /// Radians per position for one pair of values.
    fn frequency(&self, i: usize) -> f64 {
        let plain = 1.0 / self.spec.theta.powf(2.0 * i as f64 / self.spec.head_dim as f64);
        let scaling = &self.spec.scaling;
        let number = |name: &str| scaling[name].as_f64().unwrap();
        match scaling["rope_type"].as_str() {
            None => plain,
            Some("linear") => plain / number("factor"),
            Some("llama3") => {
                // How often the wave repeats within the context the model was first trained on.
                let repeats = number("original_max_position_embeddings") * plain / std::f64::consts::TAU;
                let (low, high) = (number("low_freq_factor"), number("high_freq_factor"));
                if repeats > high {
                    plain
                } else if repeats < low {
                    plain / number("factor")
                } else {
                    let mix = (repeats - low) / (high - low);
                    (1.0 - mix) * plain / number("factor") + mix * plain
                }
            }
            Some(other) => panic!("no reference for {other}"),
        }
    }
}

fn add(to: &mut [f64], other: &[f64]) {
    for (a, b) in to.iter_mut().zip(other) {
        *a += b;
    }
}

fn rms_norm(x: &[f64], weight: &Tensor) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let factor = (mean + f64::from(EPS as f32)).sqrt().recip();
    x.iter().zip(&weight.data).map(|(v, w)| v * factor * w).collect()
}

fn write_config(spec: &Spec, dir: &Path) {
    let mut config = json!({
        "model_type": spec.kind, "hidden_size": spec.hidden, "num_hidden_layers": spec.layers,
        "intermediate_size": spec.inner, "num_attention_heads": spec.heads, "num_key_value_heads": spec.kv_heads,
        "head_dim": spec.head_dim, "vocab_size": spec.vocab, "rms_norm_eps": EPS, "rope_theta": spec.theta,
        "rope_scaling": spec.scaling, "tie_word_embeddings": spec.tied, "sliding_window": spec.window,
        "max_position_embeddings": 4096, "hidden_act": "silu", "eos_token_id": 1
    });
    if let Some((group_size, bits)) = spec.quantization {
        config["quantization"] = json!({"group_size": group_size, "bits": bits});
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
}

fn write_weights(stored: &[Stored], shards: usize, dir: &Path) {
    let mut map = serde_json::Map::new();
    for shard in 0..shards {
        let file = if shards == 1 { "model.safetensors".into() } else { format!("model-{shard}.safetensors") };
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, kind, shape, bytes) in stored.iter().skip(shard).step_by(shards) {
            let start = data.len();
            data.extend(bytes);
            header.insert(name.clone(), json!({"dtype": kind, "shape": shape, "data_offsets": [start, data.len()]}));
            map.insert(name.clone(), json!(file));
        }
        let mut header = Value::Object(header).to_string();
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header.as_bytes());
        out.extend(data);
        std::fs::write(dir.join(file), out).unwrap();
    }
    if shards > 1 {
        std::fs::write(dir.join("model.safetensors.index.json"), json!({"weight_map": map}).to_string()).unwrap();
    }
}
