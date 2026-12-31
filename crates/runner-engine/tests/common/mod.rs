//! Makes one small random model in both formats, so that the engines can be compared with
//! each other and tested without a download. It writes printable ASCII and never stops.
#![allow(dead_code, reason = "each test program uses another part of this")]

use runner_engine::output::ToolInvocation;
use runner_engine::*;
use runner_protocol::manage::ModelFormat;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

pub const CONTEXT: usize = 2048;
const HIDDEN: usize = 64;
const LAYERS: usize = 2;
const INNER: usize = 96;
/// Heads of 32 values are the smallest that a quantized KV cache can store.
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const EPS: f64 = 1e-6;
/// These follow the 256 tokens for single bytes.
const SPECIAL: [&str; 7] =
    ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<think>", "</think>"];
const VOCAB: usize = 256 + SPECIAL.len();

struct Tensor {
    mlx: String,
    gguf: String,
    /// Rows first.
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn tensors(seed: u64, layers: usize) -> Vec<Tensor> {
    let mut state = seed;
    let mut random = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    let mut out = Vec::new();
    let mut add = |mlx: String, gguf: String, shape: &[usize], scale: f32| {
        let mut data: Vec<f32> = (0..shape.iter().product()).map(|_| random() * scale).collect();
        if gguf.ends_with("norm.weight") {
            data.iter_mut().for_each(|x| *x += 1.0);
        }
        if gguf == "output.weight" {
            // Without weights, a token gets the score 0 and is never the best one.
            for (token, row) in data.chunks_mut(HIDDEN).enumerate() {
                if !(0x20..0x7f).contains(&token) {
                    row.fill(0.0);
                }
            }
        }
        out.push(Tensor { mlx, gguf, shape: shape.to_vec(), data });
    };
    let kv = HIDDEN / HEADS * KV_HEADS;
    add("model.embed_tokens.weight".into(), "token_embd.weight".into(), &[VOCAB, HIDDEN], 1.0);
    for n in 0..layers {
        let mut layer = |mlx: &str, gguf: &str, shape: &[usize], scale: f32| {
            add(format!("model.layers.{n}.{mlx}"), format!("blk.{n}.{gguf}"), shape, scale);
        };
        layer("input_layernorm.weight", "attn_norm.weight", &[HIDDEN], 0.2);
        for (mlx, gguf, size) in [("q_proj", "attn_q", HIDDEN), ("k_proj", "attn_k", kv), ("v_proj", "attn_v", kv)] {
            layer(&format!("self_attn.{mlx}.weight"), &format!("{gguf}.weight"), &[size, HIDDEN], 0.3);
            layer(&format!("self_attn.{mlx}.bias"), &format!("{gguf}.bias"), &[size], 0.1);
        }
        layer("self_attn.o_proj.weight", "attn_output.weight", &[HIDDEN, HIDDEN], 0.3);
        layer("post_attention_layernorm.weight", "ffn_norm.weight", &[HIDDEN], 0.2);
        layer("mlp.gate_proj.weight", "ffn_gate.weight", &[INNER, HIDDEN], 0.2);
        layer("mlp.up_proj.weight", "ffn_up.weight", &[INNER, HIDDEN], 0.2);
        layer("mlp.down_proj.weight", "ffn_down.weight", &[HIDDEN, INNER], 0.2);
    }
    add("model.norm.weight".into(), "output_norm.weight".into(), &[HIDDEN], 0.2);
    add("lm_head.weight".into(), "output.weight".into(), &[VOCAB, HIDDEN], 1.0);
    out
}

/// The printable stand-in for a byte in tokenizers that work on bytes.
fn stand_in(byte: u8) -> char {
    let plain = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    if plain(byte) {
        return char::from(byte);
    }
    let before = (0..byte).filter(|b| !plain(*b)).count() as u32;
    char::from_u32(256 + before).unwrap()
}

fn vocabulary() -> Vec<String> {
    (0..=255).map(|b| stand_in(b).to_string()).chain(SPECIAL.map(str::to_owned)).collect()
}

/// Writes a folder with MLX weights.
pub fn write_mlx(dir: &Path, seed: u64) {
    write_mlx_layers(dir, seed, LAYERS);
}

/// The same with another number of layers.
pub fn write_mlx_layers(dir: &Path, seed: u64, layers: usize) {
    let mut header = Map::new();
    let mut data: Vec<u8> = Vec::new();
    for tensor in tensors(seed, layers) {
        let start = data.len();
        data.extend(tensor.data.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(tensor.mlx, json!({"dtype": "F32", "shape": tensor.shape, "data_offsets": [start, data.len()]}));
    }
    let header = Value::Object(header).to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.bytes());
    file.extend(data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();

    let config = json!({
        "model_type": "qwen2", "hidden_size": HIDDEN, "num_hidden_layers": layers, "intermediate_size": INNER,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "vocab_size": VOCAB, "rms_norm_eps": EPS,
        "rope_theta": 10000.0, "max_position_embeddings": CONTEXT, "tie_word_embeddings": false,
        "eos_token_id": 257,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let vocabulary: Map<String, Value> =
        vocabulary().into_iter().take(256).enumerate().map(|(id, token)| (token, json!(id))).collect();
    let added = SPECIAL.iter().enumerate().map(|(i, token)| {
        json!({"id": 256 + i, "content": token, "special": i < 3, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false})
    });
    let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null, "post_processor": null,
        "added_tokens": added.collect::<Vec<_>>(), "pre_tokenizer": bytes, "decoder": bytes,
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                  "vocab": vocabulary, "merges": []}
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

#[derive(Default)]
struct Gguf {
    entries: u64,
    bytes: Vec<u8>,
}

impl Gguf {
    fn string(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.bytes());
    }

    fn entry(&mut self, key: &str, kind: u32, value: &[u8]) {
        Self::string(&mut self.bytes, key);
        self.bytes.extend(kind.to_le_bytes());
        self.bytes.extend(value);
        self.entries += 1;
    }

    fn number(&mut self, key: &str, value: usize) {
        self.entry(key, 4, &(value as u32).to_le_bytes());
    }

    fn text(&mut self, key: &str, value: &str) {
        let mut bytes = Vec::new();
        Self::string(&mut bytes, value);
        self.entry(key, 8, &bytes);
    }

    fn list(&mut self, key: &str, kind: u32, count: usize, items: Vec<u8>) {
        let mut bytes = kind.to_le_bytes().to_vec();
        bytes.extend((count as u64).to_le_bytes());
        bytes.extend(items);
        self.entry(key, 9, &bytes);
    }
}

/// Writes the same model as a GGUF file.
pub fn write_gguf(path: &Path, seed: u64) {
    let mut meta = Gguf::default();
    meta.text("general.architecture", "qwen2");
    meta.number("qwen2.block_count", LAYERS);
    meta.number("qwen2.context_length", CONTEXT);
    meta.number("qwen2.embedding_length", HIDDEN);
    meta.number("qwen2.feed_forward_length", INNER);
    meta.number("qwen2.attention.head_count", HEADS);
    meta.number("qwen2.attention.head_count_kv", KV_HEADS);
    meta.entry("qwen2.attention.layer_norm_rms_epsilon", 6, &(EPS as f32).to_le_bytes());
    meta.entry("qwen2.rope.freq_base", 6, &10000f32.to_le_bytes());
    meta.text("tokenizer.ggml.model", "gpt2");
    meta.text("tokenizer.ggml.pre", "qwen2");
    let mut tokens = Vec::new();
    vocabulary().iter().for_each(|token| Gguf::string(&mut tokens, token));
    meta.list("tokenizer.ggml.tokens", 8, VOCAB, tokens);
    // 1 is an ordinary token, 3 a control token and 4 one that was added.
    let kinds = (0..VOCAB).map(|id| [1i32, 3, 4][usize::from(id >= 256) + usize::from(id >= 259)]);
    meta.list("tokenizer.ggml.token_type", 5, VOCAB, kinds.flat_map(i32::to_le_bytes).collect());
    meta.list("tokenizer.ggml.merges", 8, 0, Vec::new());
    meta.number("tokenizer.ggml.bos_token_id", 258);
    meta.number("tokenizer.ggml.eos_token_id", 257);
    meta.entry("tokenizer.ggml.add_bos_token", 7, &[0]);

    let tensors = tensors(seed, LAYERS);
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend((tensors.len() as u64).to_le_bytes());
    file.extend(meta.entries.to_le_bytes());
    file.extend(meta.bytes);
    let mut data: Vec<u8> = Vec::new();
    for tensor in &tensors {
        Gguf::string(&mut file, &tensor.gguf);
        file.extend((tensor.shape.len() as u32).to_le_bytes());
        // GGUF names the length of a row first.
        tensor.shape.iter().rev().for_each(|n| file.extend((*n as u64).to_le_bytes()));
        file.extend(0u32.to_le_bytes());
        file.extend((data.len() as u64).to_le_bytes());
        data.extend(tensor.data.iter().flat_map(|x| x.to_le_bytes()));
        data.resize(data.len().next_multiple_of(32), 0);
    }
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(data);
    std::fs::write(path, file).unwrap();
}

pub fn spec(format: ModelFormat, path: PathBuf) -> ModelSpec {
    ModelSpec {
        id: "tiny".into(),
        format: Some(format),
        architecture: "qwen2".into(),
        quantization: "F32".into(),
        path,
        total_bytes: 0,
        fingerprint: "1".into(),
        embeddings: false,
    }
}

/// A request that continues text with the most likely tokens.
pub fn continue_text(text: &str, max_tokens: u32) -> GenerateRequest {
    let mut request = GenerateRequest::new(Prompt::Text(text.into()));
    request.sampling.temperature = Some(0.0);
    request.max_tokens = Some(max_tokens);
    request
}

/// Everything a request produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub text: String,
    pub reasoning: String,
    pub calls: Vec<ToolInvocation>,
    pub cached: u64,
    pub outcome: Outcome,
}

pub async fn collect(mut events: EventStream) -> Result<Answer, EngineError> {
    use futures_util::StreamExt;
    let (mut text, mut reasoning, mut calls, mut cached) = (String::new(), String::new(), Vec::new(), 0);
    while let Some(event) = events.next().await {
        match event? {
            EngineEvent::Started { cached_tokens, .. } => cached = cached_tokens,
            EngineEvent::Content(part) => text.push_str(&part),
            EngineEvent::Reasoning(part) => reasoning.push_str(&part),
            EngineEvent::ToolCall(call) => calls.push(call),
            EngineEvent::Finished(outcome) => return Ok(Answer { text, reasoning, calls, cached, outcome }),
        }
    }
    panic!("a stream must end with a result")
}

pub async fn run(session: &dyn ModelSession, request: GenerateRequest) -> Result<Answer, EngineError> {
    collect(session.generate(request, CancellationToken::new()).await?).await
}
