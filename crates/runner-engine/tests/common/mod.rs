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

/// Numbers between -1 and 1.
fn random(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

fn tensors(seed: u64, layers: usize) -> Vec<Tensor> {
    let mut random = random(seed);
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

impl Tensor {
    /// One that only the GGUF file has.
    fn new(name: &str, shape: &[usize], value: impl FnMut() -> f32) -> Self {
        let data = std::iter::repeat_with(value).take(shape.iter().product()).collect();
        Self { mlx: String::new(), gguf: name.to_owned(), shape: shape.to_vec(), data }
    }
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

    fn numbers(&mut self, key: &str, values: &[i32]) {
        self.list(key, 5, values.len(), values.iter().flat_map(|value| value.to_le_bytes()).collect());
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
    write_file(path, describe("qwen2"), &tensors(seed, LAYERS));
}

/// The same again, but with the positions of a model that can see.
pub fn write_seeing(path: &Path, seed: u64) {
    let mut meta = describe("qwen2vl");
    meta.numbers("qwen2vl.rope.dimension_sections", &[4, 6, 6, 0]);
    write_file(path, meta, &tensors(seed, LAYERS));
}

/// Heads of the layer with a fixed state, and the size of each.
const STATE_HEADS: usize = 4;
const STATE: usize = 16;
const KERNEL: usize = 4;

/// Writes a model whose first layer has a state of a fixed size instead of a KV cache. It can
/// see as well.
pub fn write_hybrid(path: &Path, seed: u64) {
    let mut meta = describe("qwen35");
    meta.numbers("qwen35.rope.dimension_sections", &[6, 5, 5, 0]);
    meta.number("qwen35.attention.key_length", HIDDEN / HEADS);
    meta.number("qwen35.attention.value_length", HIDDEN / HEADS);
    meta.number("qwen35.full_attention_interval", LAYERS);
    meta.number("qwen35.ssm.conv_kernel", KERNEL);
    meta.number("qwen35.ssm.inner_size", STATE * STATE_HEADS);
    meta.number("qwen35.ssm.state_size", STATE);
    meta.number("qwen35.ssm.time_step_rank", STATE_HEADS);
    meta.number("qwen35.ssm.group_count", STATE_HEADS);

    let mut random = random(seed + 1);
    let mut all = tensors(seed, LAYERS);
    all.retain(|tensor| !tensor.gguf.starts_with("blk.0.attn") && !tensor.gguf.contains("attn_q."));
    all.iter_mut().for_each(|tensor| tensor.gguf = tensor.gguf.replace("ffn_norm", "post_attention_norm"));
    let inner = STATE * STATE_HEADS;
    for (name, shape, middle, scale) in [
        ("blk.0.attn_norm.weight", &[HIDDEN][..], 1.0, 0.2),
        ("blk.0.attn_qkv.weight", &[3 * inner, HIDDEN], 0.0, 0.3),
        ("blk.0.attn_gate.weight", &[inner, HIDDEN], 0.0, 0.3),
        ("blk.0.ssm_conv1d.weight", &[3 * inner, KERNEL], 0.0, 0.5),
        ("blk.0.ssm_dt.bias", &[STATE_HEADS], 0.0, 0.1),
        // This one decides how soon the state forgets.
        ("blk.0.ssm_a", &[STATE_HEADS], -0.1, 0.05),
        ("blk.0.ssm_beta.weight", &[STATE_HEADS, HIDDEN], 0.0, 0.3),
        ("blk.0.ssm_alpha.weight", &[STATE_HEADS, HIDDEN], 0.0, 0.3),
        ("blk.0.ssm_norm.weight", &[STATE], 1.0, 0.2),
        ("blk.0.ssm_out.weight", &[HIDDEN, inner], 0.0, 0.3),
        // The questions of the other layer come with a gate.
        ("blk.1.attn_q.weight", &[2 * HIDDEN, HIDDEN], 0.0, 0.3),
        ("blk.1.attn_q_norm.weight", &[HIDDEN / HEADS], 1.0, 0.2),
        ("blk.1.attn_k_norm.weight", &[HIDDEN / HEADS], 1.0, 0.2),
    ] {
        all.push(Tensor::new(name, shape, || middle + random() * scale));
    }
    // What is left of the bias belongs to no tensor of this model.
    all.retain(|tensor| !tensor.gguf.starts_with("blk.1.attn") || !tensor.gguf.ends_with(".bias"));
    write_file(path, meta, &all);
}

/// Edge of a square of pixels that the projector looks at, and the values it makes of it.
const PATCH: usize = 16;
const SIGHT: usize = 32;
/// Squares along the edge of an image as the projector knows them.
const PLACES: usize = 4;

/// Writes a projector for the models above.
pub fn write_projector(path: &Path, seed: u64) {
    let mut meta = Gguf::default();
    meta.text("general.architecture", "clip");
    meta.text("clip.projector_type", "qwen3vl_merger");
    meta.entry("clip.has_vision_encoder", 7, &[1]);
    meta.entry("clip.use_gelu", 7, &[1]);
    for (key, value) in [
        ("image_size", PATCH * PLACES),
        ("patch_size", PATCH),
        ("embedding_length", SIGHT),
        ("feed_forward_length", 2 * SIGHT),
        ("projection_dim", HIDDEN),
        ("block_count", 1),
        ("attention.head_count", 2),
        ("spatial_merge_size", 2),
    ] {
        meta.number(&format!("clip.vision.{key}"), value);
    }
    meta.entry("clip.vision.attention.layer_norm_epsilon", 6, &(EPS as f32).to_le_bytes());
    for key in ["image_mean", "image_std"] {
        meta.list(&format!("clip.vision.{key}"), 6, 3, [0.5f32; 3].iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    let mut random = random(seed);
    let mut all = Vec::new();
    let patch = &[SIGHT, 3, PATCH, PATCH][..];
    for (name, shape, middle, scale) in [
        ("v.patch_embd.weight", patch, 0.0, 0.1),
        ("v.patch_embd.weight.1", patch, 0.0, 0.1),
        ("v.patch_embd.bias", &[SIGHT], 0.0, 0.1),
        ("v.position_embd.weight", &[PLACES * PLACES, SIGHT], 0.0, 0.3),
        ("v.blk.0.ln1.weight", &[SIGHT], 1.0, 0.2),
        ("v.blk.0.ln1.bias", &[SIGHT], 0.0, 0.1),
        ("v.blk.0.attn_qkv.weight", &[3 * SIGHT, SIGHT], 0.0, 0.3),
        ("v.blk.0.attn_qkv.bias", &[3 * SIGHT], 0.0, 0.1),
        ("v.blk.0.attn_out.weight", &[SIGHT, SIGHT], 0.0, 0.3),
        ("v.blk.0.attn_out.bias", &[SIGHT], 0.0, 0.1),
        ("v.blk.0.ln2.weight", &[SIGHT], 1.0, 0.2),
        ("v.blk.0.ln2.bias", &[SIGHT], 0.0, 0.1),
        ("v.blk.0.ffn_up.weight", &[2 * SIGHT, SIGHT], 0.0, 0.3),
        ("v.blk.0.ffn_up.bias", &[2 * SIGHT], 0.0, 0.1),
        ("v.blk.0.ffn_down.weight", &[SIGHT, 2 * SIGHT], 0.0, 0.3),
        ("v.blk.0.ffn_down.bias", &[SIGHT], 0.0, 0.1),
        ("v.post_ln.weight", &[SIGHT], 1.0, 0.2),
        ("v.post_ln.bias", &[SIGHT], 0.0, 0.1),
        ("mm.0.weight", &[4 * SIGHT, 4 * SIGHT], 0.0, 0.3),
        ("mm.0.bias", &[4 * SIGHT], 0.0, 0.1),
        ("mm.2.weight", &[HIDDEN, 4 * SIGHT], 0.0, 0.3),
        ("mm.2.bias", &[HIDDEN], 0.0, 0.1),
    ] {
        all.push(Tensor::new(name, shape, || middle + random() * scale));
    }
    write_file(path, meta, &all);
}

/// A picture with stripes, as a BMP file. Another `seed` gives other stripes.
pub fn picture(width: usize, height: usize, seed: usize) -> Vec<u8> {
    let row = (width * 3).next_multiple_of(4);
    let mut out = b"BM".to_vec();
    for number in [54 + row * height, 0, 54, 40, width, height] {
        out.extend((number as u32).to_le_bytes());
    }
    // One plane with 24 bits for each pixel, and defaults for the rest.
    out.extend([1, 0, 24, 0]);
    out.extend([0; 24]);
    for y in 0..height {
        let start = out.len();
        let pixel = |x: usize| [(x * seed * 5) as u8, (y * (seed + 3)) as u8, (x * 3 + y * seed) as u8];
        out.extend((0..width).flat_map(pixel));
        out.resize(start + row, 0);
    }
    out
}

/// What the headers of all these models have in common.
fn describe(architecture: &str) -> Gguf {
    let mut meta = Gguf::default();
    let key = |name: &str| format!("{architecture}.{name}");
    meta.text("general.architecture", architecture);
    meta.number(&key("block_count"), LAYERS);
    meta.number(&key("context_length"), CONTEXT);
    meta.number(&key("embedding_length"), HIDDEN);
    meta.number(&key("feed_forward_length"), INNER);
    meta.number(&key("attention.head_count"), HEADS);
    meta.number(&key("attention.head_count_kv"), KV_HEADS);
    meta.entry(&key("attention.layer_norm_rms_epsilon"), 6, &(EPS as f32).to_le_bytes());
    meta.entry(&key("rope.freq_base"), 6, &10000f32.to_le_bytes());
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
    meta
}

fn write_file(path: &Path, meta: Gguf, tensors: &[Tensor]) {
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend((tensors.len() as u64).to_le_bytes());
    file.extend(meta.entries.to_le_bytes());
    file.extend(meta.bytes);
    let mut data: Vec<u8> = Vec::new();
    for tensor in tensors {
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
        mmproj: None,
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
            EngineEvent::ToolCallStart { .. } | EngineEvent::ToolCallDelta { .. } | EngineEvent::Progress(_) => {}
            EngineEvent::Finished(outcome) => return Ok(Answer { text, reasoning, calls, cached, outcome }),
        }
    }
    panic!("a stream must end with a result")
}

pub async fn run(session: &dyn ModelSession, request: GenerateRequest) -> Result<Answer, EngineError> {
    collect(session.generate(request, CancellationToken::new()).await?).await
}
