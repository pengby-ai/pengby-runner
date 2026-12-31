//! Compares the engine with an independent implementation in `f64`.

mod pipeline;
mod reference;

use super::*;
use reference::{Reference, Spec};
use serde_json::json;
use tempfile::TempDir;

fn create(spec: &Spec, seed: u64) -> (TempDir, Reference, MlxModel) {
    let dir = tempfile::tempdir().unwrap();
    let reference = Reference::create(spec, seed, dir.path());
    let model = MlxModel::load(dir.path()).unwrap();
    (dir, reference, model)
}

fn tokens(count: usize) -> Vec<u32> {
    (0..count as u32).map(|i| (i * 37 + 11) % 256).collect()
}

/// The largest difference, relative to the typical size of the expected scores.
fn distance(found: &[Vec<f32>], expected: &[Vec<f64>]) -> f64 {
    assert_eq!((found.len(), found[0].len()), (expected.len(), expected[0].len()));
    let expected: Vec<f64> = expected.iter().flatten().copied().collect();
    let size = (expected.iter().map(|v| v * v).sum::<f64>() / expected.len() as f64).sqrt();
    found.iter().flatten().zip(&expected).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0.0, f64::max) / size
}

/// `f32` keeps about seven digits. A wrong step anywhere is off by far more than this.
const TOLERANCE: f64 = 2e-4;

fn variants() -> Vec<(&'static str, Spec)> {
    let llama3 = json!({"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                        "original_max_position_embeddings": 64});
    vec![
        ("qwen3", Spec::new("qwen3")),
        ("qwen3, tied, wide heads", Spec { tied: true, head_dim: 24, theta: 1e6, ..Spec::new("qwen3") }),
        ("qwen3, 4 bit, tied", Spec { tied: true, quantization: Some((32, 4)), ..Spec::new("qwen3") }),
        ("qwen2", Spec { theta: 1e6, ..Spec::new("qwen2") }),
        ("qwen2, 8 bit", Spec { quantization: Some((64, 8)), head_dim: 32, inner: 128, ..Spec::new("qwen2") }),
        ("llama", Spec::new("llama")),
        (
            "llama, scaled, 4 bit, tied",
            Spec { tied: true, scaling: llama3.clone(), quantization: Some((32, 4)), ..Spec::new("llama") },
        ),
        ("llama, scaled", Spec { scaling: llama3, ..Spec::new("llama") }),
        ("llama, linear", Spec { scaling: json!({"rope_type": "linear", "factor": 4.0}), ..Spec::new("llama") }),
        ("llama, single head", Spec { heads: 1, kv_heads: 1, ..Spec::new("llama") }),
        ("llama, one key head, 6 bit", Spec { kv_heads: 1, quantization: Some((32, 6)), ..Spec::new("llama") }),
        ("llama, 3 bit, sharded", Spec { shards: 3, quantization: Some((32, 3)), ..Spec::new("llama") }),
        ("mistral, windowed", Spec { window: Some(7), kv_heads: 4, ..Spec::new("mistral") }),
        ("mistral, no window", Spec::new("mistral")),
    ]
}

#[test]
fn every_architecture_matches_the_reference() {
    for (seed, (name, spec)) in variants().into_iter().enumerate() {
        let (_dir, reference, model) = create(&spec, seed as u64);
        let input = tokens(40);
        let expected = reference.logits(&input);

        let whole = model.logits(&mut model.new_cache(), &input).unwrap();
        assert!(distance(&whole, &expected) < TOLERANCE, "{name}, at once: {}", distance(&whole, &expected));

        // A prompt, then single tokens, then several at once on top of a filled cache.
        let mut cache = model.new_cache();
        let mut parts = model.logits(&mut cache, &input[..13]).unwrap();
        for token in &input[13..29] {
            parts.extend(model.logits(&mut cache, &[*token]).unwrap());
        }
        parts.extend(model.logits(&mut cache, &input[29..]).unwrap());
        assert_eq!(cache.len(), 40);
        assert!(distance(&parts, &expected) < TOLERANCE, "{name}, in parts: {}", distance(&parts, &expected));
    }
}

#[test]
fn trimmed_and_restored_caches_continue_exactly() {
    let (dir, reference, model) = create(&Spec { quantization: Some((32, 4)), tied: true, ..Spec::new("qwen3") }, 100);
    let input = tokens(30);
    let mut cache = model.new_cache();
    model.logits(&mut cache, &input[..20]).unwrap();
    model.logits(&mut cache, &[1, 2, 3]).unwrap();

    let path = dir.path().join("snapshot.safetensors");
    model.save_cache(&cache, 20, &path).unwrap();
    assert!(model.save_cache(&cache, 24, &path).is_err());
    assert!(model.save_cache(&cache, 0, &path).is_err());

    let expected = &reference.logits(&input)[20..];
    cache.trim(20);
    let trimmed = model.logits(&mut cache, &input[20..]).unwrap();
    assert!(distance(&trimmed, expected) < TOLERANCE);

    // Two sequences that share a start do not disturb each other.
    let mut fork = model.fork_cache(&cache, 20).unwrap();
    let other = model.logits(&mut fork, &[9, 9, 9]).unwrap();
    let mut second = model.fork_cache(&cache, 20).unwrap();
    let forked = model.logits(&mut second, &input[20..]).unwrap();
    assert!(distance(&forked, expected) < TOLERANCE && distance(&other, &expected[..3]) > 0.01);
    assert_eq!((cache.len(), fork.len(), model.fork_cache(&cache, 0).unwrap().len()), (30, 23, 0));

    let bytes = Arc::new(std::fs::read(&path).unwrap());
    // 2 arrays per layer, 2 heads of 16 values, 20 tokens: the snapshot has no unused room.
    assert!(bytes.len() < 3 * 2 * 2 * 16 * 20 * 4 + 2048, "{}", bytes.len());
    for mut restored in [model.load_cache(&path).unwrap(), model.load_cache_bytes(bytes.clone()).unwrap()] {
        assert_eq!(restored.len(), 20);
        let found = model.logits(&mut restored, &input[20..]).unwrap();
        assert!(distance(&found, expected) < TOLERANCE);
    }

    // Snapshots of another model or with missing data are refused.
    let (_other_dir, _, other) = create(&Spec { layers: 2, ..Spec::new("qwen3") }, 1);
    assert!(matches!(other.load_cache(&path), Err(MlxError::Snapshot(_))));
    let (_other_dir, _, other) = create(&Spec { kv_heads: 4, ..Spec::new("qwen3") }, 1);
    assert!(matches!(other.load_cache(&path), Err(MlxError::Snapshot(_))));
    assert!(model.load_cache_bytes(Arc::new(bytes[..bytes.len() - 1].to_vec())).is_err());
}

#[test]
fn greedy_output_is_the_references_first_choice() {
    let (_dir, reference, model) = create(&Spec::new("llama"), 5);
    let mut sequence = tokens(9);
    let prompt = sequence.clone();
    let mut run = model.start(model.new_cache(), &prompt, SamplingParams::default()).unwrap();
    for _ in 0..12 {
        let token = run.next_token().unwrap();
        let scores = reference.logits(&sequence).pop().unwrap();
        let best = (0..scores.len()).max_by(|a, b| scores[*a].total_cmp(&scores[*b])).unwrap();
        assert_eq!(token as usize, best);
        sequence.push(token);
    }
    // The cache holds exactly the prompt and the returned tokens, so it can be continued.
    let mut cache = run.into_cache();
    assert_eq!(cache.len(), sequence.len());
    let next = model.logits(&mut cache, &[7]).unwrap();
    sequence.push(7);
    assert!(distance(&next, &reference.logits(&sequence)[sequence.len() - 1..]) < TOLERANCE);
}

#[test]
fn long_prompts_are_processed_in_pieces_without_changing_the_result() {
    let (_dir, _, model) = create(&Spec { quantization: Some((32, 8)), ..Spec::new("qwen2") }, 6);
    let prompt = tokens(PROMPT_STEP * 2 + 77);
    let whole = model.logits(&mut model.new_cache(), &prompt).unwrap().pop().unwrap();
    let best = (0..whole.len()).max_by(|a, b| whole[*a].total_cmp(&whole[*b])).unwrap() as u32;

    let mut run = model.start(model.new_cache(), &prompt, SamplingParams::default()).unwrap();
    let pieces: Vec<bool> = (0..3).map(|_| run.process_prompt().unwrap()).collect();
    assert_eq!((pieces, run.next_token().unwrap()), (vec![false, false, true], best));

    // A cached start of the prompt gives the same answer with less work.
    let mut cache = run.into_cache();
    cache.trim(prompt.len() - 1);
    let mut run = model.start(cache, &prompt, SamplingParams::default()).unwrap();
    assert!(run.process_prompt().unwrap());
    assert_eq!(run.next_token().unwrap(), best);

    // Giving up in the middle leaves a cache that covers the finished pieces.
    let mut run = model.start(model.new_cache(), &prompt, SamplingParams::default()).unwrap();
    assert!(!run.process_prompt().unwrap());
    assert_eq!(run.into_cache().len(), PROMPT_STEP);

    let mut full = model.new_cache();
    model.logits(&mut full, &prompt[..5]).unwrap();
    assert!(model.start(full, &prompt[..5], SamplingParams::default()).is_err());
    assert!(model.start(model.new_cache(), &[300], SamplingParams::default()).unwrap().next_token().is_err());
}

#[test]
fn sampling_is_repeatable_and_starts_from_the_models_scores() {
    let (_dir, reference, model) = create(&Spec::new("qwen3"), 7);
    let prompt = tokens(6);
    let run = |seed| {
        let params = SamplingParams { temperature: 0.8, top_k: 3, seed: Some(seed), ..Default::default() };
        let mut run = model.start(model.new_cache(), &prompt, params).unwrap();
        (0..20).map(|_| run.next_token().unwrap()).collect::<Vec<_>>()
    };
    assert_eq!(run(3), run(3));
    assert_ne!(run(3), run(4));

    let mut sequence = prompt.clone();
    for token in run(3) {
        let scores = reference.logits(&sequence).pop().unwrap();
        let better = scores.iter().filter(|s| **s > scores[token as usize]).count();
        assert!(better < 3, "token {token} was not among the three best");
        sequence.push(token);
    }
}

#[test]
fn models_that_do_not_fit_their_description_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let load = |change: &dyn Fn(&mut serde_json::Value)| {
        Reference::create(&Spec::new("qwen3"), 1, dir.path());
        let path = dir.path().join("config.json");
        let mut config = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        change(&mut config);
        std::fs::write(&path, config.to_string()).unwrap();
        MlxModel::load(dir.path()).err().map(|e| e.to_string()).unwrap_or_default()
    };
    assert_eq!(load(&|_| ()), "");
    assert!(load(&|c| c["num_hidden_layers"] = json!(4)).contains("model.layers.3.input_layernorm.weight` is missing"));
    assert!(load(&|c| c["num_hidden_layers"] = json!(2)).contains("unexpected tensors model.layers.2"));
    assert!(load(&|c| c["model_type"] = json!("llama")).contains("unexpected tensors"));
    assert!(load(&|c| c["model_type"] = json!("qwen2")).contains("biases"));
    assert!(load(&|c| c["intermediate_size"] = json!(97)).contains("shape"));

    let weights = dir.path().join("model.safetensors");
    let bytes = std::fs::read(&weights).unwrap();
    std::fs::write(&weights, &bytes[..bytes.len() - 100]).unwrap();
    assert!(MlxModel::load(dir.path()).err().unwrap().to_string().contains("cut off"));
}

#[test]
fn loading_and_dropping_models_returns_their_memory() {
    let (_dir, _, model) = create(&Spec::new("llama"), 8);
    // Weights as f32: the matrices of three layers, both vocabulary matrices and the norms.
    let layer = 64 * 64 * 2 + 32 * 64 * 2 + 3 * 96 * 64 + 2 * 64;
    assert_eq!(model.memory_bytes(), 4 * (3 * layer + 2 * 300 * 64 + 64) as u64);
    let mut cache = model.new_cache();
    assert_eq!(cache.memory_bytes(), 0);
    model.logits(&mut cache, &[1, 2, 3]).unwrap();
    // The first buffer has room for 256 positions.
    assert_eq!(cache.memory_bytes(), 3 * 2 * 4 * 2 * 16 * 256);
    model.release_buffers();
}
