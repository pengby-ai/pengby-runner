//! A model in parts must do exactly what it does as a whole.

use super::super::ffi::Dtype;
use super::*;
use crate::pipeline::{FloatType, Hidden, PipelineTail, is_in_stage};
use crate::safetensors::write_sliced_safetensors;
use std::cell::RefCell;
use std::ops::Range;

/// Stages one after the other, as if they were on other computers.
#[derive(Clone)]
struct Stages(Rc<RefCell<Vec<MlxPipelineStage>>>);

impl Stages {
    fn load(dir: &Path, layers: &[Range<usize>]) -> Self {
        let stage = |layers: &Range<usize>| MlxPipelineStage::load(dir, config(dir), layers.clone()).unwrap();
        Self(Rc::new(RefCell::new(layers.iter().map(stage).collect())))
    }

    /// How many sequences each stage knows.
    fn sequences(&self) -> Vec<usize> {
        self.0.borrow().iter().map(MlxPipelineStage::sequences).collect()
    }
}

impl PipelineTail for Stages {
    fn step(&self, sequence: u64, cached: usize, hidden: Hidden) -> Result<Hidden> {
        self.0.borrow_mut().iter_mut().try_fold(hidden, |hidden, stage| stage.step(sequence, cached, &hidden))
    }

    fn trim(&self, sequence: u64, keep: usize) {
        self.0.borrow_mut().iter_mut().for_each(|stage| stage.trim(sequence, keep));
    }

    fn fork(&self, from: u64, to: u64, keep: usize) {
        self.0.borrow_mut().iter_mut().for_each(|stage| stage.fork(from, to, keep).unwrap());
    }

    fn forget(&self, sequence: u64) {
        self.0.borrow_mut().iter_mut().for_each(|stage| stage.forget(sequence));
    }

    fn release_buffers(&self) {
        self.0.borrow().iter().for_each(MlxPipelineStage::release_buffers);
    }
}

fn config(dir: &Path) -> ModelConfig {
    ModelConfig::parse(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
}

/// Cuts the model in `dir` at the given layers. The first part leads.
fn split(dir: &Path, cuts: &[usize]) -> (MlxModel, Stages) {
    let ends = cuts[1..].iter().copied().chain([config(dir).layers]);
    let layers: Vec<_> = cuts.iter().copied().zip(ends).map(|(start, end)| start..end).collect();
    let stages = Stages::load(dir, &layers);
    let head = MlxPipelineHead { layers: cuts[0], tail: Box::new(stages.clone()) };
    (head.load(dir).unwrap(), stages)
}

fn greedy(model: &MlxModel, prompt: &[u32], count: usize) -> Vec<u32> {
    let mut run = model.start(model.new_cache(), prompt, SamplingParams::default()).unwrap();
    (0..count).map(|_| run.next_token().unwrap()).collect()
}

fn bits(scores: Vec<Vec<f32>>) -> Vec<Vec<u32>> {
    scores.into_iter().map(|row| row.into_iter().map(f32::to_bits).collect()).collect()
}

/// Stores the weights of a model with fewer digits, as most published models are.
fn store_as(dir: &Path, dtype: Dtype) {
    let (gpu, io) = (MlxDevice::gpu().unwrap(), MlxDevice::cpu().unwrap());
    let (gpu, io) = (MlxStream::new(&gpu).unwrap(), MlxStream::new(&io).unwrap());
    let path = dir.join("model.safetensors");
    let loaded = ffi::load_safetensors(&path, None, &io).unwrap().arrays;
    let less = |array: MlxArray| if array.dtype().is_float() { array.cast(dtype, &gpu).unwrap() } else { array };
    let arrays: Vec<_> = loaded.into_iter().map(|(name, array)| (name, less(array))).collect();
    ffi::eval(arrays.iter().map(|(_, array)| array)).unwrap();
    let new = dir.join("new.safetensors");
    ffi::save_safetensors(&new, &arrays, (c"note", "")).unwrap();
    std::fs::rename(new, path).unwrap();
}

#[test]
fn a_model_in_two_or_three_parts_gives_bit_for_bit_the_same_scores() {
    for (seed, (name, spec)) in variants().into_iter().enumerate() {
        let (dir, _, whole) = create(&spec, seed as u64);
        let input = tokens(40);
        let expected = bits(whole.logits(&mut whole.new_cache(), &input).unwrap());
        let mut cache = whole.new_cache();
        let mut stepwise = bits(whole.logits(&mut cache, &input[..13]).unwrap());
        for token in &input[13..] {
            stepwise.extend(bits(whole.logits(&mut cache, &[*token]).unwrap()));
        }
        let answer = greedy(&whole, &input, 20);
        for cuts in [&[1][..], &[2], &[1, 2]] {
            let (model, stages) = split(dir.path(), cuts);
            assert_eq!(bits(model.logits(&mut model.new_cache(), &input).unwrap()), expected, "{name} {cuts:?}");
            let mut cache = model.new_cache();
            let mut found = bits(model.logits(&mut cache, &input[..13]).unwrap());
            for token in &input[13..] {
                found.extend(bits(model.logits(&mut cache, &[*token]).unwrap()));
            }
            assert_eq!((found, cache.len()), (stepwise.clone(), 40), "{name} {cuts:?}, in steps");
            assert_eq!(greedy(&model, &input, 20), answer, "{name} {cuts:?}");
            drop(cache);
            assert_eq!(stages.sequences(), vec![0; cuts.len()], "{name}");
        }
    }
}

#[test]
fn parts_pass_on_numbers_in_the_precision_of_the_model() {
    let quantized = Spec { quantization: Some((32, 4)), tied: true, ..Spec::new("qwen3") };
    for (dtype, sent) in [(Dtype::F16, FloatType::F16), (Dtype::Bf16, FloatType::Bf16)] {
        for spec in [Spec::new("llama"), quantized.clone()] {
            let (dir, ..) = create(&spec, 40);
            store_as(dir.path(), dtype);
            let whole = MlxModel::load(dir.path()).unwrap();
            let (model, stages) = split(dir.path(), &[1, 2]);
            let input = tokens(PROMPT_STEP + 30);
            assert_eq!(greedy(&model, &input, 20), greedy(&whole, &input, 20));
            let scores = |model: &MlxModel| bits(model.logits(&mut model.new_cache(), &input[..50]).unwrap());
            assert_eq!(scores(&model), scores(&whole));
            let hidden = Hidden { dtype: sent, shape: [1, 1, 64], bytes: vec![0; 128] };
            assert_eq!(stages.step(1000, 0, hidden).unwrap().dtype, sent);
        }
    }
}

#[test]
fn a_part_can_be_loaded_from_a_slice_that_is_deleted_afterwards() {
    for shards in [1, 3] {
        let spec = Spec { shards, quantization: Some((32, 4)), ..Spec::new("llama") };
        let (dir, _, whole) = create(&spec, 41);
        let slice = tempfile::tempdir().unwrap();
        let mut file = std::fs::File::create(slice.path().join("model.safetensors")).unwrap();
        let size = write_sliced_safetensors(dir.path(), |name| is_in_stage(name, &(1..3)), &mut file).unwrap();
        assert_eq!(size, file.metadata().unwrap().len());
        // Other layers are neither there nor missed.
        assert!(MlxPipelineStage::load(slice.path(), config(dir.path()), 0..2).is_err());
        let stage = MlxPipelineStage::load(slice.path(), config(dir.path()), 1..3).unwrap();
        slice.close().unwrap();
        assert!(stage.memory_bytes() < size && stage.memory_bytes() + 8192 > size, "{} {size}", stage.memory_bytes());
        assert_eq!(stage.layers(), 1..3);

        let tail = Box::new(Stages(Rc::new(RefCell::new(vec![stage]))));
        let model = MlxPipelineHead { layers: 1, tail }.load(dir.path()).unwrap();
        assert_eq!(greedy(&model, &tokens(30), 16), greedy(&whole, &tokens(30), 16));
    }
}

#[test]
fn every_part_holds_only_its_own_layers() {
    let (dir, _, whole) = create(&Spec::new("qwen3"), 42);
    let (model, stages) = split(dir.path(), &[1, 2]);
    let parts: Vec<u64> = stages.0.borrow().iter().map(MlxPipelineStage::memory_bytes).collect();
    assert_eq!(parts[0], parts[1]);
    assert_eq!(model.memory_bytes() + parts[0] + parts[1], whole.memory_bytes());

    let caches = |model: &MlxModel| {
        let mut cache = model.new_cache();
        model.logits(&mut cache, &[1, 2, 3]).unwrap();
        cache.memory_bytes()
    };
    assert_eq!(caches(&model) * 3, caches(&whole));
}

#[test]
fn all_parts_forget_and_copy_the_same_positions() {
    let (dir, _, whole) = create(&Spec::new("qwen2"), 43);
    let (model, stages) = split(dir.path(), &[1, 2]);
    let input = tokens(30);
    // What follows does the same to both, in every way in which the engine reuses a cache.
    let run = |model: &MlxModel| {
        let mut out = Vec::new();
        let mut cache = model.new_cache();
        model.logits(&mut cache, &input[..20]).unwrap();
        model.logits(&mut cache, &[1, 2, 3]).unwrap();
        cache.trim(100);
        cache.trim(20);
        let mut fork = model.fork_cache(&cache, 12).unwrap();
        out.extend(model.logits(&mut cache, &input[20..]).unwrap());
        out.extend(model.logits(&mut fork, &[9, 9, 9]).unwrap());
        let mut empty = model.fork_cache(&cache, 0).unwrap();
        out.extend(model.logits(&mut empty, &input[..4]).unwrap());
        cache.trim(0);
        out.extend(model.logits(&mut cache, &input[..5]).unwrap());
        assert_eq!([cache.len(), fork.len(), empty.len()], [5, 15, 4]);
        // An answer that was given up in the middle of the prompt, and the next turn after it.
        let long = tokens(PROMPT_STEP + 9);
        let mut given_up = model.start(fork, &[&input[..12], &[9, 9, 9], &long].concat(), SamplingParams::default());
        assert!(!given_up.as_mut().unwrap().process_prompt().unwrap());
        let mut cache = given_up.unwrap().into_cache();
        cache.trim(15);
        out.extend(model.logits(&mut cache, &input[..6]).unwrap());
        out
    };
    assert_eq!(bits(run(&model)), bits(run(&whole)));
    assert_eq!(stages.sequences(), [0, 0], "nothing is left behind");

    let kept: Vec<KvCache> = (0..3).map(|_| model.new_cache()).collect();
    let mut kept: Vec<KvCache> = kept
        .into_iter()
        .map(|mut cache| {
            model.logits(&mut cache, &[5, 6]).unwrap();
            cache
        })
        .collect();
    kept.push(model.fork_cache(&kept[0], 1).unwrap());
    assert_eq!(stages.sequences(), [4, 4]);
    kept.remove(0);
    assert_eq!(stages.sequences(), [3, 3]);
    drop(kept);
    model.release_buffers();
    assert_eq!(stages.sequences(), [0, 0]);
}

#[test]
fn a_part_that_is_out_of_step_reports_it() {
    let (dir, ..) = create(&Spec::new("llama"), 44);
    let (model, stages) = split(dir.path(), &[1]);
    let hidden = |len: i32, size: i32| {
        let bytes = vec![0; (len * size * 4) as usize];
        Hidden { dtype: FloatType::F32, shape: [1, len, size], bytes }
    };
    assert_eq!(stages.step(7, 0, hidden(3, 64)).unwrap().shape, [1, 3, 64]);
    stages.step(7, 3, hidden(1, 64)).unwrap();
    for (sequence, cached, hidden) in [(7, 3, hidden(1, 64)), (8, 1, hidden(1, 64)), (9, 0, hidden(1, 32))] {
        assert!(matches!(stages.step(sequence, cached, hidden), Err(MlxError::Remote(_))));
    }
    assert_eq!(stages.sequences(), [0], "a sequence that failed is not kept");

    // The leading part notices as well, and says so instead of computing nonsense.
    let mut cache = model.new_cache();
    model.logits(&mut cache, &[1, 2, 3]).unwrap();
    stages.0.borrow_mut()[0].forget(1);
    assert!(matches!(model.logits(&mut cache, &[4]), Err(MlxError::Remote(_))));
}

#[test]
fn parts_that_cannot_work_are_refused() {
    let (dir, ..) = create(&Spec::new("llama"), 45);
    for layers in [0, 3, 4] {
        let tail = Box::new(Stages(Rc::default()));
        assert!(MlxPipelineHead { layers, tail }.load(dir.path()).is_err(), "{layers}");
    }
    for layers in [1..1, 2..4] {
        assert!(MlxPipelineStage::load(dir.path(), config(dir.path()), layers).is_err());
    }
    // A file could only hold what is on this computer.
    let (model, _) = split(dir.path(), &[2]);
    let mut cache = model.new_cache();
    model.logits(&mut cache, &[1, 2]).unwrap();
    let path = dir.path().join("snapshot.safetensors");
    assert!(matches!(model.save_cache(&cache, 2, &path), Err(MlxError::Snapshot(_))));
    assert!(matches!(model.load_cache(&path), Err(MlxError::Snapshot(_))));
}
