//! Runs GGUF files with llama.cpp, on Metal, CUDA, Vulkan or the CPU.

mod checkpoints;
mod device;
mod embed;
mod generate;
mod plan;
mod rpc;
mod slots;
mod state;
mod tool_grammar;
mod vision;

/// The small model of the other tests.
#[cfg(test)]
#[path = "../../tests/common/mod.rs"]
mod common;

pub use rpc::{end_sharing, share_devices};

use crate::worker::Worker;
use crate::{
    EmbedRequest, Embeddings, EngineError, EventStream, GenerateRequest, InferenceEngine, ModelSession, ModelSpec,
    Result, SessionInfo,
};
use async_trait::async_trait;
use device::{Device, DeviceKind};
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::{LlamaModelParams, LlamaSplitMode};
use plan::Needs;
use runner_cache::PrefixCache;
use runner_protocol::manage::{EngineKind, EngineStatus, ModelFormat};
use runner_store::gguf::GgufHeader;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

/// How exactly the state of the context is stored. Less precision saves memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvPrecision {
    #[default]
    F16,
    Q8,
    Q4,
}

/// How several devices share a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SplitMode {
    /// Each device has some of the layers, and they work one after the other. This needs little
    /// traffic between them.
    #[default]
    Layers,
    /// Each device has a part of every layer, and they work at the same time. This needs a fast
    /// connection, and flash attention. Only some architectures support it.
    Tensors,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GgmlConfig {
    /// How many requests a model computes at the same time. Each has its own context.
    pub slots: u32,
    /// Tokens for each slot. `None` picks as much as is useful and fits.
    pub context_length: Option<u32>,
    /// How many layers go to the GPU. `None` picks as many as fit.
    pub gpu_layers: Option<u32>,
    /// The share of the model for each device: first those of `rpc_servers`, then the local
    /// GPUs. Empty shares it by free memory.
    pub tensor_split: Vec<f32>,
    pub split_mode: SplitMode,
    /// `None` uses flash attention wherever the model and the device support it.
    pub flash_attention: Option<bool>,
    /// `None` halves the memory for long contexts and large models, where it matters.
    pub kv_precision: Option<KvPrecision>,
    pub threads: Option<u32>,
    /// Workers on other computers that take a part of the model, as `host:port`. Their
    /// connection is not encrypted.
    pub rpc_servers: Vec<String>,
    /// Keeps prompts across requests and restarts.
    #[serde(skip)]
    pub cache: Option<Arc<PrefixCache>>,
}

impl Default for GgmlConfig {
    fn default() -> Self {
        Self {
            slots: 2,
            context_length: None,
            gpu_layers: None,
            tensor_split: Vec::new(),
            split_mode: SplitMode::Layers,
            flash_attention: None,
            kv_precision: None,
            threads: None,
            rpc_servers: Vec::new(),
            cache: None,
        }
    }
}

impl GgmlConfig {
    /// Whether the KV cache may be quantized without being asked. llama.cpp needs flash attention
    /// for that. A cache that is split inside its layers stays exact, since nobody has tried both.
    fn can_quantize(&self) -> bool {
        self.flash_attention != Some(false) && self.split_mode != SplitMode::Tensors
    }
}

pub struct GgmlEngine {
    config: GgmlConfig,
}

impl GgmlEngine {
    pub fn new(config: GgmlConfig) -> Self {
        Self { config }
    }
}

#[async_trait]
impl InferenceEngine for GgmlEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Ggml
    }

    fn status(&self) -> EngineStatus {
        let (available, detail, devices) = match device::all() {
            Ok(all) => {
                let gpus = device::local_gpus(&all);
                let detail = match gpus.first() {
                    Some(gpu) => format!("llama.cpp on {}", gpu.backend),
                    None => "llama.cpp on the CPU".into(),
                };
                (true, detail, gpus.into_iter().map(|d| d.description).collect())
            }
            Err(error) => (false, error.to_string(), Vec::new()),
        };
        EngineStatus { kind: EngineKind::Ggml, available, detail, version: None, devices }
    }

    fn check(&self, model: &ModelSpec) -> Result<()> {
        if model.format != Some(ModelFormat::Gguf) {
            let reason = "it needs a GGUF file".into();
            return Err(EngineError::UnsupportedModel { engine: EngineKind::Ggml, model: model.id.clone(), reason });
        }
        Ok(())
    }

    async fn memory_needed(&self, model: &ModelSpec) -> u64 {
        let (config, model) = (self.config.clone(), model.clone());
        let weights = model.weight_bytes();
        let read = tokio::task::spawn_blocking(move || {
            let header = GgufHeader::read(&model.path).ok()?;
            let plan = |precision| {
                let needs = Needs::new(&header, weights, precision);
                plan::plan(&needs, Some(0), 0, config.slots.max(1), config.context_length, None)
            };
            let (plan, _) = plan::plan_with(config.kv_precision, config.can_quantize(), plan, weights);
            Some(weights + plan.kv_bytes)
        });
        // Without a header the model does not load either.
        read.await.ok().flatten().unwrap_or(weights)
    }

    async fn load(&self, model: &ModelSpec) -> Result<Arc<dyn ModelSession>> {
        self.check(model)?;
        let (config, spec) = (self.config.clone(), model.clone());
        let load_failed = |reason: String| EngineError::Load { model: model.id.clone(), reason };
        let path = model.path.clone();
        let header = tokio::task::spawn_blocking(move || GgufHeader::read(&path)).await;
        let header = header.map_err(|e| load_failed(e.to_string()))?.map_err(|e| load_failed(e.to_string()))?;
        // Models that make vectors say how to pool them.
        let pooling = header.architecture().and_then(|a| header.number(&format!("{a}.pooling_type")));
        if model.embeddings || pooling.is_some_and(|kind| kind != 0) {
            let body = move |inbox, ready| embed::run(&config, &spec, &header, &inbox, ready);
            let (worker, info) = Worker::start("ggml-embed", body).await?;
            return Ok(Arc::new(EmbedSession { worker, info }));
        }
        let body = move |inbox, ready| generate::run(&config, &spec, &header, &inbox, ready);
        let (worker, info) = Worker::start("ggml-engine", body).await?;
        Ok(Arc::new(GgmlSession { worker, info }))
    }
}

struct GgmlSession {
    worker: Worker<generate::Job>,
    info: SessionInfo,
}

#[async_trait]
impl ModelSession for GgmlSession {
    fn info(&self) -> SessionInfo {
        self.info.clone()
    }

    async fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<EventStream> {
        let (mut turn, stream) = crate::turn::Turn::new(cancel);
        turn.report_progress(request.progress);
        self.worker.submit(generate::Job { request, turn })?;
        Ok(stream)
    }

    async fn unload(&self) {
        self.worker.shut_down().await;
    }
}

struct EmbedSession {
    worker: Worker<embed::Job>,
    info: SessionInfo,
}

#[async_trait]
impl ModelSession for EmbedSession {
    fn info(&self) -> SessionInfo {
        self.info.clone()
    }

    async fn generate(&self, _: GenerateRequest, _: CancellationToken) -> Result<EventStream> {
        Err(EngineError::InvalidRequest("this model only produces embeddings".into()))
    }

    async fn embed(&self, request: EmbedRequest) -> Result<Embeddings> {
        let (reply, answer) = oneshot::channel();
        self.worker.submit(embed::Job { request, reply })?;
        answer.await.unwrap_or_else(|_| Err(EngineError::Runtime("the engine stopped unexpectedly".into())))
    }

    async fn unload(&self) {
        self.worker.shut_down().await;
    }
}

fn runtime(error: impl std::fmt::Display) -> EngineError {
    EngineError::Runtime(error.to_string())
}

/// Hyper-threads and efficiency cores slow the others down, so about half of all are used.
fn threads() -> usize {
    let all = std::thread::available_parallelism().map_or(4, usize::from);
    (all / 2).max(all.min(4)).min(16)
}

/// The devices for a model: remote ones first, then the GPUs of this computer.
fn choose_devices(config: &GgmlConfig) -> Result<(Vec<Device>, Vec<rpc::Lease>)> {
    let mut chosen: Vec<Device> = Vec::new();
    let mut leases = Vec::new();
    for endpoint in &config.rpc_servers {
        let known = chosen.iter().any(|d| d.is_remote() && d.description == *endpoint);
        if !known {
            let (devices, lease) = rpc::attach(endpoint)?;
            chosen.extend(devices);
            leases.push(lease);
        }
    }
    chosen.extend(device::local_gpus(&device::all()?));
    if chosen.len() > rpc::MAX_DEVICES {
        return Err(EngineError::Unavailable {
            engine: EngineKind::Ggml,
            reason: format!("a model can use {} devices, but there are {}", rpc::MAX_DEVICES, chosen.len()),
        });
    }
    Ok((chosen, leases))
}

fn check_split(split: &[f32], devices: usize) -> Result<(), String> {
    if split.is_empty() {
        return Ok(());
    }
    if split.len() != devices {
        return Err(format!("the tensor split has {} shares for {devices} devices", split.len()));
    }
    if split.iter().any(|share| !share.is_finite() || *share < 0.0) || split.iter().all(|share| *share == 0.0) {
        return Err("the shares of a tensor split must be positive numbers".into());
    }
    Ok(())
}

/// A model in memory, and the settings for its context.
struct Loaded {
    model: LlamaModel,
    params: LlamaContextParams,
    plan: plan::Plan,
    /// The plan if the KV cache cannot be quantized after all.
    exact: Option<plan::Plan>,
    on_gpu: bool,
    threads: i32,
    /// Main memory that may hold copies of the state of slots.
    spare: u64,
    /// A guess how many tokens of a prompt are computed in a second, if there is one.
    prompt_speed: Option<f64>,
    /// Fields are dropped in order, and the model must go first.
    _leases: Vec<rpc::Lease>,
}

impl Loaded {
    fn params(&self, precision: KvPrecision) -> LlamaContextParams {
        let kv_type = match precision {
            KvPrecision::F16 => KvCacheType::F16,
            KvPrecision::Q8 => KvCacheType::Q8_0,
            KvPrecision::Q4 => KvCacheType::Q4_0,
        };
        self.params.clone().with_type_k(kv_type).with_type_v(kv_type)
    }
}

/// The least and the most main memory for copies of the state of slots.
const SPARE: (u64, u64) = (256 << 20, 2 << 30);

/// Bytes of weights that a CUDA card reads in a second while it computes a prompt. An RTX 4090
/// takes 11,000 tokens of an 8B model, which are 5 GB each.
const CUDA_PROMPT_BYTES: f64 = 4e13;

fn load(config: &GgmlConfig, spec: &ModelSpec, header: &GgufHeader, slots: u32) -> Result<Loaded> {
    let failed = |reason: String| EngineError::Load { model: spec.id.clone(), reason };
    let (devices, leases) = choose_devices(config)?;
    check_split(&config.tensor_split, devices.len()).map_err(failed)?;
    if config.kv_precision.is_some_and(|precision| precision != KvPrecision::F16)
        && config.flash_attention == Some(false)
    {
        return Err(failed("a quantized KV cache needs flash attention".into()));
    }
    let free = devices.iter().map(|d| d.memory().0);
    // A device that does not know its free memory makes the sum meaningless.
    let gpu_free = (!devices.is_empty()).then(|| if free.clone().any(|n| n == 0) { 0 } else { free.sum() });
    let cpu_free = device::all()?.iter().find(|d| d.kind == DeviceKind::Cpu).map_or(0, |d| d.memory().0);
    // llama.cpp reports the memory of the whole computer, also in a container.
    let cpu_free = cpu_free.min(runner_hardware::container_room().unwrap_or(u64::MAX));
    let weights = spec.weight_bytes();
    let plan = |precision| {
        let needs = Needs::new(header, weights, precision);
        plan::plan(&needs, gpu_free, cpu_free, slots, config.context_length, config.gpu_layers)
    };
    let (plan, exact) = plan::plan_with(config.kv_precision, config.can_quantize(), plan, weights);

    let indices: Vec<usize> = devices.iter().map(|d| d.index).collect();
    // With one device there is nothing to share.
    let split = match config.split_mode {
        SplitMode::Tensors if devices.len() > 1 => LlamaSplitMode::Tensor,
        _ => LlamaSplitMode::Layer,
    };
    let params = LlamaModelParams::default().with_n_gpu_layers(plan.gpu_layers).with_split_mode(split);
    let params = params.with_devices(&indices).and_then(|p| p.with_tensor_split(&config.tensor_split));
    let params = params.map_err(|e| failed(e.to_string()))?;
    let model = LlamaModel::load_from_file(device::backend()?, &spec.path, &params);
    let model = model.map_err(|e| failed(e.to_string()))?;

    let threads = config.threads.map_or_else(threads, |n| n.max(1) as usize) as i32;
    let params = LlamaContextParams::default()
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_flash_attention_policy(config.flash_attention.map_or(-1, i32::from))
        .with_offload_kqv(plan.gpu_layers > 0)
        .with_no_perf(true);
    let on_gpu = plan.gpu_layers > 0;
    let cuda = on_gpu && devices.iter().all(|d| d.backend == "CUDA");
    let prompt_speed = (cuda && weights > 0).then(|| CUDA_PROMPT_BYTES / weights as f64);
    // A part of what is left after the model, which may be in main memory as well.
    let spare = (cpu_free.saturating_sub(weights.saturating_add(plan.kv_bytes)) / 8).clamp(SPARE.0, SPARE.1);
    Ok(Loaded { model, params, plan, exact, on_gpu, threads, spare, prompt_speed, _leases: leases })
}
