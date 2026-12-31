//! Serves many users at once on GPU servers.
//!
//! GGUF models run natively, shared by all GPUs and with many slots. Models that a vLLM or
//! SGLang worker on this computer serves are passed on to it. The runner attaches to one that
//! is already running, or starts and stops one itself. Callers cannot tell the difference.

mod process;
mod upstream;

use crate::{EngineError, GgmlConfig, GgmlEngine, InferenceEngine, ModelSession, ModelSpec, Result};
use async_trait::async_trait;
use process::WorkerProcess;
use runner_protocol::manage::{EngineKind, EngineStatus, ModelFormat};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use upstream::{Upstream, UpstreamSession};

/// How many requests a worker gets at once if it does not say how many it can take.
const WORKER_SLOTS: u32 = 256;

#[derive(Clone)]
pub struct RackConfig {
    /// For models that run natively.
    pub native: GgmlConfig,
    pub worker: Option<WorkerConfig>,
}

impl Default for RackConfig {
    fn default() -> Self {
        Self { native: GgmlConfig { slots: 16, ..Default::default() }, worker: None }
    }
}

/// The program that serves the models. Both speak the same protocol, but start differently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkerKind {
    #[default]
    Vllm,
    Sglang,
}

impl fmt::Display for WorkerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Vllm => "vLLM",
            Self::Sglang => "SGLang",
        })
    }
}

impl FromStr for WorkerKind {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.to_ascii_lowercase().as_str() {
            "vllm" => Ok(Self::Vllm),
            "sglang" => Ok(Self::Sglang),
            _ => Err(format!("unknown rack worker `{text}`; expected vllm or sglang")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WorkerConfig {
    pub kind: WorkerKind,
    pub source: WorkerSource,
}

#[derive(Debug, Clone, PartialEq)]
pub enum WorkerSource {
    /// A worker that runs already, at an address of this computer.
    Attach { url: String, key: Option<String> },
    /// Starts one worker for each model, and ends it when the model is unloaded.
    Launch(LaunchConfig),
}

#[derive(Debug, Clone, PartialEq)]
pub struct LaunchConfig {
    /// The installed `vllm` program, or the Python interpreter that has SGLang.
    pub program: PathBuf,
    /// Further options for the worker.
    pub args: Vec<String>,
    /// How many GPUs share one model.
    pub gpus: u32,
    /// Large models take minutes to load.
    pub start_timeout: Duration,
}

impl LaunchConfig {
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self { program: program.into(), args: Vec::new(), gpus: 1, start_timeout: Duration::from_secs(900) }
    }
}

pub struct RackEngine {
    native: GgmlEngine,
    slots: u32,
    worker: Option<WorkerConfig>,
}

impl RackEngine {
    pub fn new(config: RackConfig) -> Self {
        let slots = config.native.slots;
        Self { native: GgmlEngine::new(config.native), slots, worker: config.worker }
    }

    /// The models that an attached worker serves now. Empty without one.
    pub async fn worker_models(&self) -> Result<Vec<String>> {
        match &self.worker {
            Some(WorkerConfig { source: WorkerSource::Attach { url, key }, .. }) => {
                let models = Upstream::new(url, key.clone())?.models().await?;
                Ok(models.into_iter().map(|model| model.id).collect())
            }
            _ => Ok(Vec::new()),
        }
    }

    fn unsupported(&self, model: &ModelSpec, reason: impl Into<String>) -> EngineError {
        EngineError::UnsupportedModel { engine: EngineKind::Rack, model: model.id.clone(), reason: reason.into() }
    }

    async fn attach(&self, model: &ModelSpec, url: &str, key: Option<String>) -> Result<Option<Arc<dyn ModelSession>>> {
        let upstream = Upstream::new(url, key)?;
        let served = upstream.models().await?;
        let path = model.path.to_string_lossy();
        let found = served.into_iter().find(|served| {
            served.id.eq_ignore_ascii_case(&model.id) || (!path.is_empty() && served.root.as_deref() == Some(&*path))
        });
        Ok(found.map(|served| {
            let slots = WORKER_SLOTS;
            Arc::new(UpstreamSession::new(upstream, served, slots, None)) as Arc<dyn ModelSession>
        }))
    }
}

#[async_trait]
impl InferenceEngine for RackEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Rack
    }

    fn status(&self) -> EngineStatus {
        let native = self.native.status();
        let worker = self.worker.as_ref().map(|worker| match &worker.source {
            WorkerSource::Attach { url, .. } => format!("{} at {url}", worker.kind),
            WorkerSource::Launch(launch) => format!("{} started from {}", worker.kind, launch.program.display()),
        });
        let detail = match (&worker, native.available) {
            (Some(worker), true) => format!("{worker}; GGUF models with {}, {} slots", native.detail, self.slots),
            (Some(worker), false) => worker.clone(),
            (None, true) => format!("{}, {} slots", native.detail, self.slots),
            (None, false) => native.detail,
        };
        EngineStatus {
            kind: EngineKind::Rack,
            available: native.available || worker.is_some(),
            detail,
            version: None,
            devices: native.devices,
        }
    }

    fn check(&self, model: &ModelSpec) -> Result<()> {
        let source = self.worker.as_ref().map(|worker| &worker.source);
        match (model.format, source) {
            (Some(ModelFormat::Gguf), _) | (_, Some(WorkerSource::Attach { .. })) => Ok(()),
            (Some(ModelFormat::Mlx), Some(WorkerSource::Launch(_))) => {
                // Only MLX can read weights that MLX has quantized.
                let config = std::fs::read(model.path.join("config.json")).ok();
                let config = config.and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
                match config.is_some_and(|config| config.get("quantization").is_some_and(|q| !q.is_null())) {
                    true => Err(self.unsupported(model, "its weights are quantized for MLX")),
                    false => Ok(()),
                }
            }
            (None, Some(WorkerSource::Launch(_))) => Err(self.unsupported(model, "it is not installed")),
            (_, None) => Err(self.unsupported(model, "only GGUF files run without a vLLM or SGLang worker")),
        }
    }

    async fn memory_needed(&self, model: &ModelSpec) -> u64 {
        match model.format {
            Some(ModelFormat::Gguf) => self.native.memory_needed(model).await,
            // A worker manages the memory of its GPUs itself.
            _ => 0,
        }
    }

    async fn load(&self, model: &ModelSpec) -> Result<Arc<dyn ModelSession>> {
        self.check(model)?;
        match &self.worker {
            Some(WorkerConfig { source: WorkerSource::Attach { url, key }, kind }) => {
                match self.attach(model, url, key.clone()).await {
                    Ok(Some(session)) => return Ok(session),
                    Ok(None) if model.format != Some(ModelFormat::Gguf) => {
                        return Err(self.unsupported(model, format!("the {kind} worker at {url} does not serve it")));
                    }
                    // A worker that is down is no reason to refuse a model that needs none.
                    Err(error) if model.format != Some(ModelFormat::Gguf) => return Err(error),
                    _ => {}
                }
            }
            Some(WorkerConfig { source: WorkerSource::Launch(launch), kind })
                if model.format == Some(ModelFormat::Mlx) =>
            {
                let (process, upstream) = WorkerProcess::start(*kind, launch, model).await?;
                let served = upstream.models().await?.into_iter().find(|served| served.id == model.id);
                let Some(served) = served else {
                    process.stop().await;
                    return Err(EngineError::Worker(format!("{kind} started, but does not serve {}", model.id)));
                };
                return Ok(Arc::new(UpstreamSession::new(upstream, served, WORKER_SLOTS, Some(process))));
            }
            _ => {}
        }
        self.native.load(model).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine(source: Option<WorkerSource>) -> RackEngine {
        let worker = source.map(|source| WorkerConfig { kind: WorkerKind::Vllm, source });
        RackEngine::new(RackConfig { worker, ..Default::default() })
    }

    #[test]
    fn a_model_needs_a_worker_or_a_gguf_file() {
        let dir = tempfile::tempdir().unwrap();
        let spec = |format| ModelSpec { format, path: dir.path().into(), ..ModelSpec::external("m") };
        let attach = || Some(WorkerSource::Attach { url: "http://127.0.0.1:1".into(), key: None });
        let launch = || Some(WorkerSource::Launch(LaunchConfig::new("vllm")));
        assert!(engine(None).check(&spec(Some(ModelFormat::Gguf))).is_ok());
        assert!(engine(None).check(&spec(Some(ModelFormat::Mlx))).is_err());
        assert!(engine(None).check(&spec(None)).is_err());
        assert!(engine(attach()).check(&spec(None)).is_ok());
        assert!(engine(launch()).check(&spec(None)).is_err());
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "qwen3"}"#).unwrap();
        assert!(engine(launch()).check(&spec(Some(ModelFormat::Mlx))).is_ok());
        std::fs::write(dir.path().join("config.json"), r#"{"quantization": {"bits": 4}}"#).unwrap();
        let error = engine(launch()).check(&spec(Some(ModelFormat::Mlx))).unwrap_err();
        assert!(error.to_string().contains("quantized for MLX"), "{error}");
    }

    #[test]
    fn the_status_names_the_worker_and_the_slots() {
        let status =
            engine(Some(WorkerSource::Attach { url: "http://127.0.0.1:9".into(), key: Some("k".into()) })).status();
        assert!(status.available && status.detail.starts_with("vLLM at http://127.0.0.1:9"), "{}", status.detail);
        assert!(status.detail.contains("16 slots"), "{}", status.detail);
    }
}
