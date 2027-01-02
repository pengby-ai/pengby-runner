//! Runs models behind one interface, whatever executes them.
//!
//! * [`MlxEngine`] runs MLX weights natively on Apple silicon. With an [`MlxStage`] on each of
//!   several Macs, it runs models that are too large for one.
//! * [`GgmlEngine`] runs GGUF files on Metal, CUDA, Vulkan or the CPU.
//! * [`RackEngine`] serves many users on Linux GPU servers, natively or through a local
//!   vLLM or SGLang worker.
//!
//! [`EngineManager`] picks an engine, keeps models loaded while they are in use, and limits
//! how much runs at once. All engines produce the same [`EngineEvent`] stream, with
//! reasoning and tool calls already separated from the answer.

// The helpers of the tests see this crate from the outside.
#[cfg(test)]
extern crate self as runner_engine;

mod child;
mod defaults;
pub mod ggml;
pub mod isolated;
pub mod manager;
pub mod mlx;
pub mod output;
mod parameters;
mod prefix;
mod prompt;
pub mod rack;
mod request;
mod session;
mod spec;
mod sse;
pub mod stage;
mod turn;
mod worker;

pub use defaults::ModelDefaults;
pub use ggml::{GgmlConfig, GgmlEngine, KvPrecision, SplitMode};
pub use isolated::IsolatedEngine;
pub use manager::{ActivitySink, EngineManager, KeepLoaded, ManagedStream, ManagerConfig, Place, RunOptions};
pub use mlx::{MlxConfig, MlxEngine};
pub use rack::{LaunchConfig, RackConfig, RackEngine, WorkerConfig, WorkerKind, WorkerSource};
pub use request::{ChatPrompt, EmbedInput, EmbedRequest, Embeddings, GenerateRequest, OutputFormat, Prompt, Sampling};
pub use runner_mlx::sampler::SamplingParams;
pub use session::{EngineEvent, EventStream, InferenceEngine, ModelSession, Outcome, SessionInfo};
pub use spec::ModelSpec;
pub use stage::MlxStage;

use runner_protocol::manage::EngineKind;

/// Errors are cloned to everyone who waits for the same model, so they hold plain text.
#[derive(Debug, Clone, PartialEq, thiserror::Error, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineError {
    #[error("the {engine} engine is not available: {reason}")]
    Unavailable { engine: EngineKind, reason: String },
    #[error("the {engine} engine cannot run {model}: {reason}")]
    UnsupportedModel { engine: EngineKind, model: String, reason: String },
    /// The request itself is at fault.
    #[error("{0}")]
    InvalidRequest(String),
    #[error("the prompt has {prompt} tokens, but the context holds {limit}")]
    ContextOverflow { prompt: usize, limit: usize },
    #[error("could not load {model}: {reason}")]
    Load { model: String, reason: String },
    #[error("inference failed: {0}")]
    Runtime(String),
    #[error("the rack worker failed: {0}")]
    Worker(String),
    /// Another computer in the cluster did not finish its part.
    #[error("peer `{peer}` was lost: {reason}")]
    PeerLost { peer: String, reason: String },
    #[error("too many requests are waiting")]
    Overloaded,
    #[error("the request was cancelled")]
    Cancelled,
    #[error("the model was unloaded")]
    Unloaded,
}

pub type Result<T, E = EngineError> = std::result::Result<T, E>;

/// Milliseconds since the Unix epoch.
fn now_ms() -> i64 {
    let elapsed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX)
}
