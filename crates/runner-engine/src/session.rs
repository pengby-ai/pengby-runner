//! The interface that all engines share.

use crate::output::ToolInvocation;
use crate::{EmbedRequest, Embeddings, EngineError, GenerateRequest, ModelSpec, Result};
use async_trait::async_trait;
use futures_util::Stream;
use runner_protocol::manage::{EngineKind, EngineStatus};
use runner_protocol::openai::{FinishReason, Timings, Usage};
use serde::{Deserialize, Serialize};
use std::pin::Pin;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// What a running request reports. A stream ends after `Finished` or after an error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineEvent {
    /// The prompt is known, and so is how much of it did not have to be computed.
    Started {
        prompt_tokens: u64,
        cached_tokens: u64,
    },
    Reasoning(String),
    Content(String),
    /// A call begins whose arguments come in pieces. `index` counts the calls of an answer. One
    /// that is cut off has no `ToolCall`.
    ToolCallStart {
        index: u32,
        id: String,
        name: String,
    },
    /// The next part of the JSON with the arguments of the call that began last.
    ToolCallDelta {
        index: u32,
        arguments: String,
    },
    /// A complete call. It has the ID it began with, or it comes without a beginning.
    ToolCall(ToolInvocation),
    /// The timings so far, ahead of each part of the answer. Only for requests that want it.
    Progress(Timings),
    Finished(Outcome),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub reason: FinishReason,
    /// The stop sequence that ended the answer, if one did.
    pub stop_sequence: Option<String>,
    pub usage: Usage,
    pub timings: Timings,
}

pub type EventStream = Pin<Box<dyn Stream<Item = Result<EngineEvent>> + Send>>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionInfo {
    pub memory_bytes: u64,
    pub context_length: u32,
    /// How many requests the model works on at the same time.
    pub slots: u32,
    /// Requests may have images.
    #[serde(default)]
    pub vision: bool,
}

/// Loads models. One engine can have any number of models loaded.
#[async_trait]
pub trait InferenceEngine: Send + Sync {
    fn kind(&self) -> EngineKind;

    /// Whether the engine works on this computer, and what it runs on.
    fn status(&self) -> EngineStatus;

    /// Fails with a reason if the engine cannot run this model.
    fn check(&self, model: &ModelSpec) -> Result<()>;

    /// About how much memory a model takes once it is loaded, if there is enough.
    async fn memory_needed(&self, model: &ModelSpec) -> u64 {
        // The weights, and some room for the context.
        let weights = model.weight_bytes();
        weights + weights / 5
    }

    async fn load(&self, model: &ModelSpec) -> Result<Arc<dyn ModelSession>>;
}

/// A loaded model.
#[async_trait]
pub trait ModelSession: Send + Sync {
    fn info(&self) -> SessionInfo;

    /// Starts a request. It stops as soon as `cancel` is triggered or the stream is dropped.
    async fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<EventStream>;

    async fn embed(&self, _request: EmbedRequest) -> Result<Embeddings> {
        Err(EngineError::InvalidRequest("this model does not produce embeddings".into()))
    }

    /// False if the session cannot recover from a failure. The model has to be loaded again.
    fn is_usable(&self) -> bool {
        true
    }

    /// Stops all requests and frees the model's memory before it returns.
    async fn unload(&self);
}
