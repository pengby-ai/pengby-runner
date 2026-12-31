//! Wire types for every surface Pengby Model Runner speaks.
//!
//! * [`openai`]: the `/v1/*` routes that OpenAI SDKs call.
//! * [`anthropic`]: `/v1/messages`, including its typed event stream.
//! * [`ollama`]: the `/api/*` compatibility routes.
//! * [`manage`]: the runner's own management and telemetry surface.
//!
//! This crate holds data only. It does no I/O and starts no threads, so clients
//! can depend on it without pulling in an inference engine.

pub mod anthropic;
pub mod manage;
pub mod ollama;
pub mod openai;

/// Accepts either one value or a list of them, the way several request fields do.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    pub fn into_vec(self) -> Vec<T> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }

    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::One(value) => std::slice::from_ref(value),
            Self::Many(values) => values,
        }
    }
}

impl<T> Default for OneOrMany<T> {
    fn default() -> Self {
        Self::Many(Vec::new())
    }
}
