//! Runs language models natively on Apple silicon through the MLX C library.
//!
//! Tokenizing, prompt templates and sampling ([`text`], [`chat`], [`sampler`]) are plain
//! Rust and work on every platform. The model itself needs an Apple silicon Mac and the
//! `mlx` feature; on other systems [`MlxModel::load`] returns [`MlxError::Unavailable`]. The
//! library is opened when it is first needed, so the same happens on a Mac that lacks it.
//!
//! A model can also be spread over several Macs, see [`pipeline`].
//!
//! An [`MlxModel`] stays on the thread that loaded it. MLX ties its command queues to
//! threads, so the type is neither `Send` nor `Sync`.

pub mod chat;
pub mod config;
pub mod pipeline;
pub mod safetensors;
pub mod sampler;
pub mod text;

#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
mod native;
#[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"))]
pub use native::{
    Generation, KvCache, MlxModel, MlxPipelineStage, check_device, release_unused_memory, runtime_version,
};

#[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "mlx")))]
mod unavailable;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64", feature = "mlx")))]
pub use unavailable::{
    Generation, KvCache, MlxModel, MlxPipelineStage, check_device, release_unused_memory, runtime_version,
};

use std::path::PathBuf;

/// True if this build can run models natively.
pub const NATIVE: bool = cfg!(all(target_os = "macos", target_arch = "aarch64", feature = "mlx"));

#[derive(Debug, thiserror::Error)]
pub enum MlxError {
    /// The engine cannot run here. The text says why, and what helps.
    #[error("{0}")]
    Unavailable(String),
    #[error("MLX: {0}")]
    Runtime(String),
    #[error("{path}: {reason}")]
    Model { path: PathBuf, reason: String },
    #[error("`{0}` models are not supported by the native engine")]
    UnsupportedArchitecture(String),
    #[error("unsupported model setting: {0}")]
    UnsupportedConfig(String),
    #[error("the weights do not match config.json: {0}")]
    Weights(String),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("chat template: {0}")]
    Template(String),
    #[error("the model produced no usable probabilities")]
    BadLogits,
    #[error("a saved cache does not fit this model: {0}")]
    Snapshot(String),
    /// The layers on another computer could not do their part.
    #[error("{0}")]
    Remote(String),
}

pub type Result<T, E = MlxError> = std::result::Result<T, E>;
