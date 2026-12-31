//! Computes some layers of a model for another computer, which leads.

use crate::worker::{Inbox, Worker};
use crate::{EngineError, Result};
use runner_mlx::config::ModelConfig;
use runner_mlx::pipeline::Hidden;
use runner_mlx::{MlxError, MlxPipelineStage};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::oneshot;

/// Consecutive layers of a model on a thread of their own. What it is told is done in the order
/// in which it was told. See [`runner_mlx::pipeline::PipelineTail`] for what each means.
pub struct MlxStage {
    worker: Worker<Job>,
    memory_bytes: u64,
    sequences: Arc<AtomicUsize>,
}

enum Job {
    Step { sequence: u64, cached: usize, hidden: Hidden, done: oneshot::Sender<Result<Hidden>> },
    Trim { sequence: u64, keep: usize },
    Fork { from: u64, to: u64, keep: usize },
    Forget { sequence: u64 },
    ReleaseBuffers,
}

impl MlxStage {
    /// Loads the given layers from a folder with safetensors files. `config` is the content of
    /// the model's `config.json`. The files are not needed anymore once this returns.
    pub async fn load(dir: PathBuf, config: String, layers: Range<usize>) -> Result<Self> {
        let sequences = Arc::new(AtomicUsize::new(0));
        let counter = sequences.clone();
        let body = move |inbox: Inbox<Job>, ready| {
            run(&dir, &config, layers, &inbox, ready, &counter);
            counter.store(0, Ordering::SeqCst);
            runner_mlx::release_unused_memory();
        };
        let (worker, memory_bytes) = Worker::start("mlx-stage", body).await?;
        Ok(Self { worker, memory_bytes, sequences })
    }

    /// Size of the weights in memory.
    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// How many sequences have something cached.
    pub fn sequences(&self) -> usize {
        self.sequences.load(Ordering::SeqCst)
    }

    /// Runs the layers on new positions. The step is in line when this returns, so what is told
    /// after it happens after it.
    pub fn step(&self, sequence: u64, cached: usize, hidden: Hidden) -> Result<oneshot::Receiver<Result<Hidden>>> {
        let (done, output) = oneshot::channel();
        self.worker.submit(Job::Step { sequence, cached, hidden, done })?;
        Ok(output)
    }

    pub fn trim(&self, sequence: u64, keep: usize) -> Result<()> {
        self.worker.submit(Job::Trim { sequence, keep })
    }

    pub fn fork(&self, from: u64, to: u64, keep: usize) -> Result<()> {
        self.worker.submit(Job::Fork { from, to, keep })
    }

    pub fn forget(&self, sequence: u64) -> Result<()> {
        self.worker.submit(Job::Forget { sequence })
    }

    pub fn release_buffers(&self) -> Result<()> {
        self.worker.submit(Job::ReleaseBuffers)
    }

    /// Frees the memory before it returns.
    pub async fn unload(&self) {
        self.worker.shut_down().await;
    }
}

fn runtime(error: MlxError) -> EngineError {
    EngineError::Runtime(error.to_string())
}

fn run(
    dir: &Path,
    config: &str,
    layers: Range<usize>,
    inbox: &Inbox<Job>,
    ready: oneshot::Sender<Result<u64>>,
    sequences: &AtomicUsize,
) {
    let load = || MlxPipelineStage::load(dir, ModelConfig::parse(config)?, layers);
    let mut stage = match load().map_err(runtime) {
        Ok(stage) => stage,
        Err(error) => return drop(ready.send(Err(error))),
    };
    if ready.send(Ok(stage.memory_bytes())).is_ok() {
        while !inbox.stop.is_cancelled() {
            let Ok(job) = inbox.jobs.recv() else { break };
            let mut answer = None;
            match job {
                Job::Step { sequence, cached, hidden, done } => {
                    answer = Some((done, stage.step(sequence, cached, &hidden).map_err(runtime)));
                }
                Job::Trim { sequence, keep } => stage.trim(sequence, keep),
                Job::Fork { from, to, keep } => {
                    // The first step of the new sequence will fail, and its request with it.
                    if let Err(error) = stage.fork(from, to, keep) {
                        tracing::warn!(%error, "a sequence could not be copied");
                    }
                }
                Job::Forget { sequence } => stage.forget(sequence),
                Job::ReleaseBuffers => stage.release_buffers(),
            }
            sequences.store(stage.sequences(), Ordering::SeqCst);
            if let Some((done, result)) = answer {
                let _ = done.send(result);
            }
        }
    }
}
