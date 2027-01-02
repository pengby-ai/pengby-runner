//! The thread that turns text into vectors with one model.

use super::{GgmlConfig, load, runtime};
use crate::worker::Inbox;
use crate::{EmbedInput, EmbedRequest, Embeddings, EngineError, ModelSpec, Result, SessionInfo};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaPoolingType;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use runner_store::gguf::GgufHeader;
use std::num::NonZeroU32;
use tokio::sync::oneshot;

/// How many texts go into one batch.
const SEQUENCES: usize = 16;
/// Each text has to fit into one batch, whose buffers grow with the square of its length.
const MAX_TOKENS: u32 = 8192;

pub(super) struct Job {
    pub request: EmbedRequest,
    pub reply: oneshot::Sender<Result<Embeddings>>,
}

struct Host<'m> {
    model: &'m LlamaModel,
    context: LlamaContext<'m>,
    limit: usize,
    /// The model wants its vectors normalized in a special way before they are shortened.
    center: bool,
}

pub(super) fn run(
    config: &GgmlConfig,
    spec: &ModelSpec,
    header: &GgufHeader,
    inbox: &Inbox<Job>,
    ready: oneshot::Sender<Result<SessionInfo>>,
) {
    let failed = |reason: String| EngineError::Load { model: spec.id.clone(), reason };
    let config = GgmlConfig { context_length: config.context_length.or(Some(MAX_TOKENS)), ..config.clone() };
    let loaded = match load(&config, spec, header, 1) {
        Ok(loaded) => loaded,
        Err(error) => return drop(ready.send(Err(error))),
    };
    let architecture = header.architecture().unwrap_or_default();
    let limit = loaded.plan.context.min(MAX_TOKENS);
    let mut params = loaded
        .params(loaded.plan.precision)
        .with_embeddings(true)
        .with_n_ctx(NonZeroU32::new(limit))
        .with_n_batch(limit)
        .with_n_ubatch(limit)
        .with_n_seq_max(SEQUENCES as u32)
        .with_kv_unified(true);
    if header.number(&format!("{architecture}.pooling_type")).is_none_or(|kind| kind == 0) {
        // Without a hint: encoders average all tokens, and decoders have read everything
        // only at the last one.
        let encoder = architecture.contains("bert");
        params = params.with_pooling_type(if encoder { LlamaPoolingType::Mean } else { LlamaPoolingType::Last });
    }
    let context = super::device::backend().and_then(|backend| {
        loaded.model.new_context(backend, params).map_err(|e| failed(format!("there is no room for its context ({e})")))
    });
    let context = match context {
        Ok(context) => context,
        Err(error) => return drop(ready.send(Err(error))),
    };
    let memory_bytes = loaded.model.size() + loaded.plan.kv_bytes;
    let info = SessionInfo { memory_bytes, context_length: limit, slots: 1, vision: false };
    let mut host = Host { model: &loaded.model, context, limit: limit as usize, center: architecture == "nomic-bert" };
    if ready.send(Ok(info)).is_err() {
        return;
    }
    while let Ok(job) = inbox.jobs.recv() {
        let result = if inbox.stop.is_cancelled() {
            Err(EngineError::Unloaded)
        } else {
            host.embed(&job.request, || inbox.stop.is_cancelled() || job.reply.is_closed())
        };
        // Nobody listens any more if the request was cancelled.
        let _ = job.reply.send(result);
    }
}

impl Host<'_> {
    fn embed(&mut self, request: &EmbedRequest, stop: impl Fn() -> bool) -> Result<Embeddings> {
        let size = usize::try_from(self.model.n_embd_out()).unwrap_or(0);
        if request.dimensions.is_some_and(|n| n == 0 || n > size) {
            return Err(EngineError::InvalidRequest(format!("`dimensions` must be between 1 and {size}")));
        }
        let inputs = request.inputs.iter().map(|input| self.tokenize(input)).collect::<Result<Vec<_>>>()?;
        let mut vectors = Vec::with_capacity(inputs.len());
        let mut batch = LlamaBatch::new(self.limit, 1);
        let mut rest = &inputs[..];
        while !rest.is_empty() {
            if stop() {
                return Err(EngineError::Cancelled);
            }
            let mut total = 0;
            let fits = rest.iter().take(SEQUENCES).take_while(|tokens| {
                total += tokens.len();
                total <= self.limit
            });
            let (group, later) = rest.split_at(fits.count());
            rest = later;
            batch.clear();
            for (sequence, tokens) in group.iter().enumerate() {
                for (position, token) in tokens.iter().enumerate() {
                    batch.add(*token, position as i32, &[sequence as i32], true).map_err(runtime)?;
                }
            }
            self.context.clear_kv_cache();
            self.context.decode(&mut batch).map_err(runtime)?;
            for sequence in 0..group.len() {
                let vector = self.context.embeddings_seq_ith(sequence as i32).map_err(runtime)?;
                vectors.push(finish(vector, request.dimensions, self.center)?);
            }
        }
        Ok(Embeddings { vectors, prompt_tokens: inputs.iter().map(|tokens| tokens.len() as u64).sum() })
    }

    fn tokenize(&self, input: &EmbedInput) -> Result<Vec<LlamaToken>> {
        let vocab = self.model.vocab();
        let tokens = match input {
            EmbedInput::Text(text) => vocab.tokenize(text.as_bytes(), true, false),
            EmbedInput::Tokens(tokens) => {
                let known = vocab.n_tokens() as u32;
                if let Some(token) = tokens.iter().find(|token| **token >= known) {
                    return Err(EngineError::InvalidRequest(format!("the model has no token {token}")));
                }
                tokens.iter().map(|token| LlamaToken(*token as i32)).collect()
            }
        };
        match tokens.len() {
            0 => Err(EngineError::InvalidRequest("an input is empty".into())),
            prompt if prompt > self.limit => Err(EngineError::ContextOverflow { prompt, limit: self.limit }),
            _ => Ok(tokens),
        }
    }
}

/// Shortens a vector if asked to, and scales it to length 1.
fn finish(vector: &[f32], dimensions: Option<usize>, center: bool) -> Result<Vec<f32>> {
    let mut vector: Vec<f64> = vector.iter().map(|x| f64::from(*x)).collect();
    if let Some(dimensions) = dimensions.filter(|n| *n < vector.len()) {
        if center {
            let count = vector.len() as f64;
            let mean = vector.iter().sum::<f64>() / count;
            let variance = vector.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count;
            let deviation = (variance + 1e-5).sqrt();
            vector.iter_mut().for_each(|x| *x = (*x - mean) / deviation);
        }
        vector.truncate(dimensions);
    }
    let length = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !length.is_finite() || length == 0.0 {
        return Err(EngineError::Runtime("the model produced a vector without a direction".into()));
    }
    Ok(vector.into_iter().map(|x| (x / length) as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_have_length_one_at_any_size() {
        assert_eq!(finish(&[3.0, 4.0], None, true).unwrap(), [0.6, 0.8]);
        assert_eq!(finish(&[3.0, 4.0, 12.0], Some(2), false).unwrap(), [0.6, 0.8]);
        assert_eq!(finish(&[3.0, 4.0], Some(2), true).unwrap(), [0.6, 0.8]);
        // Mean 2 and the same distance on both sides: the signs show that it was centered.
        let centered = finish(&[1.0, 3.0, 1.0, 3.0], Some(2), true).unwrap();
        assert!((centered[0] + centered[1]).abs() < 1e-6 && centered[0] < 0.0, "{centered:?}");
        assert!(finish(&[0.0, 0.0], None, false).is_err());
        assert!(finish(&[f32::NAN, 1.0], None, false).is_err());
    }
}
