//! Measures how fast a model runs on this computer.
//!
//! Every prompt is new, so nothing comes from the cache, and every answer has the wanted
//! length, because the model may not end it.

use crate::app::App;
use crate::error::{Body, Problem};
use axum::Json;
use axum::extract::State;
use futures_util::StreamExt;
use futures_util::future::try_join_all;
use runner_cluster::NodeHost;
use runner_engine::{EngineError, EngineEvent, GenerateRequest, ModelSpec, Outcome, Prompt, RunOptions};
use runner_protocol::manage::{BenchRequest, BenchResult, BenchSample};
use std::fmt::Write;
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

const WORDS: [&str; 32] = [
    "river", "stone", "light", "garden", "window", "paper", "music", "winter", "market", "bridge", "yellow", "engine",
    "forest", "silver", "dinner", "letter", "summer", "island", "mirror", "basket", "cotton", "dragon", "harbor",
    "ladder", "meadow", "needle", "orange", "pencil", "rocket", "saddle", "ticket", "valley",
];

/// Text that has not been computed before.
fn prompt(words: usize) -> Result<String, Problem> {
    let mut seed = [0; 8];
    getrandom::fill(&mut seed).map_err(|e| std::io::Error::other(e.to_string()))?;
    let mut state = u64::from_le_bytes(seed);
    let mut text = String::new();
    for n in 0..words {
        // SplitMix64
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let _ = write!(text, "{}{}", if n == 0 { "" } else { " " }, WORDS[(z >> 59) as usize]);
    }
    Ok(text)
}

struct Measured {
    first: Instant,
    end: Instant,
    outcome: Outcome,
}

struct Bench<'a> {
    app: &'a App,
    model: ModelSpec,
    cancel: CancellationToken,
}

impl Bench<'_> {
    async fn run(&self, words: usize, output_tokens: u32) -> Result<Measured, Problem> {
        let mut request = GenerateRequest::new(Prompt::Text(prompt(words)?));
        request.sampling.temperature = Some(0.0);
        request.max_tokens = Some(output_tokens);
        request.ignore_end = true;
        let manager = &self.app.node.manager;
        let mut events =
            manager.generate(&self.model, request, self.cancel.child_token(), RunOptions::default()).await?;
        let mut first = None;
        while let Some(event) = events.next().await {
            match event? {
                EngineEvent::Started { .. } => {}
                EngineEvent::Finished(outcome) => {
                    let end = Instant::now();
                    return Ok(Measured { first: first.unwrap_or(end), end, outcome });
                }
                _ => drop(first.get_or_insert_with(Instant::now)),
            }
        }
        Err(EngineError::Runtime("the engine stopped in the middle of the answer".into()).into())
    }
}

fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut values: Vec<f64> = values.collect();
    values.sort_by(f64::total_cmp);
    match values.len() {
        0 => 0.0,
        n if n % 2 == 1 => values[n / 2],
        n => f64::midpoint(values[n / 2 - 1], values[n / 2]),
    }
}

pub(crate) async fn bench(
    State(app): State<Arc<App>>,
    Body(request): Body<BenchRequest>,
) -> Result<Json<BenchResult>, Problem> {
    let within = |name: &str, value: u32, most: u32| {
        if (1..=most).contains(&value) {
            Ok(())
        } else {
            Err(Problem::bad(format!("`{name}` must be between 1 and {most}")))
        }
    };
    within("prompt_tokens", request.prompt_tokens, 1 << 20)?;
    within("output_tokens", request.output_tokens, 1 << 16)?;
    within("repeats", request.repeats, 100)?;
    within("concurrency", request.concurrency, 1024)?;
    let name = app.node.local_name(&request.model).ok_or_else(|| Problem::unknown_model(&request.model))?;
    let installed = app.node.installed(&name);
    let model = installed.map_or_else(|| Ok(ModelSpec::external(name)), |model| ModelSpec::from_installed(&model))?;
    let engine = app.node.manager.engine_for(&model)?;
    if let Some(wanted) = request.engine.fixed().filter(|wanted| *wanted != engine) {
        let reason = format!("`{}` runs with the {engine} engine here, and not with {wanted}", model.id);
        return Err(Problem::bad(reason));
    }

    let _alone = app
        .bench
        .try_lock()
        .map_err(|_| Problem::new(axum::http::StatusCode::CONFLICT, "another benchmark is running"))?;
    let _busy = app.busy();
    let ready = app.node.manager.loaded().iter().any(|loaded| loaded.id == model.id && loaded.engine == engine);
    let load = app.node.manager.preload(&model, RunOptions::default()).await?;
    let load = if ready { std::time::Duration::ZERO } else { load };
    // Everything stops if the client leaves, because this function is then dropped.
    let cancel = CancellationToken::new();
    let _guard = cancel.clone().drop_guard();
    let bench = Bench { app: &app, model, cancel };

    // The first request also tells how many tokens a word has.
    let mut words = request.prompt_tokens as usize;
    let warm_up = bench.run(words, 8.min(request.output_tokens)).await?;
    let tokens = warm_up.outcome.usage.prompt_tokens.max(1);
    words = ((words as f64 * f64::from(request.prompt_tokens) / tokens as f64).round() as usize).max(1);

    let (mut samples, mut prompt_tokens, mut output_tokens) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..request.repeats {
        let runs = (0..request.concurrency).map(|_| bench.run(words, request.output_tokens));
        let runs = try_join_all(runs).await?;
        let timings = || runs.iter().map(|run| &run.outcome.timings);
        let written: u64 = runs.iter().map(|run| run.outcome.usage.completion_tokens).sum();
        // Requests that run together are measured from the first token of any to the last.
        let first = runs.iter().map(|run| run.first).min();
        let end = runs.iter().map(|run| run.end).max();
        let span = first.zip(end).map_or(0.0, |(first, end)| (end - first).as_secs_f64());
        samples.push(BenchSample {
            ttft_ms: median(timings().map(|t| t.ttft_ms)),
            prefill_tps: median(timings().map(|t| t.prefill_tps)),
            decode_tps: match request.concurrency {
                1 => runs[0].outcome.timings.decode_tps,
                _ if span > 0.0 => written as f64 / span,
                _ => 0.0,
            },
        });
        prompt_tokens.extend(runs.iter().map(|run| run.outcome.usage.prompt_tokens as f64));
        output_tokens.extend(runs.iter().map(|run| run.outcome.usage.completion_tokens as f64));
    }
    let loaded = app.node.manager.loaded().into_iter().find(|loaded| loaded.id == bench.model.id);
    Ok(Json(BenchResult {
        engine,
        prompt_tokens: median(prompt_tokens.into_iter()) as u32,
        output_tokens: median(output_tokens.into_iter()) as u32,
        concurrency: request.concurrency,
        load_ms: load.as_secs_f64() * 1e3,
        median_ttft_ms: median(samples.iter().map(|sample| sample.ttft_ms)),
        median_prefill_tps: median(samples.iter().map(|sample| sample.prefill_tps)),
        median_decode_tps: median(samples.iter().map(|sample| sample.decode_tps)),
        samples,
        peak_memory_bytes: loaded.map(|loaded| loaded.memory_bytes),
        model: bench.model.id,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_have_the_wanted_length_and_never_repeat() {
        let (a, b) = (prompt(100).unwrap(), prompt(100).unwrap());
        assert_eq!((a.split(' ').count(), b.split(' ').count()), (100, 100));
        assert_ne!(a[..60], b[..60]);
    }

    #[test]
    fn the_median_ignores_outliers() {
        assert_eq!(median([1.0, 100.0, 2.0].into_iter()), 2.0);
        assert_eq!(median([1.0, 2.0, 3.0, 100.0].into_iter()), 2.5);
        assert_eq!(median(std::iter::empty()), 0.0);
    }
}
