//! `/metrics` in the text format of Prometheus. Counters start at zero with the runner.

use crate::app::App;
use crate::error::Problem;
use axum::extract::State;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use runner_cluster::NodeHost;
use runner_protocol::manage::PeerHealth;
use std::fmt::Write;
use std::sync::Arc;

#[derive(Default)]
struct Text(String);

impl Text {
    fn family(&mut self, name: &str, kind: &str, help: &str) {
        let _ = write!(self.0, "# HELP pengby_runner_{name} {help}\n# TYPE pengby_runner_{name} {kind}\n");
    }

    fn value(&mut self, name: &str, labels: &[(&str, &str)], value: f64) {
        let _ = write!(self.0, "pengby_runner_{name}");
        for (n, (label, text)) in labels.iter().enumerate() {
            let text = text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
            let _ = write!(self.0, "{}{label}=\"{text}\"", if n == 0 { '{' } else { ',' });
        }
        let _ = writeln!(self.0, "{} {value}", if labels.is_empty() { "" } else { "}" });
    }

    fn one(&mut self, name: &str, kind: &str, help: &str, value: f64) {
        self.family(name, kind, help);
        self.value(name, &[], value);
    }
}

pub(crate) async fn metrics(State(app): State<Arc<App>>) -> Result<Response, Problem> {
    let activity = app.node.ledger.summary(app.started_at_ms, 0)?;
    let (active, waiting) = app.node.manager.load();
    let (cache, node, cluster) = (app.cache_stats(), app.node.snapshot(), app.cluster.state());
    let mut out = Text::default();

    out.family("info", "gauge", "The version of the runner.");
    out.value("info", &[("version", env!("CARGO_PKG_VERSION"))], 1.0);
    out.one("uptime_seconds", "gauge", "Seconds since the runner has started.", app.started.elapsed().as_secs_f64());
    out.one("requests_active", "gauge", "Requests that models work on.", f64::from(active));
    out.one("requests_waiting", "gauge", "Requests that wait for a model.", f64::from(waiting));

    out.family("requests_total", "counter", "Finished requests by result.");
    let ok = activity.requests - activity.errors - activity.cancelled;
    for (status, count) in [("ok", ok), ("error", activity.errors), ("cancelled", activity.cancelled)] {
        out.value("requests_total", &[("status", status)], count as f64);
    }
    out.family("tokens_total", "counter", "Tokens by model and kind. Cached ones are also prompt tokens.");
    for model in &activity.by_model {
        let kinds =
            [("prompt", model.prompt_tokens), ("cached", model.cached_tokens), ("completion", model.completion_tokens)];
        for (kind, count) in kinds {
            out.value("tokens_total", &[("model", &model.model_id), ("kind", kind)], count as f64);
        }
    }
    out.family("decode_tokens_per_second", "gauge", "Mean writing speed of each model since the start.");
    for model in &activity.by_model {
        if let Some(speed) = model.mean_decode_tps {
            out.value("decode_tokens_per_second", &[("model", &model.model_id)], speed);
        }
    }
    out.family("time_to_first_token_seconds", "gauge", "Mean time until each model began to answer.");
    for model in &activity.by_model {
        if let Some(time) = model.mean_ttft_ms {
            out.value("time_to_first_token_seconds", &[("model", &model.model_id)], time / 1e3);
        }
    }

    out.family("model_memory_bytes", "gauge", "Memory of each loaded model.");
    for model in app.node.manager.loaded() {
        let labels = [("model", model.id.as_str()), ("engine", model.engine.as_str())];
        out.value("model_memory_bytes", &labels, model.memory_bytes as f64);
    }
    out.one("memory_free_bytes", "gauge", "Free memory for models.", node.free_memory_bytes as f64);
    out.one("memory_total_bytes", "gauge", "All memory for models.", node.total_memory_bytes as f64);

    out.one("cache_hits_total", "counter", "Prompts that began with a cached one.", cache.hits as f64);
    out.one("cache_misses_total", "counter", "Prompts that nothing was cached for.", cache.misses as f64);
    let saved = cache.total_saved_prompt_tokens as f64;
    out.one("cache_saved_tokens_total", "counter", "Prompt tokens that were not computed again.", saved);
    out.family("cache_bytes", "gauge", "Size of the prompt cache by place.");
    out.value("cache_bytes", &[("place", "ram")], cache.ram_used_bytes as f64);
    out.value("cache_bytes", &[("place", "ssd")], cache.ssd_used_bytes as f64);

    out.family("cluster_peer_up", "gauge", "Whether each paired computer answers.");
    for peer in &cluster.peers {
        let up = f64::from(u8::from(peer.health != PeerHealth::Offline));
        out.value("cluster_peer_up", &[("peer", &peer.name), ("node", &peer.node_id)], up);
    }
    Ok(([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], out.0).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_cannot_break_the_format() {
        let mut out = Text::default();
        out.value("x", &[("model", "a\"b\\c\nd"), ("k", "v")], 1.5);
        out.value("y", &[], 2.0);
        assert_eq!(out.0, "pengby_runner_x{model=\"a\\\"b\\\\c\\nd\",k=\"v\"} 1.5\npengby_runner_y 2\n");
    }
}
