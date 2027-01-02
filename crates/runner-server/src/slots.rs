//! `/props` and `/slots`: what programs that watch over a llama.cpp server ask it for.

use crate::app::App;
use axum::Json;
use axum::extract::State;
use runner_protocol::manage::{LoadedModel, ModelFormat};
use serde_json::{Value, json};
use std::sync::Arc;

/// The slots of a model.
struct Slots {
    count: u32,
    used: u32,
    /// Tokens for each, if that is known.
    context: Option<u32>,
}

/// The slots of each loaded model. Before a model is loaded, these are the slots that the next one
/// gets.
fn occupied(app: &App, loaded: &[LoadedModel]) -> Vec<Slots> {
    if loaded.is_empty() {
        let native = app.pull_options(None).prefer_mlx;
        let count = if native { app.config.mlx.slots } else { app.config.ggml.slots };
        return vec![Slots { count, used: 0, context: app.config.ggml.context_length }];
    }
    let of = |model: &LoadedModel| Slots {
        count: model.slots,
        // More requests than slots only means that some of them wait.
        used: model.active_requests.min(model.slots),
        context: Some(model.context_length),
    };
    loaded.iter().map(of).collect()
}

/// The context is that of the model which was used last. Without one it is only known if it was
/// set for all of them. A zero would tell that there is no room for any chat. Whether images are
/// of use also depends on that model, or else on those that are installed.
pub(crate) async fn props(State(app): State<Arc<App>>) -> Json<Value> {
    let loaded = app.node.manager.loaded();
    let latest = loaded.iter().max_by_key(|model| model.last_used_ms);
    let context = latest.map(|model| model.context_length).or(app.config.ggml.context_length);
    let vision = latest.map_or_else(|| can_see(&app), |model| model.vision);
    let slots: u32 = occupied(&app, &loaded).iter().map(|slots| slots.count).sum();
    Json(json!({
        "default_generation_settings": {"n_ctx": context},
        "total_slots": slots,
        "modalities": {"vision": vision},
    }))
}

/// Whether there is a model for images. The engine for the MLX format does not take any.
fn can_see(app: &App) -> bool {
    let installed = app.node.library.list().unwrap_or_default();
    installed.iter().any(|model| model.capabilities.vision && model.format == ModelFormat::Gguf)
}

pub(crate) async fn slots(State(app): State<Arc<App>>) -> Json<Value> {
    let models = occupied(&app, &app.node.manager.loaded());
    let each = models.iter().flat_map(|slots| (0..slots.count).map(move |slot| (slots.context, slot < slots.used)));
    let entry = |(id, (context, working))| json!({"id": id, "n_ctx": context, "is_processing": working});
    Json(each.enumerate().map(entry).collect())
}
