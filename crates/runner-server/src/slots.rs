//! `/props` and `/slots`: what programs that watch over a llama.cpp server ask it for.

use crate::app::App;
use axum::Json;
use axum::extract::State;
use runner_protocol::manage::LoadedModel;
use serde_json::{Value, json};
use std::sync::Arc;

/// How many slots each loaded model has, and how many of them are in use. Before a model is
/// loaded, these are the slots that the next one gets.
fn occupied(app: &App, loaded: &[LoadedModel]) -> Vec<(u32, u32)> {
    if loaded.is_empty() {
        let native = app.pull_options(None).prefer_mlx;
        return vec![(if native { app.config.mlx.slots } else { app.config.ggml.slots }, 0)];
    }
    // More requests than slots only means that some of them wait.
    loaded.iter().map(|model| (model.slots, model.active_requests.min(model.slots))).collect()
}

/// The context is that of the model which was used last. Without one it is only known if it was
/// set for all of them. A zero would tell that there is no room for any chat.
pub(crate) async fn props(State(app): State<Arc<App>>) -> Json<Value> {
    let loaded = app.node.manager.loaded();
    let latest = loaded.iter().max_by_key(|model| model.last_used_ms).map(|model| model.context_length);
    let context = latest.or(app.config.ggml.context_length);
    let slots: u32 = occupied(&app, &loaded).into_iter().map(|(slots, _)| slots).sum();
    Json(json!({"default_generation_settings": {"n_ctx": context}, "total_slots": slots}))
}

pub(crate) async fn slots(State(app): State<Arc<App>>) -> Json<Value> {
    let models = occupied(&app, &app.node.manager.loaded());
    let working = models.into_iter().flat_map(|(slots, used)| (0..slots).map(move |slot| slot < used));
    Json(working.enumerate().map(|(id, working)| json!({"id": id, "is_processing": working})).collect())
}
