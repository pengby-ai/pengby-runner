//! `/api/v1/*`: everything that the dashboard and the command line need.

use crate::app::App;
use crate::error::{Body, Problem};
use crate::node::now_ms;
use crate::settings::Overrides;
use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use runner_cluster::NodeHost;
use runner_cluster::cloud::JoinRequest;
use runner_engine::ModelSpec;
use runner_protocol::manage::*;
use runner_store::hub::CatalogOrigin;
use runner_store::import::{ImportOptions, import};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

type Shared = State<Arc<App>>;
type Answer<T> = Result<Json<T>, Problem>;

const HOUR_MS: i64 = 3_600_000;

pub(crate) async fn status(State(app): Shared) -> Json<Status> {
    let (active_requests, queued_requests) = app.node.manager.load();
    Json(Status {
        version: env!("CARGO_PKG_VERSION").into(),
        started_at_ms: app.started_at_ms,
        uptime_seconds: app.started.elapsed().as_secs(),
        listen: app.address.to_string(),
        home: app.config.home.display().to_string(),
        engine_choice: app.node.manager.choice(),
        engines: engine_list(&app).await,
        loaded_models: app.node.manager.loaded(),
        active_requests,
        queued_requests,
        cache: app.cache_stats(),
    })
}

/// The first call starts the engines' libraries, which takes a moment.
async fn engine_list(app: &Arc<App>) -> Vec<EngineStatus> {
    let app = app.clone();
    tokio::task::spawn_blocking(move || app.node.manager.engines()).await.unwrap_or_default()
}

pub(crate) async fn hardware(State(app): Shared) -> Json<HardwareProfile> {
    Json(app.node.hardware.profile())
}

/// The memory that paired computers offer for a model in a format. Only Macs can share MLX models.
fn cluster_memory(app: &App) -> impl Fn(ModelFormat) -> u64 {
    let (any, mlx) = (app.cluster.free_bytes(), app.cluster.free_mlx_bytes());
    move |format| if format == ModelFormat::Mlx { mlx } else { any }
}

pub(crate) async fn catalog(State(app): Shared) -> Json<CatalogResponse> {
    let (origin, models) = app.puller.hub().catalog().await;
    let installed = app.node.library.list().unwrap_or_default();
    let options = app.pull_options(None);
    let cluster_free = cluster_memory(&app);
    let entry = |model: CatalogModel| {
        let variant = runner_store::catalog::choose_variant(&model, None, options.prefer_mlx)?;
        let choice = VariantChoice {
            format: variant.format,
            quantization: variant.quantization.clone(),
            total_bytes: variant.total_bytes,
        };
        let context = Some(model.context_length);
        Some(CatalogEntry {
            fit: app.node.hardware.fit(
                choice.format,
                choice.total_bytes,
                context,
                model.is_moe,
                cluster_free(choice.format),
            ),
            installed: installed.iter().any(|known| known.id.eq_ignore_ascii_case(&model.id)),
            choice,
            model,
        })
    };
    Json(CatalogResponse {
        from_hub: origin == CatalogOrigin::Hub,
        models: models.into_iter().filter_map(entry).collect(),
    })
}

pub(crate) async fn models(State(app): Shared) -> Answer<ModelsResponse> {
    let loaded = app.node.manager.loaded();
    let placements = app.cluster.placements();
    let cluster_free = cluster_memory(&app);
    let entry = |model: InstalledModel| {
        let engine = ModelSpec::from_installed(&model).and_then(|spec| app.node.manager.engine_for(&spec));
        let (engine, problem) = match engine {
            Ok(engine) => (Some(engine), None),
            Err(error) => (None, Some(error.to_string())),
        };
        ModelEntry {
            engine,
            problem,
            fit: app.node.hardware.fit(
                model.format,
                model.total_bytes,
                model.context_length,
                false,
                cluster_free(model.format),
            ),
            loaded: loaded.iter().find(|loaded| loaded.id == model.id && reads(loaded.engine, model.format)).cloned(),
            placement: placements.get(&model.id.to_ascii_lowercase()).copied().unwrap_or_default(),
            model,
        }
    };
    let models: Vec<_> = app.node.library.list()?.into_iter().map(entry).collect();
    let mut remote: Vec<RemoteModel> = Vec::new();
    for (model, peer) in app.cluster.remote_models() {
        if models.iter().any(|known| known.model.id.eq_ignore_ascii_case(&model.id)) {
            continue;
        }
        match remote.iter_mut().find(|known| known.id.eq_ignore_ascii_case(&model.id)) {
            Some(known) => known.peers.push(peer),
            None => remote.push(RemoteModel { id: model.id, peers: vec![peer] }),
        }
    }
    let worker = app.config.worker.kind.to_string();
    for id in app.node.worker_models().into_iter().filter(|id| !models.iter().any(|known| known.model.id == *id)) {
        remote.push(RemoteModel { id, peers: vec![worker.clone()] });
    }
    Ok(Json(ModelsResponse { models, remote }))
}

pub(crate) async fn pull(State(app): Shared, Body(request): Body<PullModel>) -> Result<Response, Problem> {
    let handle = app.puller.start(&request.model, app.pull_options(request.format)).await?;
    let progress = handle.progress.borrow().clone();
    Ok((StatusCode::ACCEPTED, Json(progress)).into_response())
}

#[derive(Deserialize)]
pub(crate) struct WhichFormat {
    format: Option<ModelFormat>,
}

pub(crate) async fn delete_model(
    State(app): Shared,
    Path(id): Path<String>,
    Query(which): Query<WhichFormat>,
) -> Answer<Value> {
    let id = app.node.installed(&id).map(|model| model.id).ok_or_else(|| Problem::unknown_model(&id))?;
    // Nothing may read the files while they are deleted.
    app.node.manager.unload(&id).await;
    let library = app.node.library.clone();
    let name = id.clone();
    let removed = tokio::task::spawn_blocking(move || {
        let mut removed = 0;
        while library.remove(&name, which.format)? {
            removed += 1;
        }
        Ok::<_, Problem>(removed)
    });
    let removed = removed.await.map_err(|e| Problem::from(std::io::Error::other(e)))??;
    if removed == 0 {
        return Err(Problem::new(StatusCode::NOT_FOUND, format!("`{id}` is not installed in that format")));
    }
    Ok(Json(json!({"deleted": id, "copies": removed})))
}

pub(crate) async fn unload(State(app): Shared, Path(id): Path<String>) -> Answer<Value> {
    let name = app.node.local_name(&id).unwrap_or(id);
    Ok(Json(json!({"unloaded": app.node.manager.unload(&name).await})))
}

pub(crate) async fn import_model(State(app): Shared, Body(request): Body<ImportModel>) -> Answer<InstalledModel> {
    let library = app.node.library.clone();
    // Copying can take a while if the files are on another volume.
    let work = tokio::task::spawn_blocking(move || {
        let options = ImportOptions { id: request.id, link: request.link, mmproj: request.mmproj.map(PathBuf::from) };
        import(&library, &PathBuf::from(request.path), &options)
    });
    Ok(Json(work.await.map_err(|e| Problem::from(std::io::Error::other(e)))??))
}

pub(crate) async fn downloads(State(app): Shared) -> Json<Vec<DownloadProgress>> {
    Json(app.puller.list())
}

pub(crate) async fn cancel_download(State(app): Shared, Path(id): Path<String>) -> Answer<Value> {
    if app.puller.cancel(&id) || app.cluster.cancel_transfer(&id) {
        return Ok(Json(json!({"cancelled": id})));
    }
    Err(Problem::new(StatusCode::NOT_FOUND, format!("there is no download `{id}`")))
}

pub(crate) async fn engines(State(app): Shared) -> Json<Value> {
    Json(json!({"choice": app.node.manager.choice(), "engines": engine_list(&app).await}))
}

#[derive(Deserialize)]
pub(crate) struct ChooseEngine {
    engine: EngineChoice,
}

pub(crate) async fn choose_engine(State(app): Shared, Body(request): Body<ChooseEngine>) -> Answer<Value> {
    if let Some(kind) = request.engine.fixed() {
        let found = engine_list(&app).await.into_iter().find(|engine| engine.kind == kind);
        if let Some(engine) = found.filter(|engine| !engine.available) {
            return Err(Problem::bad(format!("the {kind} engine does not work here: {}", engine.detail)));
        }
    }
    app.change_settings(Overrides { engine: Some(request.engine), ..Default::default() }).await?;
    Ok(engines(State(app)).await)
}

// ---------------------------------------------------------------- activity and cache

#[derive(Deserialize)]
pub(crate) struct ActivityQuery {
    range: Option<String>,
    recent: Option<u32>,
}

pub(crate) async fn activity(State(app): Shared, Query(query): Query<ActivityQuery>) -> Answer<ActivitySummary> {
    let (hours, parts) = match query.range.as_deref() {
        None | Some("24h") => (24, 24),
        Some("7d") => (7 * 24, 28),
        Some("30d") => (30 * 24, 30),
        Some(other) => return Err(Problem::bad(format!("unknown range `{other}`; use 24h, 7d or 30d"))),
    };
    let now = now_ms();
    let since = now - hours * HOUR_MS;
    let mut summary = app.node.ledger.summary(since, query.recent.unwrap_or(50).min(1000))?;
    summary.timeline = app.node.ledger.timeline(since, now, parts)?;
    Ok(Json(summary))
}

pub(crate) async fn clear_activity(State(app): Shared) -> Answer<Value> {
    Ok(Json(json!({"deleted": app.node.ledger.clear()?})))
}

pub(crate) async fn cache(State(app): Shared) -> Json<CacheStats> {
    Json(app.cache_stats())
}

pub(crate) async fn clear_cache(State(app): Shared) -> Json<CacheStats> {
    if let Some(cache) = app.cache.clone() {
        let _ = tokio::task::spawn_blocking(move || cache.clear()).await;
    }
    cache(State(app)).await
}

// ---------------------------------------------------------------- settings

pub(crate) async fn settings(State(app): Shared) -> Json<Settings> {
    Json(app.settings())
}

pub(crate) async fn change_settings(State(app): Shared, Body(change): Body<Overrides>) -> Answer<Settings> {
    Ok(Json(app.change_settings(change).await?))
}

pub(crate) async fn token(State(app): Shared) -> Json<Value> {
    Json(json!({"token": app.auth.token(), "base_url": format!("http://{}", app.local_address())}))
}

pub(crate) async fn ticket(State(app): Shared) -> Answer<Value> {
    let ticket = app.auth.ticket()?;
    Ok(Json(json!({"url": format!("http://{}/ui/session?ticket={ticket}", app.local_address())})))
}

pub(crate) async fn shut_down(State(app): Shared) -> Json<Value> {
    tokio::spawn(async move {
        // The answer has to leave first.
        tokio::time::sleep(Duration::from_millis(100)).await;
        app.stop.cancel();
    });
    Json(json!({"stopping": true}))
}

// ---------------------------------------------------------------- cluster

pub(crate) async fn cluster_state(State(app): Shared) -> Json<ClusterState> {
    Json(app.cluster.state())
}

pub(crate) async fn cluster_enable(State(app): Shared) -> Answer<ClusterState> {
    app.cluster.enable().await?;
    Ok(cluster_state(State(app)).await)
}

pub(crate) async fn cluster_disable(State(app): Shared) -> Answer<ClusterState> {
    app.cluster.disable().await?;
    Ok(cluster_state(State(app)).await)
}

pub(crate) async fn cluster_discover(State(app): Shared) -> Json<Vec<DiscoveredNode>> {
    Json(app.cluster.state().discovered)
}

pub(crate) async fn cluster_pair(State(app): Shared, Body(request): Body<PairPeer>) -> Answer<ClusterState> {
    match (request.target, request.pin) {
        _ if request.close => app.cluster.close_pairing(),
        (Some(target), Some(pin)) => {
            app.cluster.pair(target.trim(), &pin).await?;
        }
        (None, None) => {
            app.cluster.open_pairing()?;
        }
        _ => return Err(Problem::bad("pairing with another computer needs both its address and its PIN")),
    }
    Ok(cluster_state(State(app)).await)
}

pub(crate) async fn cluster_unpair(State(app): Shared, Body(request): Body<PeerName>) -> Answer<ClusterState> {
    app.cluster.unpair(&request.peer).await?;
    Ok(cluster_state(State(app)).await)
}

pub(crate) async fn cluster_placement(State(app): Shared, Body(request): Body<PlaceModel>) -> Answer<ClusterState> {
    let model = app.resolve(&request.model)?;
    app.cluster.set_placement(&model, request.placement)?;
    Ok(cluster_state(State(app)).await)
}

pub(crate) async fn cluster_send(State(app): Shared, Body(request): Body<SendModel>) -> Result<Response, Problem> {
    let model = app.node.local_name(&request.model).ok_or_else(|| Problem::unknown_model(&request.model))?;
    Ok((StatusCode::ACCEPTED, Json(app.cluster.send(&model, &request.peer)?)).into_response())
}

// ---------------------------------------------------------------- cloud

pub(crate) async fn cloud_status(State(app): Shared) -> Answer<CloudEndpointStatus> {
    Ok(Json(app.cloud()?.status()))
}

pub(crate) async fn cloud_join(State(app): Shared, Body(request): Body<JoinRequest>) -> Answer<CloudEndpointStatus> {
    app.cloud()?.join(request)?;
    cloud_status(State(app)).await
}

pub(crate) async fn cloud_leave(State(app): Shared) -> Answer<CloudEndpointStatus> {
    app.cloud()?.leave()?;
    cloud_status(State(app)).await
}

pub(crate) async fn cloud_pause(State(app): Shared) -> Answer<CloudEndpointStatus> {
    app.cloud()?.set_paused(true)?;
    cloud_status(State(app)).await
}

pub(crate) async fn cloud_resume(State(app): Shared) -> Answer<CloudEndpointStatus> {
    app.cloud()?.set_paused(false)?;
    cloud_status(State(app)).await
}

/// Whether an engine that has loaded a model can have read it from files of this format. Two
/// copies of a model share their name, and only one of them is in memory.
fn reads(engine: EngineKind, format: ModelFormat) -> bool {
    match engine {
        EngineKind::Mlx => format == ModelFormat::Mlx,
        EngineKind::Ggml => format == ModelFormat::Gguf,
        // Its workers read one format, and its own engine the other.
        EngineKind::Rack => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_copy_that_an_engine_can_read_counts_as_loaded() {
        assert!(reads(EngineKind::Mlx, ModelFormat::Mlx) && !reads(EngineKind::Mlx, ModelFormat::Gguf));
        assert!(reads(EngineKind::Ggml, ModelFormat::Gguf) && !reads(EngineKind::Ggml, ModelFormat::Mlx));
    }
}
