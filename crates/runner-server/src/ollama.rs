//! The `/api/*` routes that programs for Ollama call.

use crate::answer::{Full, collect, describe, line, respond, stream};
use crate::app::{App, Started};
use crate::error::{Body, Dialect, Problem};
use crate::node::now_ms;
use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use runner_cluster::NodeHost;
use runner_engine::{EngineEvent, GenerateRequest, KeepLoaded, ModelSpec, Outcome, Prompt, RunOptions};
use runner_protocol::manage::{DownloadState, InstalledModel, ModelFormat};
use runner_protocol::ollama::{self, *};
use runner_protocol::openai::{self, ChatCompletionRequest, FinishReason, MessageContent, ResponseFormat, Role};
use runner_store::StoreError;
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::time::Duration;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

const NDJSON: &str = "application/x-ndjson";

fn timestamp(ms: i64) -> String {
    let time = OffsetDateTime::from_unix_timestamp_nanos(i128::from(ms) * 1_000_000);
    time.ok().and_then(|time| time.format(&Rfc3339).ok()).unwrap_or_default()
}

fn refuse(problem: Problem) -> Response {
    problem.respond(Dialect::Ollama)
}

fn format_name(format: ModelFormat) -> String {
    match format {
        ModelFormat::Gguf => "gguf".into(),
        ModelFormat::Mlx => "mlx".into(),
    }
}

fn details(model: &InstalledModel) -> ModelDetails {
    ModelDetails {
        parent_model: String::new(),
        format: format_name(model.format),
        family: model.architecture.clone(),
        families: vec![model.architecture.clone()],
        parameter_size: String::new(),
        quantization_level: model.quantization.clone(),
    }
}

/// Identifies the weights, as far as that is known without reading them.
fn digest(model: &InstalledModel) -> String {
    let largest = model.files.iter().max_by_key(|file| file.size);
    largest.and_then(|file| file.sha256.clone()).unwrap_or_default()
}

pub(crate) async fn version() -> Json<Value> {
    Json(json!({"version": env!("CARGO_PKG_VERSION")}))
}

pub(crate) async fn tags(State(app): State<Arc<App>>) -> Response {
    let entry = |model: InstalledModel| TagEntry {
        modified_at: timestamp(model.installed_at_ms),
        size: model.total_bytes,
        digest: digest(&model),
        details: details(&model),
        name: model.id.clone(),
        model: model.id,
    };
    let mut models: Vec<TagEntry> = match app.node.library.list() {
        Ok(models) => models.into_iter().map(entry).collect(),
        Err(error) => return refuse(error.into()),
    };
    // Of models elsewhere only the name and at times the size and format are known.
    let elsewhere = |id: String, size: u64, format: Option<ModelFormat>| TagEntry {
        modified_at: timestamp(app.started_at_ms),
        size,
        digest: String::new(),
        details: ModelDetails { format: format.map(format_name).unwrap_or_default(), ..Default::default() },
        name: id.clone(),
        model: id,
    };
    let worker = app.node.worker_models().into_iter().map(|id| elsewhere(id, 0, None));
    let peers = app.cluster.remote_models().into_iter();
    for model in worker.chain(peers.map(|(model, _)| elsewhere(model.id, model.total_bytes, model.format))) {
        if !models.iter().any(|known| known.name.eq_ignore_ascii_case(&model.name)) {
            models.push(model);
        }
    }
    Json(TagsResponse { models }).into_response()
}

fn installed(app: &App, model: &str) -> Result<InstalledModel, Problem> {
    let name = app.node.local_name(model);
    name.and_then(|name| app.node.installed(&name)).ok_or_else(|| Problem::unknown_model(model))
}

fn described_elsewhere(app: &App, name: &str) -> ShowResponse {
    let peers = app.cluster.remote_models();
    let known = peers.into_iter().map(|(model, _)| model).find(|model| model.id.eq_ignore_ascii_case(name));
    let embeds = known.as_ref().is_some_and(|model| model.embeddings);
    let format = known.and_then(|model| model.format).map(format_name).unwrap_or_default();
    ShowResponse {
        details: ModelDetails { format, ..Default::default() },
        capabilities: vec![if embeds { "embedding" } else { "completion" }.into()],
        ..Default::default()
    }
}

pub(crate) async fn show(State(app): State<Arc<App>>, Body(request): Body<ShowRequest>) -> Response {
    let model = match installed(&app, &request.model) {
        Ok(model) => model,
        // A worker or a paired computer has it. Clients ask about every model that is listed.
        Err(_) => {
            return match app.resolve(&request.model) {
                Ok(name) => Json(described_elsewhere(&app, &name)).into_response(),
                Err(problem) => refuse(problem),
            };
        }
    };
    let mut capabilities = vec![if model.capabilities.embeddings { "embedding" } else { "completion" }];
    let known = [
        (model.capabilities.tools, "tools"),
        (model.capabilities.reasoning, "thinking"),
        (model.capabilities.vision, "vision"),
    ];
    capabilities.extend(known.into_iter().filter(|(has, _)| *has).map(|(_, name)| name));
    let mut info = Map::new();
    info.insert("general.architecture".into(), json!(model.architecture));
    if let Some(length) = model.context_length {
        info.insert(format!("{}.context_length", model.architecture), json!(length));
    }
    let license = app.puller.hub().catalog().await.1.into_iter().find(|known| known.id == model.id);
    Json(ShowResponse {
        details: details(&model),
        license: license.map(|known| known.license).unwrap_or_default(),
        model_info: info,
        capabilities: capabilities.into_iter().map(str::to_owned).collect(),
        ..Default::default()
    })
    .into_response()
}

pub(crate) async fn ps(State(app): State<Arc<App>>) -> Json<PsResponse> {
    // What stays loaded has a date that never comes.
    const NEVER_MS: i64 = 7_258_118_400_000;
    let entry = |loaded: runner_protocol::manage::LoadedModel| {
        let model = app.node.installed(&loaded.id);
        PsEntry {
            size: loaded.memory_bytes,
            size_vram: loaded.memory_bytes,
            digest: model.as_ref().map(digest).unwrap_or_default(),
            details: model.as_ref().map(details).unwrap_or_default(),
            expires_at: timestamp(loaded.expires_at_ms.unwrap_or(NEVER_MS)),
            context_length: loaded.context_length,
            name: loaded.id.clone(),
            model: loaded.id,
        }
    };
    Json(PsResponse { models: app.node.manager.loaded().into_iter().map(entry).collect() })
}

pub(crate) async fn pull(State(app): State<Arc<App>>, Body(request): Body<PullRequest>) -> Response {
    let name = request.model.strip_suffix(":latest").unwrap_or(&request.model);
    let success = || PullStatus { status: "success".into(), ..Default::default() };
    let handle = match app.puller.start(name, app.pull_options(None)).await {
        Ok(handle) => handle,
        Err(StoreError::AlreadyInstalled(_)) if request.stream => return (ndjson(), line(&success())).into_response(),
        Err(StoreError::AlreadyInstalled(_)) => return Json(success()).into_response(),
        Err(error) => return refuse(error.into()),
    };
    let id = handle.id.clone();
    let status = move |progress: &runner_protocol::manage::DownloadProgress| {
        let mut out = PullStatus {
            status: format!("pulling {id}"),
            total: Some(progress.total_bytes),
            completed: Some(progress.downloaded_bytes),
            ..Default::default()
        };
        match progress.state {
            DownloadState::Verifying => out.status = "verifying sha256 digest".into(),
            DownloadState::Failed => {
                out.error = Some(progress.error.clone().unwrap_or_else(|| "the download failed".into()))
            }
            DownloadState::Cancelled => out.error = Some("the download was cancelled".into()),
            _ => {}
        }
        out
    };
    if !request.stream {
        return match handle.task.await {
            Ok(Ok(_)) => Json(success()).into_response(),
            Ok(Err(error)) => refuse(error.into()),
            Err(error) => refuse(Problem::new(axum::http::StatusCode::INTERNAL_SERVER_ERROR, error.to_string())),
        };
    }
    // The download goes on if the client leaves, as it does when it was started in the dashboard.
    let updates = futures_util::stream::unfold(Some(handle), move |handle| {
        let status = status.clone();
        async move {
            let mut handle = handle?;
            tokio::time::sleep(Duration::from_millis(200)).await;
            let progress = handle.progress.borrow_and_update().clone();
            if !progress.state.is_final() {
                return Some((line(&status(&progress)), Some(handle)));
            }
            let end = match handle.task.await {
                Ok(Ok(_)) => success(),
                Ok(Err(error)) => PullStatus { error: Some(error.to_string()), ..Default::default() },
                Err(_) => status(&progress),
            };
            Some((line(&end), None))
        }
    });
    respond(HeaderMap::new(), NDJSON, None, Box::pin(updates))
}

fn ndjson() -> [(axum::http::HeaderName, &'static str); 1] {
    [(axum::http::header::CONTENT_TYPE, NDJSON)]
}

/// The settings that both kinds of requests have.
struct Shared {
    format: Option<Value>,
    options: Option<Options>,
    think: Option<Think>,
    keep_alive: Option<KeepAlive>,
}

impl Shared {
    fn keep(&self) -> Result<KeepLoaded, Problem> {
        let Some(keep) = &self.keep_alive else { return Ok(KeepLoaded::Unchanged) };
        Ok(match keep.seconds().map_err(Problem::bad)? {
            Some(seconds) => KeepLoaded::For(Duration::from_secs(seconds)),
            None => KeepLoaded::Forever,
        })
    }

    fn apply(&self, request: &mut ChatCompletionRequest) -> Result<(), Problem> {
        request.response_format = match &self.format {
            None => None,
            Some(Value::String(name)) if name.is_empty() => None,
            Some(Value::String(name)) if name == "json" => Some(ResponseFormat::JsonObject),
            Some(schema @ Value::Object(_)) => Some(ResponseFormat::JsonSchema {
                json_schema: openai::JsonSchemaFormat {
                    name: "answer".into(),
                    description: None,
                    schema: Some(schema.clone()),
                    strict: None,
                },
            }),
            Some(_) => return Err(Problem::bad("`format` must be `json` or a JSON schema")),
        };
        match &self.think {
            None => {}
            Some(Think::Enabled(enabled)) => {
                request.chat_template_kwargs.get_or_insert_default().insert("enable_thinking".into(), json!(enabled));
            }
            Some(Think::Level(level)) => request.reasoning_effort = Some(level.clone()),
        }
        let Some(options) = self.options.clone() else { return Ok(()) };
        // A negative number means as much as there is room for.
        request.max_tokens = options.num_predict.and_then(|tokens| u32::try_from(tokens).ok());
        request.temperature = options.temperature;
        request.top_k = options.top_k;
        request.top_p = options.top_p;
        request.min_p = options.min_p;
        request.repetition_penalty = options.repeat_penalty;
        request.presence_penalty = options.presence_penalty;
        request.frequency_penalty = options.frequency_penalty;
        request.seed = options.seed;
        request.stop = options.stop;
        Ok(())
    }
}

/// Images come as plain base64. The first bytes tell what they are.
fn with_images(text: String, images: Option<Vec<String>>) -> MessageContent {
    let Some(images) = images.filter(|images| !images.is_empty()) else { return MessageContent::Text(text) };
    let mut parts = vec![openai::ContentPart::Text { text }];
    parts.extend(images.into_iter().map(|data| {
        let kind = if data.starts_with("iVBOR") { "png" } else { "jpeg" };
        let url = format!("data:image/{kind};base64,{data}");
        openai::ContentPart::ImageUrl { image_url: openai::ImageUrl { url, detail: None } }
    }));
    MessageContent::Parts(parts)
}

fn to_openai(messages: Vec<ollama::ChatMessage>) -> Result<Vec<openai::ChatMessage>, Problem> {
    let mut out: Vec<openai::ChatMessage> = Vec::new();
    let mut calls = 0;
    // Results do not say which call they answer, only in which order they come.
    let mut open: std::collections::VecDeque<String> = Default::default();
    for message in messages {
        let role = match message.role.as_str() {
            "system" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            other => return Err(Problem::bad(format!("unknown role `{other}`"))),
        };
        let tool_calls: Vec<openai::ToolCall> = message
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .map(|call| {
                calls += 1;
                let id = format!("call_{calls}");
                open.push_back(id.clone());
                let arguments = call.function.arguments.to_string();
                let function = openai::FunctionCall { name: call.function.name, arguments };
                openai::ToolCall { id, kind: "function".into(), function }
            })
            .collect();
        out.push(openai::ChatMessage {
            content: Some(with_images(message.content, message.images)),
            name: message.tool_name,
            reasoning_content: message.thinking,
            tool_call_id: if role == Role::Tool { open.pop_front() } else { None },
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            ..openai::ChatMessage::new(role, "")
        });
    }
    Ok(out)
}

/// Loads or unloads a model. That is what a request without content is for.
async fn only_load(app: &App, model: &str, keep: KeepLoaded) -> Result<(String, &'static str), Problem> {
    let installed = installed(app, model)?;
    if keep == KeepLoaded::For(Duration::ZERO) {
        app.node.manager.unload(&installed.id).await;
        return Ok((installed.id, "unload"));
    }
    let spec = ModelSpec::from_installed(&installed)?;
    app.node.manager.preload(&spec, RunOptions { keep, place: None }).await?;
    Ok((installed.id, "load"))
}

fn done_reason(reason: FinishReason) -> Option<String> {
    Some(if reason == FinishReason::Length { "length" } else { "stop" }.into())
}

fn statistics(outcome: &Outcome, load_ms: f64) -> RunStats {
    let nanoseconds = |seconds: f64| Some((seconds * 1e9) as u64);
    let (usage, timings) = (&outcome.usage, &outcome.timings);
    let cached = usage.prompt_tokens_details.map_or(0, |details| details.cached_tokens);
    let time = |tokens: u64, speed: f64| nanoseconds(if speed > 0.0 { tokens as f64 / speed } else { 0.0 });
    RunStats {
        total_duration: nanoseconds((timings.total_ms + load_ms) / 1e3),
        load_duration: nanoseconds(load_ms / 1e3),
        prompt_eval_count: Some(usage.prompt_tokens),
        prompt_eval_duration: time(usage.prompt_tokens.saturating_sub(cached), timings.prefill_tps),
        eval_count: Some(usage.completion_tokens),
        eval_duration: time(usage.completion_tokens, timings.decode_tps),
    }
}

/// The differences between the answers of the two routes.
trait Shape: Send + Unpin + 'static {
    fn part(&self, text: String, thinking: Option<String>, calls: Vec<ToolCall>) -> Value;
    fn last(&self, text: Full, stats: RunStats) -> Value;
}

struct ChatShape(String);
struct TextShape(String);

fn call_of(call: &runner_engine::output::ToolInvocation) -> ToolCall {
    ToolCall {
        function: ToolCallFunction { name: call.name.clone(), arguments: Value::Object(call.arguments.clone()) },
    }
}

fn value(data: impl serde::Serialize) -> Value {
    serde_json::to_value(data).expect("answers are plain data")
}

impl Shape for ChatShape {
    fn part(&self, content: String, thinking: Option<String>, calls: Vec<ToolCall>) -> Value {
        let tool_calls = (!calls.is_empty()).then_some(calls);
        value(ChatResponse {
            model: self.0.clone(),
            created_at: timestamp(now_ms()),
            message: ollama::ChatMessage {
                role: "assistant".into(),
                content,
                thinking,
                tool_calls,
                ..Default::default()
            },
            done: false,
            done_reason: None,
            stats: RunStats::default(),
        })
    }

    fn last(&self, full: Full, stats: RunStats) -> Value {
        let thinking = (!full.reasoning.is_empty()).then_some(full.reasoning);
        let mut out = self.part(full.text, thinking, full.calls.iter().map(call_of).collect());
        finish(&mut out, done_reason(full.outcome.reason), stats);
        out
    }
}

impl Shape for TextShape {
    fn part(&self, response: String, thinking: Option<String>, _: Vec<ToolCall>) -> Value {
        value(GenerateResponse {
            model: self.0.clone(),
            created_at: timestamp(now_ms()),
            response,
            thinking,
            done: false,
            done_reason: None,
            stats: RunStats::default(),
        })
    }

    fn last(&self, full: Full, stats: RunStats) -> Value {
        let thinking = (!full.reasoning.is_empty()).then_some(full.reasoning);
        let mut out = self.part(full.text, thinking, Vec::new());
        finish(&mut out, done_reason(full.outcome.reason), stats);
        out
    }
}

fn finish(out: &mut Value, reason: Option<String>, stats: RunStats) {
    if let (Some(out), Value::Object(stats)) = (out.as_object_mut(), value(stats)) {
        out.insert("done".into(), json!(true));
        out.insert("done_reason".into(), json!(reason));
        out.extend(stats);
    }
}

async fn answer(app: &Arc<App>, mut started: Started, streams: bool, shape: impl Shape) -> Result<Response, Problem> {
    let load_ms = started.events.load_ms();
    if !streams {
        let _busy = app.busy();
        let headers = describe(&started);
        let full = collect(&mut started).await?;
        let stats = statistics(&full.outcome, load_ms);
        return Ok((headers, Json(shape.last(full, stats))).into_response());
    }
    Ok(stream(app, started, NDJSON, None, Vec::new(), move |event| match event {
        Ok(EngineEvent::Started { .. } | EngineEvent::Progress(_)) => Vec::new(),
        // This API only knows whole calls.
        Ok(EngineEvent::ToolCallStart { .. } | EngineEvent::ToolCallDelta { .. }) => Vec::new(),
        Ok(EngineEvent::Content(text)) => line(&shape.part(text, None, Vec::new())),
        Ok(EngineEvent::Reasoning(text)) => line(&shape.part(String::new(), Some(text), Vec::new())),
        Ok(EngineEvent::ToolCall(call)) => line(&shape.part(String::new(), None, vec![call_of(&call)])),
        Ok(EngineEvent::Finished(outcome)) => {
            let stats = statistics(&outcome, load_ms);
            line(&shape.last(Full { text: String::new(), reasoning: String::new(), calls: Vec::new(), outcome }, stats))
        }
        Err(problem) => line(&json!({"error": problem.message})),
    }))
}

pub(crate) async fn chat(State(app): State<Arc<App>>, Body(request): Body<ChatRequest>) -> Response {
    let answered = async {
        let shared = Shared {
            format: request.format,
            options: request.options,
            think: request.think,
            keep_alive: request.keep_alive,
        };
        let keep = shared.keep()?;
        if request.messages.is_empty() {
            let (model, reason) = only_load(&app, &request.model, keep).await?;
            let mut out = ChatShape(model).part(String::new(), None, Vec::new());
            finish(&mut out, Some(reason.into()), RunStats::default());
            return Ok(Json(out).into_response());
        }
        let mut chat = ChatCompletionRequest {
            model: request.model,
            messages: to_openai(request.messages)?,
            tools: request.tools,
            ..Default::default()
        };
        shared.apply(&mut chat)?;
        let started = app.generate(&chat.model, GenerateRequest::from_chat(&chat)?, keep).await?;
        let shape = ChatShape(started.model.clone());
        answer(&app, started, request.stream, shape).await
    };
    answered.await.unwrap_or_else(refuse)
}

pub(crate) async fn generate(State(app): State<Arc<App>>, Body(request): Body<ollama::GenerateRequest>) -> Response {
    let answered = async {
        if request.template.as_deref().is_some_and(|template| !template.is_empty()) {
            return Err(Problem::bad("`template` is not supported; use `raw` with a complete prompt"));
        }
        if request.suffix.as_deref().is_some_and(|suffix| !suffix.is_empty()) {
            return Err(Problem::bad("`suffix` is not supported"));
        }
        let shared = Shared {
            format: request.format,
            options: request.options,
            think: request.think,
            keep_alive: request.keep_alive,
        };
        let keep = shared.keep()?;
        if request.prompt.is_empty() && request.images.is_none() {
            let (model, reason) = only_load(&app, &request.model, keep).await?;
            let mut out = TextShape(model).part(String::new(), None, Vec::new());
            finish(&mut out, Some(reason.into()), RunStats::default());
            return Ok(Json(out).into_response());
        }
        let mut messages = Vec::new();
        let system = request.system.filter(|system| !system.is_empty());
        messages.extend(system.map(|system| openai::ChatMessage::new(Role::System, system)));
        messages.push(openai::ChatMessage {
            content: Some(with_images(request.prompt.clone(), request.images)),
            ..openai::ChatMessage::new(Role::User, "")
        });
        let mut chat = ChatCompletionRequest { model: request.model, messages, ..Default::default() };
        shared.apply(&mut chat)?;
        let mut wanted = GenerateRequest::from_chat(&chat)?;
        if request.raw {
            wanted.prompt = Prompt::Text(request.prompt);
        }
        let started = app.generate(&chat.model, wanted, keep).await?;
        let shape = TextShape(started.model.clone());
        answer(&app, started, request.stream, shape).await
    };
    answered.await.unwrap_or_else(refuse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_readable() {
        assert_eq!(timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(timestamp(1_700_000_000_123), "2023-11-14T22:13:20.123Z");
    }

    #[test]
    fn results_are_matched_to_calls_by_their_order() {
        let call =
            |name: &str| ToolCall { function: ToolCallFunction { name: name.into(), arguments: json!({"a": 1}) } };
        let message = |role: &str| ollama::ChatMessage { role: role.into(), content: "x".into(), ..Default::default() };
        let calls = ollama::ChatMessage { tool_calls: Some(vec![call("f"), call("g")]), ..message("assistant") };
        let messages = to_openai(vec![message("user"), calls, message("tool"), message("tool")]).unwrap();
        let ids: Vec<_> = messages[1].tool_calls.as_ref().unwrap().iter().map(|call| call.id.clone()).collect();
        assert_eq!(
            [&messages[2].tool_call_id, &messages[3].tool_call_id],
            [&Some(ids[0].clone()), &Some(ids[1].clone())]
        );
        assert!(to_openai(vec![message("wizard")]).is_err());
    }
}
