//! `/v1/models`, `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings`.

use crate::answer::{Full, arguments, collect, describe, id, respond, sse, stream};
use crate::app::App;
use crate::error::{Body, Problem};
use crate::node::now_ms;
use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use base64::Engine;
use futures_util::StreamExt;
use runner_engine::output::ToolInvocation;
use runner_engine::{EmbedRequest, EngineEvent, GenerateRequest, KeepLoaded, Outcome, Prompt};
use runner_protocol::openai::*;
use std::sync::Arc;

const SSE: &str = "text/event-stream";
const COMMENT: Option<&str> = Some(": still working\n\n");

fn seconds() -> i64 {
    now_ms() / 1000
}

pub(crate) async fn models(State(app): State<Arc<App>>) -> Result<Json<ModelList>, Problem> {
    let entry = |id: String, created: i64, owned_by: &str| ModelObject {
        id,
        object: "model".into(),
        created,
        owned_by: owned_by.into(),
    };
    let mut list: Vec<ModelObject> = Vec::new();
    let mut add = |model: ModelObject| {
        if !list.iter().any(|known| known.id.eq_ignore_ascii_case(&model.id)) {
            list.push(model);
        }
    };
    for model in app.node.library.list()? {
        add(entry(model.id, model.installed_at_ms / 1000, "pengby-runner"));
    }
    let worker = app.node.worker_models.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    worker.into_iter().for_each(|id| add(entry(id, app.started_at_ms / 1000, "rack-worker")));
    for (model, peer) in app.cluster.remote_models() {
        add(entry(model.id, app.started_at_ms / 1000, &peer));
    }
    Ok(Json(ModelList::new(list)))
}

pub(crate) fn tool_call(call: &ToolInvocation) -> ToolCall {
    let function = FunctionCall { name: call.name.clone(), arguments: arguments(call) };
    ToolCall { id: format!("call_{}", call.id), kind: "function".into(), function }
}

pub(crate) async fn chat(
    State(app): State<Arc<App>>,
    Body(request): Body<ChatCompletionRequest>,
) -> Result<Response, Problem> {
    let mut started =
        app.generate(&request.model, GenerateRequest::from_chat(&request)?, KeepLoaded::Unchanged).await?;
    let (id, created, model) = (id("chatcmpl-"), seconds(), started.model.clone());
    if !request.stream {
        let _busy = app.busy();
        let headers = describe(&started);
        let Full { text, reasoning, calls, outcome } = collect(&mut started).await?;
        let message = ChatMessage {
            content: (!text.is_empty() || calls.is_empty()).then_some(MessageContent::Text(text)),
            reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
            tool_calls: (!calls.is_empty()).then(|| calls.iter().map(tool_call).collect()),
            ..ChatMessage::new(Role::Assistant, "")
        };
        let choice = ChatChoice { index: 0, message, finish_reason: Some(outcome.reason) };
        let body = ChatCompletion {
            id,
            object: "chat.completion".into(),
            created,
            model,
            choices: vec![choice],
            usage: outcome.usage,
            timings: Some(outcome.timings),
            system_fingerprint: None,
        };
        return Ok((headers, Json(body)).into_response());
    }

    let include_usage = request.stream_options.is_some_and(|options| options.include_usage);
    let chunk = move |delta: Option<ChatDelta>, end: Option<&Outcome>, timings: Option<Timings>| {
        let finish_reason = end.map(|outcome| outcome.reason);
        let choice = delta.map(|delta| ChunkChoice { index: 0, delta, finish_reason });
        let body = ChatCompletionChunk {
            id: id.clone(),
            object: "chat.completion.chunk".into(),
            created,
            model: model.clone(),
            usage: end.filter(|_| choice.is_none()).map(|outcome| outcome.usage),
            timings: end.map(|outcome| outcome.timings).or(timings),
            choices: choice.into_iter().collect(),
        };
        sse(None, &body)
    };
    let role = ChatDelta { role: Some(Role::Assistant), content: Some(String::new()), ..Default::default() };
    let first = chunk(Some(role), None, None);
    // How many calls have begun, and the ID of the one that is sent in parts.
    let (mut calls, mut open) = (0, String::new());
    let call_start = |index: u32, id: &str, name: String| ToolCallDelta {
        index,
        id: Some(format!("call_{id}")),
        kind: Some("function".into()),
        function: FunctionCallDelta { name: Some(name), arguments: Some(String::new()) },
    };
    let call_part = |index: u32, arguments: String| ToolCallDelta {
        index,
        id: None,
        kind: None,
        function: FunctionCallDelta { name: None, arguments: Some(arguments) },
    };
    let of_call = |delta: ToolCallDelta| Some(ChatDelta { tool_calls: Some(vec![delta]), ..Default::default() });
    // What the next part of the answer comes with, if the request wants to know.
    let mut progress = None;
    Ok(stream(&app, started, SSE, COMMENT, first, move |event| match event {
        Ok(EngineEvent::Started { .. }) => Vec::new(),
        Ok(EngineEvent::Progress(timings)) => {
            progress = Some(timings);
            Vec::new()
        }
        Ok(EngineEvent::Content(text)) => {
            chunk(Some(ChatDelta { content: Some(text), ..Default::default() }), None, progress)
        }
        Ok(EngineEvent::Reasoning(text)) => {
            chunk(Some(ChatDelta { reasoning_content: Some(text), ..Default::default() }), None, progress)
        }
        Ok(EngineEvent::ToolCallStart { id, name, .. }) => {
            calls += 1;
            let start = call_start(calls - 1, &id, name);
            open = id;
            chunk(of_call(start), None, progress)
        }
        Ok(EngineEvent::ToolCallDelta { arguments, .. }) => {
            chunk(of_call(call_part(calls - 1, arguments)), None, progress)
        }
        Ok(EngineEvent::ToolCall(call)) if call.id == open => Vec::new(),
        // Some calls are only understood at their end. They come in the same form.
        Ok(EngineEvent::ToolCall(call)) => {
            calls += 1;
            let mut out = chunk(of_call(call_start(calls - 1, &call.id, call.name.clone())), None, progress);
            out.extend(chunk(of_call(call_part(calls - 1, arguments(&call))), None, progress));
            out
        }
        Ok(EngineEvent::Finished(outcome)) => {
            let mut out = chunk(Some(ChatDelta::default()), Some(&outcome), None);
            if include_usage {
                out.extend(chunk(None, Some(&outcome), None));
            }
            out.extend(b"data: [DONE]\n\n");
            out
        }
        Err(problem) => sse(None, &problem.openai_body()),
    }))
}

pub(crate) async fn completions(
    State(app): State<Arc<App>>,
    Body(request): Body<CompletionRequest>,
) -> Result<Response, Problem> {
    let requests = GenerateRequest::from_completion(&request)?;
    if requests.is_empty() {
        return Err(Problem::bad("the request has no prompt"));
    }
    let echoes = requests.iter().map(|prompt| match &prompt.prompt {
        Prompt::Text(text) if request.echo => Ok(text.clone()),
        _ if request.echo => Err(Problem::bad("`echo` needs a prompt that is text")),
        _ => Ok(String::new()),
    });
    let echoes = echoes.collect::<Result<Vec<String>, _>>()?;
    let (id, created, model) = (id("cmpl-"), seconds(), app.resolve(&request.model)?);
    let body = move |choices: Vec<CompletionChoice>, outcome: Option<(Usage, Timings)>| CompletionResponse {
        id: id.clone(),
        object: "text_completion".into(),
        created,
        model: model.clone(),
        choices,
        usage: outcome.map(|(usage, _)| usage),
        timings: outcome.map(|(_, timings)| timings),
    };
    let add = |a: Usage, b: Usage| {
        let cached = |usage: Usage| usage.prompt_tokens_details.map_or(0, |details| details.cached_tokens);
        Usage::new(a.prompt_tokens + b.prompt_tokens, a.completion_tokens + b.completion_tokens, cached(a) + cached(b))
    };

    let starts = requests.into_iter().map(|prompt| app.generate(&request.model, prompt, KeepLoaded::Unchanged));
    let mut started = futures_util::future::try_join_all(starts).await?;
    let headers = describe(&started[0]);
    if !request.stream {
        let _busy = app.busy();
        let answers = futures_util::future::try_join_all(started.iter_mut().map(collect)).await?;
        let (mut usage, mut timings, mut choices) = (Usage::default(), Timings::default(), Vec::new());
        for (index, (answer, echo)) in answers.into_iter().zip(echoes).enumerate() {
            usage = add(usage, answer.outcome.usage);
            timings = answer.outcome.timings;
            // Reasoning is a part of the text here, since nobody asked for a chat.
            let text = format!("{echo}{}{}", answer.reasoning, answer.text);
            choices.push(CompletionChoice { index: index as u32, text, finish_reason: Some(answer.outcome.reason) });
        }
        return Ok((headers, Json(body(choices, Some((usage, timings))))).into_response());
    }

    let include_usage = request.stream_options.is_some_and(|options| options.include_usage);
    let mut parts = Vec::new();
    let mut guards = Vec::new();
    for (index, (started, echo)) in started.into_iter().zip(echoes).enumerate() {
        let index = index as u32;
        guards.push(started.guard);
        let first = (!echo.is_empty()).then_some((index, Ok(EngineEvent::Content(echo))));
        let events = started.events.map(move |event| (index, event.map_err(Problem::from)));
        parts.push(futures_util::stream::iter(first).chain(events).boxed());
    }
    let (mut open, mut failed) = (parts.len(), false);
    let mut total = (Usage::default(), Timings::default());
    let parts = futures_util::stream::select_all(parts).map(move |(index, event)| {
        let one = |text: String, finish_reason| vec![CompletionChoice { index, text, finish_reason }];
        match event {
            _ if failed => Vec::new(),
            Ok(EngineEvent::Content(text) | EngineEvent::Reasoning(text)) => sse(None, &body(one(text, None), None)),
            Ok(
                EngineEvent::Started { .. }
                | EngineEvent::ToolCallStart { .. }
                | EngineEvent::ToolCallDelta { .. }
                | EngineEvent::ToolCall(_)
                | EngineEvent::Progress(_),
            ) => Vec::new(),
            Ok(EngineEvent::Finished(outcome)) => {
                total = (add(total.0, outcome.usage), outcome.timings);
                open -= 1;
                let mut out = sse(None, &body(one(String::new(), Some(outcome.reason)), None));
                if open == 0 {
                    if include_usage {
                        out.extend(sse(None, &body(Vec::new(), Some(total))));
                    }
                    out.extend(b"data: [DONE]\n\n");
                }
                out
            }
            Err(problem) => {
                failed = true;
                sse(None, &problem.openai_body())
            }
        }
    });
    Ok(respond(headers, SSE, COMMENT, crate::app::Holding { stream: parts, _held: (guards, app.busy()) }))
}

pub(crate) async fn embeddings(
    State(app): State<Arc<App>>,
    Body(request): Body<EmbeddingRequest>,
) -> Result<Json<EmbeddingResponse>, Problem> {
    let _busy = app.busy();
    let (model, vectors) = app.embed(&request.model, EmbedRequest::from_openai(&request)).await?;
    let encode = |vector: Vec<f32>| match request.encoding_format {
        Some(EncodingFormat::Base64) => {
            let bytes: Vec<u8> = vector.iter().flat_map(|value| value.to_le_bytes()).collect();
            EmbeddingVector::Base64(base64::engine::general_purpose::STANDARD.encode(bytes))
        }
        _ => EmbeddingVector::Float(vector),
    };
    let object = |(index, vector)| EmbeddingObject {
        object: "embedding".into(),
        index: index as u32,
        embedding: encode(vector),
    };
    let usage = EmbeddingUsage { prompt_tokens: vectors.prompt_tokens, total_tokens: vectors.prompt_tokens };
    let data = vectors.vectors.into_iter().enumerate().map(object).collect();
    Ok(Json(EmbeddingResponse { object: "list".into(), model, data, usage }))
}
