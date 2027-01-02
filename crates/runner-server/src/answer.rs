//! What the APIs have in common: reading an engine's events, and sending streams.

use crate::app::{App, Holding, Started};
use crate::error::Problem;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderName, HeaderValue, header};
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use runner_cluster::trust::ascii_name;
use runner_engine::output::ToolInvocation;
use runner_engine::{EngineEvent, Outcome};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

/// Proxies and clients give up on connections that are silent for long.
const KEEP_ALIVE: Duration = Duration::from_secs(15);

pub(crate) fn id(prefix: &str) -> String {
    format!("{prefix}{}", uuid::Uuid::new_v4().simple())
}

pub(crate) fn arguments(call: &ToolInvocation) -> String {
    serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".into())
}

/// A complete answer.
pub(crate) struct Full {
    pub text: String,
    pub reasoning: String,
    pub calls: Vec<ToolInvocation>,
    pub outcome: Outcome,
}

pub(crate) async fn collect(started: &mut Started) -> Result<Full, Problem> {
    let (mut text, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    while let Some(event) = started.events.next().await {
        match event? {
            EngineEvent::Started { .. } | EngineEvent::Progress(_) => {}
            // The whole call follows.
            EngineEvent::ToolCallStart { .. } | EngineEvent::ToolCallDelta { .. } => {}
            EngineEvent::Content(part) => text.push_str(&part),
            EngineEvent::Reasoning(part) => reasoning.push_str(&part),
            EngineEvent::ToolCall(call) => calls.push(call),
            EngineEvent::Finished(outcome) => return Ok(Full { text, reasoning, calls, outcome }),
        }
    }
    Err(runner_engine::EngineError::Runtime("the engine stopped in the middle of the answer".into()).into())
}

/// Names of computers can have letters that a header cannot.
fn name_value(name: &str) -> HeaderValue {
    HeaderValue::from_str(&ascii_name(name)).expect("printable ASCII is always valid")
}

/// Says which engine and which computer has answered.
pub(crate) fn describe(started: &Started) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("x-runner-engine", HeaderValue::from_static(started.events.engine().as_str()));
    let load_ms = format!("{:.0}", started.events.load_ms());
    headers.extend(HeaderValue::from_str(&load_ms).ok().map(|v| (HeaderName::from_static("x-runner-load-ms"), v)));
    if let Some(peer) = started.events.peer() {
        headers.insert("x-runner-peer", name_value(peer));
    }
    headers
}

/// Sends what `convert` makes of each event. Dropping the response stops the engine.
pub(crate) fn stream(
    app: &Arc<App>,
    started: Started,
    content_type: &'static str,
    keep_alive: Option<&'static str>,
    first: Vec<u8>,
    mut convert: impl FnMut(Result<EngineEvent, Problem>) -> Vec<u8> + Send + Unpin + 'static,
) -> Response {
    let headers = describe(&started);
    let Started { events, guard, .. } = started;
    let parts = events.map(move |event| convert(event.map_err(Problem::from)));
    let parts = futures_util::stream::iter([first]).chain(parts);
    respond(headers, content_type, keep_alive, Holding { stream: parts, _held: (guard, app.busy()) })
}

pub(crate) fn respond(
    mut headers: HeaderMap,
    content_type: &'static str,
    keep_alive: Option<&'static str>,
    parts: impl Stream<Item = Vec<u8>> + Send + Unpin + 'static,
) -> Response {
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    // nginx would otherwise collect the stream.
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    let bytes = futures_util::stream::unfold(parts, move |mut parts| async move {
        loop {
            let next = match keep_alive {
                Some(sign) => match tokio::time::timeout(KEEP_ALIVE, parts.next()).await {
                    Ok(next) => next?,
                    Err(_) => sign.as_bytes().to_vec(),
                },
                None => parts.next().await?,
            };
            if !next.is_empty() {
                return Some((Ok::<_, Infallible>(Bytes::from(next)), parts));
            }
        }
    });
    (headers, Body::from_stream(bytes)).into_response()
}

/// One server-sent event.
pub(crate) fn sse(name: Option<&str>, data: &impl serde::Serialize) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some(name) = name {
        out.extend(format!("event: {name}\n").into_bytes());
    }
    out.extend(b"data: ");
    out.extend(serde_json::to_vec(data).expect("events are plain data"));
    out.extend(b"\n\n");
    out
}

/// One line of JSON.
pub(crate) fn line(data: &impl serde::Serialize) -> Vec<u8> {
    let mut out = serde_json::to_vec(data).expect("events are plain data");
    out.push(b'\n');
    out
}
