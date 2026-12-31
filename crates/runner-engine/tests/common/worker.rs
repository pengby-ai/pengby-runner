//! A server that plays the part of vLLM or SGLang: it streams the events that they send for each
//! kind of request. The last message, or the prompt, says which answer to play.

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

pub const KEY: &str = "worker-key";

#[derive(Clone, Default)]
pub struct Worker {
    /// Every body the worker received.
    pub seen: Arc<Mutex<Vec<Value>>>,
    /// Cancelled when a client leaves in the middle of an endless answer.
    pub left: CancellationToken,
}

impl Worker {
    pub fn last(&self) -> Value {
        self.seen.lock().unwrap().last().cloned().unwrap()
    }
}

/// Starts a worker and returns its address.
pub async fn serve(worker: Worker) -> String {
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(answer))
        .route("/v1/completions", post(answer))
        .route("/v1/embeddings", post(embed))
        .layer(axum::middleware::from_fn(authorize))
        .with_state(worker);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{address}")
}

async fn authorize(headers: HeaderMap, request: Request, next: axum::middleware::Next) -> Response {
    match headers.get(header::AUTHORIZATION) {
        Some(value) if value == &format!("Bearer {KEY}") => next.run(request).await,
        _ => (StatusCode::UNAUTHORIZED, Json(json!({"error": "Unauthorized"}))).into_response(),
    }
}

async fn models() -> Json<Value> {
    Json(json!({"object": "list", "data": [
        {"id": "big-model", "object": "model", "root": "/weights/big", "max_model_len": 65536},
        {"id": "small-model", "object": "model"},
    ]}))
}

struct Leaving(CancellationToken);
impl Drop for Leaving {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub fn stream(events: Vec<Value>, done: bool) -> Response {
    let mut parts: Vec<Bytes> = Vec::new();
    for event in events {
        // Cut in the middle, as a network does.
        let text = format!("data: {event}\n\n");
        let (a, b) = text.as_bytes().split_at(text.len() / 2);
        parts.extend([Bytes::copy_from_slice(a), Bytes::copy_from_slice(b)]);
    }
    if done {
        parts.push("data: [DONE]\n\n".into());
    }
    let parts = futures_util::stream::iter(parts.into_iter().map(Ok::<_, Infallible>));
    ([(header::CONTENT_TYPE, "text/event-stream")], Body::from_stream(parts)).into_response()
}

pub fn delta(delta: Value) -> Value {
    json!({"id": "c", "choices": [{"index": 0, "delta": delta, "finish_reason": null}],
           "usage": {"prompt_tokens": 40, "completion_tokens": 1, "total_tokens": 41,
                     "prompt_tokens_details": {"cached_tokens": 32}}})
}

pub fn end(reason: &str, stop: Value) -> [Value; 2] {
    [
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason, "stop_reason": stop}]}),
        json!({"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47,
                                        "prompt_tokens_details": {"cached_tokens": 32}}}),
    ]
}

/// The last message or the prompt says which answer to play.
async fn answer(State(worker): State<Worker>, Json(body): Json<Value>) -> Response {
    worker.seen.lock().unwrap().push(body.clone());
    let scene = match body["messages"].as_array() {
        Some(messages) => messages.last().unwrap()["content"].as_str().unwrap().to_owned(),
        None => body["prompt"].as_str().unwrap_or("text").to_owned(),
    };
    let parts = |parts: &[Value], last: [Value; 2]| parts.iter().cloned().chain(last).collect::<Vec<_>>();
    match scene.as_str() {
        "reason" => stream(
            parts(
                &[
                    delta(json!({"role": "assistant", "content": ""})),
                    delta(json!({"reasoning": "Let me ", "reasoning_content": "Let me "})),
                    delta(json!({"reasoning_content": "think."})),
                    delta(json!({"content": "Forty-"})),
                    delta(json!({"content": "two ü"})),
                ],
                end("stop", json!(151645)),
            ),
            true,
        ),
        "raw" => stream(
            parts(
                &[
                    delta(json!({"content": "<thi"})),
                    delta(json!({"content": "nk>plan</think>ok <tool_"})),
                    delta(json!({"content": "call>{\"name\": \"look\", \"arguments\": {\"a\": 1}}</tool_call>"})),
                ],
                end("stop", Value::Null),
            ),
            true,
        ),
        "call" => {
            let call = |index: u32, id: Value, name: Value, arguments: &str| {
                delta(json!({"tool_calls": [{"index": index, "id": id, "type": "function",
                                             "function": {"name": name, "arguments": arguments}}]}))
            };
            stream(
                parts(
                    &[
                        call(0, json!("x1"), json!("look"), ""),
                        call(0, Value::Null, Value::Null, "{\"place\": \"Por"),
                        call(0, Value::Null, Value::Null, "to\"}"),
                        call(1, json!("x2"), json!("wait"), ""),
                    ],
                    end("tool_calls", Value::Null),
                ),
                true,
            )
        }
        "stop" => stream(parts(&[delta(json!({"content": "one"}))], end("stop", json!("two"))), true),
        "text" => stream(
            vec![
                json!({"choices": [{"index": 0, "text": "con", "finish_reason": null}]}),
                json!({"choices": [{"index": 0, "text": "tinued", "finish_reason": "length"}]}),
            ],
            true,
        ),
        // Ends without a reason, as if the worker had crashed.
        "cut" => stream(vec![delta(json!({"content": "half an ans"}))], false),
        "fail" => stream(
            vec![delta(json!({"content": "a"})), json!({"error": {"message": "CUDA out of memory", "code": 500}})],
            true,
        ),
        "endless" => {
            let guard = Leaving(worker.left.clone());
            let events = futures_util::stream::unfold(guard, |guard| async {
                tokio::time::sleep(Duration::from_millis(5)).await;
                let event = format!("data: {}\n\n", delta(json!({"content": "again "})));
                Some((Ok::<_, Infallible>(Bytes::from(event)), guard))
            });
            ([(header::CONTENT_TYPE, "text/event-stream")], Body::from_stream(events)).into_response()
        }
        "too long" => {
            let error = json!({"error": {"message": "maximum context length is 65536 tokens", "code": 400}});
            (StatusCode::BAD_REQUEST, Json(error)).into_response()
        }
        "busy" => StatusCode::SERVICE_UNAVAILABLE.into_response(),
        "crash" => (StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error").into_response(),
        other => panic!("no such scene: {other}"),
    }
}

async fn embed(Json(body): Json<Value>) -> Json<Value> {
    let count = body["input"].as_array().unwrap().len();
    // In reverse order, which the protocol allows.
    let data = (0..count)
        .rev()
        .map(|i| json!({"object": "embedding", "index": i, "embedding": [3.0 * (i + 1) as f32, 4.0 * (i + 1) as f32]}));
    Json(json!({"object": "list", "model": body["model"], "data": data.collect::<Vec<_>>(),
                "usage": {"prompt_tokens": 5, "total_tokens": 5}}))
}
