//! Runs the rack engine against a worker on a real local connection. The worker plays the
//! part of vLLM or SGLang: it streams the events that they send for each kind of request.

mod common;
#[path = "common/worker.rs"]
mod worker;

use axum::http::{HeaderMap, header};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use common::{collect, run, spec, write_gguf};
use futures_util::StreamExt;
use runner_engine::*;
use runner_protocol::manage::ModelFormat;
use runner_protocol::openai::{ChatCompletionRequest, FinishReason};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use worker::{KEY, Worker, delta, end, serve, stream};

fn engine(url: &str, key: &str) -> RackEngine {
    let source = WorkerSource::Attach { url: url.into(), key: Some(key.into()) };
    RackEngine::new(RackConfig { worker: Some(WorkerConfig { kind: WorkerKind::Vllm, source }), ..Default::default() })
}

fn chat(scene: &str, extra: Value) -> GenerateRequest {
    let mut body = json!({"model": "ignored", "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": scene}]});
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    GenerateRequest::from_chat(&serde_json::from_value::<ChatCompletionRequest>(body).unwrap()).unwrap()
}

async fn session(worker: &Worker) -> Arc<dyn ModelSession> {
    engine(&serve(worker.clone()).await, KEY).load(&ModelSpec::external("big-model")).await.unwrap()
}

#[tokio::test]
async fn an_answer_streams_with_its_reasoning_and_counts() {
    let worker = Worker::default();
    let session = session(&worker).await;
    assert_eq!(session.info().context_length, 65536);
    let mut events = session.generate(chat("reason", json!({})), CancellationToken::new()).await.unwrap();
    let mut seen = Vec::new();
    while let Some(event) = events.next().await {
        seen.push(event.unwrap());
    }
    assert_eq!(seen[0], EngineEvent::Started { prompt_tokens: 40, cached_tokens: 32 });
    assert_eq!(
        seen[1..5],
        [
            EngineEvent::Reasoning("Let me ".into()),
            EngineEvent::Reasoning("think.".into()),
            EngineEvent::Content("Forty-".into()),
            EngineEvent::Content("two ü".into()),
        ]
    );
    let EngineEvent::Finished(outcome) = &seen[5] else { panic!("{seen:?}") };
    assert_eq!((outcome.reason, &outcome.stop_sequence), (FinishReason::Stop, &None));
    assert_eq!((outcome.usage.prompt_tokens, outcome.usage.completion_tokens), (40, 7));
    assert_eq!(outcome.usage.prompt_tokens_details.unwrap().cached_tokens, 32);
    assert!(outcome.timings.ttft_ms > 0.0 && outcome.timings.total_ms >= outcome.timings.ttft_ms);
    assert_eq!(seen.len(), 6);
}

#[tokio::test]
async fn the_worker_gets_the_whole_request() {
    let worker = Worker::default();
    let session = session(&worker).await;
    let tool = json!({"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}});
    let request = chat(
        "reason",
        json!({
            "temperature": 0.2, "top_p": 0.9, "top_k": 40, "min_p": 0.05, "repetition_penalty": 1.1, "seed": 7,
            "max_tokens": 99, "stop": ["END"], "tools": [tool], "tool_choice": "auto",
            "chat_template_kwargs": {"enable_thinking": false},
            "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
        }),
    );
    run(&*session, request).await.unwrap();
    let body = worker.last();
    let expected = json!({
        "model": "big-model", "stream": true, "temperature": 0.2, "top_p": 0.9, "top_k": 40, "min_p": 0.05,
        "repetition_penalty": 1.1, "seed": 7, "max_tokens": 99, "stop": ["END"], "tools": [tool], "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": false},
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}},
        "stream_options": {"include_usage": true, "continuous_usage_stats": true},
    });
    for (name, value) in expected.as_object().unwrap() {
        assert_eq!(&body[name], value, "{name}");
    }
    assert_eq!(body["messages"][0], json!({"role": "system", "content": "S"}));
}

#[tokio::test]
async fn tool_calls_arrive_whole_whoever_parses_them() {
    let worker = Worker::default();
    let session = session(&worker).await;
    let names = |names: &[&str]| {
        let tools: Vec<_> = names.iter().map(|n| json!({"type": "function", "function": {"name": n}})).collect();
        json!({"tools": tools})
    };
    // The worker has parsed them.
    let answer = run(&*session, chat("call", names(&["look", "wait"]))).await.unwrap();
    assert_eq!(answer.calls.len(), 2);
    assert_eq!(
        (answer.calls[0].name.as_str(), answer.calls[0].arguments_json()),
        ("look", "{\"place\":\"Porto\"}".into())
    );
    assert_eq!((answer.calls[1].name.as_str(), answer.calls[1].arguments_json()), ("wait", "{}".into()));
    assert_eq!((answer.outcome.reason, answer.text.as_str()), (FinishReason::ToolCalls, ""));
    // This worker makes two calls even if it is asked for one.
    let mut one = names(&["look", "wait"]);
    one["parallel_tool_calls"] = json!(false);
    let answer = run(&*session, chat("call", one)).await.unwrap();
    assert_eq!((answer.calls.len(), answer.outcome.reason), (1, FinishReason::ToolCalls));
    assert_eq!((answer.calls[0].name.as_str(), &worker.last()["parallel_tool_calls"]), ("look", &json!(false)));
    // The worker has no parser for the model and passes on what it writes.
    let answer = run(&*session, chat("raw", names(&["look"]))).await.unwrap();
    assert_eq!((answer.reasoning.as_str(), answer.text.as_str()), ("plan", "ok"));
    assert_eq!((answer.calls[0].name.as_str(), answer.outcome.reason), ("look", FinishReason::ToolCalls));
}

#[tokio::test]
async fn plain_text_stop_sequences_and_vectors_work_too() {
    let worker = Worker::default();
    let session = session(&worker).await;
    let answer = run(&*session, GenerateRequest::new(Prompt::Text("text".into()))).await.unwrap();
    assert_eq!((answer.text.as_str(), answer.outcome.reason), ("continued", FinishReason::Length));
    // This worker did not count, so the pieces are.
    assert_eq!(answer.outcome.usage.completion_tokens, 2);
    let answer = run(&*session, chat("stop", json!({"stop": "two"}))).await.unwrap();
    assert_eq!((answer.text.as_str(), answer.outcome.stop_sequence.as_deref()), ("one", Some("two")));

    let inputs = vec![EmbedInput::Text("a".into()), EmbedInput::Text("b".into())];
    let vectors = session.embed(EmbedRequest { inputs, dimensions: None }).await.unwrap();
    assert_eq!((vectors.vectors, vectors.prompt_tokens), (vec![vec![0.6, 0.8], vec![0.6, 0.8]], 5));
}

#[tokio::test]
async fn cancelling_or_leaving_stops_the_worker() {
    for leave in [false, true] {
        let worker = Worker::default();
        let session = session(&worker).await;
        let cancel = CancellationToken::new();
        let mut events = session.generate(chat("endless", json!({})), cancel.clone()).await.unwrap();
        while !matches!(events.next().await, Some(Ok(EngineEvent::Content(_)))) {}
        if leave {
            drop(events);
        } else {
            cancel.cancel();
            assert_eq!(collect(events).await, Err(EngineError::Cancelled));
        }
        tokio::time::timeout(Duration::from_secs(5), worker.left.cancelled()).await.expect("the worker goes on");
    }
    // Unloading ends what runs, and nothing new can begin.
    let session = session(&Worker::default()).await;
    let events = session.generate(chat("endless", json!({})), CancellationToken::new()).await.unwrap();
    session.unload().await;
    assert_eq!(collect(events).await, Err(EngineError::Unloaded));
    assert_eq!(run(&*session, chat("reason", json!({}))).await, Err(EngineError::Unloaded));
}

#[tokio::test]
async fn failures_of_the_worker_are_reported_as_what_they_are() {
    let worker = Worker::default();
    let url = serve(worker.clone()).await;
    let session = engine(&url, KEY).load(&ModelSpec::external("big-model")).await.unwrap();
    let ask = |scene: &'static str| run(&*session, chat(scene, json!({})));
    let Err(EngineError::Worker(cut)) = ask("cut").await else { panic!("half an answer must not pass as a whole one") };
    assert!(cut.contains("before the answer was complete"), "{cut}");
    assert_eq!(ask("fail").await, Err(EngineError::Worker("CUDA out of memory".into())));
    assert_eq!(
        ask("too long").await,
        Err(EngineError::InvalidRequest("maximum context length is 65536 tokens".into()))
    );
    assert_eq!(ask("busy").await, Err(EngineError::Overloaded));
    assert_eq!(ask("crash").await, Err(EngineError::Worker("Internal Server Error".into())));

    let load = |engine: RackEngine, spec: ModelSpec| async move { engine.load(&spec).await.err().unwrap() };
    let unknown = load(engine(&url, KEY), ModelSpec::external("other")).await;
    assert!(matches!(&unknown, EngineError::UnsupportedModel { reason, .. } if reason.contains("does not serve")));
    let refused = load(engine(&url, "wrong"), ModelSpec::external("big-model")).await;
    assert!(refused.to_string().contains("refused the access key"), "{refused}");
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let nobody = load(engine(&format!("http://{free}"), KEY), ModelSpec::external("big-model")).await;
    assert!(nobody.to_string().contains("no answer"), "{nobody}");
    assert_eq!(engine(&url, KEY).worker_models().await.unwrap(), ["big-model", "small-model"]);
}

#[tokio::test]
async fn gguf_models_run_natively_even_if_the_worker_is_down() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    write_gguf(&path, 7);
    let engine = engine("http://127.0.0.1:9", KEY);
    let session = engine.load(&spec(ModelFormat::Gguf, path)).await.unwrap();
    assert_eq!(session.info().slots, 16);
    let prompts = (0..16).map(|i| run(&*session, common::continue_text(&format!("number {i} of many"), 12)));
    let answers = futures_util::future::join_all(prompts).await;
    assert!(answers.into_iter().all(|answer| answer.unwrap().text.len() == 12));
    session.unload().await;
}

/// Holds the arguments that a started worker got.
const ARGUMENTS: &str = "PENGBY_RUNNER_TEST_WORKER";

/// Started by the test below in a process of its own, in place of the `vllm` program.
#[tokio::test]
#[ignore = "started by the test below"]
async fn worker_process() {
    let Ok(arguments) = std::env::var(ARGUMENTS) else { return };
    let words: Vec<&str> = arguments.split_whitespace().collect();
    let after = |name: &str| words[words.iter().position(|w| *w == name).unwrap() + 1].to_owned();
    let (port, model) = (after("--port"), after("--served-model-name"));
    let key = format!("Bearer {}", std::env::var("VLLM_API_KEY").unwrap());
    let app = Router::new()
        .route(
            "/v1/models",
            get(async move |headers: HeaderMap| {
                assert_eq!(headers[header::AUTHORIZATION], key);
                Json(json!({"data": [{"id": model, "max_model_len": 100}]}))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(async |Json(body): Json<Value>| -> Response {
                if body["messages"][1]["content"] == "die" {
                    std::process::exit(3);
                }
                stream([delta(json!({"content": "ready"}))].into_iter().chain(end("stop", Value::Null)).collect(), true)
            }),
        );
    let listener = tokio::net::TcpListener::bind(format!("127.0.0.1:{port}")).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

/// Writes a program that the system can start without a compiler.
fn write_script(path: &std::path::Path, lines: &str) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, format!("#!/bin/sh\n{lines}\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    #[cfg(not(unix))]
    std::fs::write(path, format!("@echo off\r\n{lines}\r\n")).unwrap();
}

#[tokio::test]
async fn a_started_worker_is_watched_and_ended() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), "{}").unwrap();
    let program = dir.path().join(if cfg!(windows) { "vllm.cmd" } else { "vllm" });
    let this = std::env::current_exe().unwrap();
    let this = this.display();
    // On Windows the script stays, and the program is its child. Both have to end.
    let (works, fails, status) = if cfg!(windows) {
        let works = format!("set \"{ARGUMENTS}=%*\"\r\n\"{this}\" --ignored --exact worker_process");
        (works, "echo no GPU was found 1>&2\r\nexit /b 7", "exit code")
    } else {
        let works = format!("{ARGUMENTS}=\"$*\" exec '{this}' --ignored --exact worker_process");
        (works, "echo 'no GPU was found' >&2; exit 7", "exit status")
    };
    write_script(&program, &works);
    let model = ModelSpec { id: "weights".into(), ..spec(ModelFormat::Mlx, dir.path().into()) };
    let engine = || {
        let launch = LaunchConfig { start_timeout: Duration::from_secs(30), ..LaunchConfig::new(&program) };
        let worker = WorkerConfig { kind: WorkerKind::Vllm, source: WorkerSource::Launch(launch) };
        RackEngine::new(RackConfig { worker: Some(worker), ..Default::default() })
    };
    let session = engine().load(&model).await.unwrap();
    assert_eq!(session.info().context_length, 100);
    assert_eq!(run(&*session, chat("hello", json!({}))).await.unwrap().text, "ready");
    assert!(session.is_usable());
    // A worker that crashes is named as the reason, and the session is of no use any more.
    let error = run(&*session, chat("die", json!({}))).await.unwrap_err();
    assert!(error.to_string().contains(&format!("{status}: 3")), "{error}");
    assert!(!session.is_usable());

    let session = engine().load(&model).await.unwrap();
    tokio::time::timeout(Duration::from_secs(8), session.unload()).await.expect("the worker did not end");

    // One that cannot start says why.
    write_script(&program, fails);
    let error = engine().load(&model).await.err().unwrap().to_string();
    assert!(error.contains(&format!("{status}: 7")) && error.contains("no GPU was found"), "{error}");
}
