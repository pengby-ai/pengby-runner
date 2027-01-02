//! The server as programs and browsers see it: real requests to a real small model. Answers with
//! thoughts and tool calls come from a stand-in for vLLM, since the small model has none.

#[path = "../../runner-engine/tests/common/mod.rs"]
mod common;
#[path = "../../runner-engine/tests/common/worker.rs"]
#[allow(dead_code)]
mod worker;

use axum::Router;
use axum::http::{StatusCode, Uri};
use axum::routing::get;
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use common::{picture, write_gguf, write_hybrid, write_projector};
use reqwest::{Client, Method, RequestBuilder, Response};
use runner_cluster::ChildProgram;
use runner_server::*;
use runner_store::hub::HubConfig;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tokio::sync::Semaphore;
use worker::Worker;

struct Runner {
    dir: TempDir,
    server: Server,
    token: String,
    http: Client,
}

fn config(home: &Path) -> ServerConfig {
    // These tests need no other processes. This program ends at once with an error.
    let refused = vec!["--there-is-no-such-option".to_owned()];
    let program = std::env::current_exe().unwrap();
    let program = ChildProgram { program, worker_args: refused.clone(), engine_args: refused };
    let mut config = ServerConfig::new(home.to_path_buf(), program);
    config.listen = SocketAddr::from(([127, 0, 0, 1], 0));
    config.cluster.listen = SocketAddr::from(([127, 0, 0, 1], 0));
    config.cluster.worker_port = 0;
    config.cluster.discovery = false;
    // Nothing answers there, so the built-in catalog is used.
    let nowhere = "http://127.0.0.1:9".to_owned();
    config.hub = HubConfig { hub_url: nowhere.clone(), weights_url: nowhere, token: None };
    config.ggml.slots = 2;
    config
}

impl Runner {
    async fn start() -> Self {
        Self::with(|_| {}).await
    }

    async fn with(change: impl FnOnce(&mut ServerConfig)) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut config = config(dir.path());
        change(&mut config);
        let server = Server::start(config).await.unwrap();
        let token = std::fs::read_to_string(dir.path().join("token")).unwrap().trim().to_owned();
        let http = Client::builder().redirect(reqwest::redirect::Policy::none()).no_proxy().build().unwrap();
        Self { dir, server, token, http }
    }

    /// One with a small model that writes until it reaches the limit.
    async fn with_model() -> Self {
        let runner = Self::start().await;
        runner.install("tiny:1", 7).await;
        runner
    }

    async fn with_worker(worker: &Worker) -> Self {
        let url = worker::serve(worker.clone()).await;
        Self::with(|config| {
            config.overrides.worker_url = Some(url);
            config.worker.key = Some(worker::KEY.into());
        })
        .await
    }

    async fn install(&self, id: &str, seed: u64) {
        let path = self.dir.path().join(format!("{seed}.gguf"));
        write_gguf(&path, seed);
        let model = self.post("/api/v1/models/import", json!({"path": path, "id": id})).await;
        assert_eq!((model["id"].as_str(), model["format"].as_str()), (Some(id), Some("gguf")));
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.server.address())
    }

    fn plain(&self, method: Method, path: &str) -> RequestBuilder {
        self.http.request(method, self.url(path))
    }

    async fn send(&self, method: Method, path: &str, body: Option<Value>) -> Response {
        let request = self.plain(method, path).bearer_auth(&self.token);
        match body {
            Some(body) => request.json(&body),
            None => request,
        }
        .send()
        .await
        .unwrap()
    }

    async fn good(&self, method: Method, path: &str, body: Option<Value>) -> Value {
        let response = self.send(method, path, body).await;
        let (status, text) = (response.status(), response.text().await.unwrap());
        assert!(status.is_success(), "{path}: {status} {text}");
        serde_json::from_str(&text).unwrap()
    }

    async fn get(&self, path: &str) -> Value {
        self.good(Method::GET, path, None).await
    }

    async fn post(&self, path: &str, body: Value) -> Value {
        self.good(Method::POST, path, Some(body)).await
    }

    async fn delete(&self, path: &str) -> Value {
        self.good(Method::DELETE, path, None).await
    }

    /// Status and body of a request that has to fail.
    async fn fails(&self, method: Method, path: &str, body: Value) -> (u16, Value) {
        let response = self.send(method, path, Some(body)).await;
        let status = response.status().as_u16();
        assert!(status >= 400, "{path} should have failed");
        (status, response.json().await.unwrap())
    }

    /// The names and data of the server-sent events that answer a request.
    async fn events(&self, path: &str, body: Value) -> Vec<(String, Value)> {
        let response = self.send(Method::POST, path, Some(body)).await;
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        let text = response.text().await.unwrap();
        let event = |part: &str| {
            let field = |name: &str| part.lines().find_map(|line| line.strip_prefix(name)).unwrap_or_default().trim();
            let data = field("data:");
            (field("event:").to_owned(), serde_json::from_str(data).unwrap_or_else(|_| json!(data)))
        };
        text.split("\n\n").filter(|part| part.contains("data:")).map(event).collect()
    }
}

/// All values at `path` in the events, joined.
fn joined(events: &[(String, Value)], path: &str) -> String {
    events.iter().filter_map(|(_, data)| data.pointer(path)?.as_str()).collect()
}

/// The ID, the name and the arguments of each call in a stream, put together as clients do it.
fn streamed_calls(events: &[(String, Value)]) -> Vec<(String, String, Value)> {
    let mut calls: Vec<(String, String, String)> = Vec::new();
    for part in events.iter().filter_map(|(_, data)| data.pointer("/choices/0/delta/tool_calls")?.as_array()).flatten()
    {
        let arguments = part["function"]["arguments"].as_str().unwrap();
        if part["index"] == calls.len() {
            let text = |value: &Value| value.as_str().unwrap().to_owned();
            assert_eq!((&part["type"], arguments), (&json!("function"), ""));
            calls.push((text(&part["id"]), text(&part["function"]["name"]), String::new()));
        } else {
            let only_arguments = json!({"index": calls.len() - 1, "function": {"arguments": arguments}});
            assert_eq!(part, &only_arguments);
            calls.last_mut().unwrap().2.push_str(arguments);
        }
    }
    calls.into_iter().map(|(id, name, text)| (id, name, serde_json::from_str(&text).expect(&text))).collect()
}

fn ask(model: &str, text: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 12, "temperature": 0})
}

fn with(mut body: Value, extra: Value) -> Value {
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

async fn until<F: Future<Output = bool>>(what: &str, condition: impl Fn() -> F) {
    let began = Instant::now();
    while !condition().await {
        assert!(began.elapsed() < Duration::from_secs(20), "this never happened: {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

// ---------------------------------------------------------------- who may do what

#[tokio::test]
async fn nothing_but_the_health_check_works_without_the_token() {
    let runner = Runner::start().await;
    for (method, path) in [
        (Method::GET, "/v1/models"),
        (Method::POST, "/v1/chat/completions"),
        (Method::POST, "/v1/messages"),
        (Method::GET, "/api/tags"),
        (Method::GET, "/metrics"),
        (Method::GET, "/props"),
        (Method::GET, "/slots"),
        (Method::GET, "/api/v1/status"),
        (Method::GET, "/api/v1/token"),
        (Method::POST, "/api/v1/shutdown"),
        (Method::POST, "/api/v1/cluster/pair"),
    ] {
        let without = runner.plain(method.clone(), path).send().await.unwrap();
        assert_eq!(without.status(), 401, "{path}");
        let body: Value = without.json().await.unwrap();
        // Each API has its own form of errors.
        match path {
            "/api/tags" => assert!(body["error"].is_string()),
            "/v1/messages" => {
                assert_eq!((&body["type"], &body["error"]["type"]), (&json!("error"), &json!("authentication_error")))
            }
            _ => assert!(body["error"]["message"].as_str().unwrap().contains("token"), "{body}"),
        }
        let wrong = runner.plain(method, path).bearer_auth("0".repeat(64)).send().await.unwrap();
        assert_eq!(wrong.status(), 401, "{path}");
    }
    for path in ["/healthz", "/health"] {
        let health = runner.plain(Method::GET, path).send().await.unwrap();
        assert_eq!((health.status().as_u16(), health.json::<Value>().await.unwrap()), (200, json!({"status": "ok"})));
    }
    let by_key = runner.plain(Method::GET, "/v1/models").header("x-api-key", &runner.token).send().await.unwrap();
    assert_eq!(by_key.status(), 200);

    assert_eq!(runner.token.len(), 64);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |name: &str| std::fs::metadata(runner.dir.path().join(name)).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode("token"), mode("")), (0o600, 0o700));
    }
}

#[tokio::test]
async fn unknown_routes_and_methods_are_named() {
    let runner = Runner::start().await;
    let (status, body) = runner.fails(Method::GET, "/v1/nothing", Value::Null).await;
    assert_eq!((status, body["error"]["message"].as_str()), (404, Some("there is no route GET /v1/nothing")));
    assert_eq!(runner.fails(Method::DELETE, "/v1/chat/completions", Value::Null).await.0, 405);
    let broken = runner.plain(Method::POST, "/v1/chat/completions").bearer_auth(&runner.token).body("{");
    assert_eq!(broken.send().await.unwrap().status(), 400);
}

#[tokio::test]
async fn the_dashboard_is_complete_and_strict() {
    let runner = Runner::start().await;
    let load = async |path: &str| runner.plain(Method::GET, path).send().await.unwrap();
    let home = load("/").await;
    assert_eq!((home.status(), home.headers()["location"].to_str().unwrap()), (StatusCode::SEE_OTHER, "/ui"));

    for (path, kind, part) in [
        ("/ui", "text/html; charset=utf-8", "<title>Pengby Model Runner</title>"),
        ("/ui/app.css", "text/css; charset=utf-8", "#151413"),
        ("/ui/app.js", "text/javascript; charset=utf-8", "/v1/chat/completions"),
        ("/ui/icon.svg", "image/svg+xml", "<svg"),
    ] {
        let response = load(path).await;
        assert_eq!((response.status().as_u16(), response.headers()["content-type"].to_str().unwrap()), (200, kind));
        let policy = response.headers()["content-security-policy"].to_str().unwrap().to_owned();
        assert!(policy.starts_with("default-src 'none'; script-src 'self';") && !policy.contains("unsafe"));
        assert_eq!(response.headers()["x-content-type-options"], "nosniff");
        assert_eq!(response.headers()["x-frame-options"], "DENY");
        assert_eq!(response.headers()["referrer-policy"], "no-referrer");
        assert_eq!(response.headers()["cache-control"], "no-cache");
        let text = response.text().await.unwrap();
        assert!(text.contains(part), "{path}");
        // The policy would block these, and the dashboard would silently miss something.
        for forbidden in ["style=\"", "onclick=\"", "<script>", "innerHTML", "@import", "url(http"] {
            assert!(!text.contains(forbidden), "{path} has {forbidden}");
        }
        let elsewhere = text.split("https://").skip(1).chain(text.split("src=\"http").skip(1)).count();
        assert_eq!(elsewhere, 0, "{path} mentions another server");
    }
    let api = runner.send(Method::GET, "/api/v1/status", None).await;
    assert_eq!(api.headers()["cache-control"], "no-store");
    assert_eq!(api.headers()["x-content-type-options"], "nosniff");
}

#[tokio::test]
async fn a_browser_signs_in_and_other_pages_get_nothing() {
    let runner = Runner::start().await;
    let login = async |token: &str| {
        runner.plain(Method::POST, "/ui/session").json(&json!({"token": token})).send().await.unwrap()
    };
    assert_eq!(login("wrong").await.status(), 401);
    let answer = login(&runner.token).await;
    let cookie = answer.headers()["set-cookie"].to_str().unwrap().to_owned();
    assert!(cookie.contains("HttpOnly") && cookie.contains("SameSite=Strict") && !cookie.contains(&runner.token));
    let cookie = cookie.split(';').next().unwrap().to_owned();

    let status = async |headers: &[(&str, &str)]| {
        let mut request = runner.plain(Method::GET, "/api/v1/status").header("cookie", &cookie);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        request.send().await.unwrap().status().as_u16()
    };
    assert_eq!(status(&[("x-pengby-ui", "1")]).await, 200);
    assert_eq!(status(&[]).await, 403);
    assert_eq!(status(&[("x-pengby-ui", "1"), ("origin", "http://evil.example")]).await, 403);
    assert_eq!(status(&[("x-pengby-ui", "1"), ("host", "evil.example")]).await, 403);
    let page = runner.plain(Method::GET, "/ui").header("host", "evil.example").send().await.unwrap();
    assert_eq!(page.status(), 403);

    // `open` gives the browser a ticket instead of the token.
    let url = runner.post("/api/v1/ui/ticket", json!({})).await["url"].as_str().unwrap().to_owned();
    let redeem = async || runner.http.get(&url).send().await.unwrap();
    let first = redeem().await;
    assert_eq!((first.status(), &first.headers()["location"]), (StatusCode::SEE_OTHER, &"/ui".parse().unwrap()));
    assert!(first.headers().contains_key("set-cookie"));
    assert!(!redeem().await.headers().contains_key("set-cookie"));
}

// ---------------------------------------------------------------- OpenAI

#[tokio::test]
async fn openai_chat_answers_at_once_or_in_parts() {
    let runner = Runner::with_model().await;
    let models = runner.get("/v1/models").await;
    assert_eq!((&models["object"], &models["data"][0]["id"]), (&json!("list"), &json!("tiny:1")));

    let question = "Tell me something about the sea and the ships that cross it.";
    let whole = runner.post("/v1/chat/completions", ask("tiny:1", question)).await;
    let choice = &whole["choices"][0];
    let text = choice["message"]["content"].as_str().unwrap();
    assert_eq!(
        (text.len(), &choice["finish_reason"], &choice["message"]["role"]),
        (12, &json!("length"), &json!("assistant"))
    );
    assert_eq!((&whole["object"], &whole["usage"]["completion_tokens"]), (&json!("chat.completion"), &json!(12)));
    assert!(whole["timings"]["decode_tps"].as_f64().unwrap() > 0.0);

    let options = json!({"stream": true, "stream_options": {"include_usage": true}});
    let events = runner.events("/v1/chat/completions", with(ask("tiny", question), options)).await;
    assert_eq!(joined(&events, "/choices/0/delta/content"), text);
    assert_eq!(events[0].1["choices"][0]["delta"]["role"], "assistant");
    let [.., end, usage, done] = events.as_slice() else { panic!("too few events") };
    assert_eq!((&end.1["choices"][0]["finish_reason"], &done.1), (&json!("length"), &json!("[DONE]")));
    assert_eq!((&usage.1["choices"], &usage.1["usage"]["total_tokens"]), (&json!([]), &whole["usage"]["total_tokens"]));
    // The same question was computed before.
    assert!(usage.1["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 20);
    assert!(events.iter().all(|(_, data)| data["model"] == "tiny:1" || data == "[DONE]"));

    let (status, body) = runner.fails(Method::POST, "/v1/chat/completions", ask("missing", "x")).await;
    assert_eq!((status, &body["error"]["code"]), (404, &json!("model_not_found")));
    let (status, body) = runner.fails(Method::POST, "/v1/chat/completions", ask("tiny:1", &"long ".repeat(2000))).await;
    let error = &body["error"];
    assert_eq!((status, &error["code"]), (400, &json!("context_length_exceeded")));
    assert_eq!((&error["type"], &error["n_ctx"]), (&json!("invalid_request_error"), &json!(common::CONTEXT)));
    assert!(error["n_prompt_tokens"].as_u64().unwrap() > 10_000, "{body}");
    // Other errors have nothing to do with the context.
    let (_, body) = runner.fails(Method::POST, "/v1/chat/completions", with(ask("tiny:1", "x"), json!({"n": 2}))).await;
    assert!(body["error"].get("n_ctx").is_none() && body["error"].get("n_prompt_tokens").is_none(), "{body}");
}

#[tokio::test]
async fn a_stream_counts_its_tokens_if_it_is_asked_to() {
    let runner = Runner::with_model().await;
    let counted = json!({"stream": true, "timings_per_token": true});
    let events = runner.events("/v1/chat/completions", with(ask("tiny:1", "Hello"), counted)).await;
    let counts = |events: &[(String, Value)]| -> Vec<Value> {
        let parts = events
            .iter()
            .filter(|(_, data)| !data["choices"][0]["delta"]["content"].as_str().unwrap_or_default().is_empty());
        parts.map(|(_, data)| data["timings"]["predicted_n"].clone()).collect()
    };
    // Each token of this model is a letter.
    assert_eq!(counts(&events), (1..=12).map(|count| json!(count)).collect::<Vec<_>>());
    let end = events.iter().find(|(_, data)| data["choices"][0]["finish_reason"] == "length").unwrap();
    assert_eq!(end.1["timings"]["predicted_n"], 12);
    for wanted in [json!({"stream": true}), json!({"stream": true, "timings_per_token": false})] {
        let events = runner.events("/v1/chat/completions", with(ask("tiny:1", "Hello"), wanted)).await;
        let timed: Vec<_> = events.iter().filter(|(_, data)| data.get("timings").is_some()).collect();
        assert!(timed.len() == 1 && timed[0].1["timings"].get("predicted_n").is_none(), "{timed:?}");
    }
}

#[tokio::test]
async fn every_api_takes_images_for_a_model_that_can_see() {
    let runner = Runner::start().await;
    let [model, projector] = ["seeing.gguf", "sight.gguf"].map(|name| runner.dir.path().join(name));
    write_hybrid(&model, 7);
    write_projector(&projector, 5);
    assert_eq!(runner.get("/props").await["modalities"], json!({"vision": false}));
    let request = json!({"path": model, "id": "seeing:1", "mmproj": projector, "link": true});
    let installed = runner.post("/api/v1/models/import", request).await;
    assert_eq!(installed["capabilities"]["vision"], true);
    let names: Vec<_> =
        installed["files"].as_array().unwrap().iter().map(|file| file["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["seeing.gguf", "mmproj-sight.gguf"]);
    assert_eq!(runner.get("/props").await["modalities"], json!({"vision": true}));

    let data = BASE64_STANDARD.encode(picture(96, 96, 1));
    let url = format!("data:image/bmp;base64,{data}");
    let parts = json!([{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}]);
    let body = json!({"model": "seeing:1", "messages": [{"role": "user", "content": parts}], "max_tokens": 12, "temperature": 0,
                      "reasoning_effort": "none"});
    let answer = runner.post("/v1/chat/completions", body.clone()).await;
    let text = answer["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(text.len(), 12);
    assert_eq!(
        joined(
            &runner.events("/v1/chat/completions", with(body.clone(), json!({"stream": true}))).await,
            "/choices/0/delta/content"
        ),
        text
    );

    let source = json!({"type": "base64", "media_type": "image/bmp", "data": data});
    let parts = json!([{"type": "text", "text": "What is this?"}, {"type": "image", "source": source}]);
    let message = json!({"model": "seeing:1", "messages": [{"role": "user", "content": parts}], "max_tokens": 12, "temperature": 0});
    assert_eq!(runner.post("/v1/messages", message).await["content"][0]["text"], text);
    let chat = json!({"model": "seeing:1", "stream": false, "options": {"temperature": 0, "num_predict": 12}, "think": false,
                      "messages": [{"role": "user", "content": "What is this?", "images": [data]}]});
    assert_eq!(runner.post("/api/chat", chat).await["message"]["content"], text);
    let input = json!([{"role": "user", "content": [{"type": "input_text", "text": "What is this?"}, {"type": "input_image", "image_url": url}]}]);
    let response = json!({"model": "seeing:1", "input": input, "max_output_tokens": 12, "temperature": 0, "reasoning": {"effort": "none"}});
    assert_eq!(runner.post("/v1/responses", response).await["output"][0]["content"][0]["text"], text);
    assert_eq!(runner.get("/props").await["modalities"], json!({"vision": true}));

    // Nothing is fetched, and the model that was used last has no eyes.
    let mut remote = body.clone();
    remote["messages"][0]["content"][1]["image_url"]["url"] = json!("http://127.0.0.1:9/cat.png");
    let (status, refused) = runner.fails(Method::POST, "/v1/chat/completions", remote).await;
    assert_eq!((status, &refused["error"]["message"]), (400, &json!("images must be sent as base64 data URLs")));
    runner.install("tiny:1", 7).await;
    let (status, refused) =
        runner.fails(Method::POST, "/v1/chat/completions", with(body, json!({"model": "tiny:1"}))).await;
    assert_eq!((status, &refused["error"]["message"]), (400, &json!("image input is not supported by this model")));
    assert_eq!(runner.get("/props").await["modalities"], json!({"vision": false}));
}

// ---------------------------------------------------------------- models for the start

/// A worker that takes as long to tell about its model as the test wants.
async fn slow_worker() -> (String, Arc<Semaphore>) {
    let (asked, gate) = (Arc::new(AtomicBool::new(false)), Arc::new(Semaphore::new(0)));
    let wait = gate.clone();
    let models = move || {
        let (asked, gate) = (asked.clone(), wait.clone());
        async move {
            // The runner asks once before it listens. Only then it loads models.
            if asked.swap(true, Ordering::SeqCst) {
                let _ = gate.acquire().await.unwrap();
            }
            axum::Json(
                json!({"object": "list", "data": [{"id": "late-model", "object": "model", "max_model_len": 4096}]}),
            )
        }
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, Router::new().route("/v1/models", get(models))).await.unwrap() });
    (url, gate)
}

async fn health(runner: &Runner, path: &str) -> (u16, Value) {
    let response = runner.plain(Method::GET, path).send().await.unwrap();
    (response.status().as_u16(), response.json().await.unwrap())
}

#[tokio::test]
async fn a_runner_is_ready_once_its_models_are_loaded() {
    let (url, gate) = slow_worker().await;
    let change = |config: &mut ServerConfig| {
        config.overrides.worker_url = Some(url);
        config.preload = vec!["late-model".into()];
        config.idle_exit = Some(Duration::from_secs(1));
    };
    let runner = Runner::with(change).await;
    // It answers, but does not end because nobody has used it yet.
    for _ in 0..5 {
        assert_eq!(health(&runner, "/health").await, (503, json!({"status": "loading"})));
        assert_eq!(health(&runner, "/healthz").await, (200, json!({"status": "ok"})));
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    gate.add_permits(1);
    until("the runner is ready", async || health(&runner, "/health").await == (200, json!({"status": "ok"}))).await;
    assert!(runner.get("/api/ps").await["models"].to_string().contains("late-model"));
}

#[tokio::test]
async fn a_runner_that_is_stopped_while_it_loads_has_not_failed() {
    let (url, _gate) = slow_worker().await;
    let change = |config: &mut ServerConfig| {
        config.overrides.worker_url = Some(url);
        config.preload = vec!["late-model".into()];
    };
    let runner = Runner::with(change).await;
    assert_eq!(health(&runner, "/health").await.0, 503);
    runner.server.stopper().cancel();
    let ended = tokio::time::timeout(Duration::from_secs(20), runner.server.wait()).await;
    ended.expect("the server did not stop").unwrap();
}

/// Nothing is connected, so the server may have ended before anybody waits for that.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_start_is_reported_however_fast_the_server_ends() {
    let dir = tempfile::tempdir().unwrap();
    for round in 0..40 {
        let mut config = config(dir.path());
        config.preload = vec!["missing:1".into()];
        let server = Server::start(config).await.unwrap();
        let ended = tokio::time::timeout(Duration::from_secs(20), server.wait()).await;
        let result = ended.expect("the server did not stop");
        assert!(matches!(result, Err(ServerError::Preload { .. })), "round {round}: {result:?}");
    }
}

#[tokio::test]
async fn a_model_that_cannot_be_loaded_at_the_start_ends_the_runner() {
    let runner = Runner::with_model().await;
    let Runner { dir, server, .. } = runner;
    server.stop().await;
    let start = async |models: &[&str]| {
        let mut config = config(dir.path());
        config.preload = models.iter().map(|model| (*model).to_owned()).collect();
        Server::start(config).await.unwrap()
    };
    let server = start(&["tiny", "missing:1"]).await;
    let ended = tokio::time::timeout(Duration::from_secs(20), server.wait()).await.expect("the server did not stop");
    let error = ended.unwrap_err().to_string();
    assert!(error.contains("`missing:1` could not be loaded") && error.contains("is not installed"), "{error}");

    let server = start(&["tiny"]).await;
    let url = format!("http://{}", server.address());
    until("the model is loaded", async || reqwest::get(format!("{url}/health")).await.unwrap().status() == 200).await;
    let token = load_token(&dir.path().join("token")).unwrap();
    let slots = Client::new().get(format!("{url}/slots")).bearer_auth(token).send().await.unwrap();
    assert_eq!(
        slots.json::<Value>().await.unwrap()[0],
        json!({"id": 0, "n_ctx": common::CONTEXT, "is_processing": false})
    );
    server.stop().await;
}

#[tokio::test]
async fn openai_completions_take_several_prompts() {
    let runner = Runner::with_model().await;
    let body = json!({"model": "tiny:1", "prompt": ["One ", "Two "], "max_tokens": 5, "temperature": 0, "echo": true});
    let whole = runner.post("/v1/completions", body.clone()).await;
    let text = |n: usize| whole["choices"][n]["text"].as_str().unwrap();
    assert!(text(0).starts_with("One ") && text(1).starts_with("Two "));
    assert_eq!(
        (text(0).len(), &whole["choices"][1]["index"], &whole["usage"]["completion_tokens"]),
        (9, &json!(1), &json!(10))
    );

    let events = runner.events("/v1/completions", with(body, json!({"stream": true}))).await;
    let of = |n: u64| -> String {
        let mine = events.iter().filter(|(_, data)| data["choices"][0]["index"] == n);
        mine.filter_map(|(_, data)| data["choices"][0]["text"].as_str()).collect()
    };
    assert_eq!((of(0).as_str(), of(1).as_str()), (text(0), text(1)));
    assert_eq!(events.last().unwrap().1, "[DONE]");
}

#[tokio::test]
async fn thoughts_and_tool_calls_reach_every_api() {
    let worker = Worker::default();
    let runner = Runner::with_worker(&worker).await;
    assert_eq!(runner.get("/v1/models").await["data"][0]["id"], "big-model");
    assert_eq!(runner.get("/api/tags").await["models"][0]["name"], "big-model");
    let tools = json!({"tools": [
        {"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "wait"}},
    ]});

    // OpenAI
    let thought = runner.post("/v1/chat/completions", ask("big-model", "reason")).await;
    let message = &thought["choices"][0]["message"];
    assert_eq!((&message["reasoning_content"], &message["content"]), (&json!("Let me think."), &json!("Forty-two ü")));
    let called = runner.post("/v1/chat/completions", with(ask("big-model", "call"), tools.clone())).await;
    let choice = &called["choices"][0];
    let call = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!((&choice["finish_reason"], &call["name"]), (&json!("tool_calls"), &json!("look")));
    let arguments: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
    assert_eq!((arguments, choice["message"]["content"].is_null()), (json!({"place": "Porto"}), true));
    let streamed = with(with(ask("big-model", "call"), tools.clone()), json!({"stream": true}));
    let events = runner.events("/v1/chat/completions", streamed).await;
    // The worker's calls are only read at their end, but come in the same form as any other.
    let parts: Vec<_> = events.iter().filter_map(|(_, data)| data.pointer("/choices/0/delta/tool_calls/0")).collect();
    assert_eq!((parts.len(), &parts[2]["index"], &parts[2]["function"]["name"]), (4, &json!(1), &json!("wait")));
    let calls = streamed_calls(&events);
    assert_eq!((calls[0].1.as_str(), &calls[0].2), ("look", &json!({"place": "Porto"})));
    assert_eq!((calls[1].1.as_str(), &calls[1].2, calls.len()), ("wait", &json!({}), 2));

    // Anthropic
    let anthropic_tools = json!({"tools": [{"name": "look", "input_schema": {"type": "object"}}, {"name": "wait", "input_schema": {"type": "object"}}]});
    let thinking = json!({"thinking": {"type": "enabled", "budget_tokens": 1024}});
    let events = runner
        .events("/v1/messages", with(with(ask("big-model", "reason"), thinking.clone()), json!({"stream": true})))
        .await;
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).filter(|name| *name != "ping").collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );
    assert_eq!(joined(&events, "/delta/thinking"), "Let me think.");
    assert_eq!(joined(&events, "/delta/text"), "Forty-two ü");
    assert!(events.iter().all(|(name, data)| data["type"] == *name));
    let end = &events[events.len() - 2].1;
    assert_eq!((&end["delta"]["stop_reason"], end["usage"]["output_tokens"].as_u64()), (&json!("end_turn"), Some(7)));

    let events = runner
        .events("/v1/messages", with(with(ask("big-model", "call"), anthropic_tools.clone()), json!({"stream": true})))
        .await;
    let starts: Vec<_> =
        events.iter().filter(|(name, _)| name == "content_block_start").map(|(_, data)| data).collect();
    assert_eq!(
        (starts.len(), &starts[0]["content_block"]["type"], &starts[0]["content_block"]["name"]),
        (2, &json!("tool_use"), &json!("look"))
    );
    let parts: Value = serde_json::from_str(
        events.iter().find_map(|(_, data)| data.pointer("/delta/partial_json")?.as_str()).unwrap(),
    )
    .unwrap();
    assert_eq!(parts, json!({"place": "Porto"}));
    assert_eq!(events[events.len() - 2].1["delta"]["stop_reason"], "tool_use");

    let whole = runner.post("/v1/messages", with(ask("big-model", "call"), anthropic_tools)).await;
    assert_eq!((&whole["type"], &whole["stop_reason"]), (&json!("message"), &json!("tool_use")));
    assert_eq!(whole["content"][0]["input"], json!({"place": "Porto"}));
    // Thoughts only go to those who have asked for them.
    let whole = runner.post("/v1/messages", ask("big-model", "reason")).await;
    assert_eq!(whole["content"], json!([{"type": "text", "text": "Forty-two ü"}]));
    let whole = runner.post("/v1/messages", with(ask("big-model", "reason"), thinking)).await;
    assert_eq!(
        (&whole["content"][0]["type"], &whole["content"][0]["thinking"]),
        (&json!("thinking"), &json!("Let me think."))
    );

    // Ollama
    let whole =
        runner.post("/api/chat", with(with(ask("big-model", "call"), tools.clone()), json!({"stream": false}))).await;
    assert_eq!(whole["message"]["tool_calls"][0]["function"], json!({"name": "look", "arguments": {"place": "Porto"}}));
    // This API only knows whole calls, also if the runner reads them while they are written.
    let response = runner.send(Method::POST, "/api/chat", Some(with(ask("big-model", "raw"), tools.clone()))).await;
    let text = response.text().await.unwrap();
    let parts = text.lines().map(|line| serde_json::from_str::<Value>(line).unwrap());
    let calls: Vec<_> = parts.filter_map(|part| part["message"].get("tool_calls").cloned()).collect();
    assert_eq!((calls.len(), &calls[0][0]["function"]), (1, &json!({"name": "look", "arguments": {"a": 1}})));
    let whole = runner.post("/api/chat", with(ask("big-model", "reason"), json!({"stream": false}))).await;
    assert_eq!(
        (&whole["message"]["thinking"], &whole["message"]["content"]),
        (&json!("Let me think."), &json!("Forty-two ü"))
    );

    // Responses
    let request = json!({"model": "big-model", "input": "reason"});
    let whole = runner.post("/v1/responses", request.clone()).await;
    let kinds: Vec<_> = whole["output"].as_array().unwrap().iter().map(|item| item["type"].as_str().unwrap()).collect();
    assert_eq!((kinds, &whole["status"]), (vec!["reasoning", "message"], &json!("completed")));
    let events = runner.events("/v1/responses", with(request, json!({"stream": true}))).await;
    let text: String = events
        .iter()
        .filter(|(name, _)| name == "response.output_text.delta")
        .filter_map(|(_, data)| data["delta"].as_str())
        .collect();
    assert_eq!(
        (events[0].0.as_str(), text.as_str(), events.last().unwrap().0.as_str()),
        ("response.created", "Forty-two ü", "response.completed")
    );
}

/// Two tools that even the small model can call, since the engine only lets it write this.
fn simple_tools() -> [Value; 2] {
    let parameters = json!({"type": "object", "additionalProperties": false, "required": ["city", "days"],
        "properties": {"city": {"enum": ["Rome", "Oslo"]}, "days": {"type": "integer"}}});
    let tool = |name: &str| (name.to_owned(), parameters.clone());
    [tool("look"), tool("wait")].map(|(name, parameters)| json!({"name": name, "parameters": parameters}))
}

#[tokio::test]
async fn a_call_arrives_while_the_model_writes_it() {
    let runner = Runner::with_model().await;
    let check = |name: &str, arguments: &Value| {
        assert!(["look", "wait"].contains(&name), "{name}");
        assert!(["Rome", "Oslo"].contains(&arguments["city"].as_str().unwrap()), "{arguments}");
        assert!(arguments["days"].is_i64(), "{arguments}");
    };
    let stream = || json!({"stream": true});

    // OpenAI
    let tools: Vec<_> = simple_tools().iter().map(|tool| json!({"type": "function", "function": tool})).collect();
    let extra = json!({"tools": tools, "tool_choice": "required", "parallel_tool_calls": false, "max_tokens": 200});
    let request = with(ask("tiny:1", "Hello"), extra);
    let whole = runner.post("/v1/chat/completions", request.clone()).await;
    let choice = &whole["choices"][0];
    assert_eq!((&choice["finish_reason"], &choice["message"]["content"]), (&json!("tool_calls"), &Value::Null));
    let made = &choice["message"]["tool_calls"][0];
    let arguments: Value = serde_json::from_str(made["function"]["arguments"].as_str().unwrap()).unwrap();
    check(made["function"]["name"].as_str().unwrap(), &arguments);

    let events = runner.events("/v1/chat/completions", with(request.clone(), stream())).await;
    let parts = events.iter().filter(|(_, data)| data.pointer("/choices/0/delta/tool_calls").is_some()).count();
    let calls = streamed_calls(&events);
    // Each token of this model is a letter.
    assert!(parts > 10 && calls.len() == 1, "{parts} parts of {calls:?}");
    assert_eq!((&json!(calls[0].1), &calls[0].2), (&made["function"]["name"], &arguments));
    assert!(calls[0].0.starts_with("call_"));
    assert_eq!(events[events.len() - 2].1["choices"][0]["finish_reason"], "tool_calls");

    // Anthropic
    let tools = simple_tools().map(|tool| json!({"name": tool["name"], "input_schema": tool["parameters"]}));
    let extra = json!({"tools": tools, "tool_choice": {"type": "tool", "name": "wait"}, "max_tokens": 200});
    let events = runner.events("/v1/messages", with(with(ask("tiny:1", "Hello"), extra), stream())).await;
    let of = |kind: &str| events.iter().filter(|(name, _)| name == kind).map(|(_, data)| data).collect::<Vec<_>>();
    let (starts, parts, ends) = (of("content_block_start"), of("content_block_delta"), of("content_block_stop"));
    let block = &starts[0]["content_block"];
    assert_eq!((&block["type"], &block["name"], &block["input"]), (&json!("tool_use"), &json!("wait"), &json!({})));
    assert_eq!((starts.len(), ends.len()), (ends.len(), starts.len()));
    let of_first: Vec<_> = parts.iter().filter(|part| part["index"] == 0).collect();
    assert!(of_first.len() > 10 && of_first.iter().all(|part| part["delta"]["type"] == "input_json_delta"));
    let text: String = of_first.iter().filter_map(|part| part["delta"]["partial_json"].as_str()).collect();
    check("wait", &serde_json::from_str(&text).unwrap());

    // Responses
    let tools = simple_tools().map(|tool| with(tool, json!({"type": "function"})));
    let request = json!({"model": "tiny:1", "input": "Hello", "tools": tools, "max_output_tokens": 200, "temperature": 0,
        "tool_choice": {"type": "function", "name": "look"}, "stream": true});
    let events = runner.events("/v1/responses", request.clone()).await;
    let of =
        |kind: &str| events.iter().filter(|(name, _)| name.ends_with(kind)).map(|(_, data)| data).collect::<Vec<_>>();
    let (added, parts) = (of("output_item.added"), of("function_call_arguments.delta"));
    let item = &added[0]["item"];
    assert_eq!(
        (&item["type"], &item["name"], &item["arguments"]),
        (&json!("function_call"), &json!("look"), &json!(""))
    );
    let of_first: Vec<_> = parts.iter().filter(|part| part["item_id"] == item["id"]).collect();
    let text: String = of_first.iter().filter_map(|part| part["delta"].as_str()).collect();
    assert!(of_first.len() > 10 && of_first.iter().all(|part| part["output_index"] == 0));
    check("look", &serde_json::from_str(&text).unwrap());
    assert_eq!(of("function_call_arguments.done")[0]["arguments"], text);
    let done = &of("output_item.done")[0]["item"];
    assert_eq!((&done["id"], &done["call_id"], &done["arguments"]), (&item["id"], &item["call_id"], &json!(text)));
    assert!(done.get("status").is_none());
    for (number, (_, data)) in events.iter().enumerate() {
        assert_eq!(data["sequence_number"], number);
    }
}

#[tokio::test]
async fn a_call_that_reaches_the_limit_is_not_complete() {
    let runner = Runner::with_model().await;
    let tools: Vec<_> = simple_tools().iter().map(|tool| json!({"type": "function", "function": tool})).collect();
    let choice = json!({"type": "function", "function": {"name": "look"}});
    let request = with(ask("tiny:1", "Hello"), json!({"tools": tools, "tool_choice": choice}));
    let whole = runner.post("/v1/chat/completions", request.clone()).await;
    let answer = &whole["choices"][0];
    assert_eq!((&answer["finish_reason"], answer["message"].get("tool_calls")), (&json!("length"), None));
    let events = runner.events("/v1/chat/completions", with(request, json!({"stream": true}))).await;
    assert_eq!(events[events.len() - 2].1["choices"][0]["finish_reason"], "length");

    let tools = simple_tools().map(|tool| json!({"name": tool["name"], "input_schema": tool["parameters"]}));
    let extra = json!({"tools": tools, "tool_choice": {"type": "tool", "name": "look"}, "stream": true});
    let events = runner.events("/v1/messages", with(ask("tiny:1", "Hello"), extra)).await;
    let names: Vec<_> = events.iter().rev().take(3).map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["message_stop", "message_delta", "content_block_stop"]);
    assert_eq!(events[events.len() - 2].1["delta"]["stop_reason"], "max_tokens");

    let tools = simple_tools().map(|tool| with(tool, json!({"type": "function"})));
    let request = json!({"model": "tiny:1", "input": "Hello", "tools": tools, "max_output_tokens": 12, "temperature": 0,
        "tool_choice": {"type": "function", "name": "look"}, "stream": true});
    let events = runner.events("/v1/responses", request).await;
    let (name, last) = events.last().unwrap();
    assert_eq!(
        (name.as_str(), &last["response"]["output"][0]["status"]),
        ("response.incomplete", &json!("incomplete"))
    );
    assert!(events.iter().all(|(name, _)| !name.ends_with("arguments.done")));
}

#[tokio::test]
async fn failures_in_the_middle_of_an_answer_are_reported() {
    let runner = Runner::with_worker(&Worker::default()).await;
    let stream = json!({"stream": true});
    let events = runner.events("/v1/chat/completions", with(ask("big-model", "fail"), stream.clone())).await;
    assert!(events.last().unwrap().1["error"]["message"].as_str().unwrap().contains("CUDA out of memory"));
    let events = runner.events("/v1/messages", with(ask("big-model", "fail"), stream)).await;
    assert_eq!((events.last().unwrap().0.as_str(), &events.last().unwrap().1["type"]), ("error", &json!("error")));
    let (status, _) = runner.fails(Method::POST, "/v1/chat/completions", ask("big-model", "too long")).await;
    assert_eq!(status, 400);
}

#[tokio::test]
async fn an_answer_ends_when_the_client_leaves() {
    let worker = Worker::default();
    let runner = Runner::with_worker(&worker).await;
    let mut response = runner
        .send(Method::POST, "/v1/chat/completions", Some(with(ask("big-model", "endless"), json!({"stream": true}))))
        .await;
    assert!(response.chunk().await.unwrap().is_some());
    drop(response);
    tokio::time::timeout(Duration::from_secs(5), worker.left.cancelled()).await.expect("the worker was not told");
    until("the request is counted", async || runner.get("/api/v1/activity").await["cancelled"] == 1).await;
    // Also when it waits for the whole answer.
    let slow = runner.plain(Method::POST, "/v1/chat/completions").bearer_auth(&runner.token);
    let slow = slow.json(&ask("big-model", "endless")).timeout(Duration::from_millis(300)).send().await;
    assert!(slow.unwrap_err().is_timeout());
    until("both are counted", async || runner.get("/api/v1/activity").await["cancelled"] == 2).await;
    until("nothing runs", async || runner.get("/api/v1/status").await["active_requests"] == 0).await;
}

#[tokio::test]
async fn embeddings_come_as_numbers_or_base64() {
    let runner = Runner::with_worker(&Worker::default()).await;
    let request = json!({"model": "big-model", "input": ["a", "b"]});
    let vectors = runner.post("/v1/embeddings", request.clone()).await;
    assert_eq!((vectors["data"].as_array().unwrap().len(), &vectors["data"][1]["index"]), (2, &json!(1)));
    let first: Vec<f64> = serde_json::from_value(vectors["data"][0]["embedding"].clone()).unwrap();
    assert_eq!(first.len(), 2);
    let packed = runner.post("/v1/embeddings", with(request, json!({"encoding_format": "base64"}))).await;
    use base64::Engine;
    let bytes =
        base64::engine::general_purpose::STANDARD.decode(packed["data"][0]["embedding"].as_str().unwrap()).unwrap();
    let floats: Vec<f64> = bytes.chunks(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap()))).collect();
    assert!(floats.iter().zip(&first).all(|(a, b)| (a - b).abs() < 1e-6), "{floats:?} {first:?}");
}

// ---------------------------------------------------------------- Anthropic and Ollama

#[tokio::test]
async fn anthropic_messages_run_on_a_local_model() {
    let runner = Runner::with_model().await;
    let request = with(ask("tiny:1", "Hello there"), json!({"system": "Be kind."}));
    let whole = runner.post("/v1/messages", request.clone()).await;
    assert_eq!((&whole["role"], &whole["stop_reason"]), (&json!("assistant"), &json!("max_tokens")));
    let text = whole["content"][0]["text"].as_str().unwrap();
    let events = runner.events("/v1/messages", with(request, json!({"stream": true}))).await;
    assert_eq!(joined(&events, "/delta/text"), text);
    let started = &events[0].1["message"];
    assert_eq!((&started["content"], &started["stop_reason"]), (&json!([]), &Value::Null));
    // What came from the cache is counted apart from the rest.
    let usage = |name: &str| started["usage"][name].as_u64().unwrap();
    assert!(usage("cache_read_input_tokens") > 0);
    assert_eq!(
        usage("input_tokens") + usage("cache_read_input_tokens"),
        whole["usage"]["input_tokens"].as_u64().unwrap()
    );
    let (status, body) = runner.fails(Method::POST, "/v1/messages", ask("missing", "x")).await;
    assert_eq!((status, &body["type"], &body["error"]["type"]), (404, &json!("error"), &json!("not_found_error")));
}

#[tokio::test]
async fn ollama_clients_work() {
    let runner = Runner::with_model().await;
    let tags = runner.get("/api/tags").await;
    assert_eq!(
        (&tags["models"][0]["name"], &tags["models"][0]["details"]["format"]),
        (&json!("tiny:1"), &json!("gguf"))
    );
    assert!(tags["models"][0]["size"].as_u64().unwrap() > 0);
    assert!(runner.get("/api/version").await["version"].is_string());
    let shown = runner.post("/api/show", json!({"model": "tiny:1"})).await;
    assert_eq!(shown["details"]["family"], "qwen2");
    assert_eq!(runner.get("/api/ps").await["models"], json!([]));

    let lines = async |path: &str, body: Value| -> Vec<Value> {
        let response = runner.send(Method::POST, path, Some(body)).await;
        assert_eq!(response.headers()["content-type"], "application/x-ndjson");
        response.text().await.unwrap().lines().map(|line| serde_json::from_str(line).unwrap()).collect()
    };
    let options = json!({"options": {"num_predict": 6, "temperature": 0}});
    let parts = lines(
        "/api/chat",
        with(json!({"model": "tiny:1", "messages": [{"role": "user", "content": "Hi"}]}), options.clone()),
    )
    .await;
    let text: String = parts.iter().filter_map(|part| part["message"]["content"].as_str()).collect();
    let end = parts.last().unwrap();
    assert_eq!(
        (text.len(), &end["done"], &end["done_reason"], &end["eval_count"]),
        (6, &json!(true), &json!("length"), &json!(6))
    );
    let parts = lines("/api/generate", with(json!({"model": "tiny:1", "prompt": "Hi", "raw": true}), options)).await;
    let text: String = parts.iter().filter_map(|part| part["response"].as_str()).collect();
    assert_eq!(text.len(), 6);
    assert_eq!(runner.get("/api/ps").await["models"][0]["name"], "tiny:1");
    // An empty request with this option unloads the model.
    runner.post("/api/generate", json!({"model": "tiny:1", "keep_alive": 0})).await;
    until("the model is unloaded", async || runner.get("/api/ps").await["models"] == json!([])).await;
    let (status, body) = runner.fails(Method::POST, "/api/chat", json!({"model": "missing", "messages": []})).await;
    assert!(status == 404 && body["error"].is_string());
}

// ---------------------------------------------------------------- management

/// A hub with one model, whose file it also serves.
async fn hub(file: Vec<u8>) -> String {
    use sha2::{Digest, Sha256};
    let checksum = hex::encode(Sha256::digest(&file));
    let catalog = json!({"models": [{
        "id": "sample:tiny", "name": "Sample", "family": "sample", "tier": "fast", "capabilities": {"tools": true},
        "parameters": 100_000, "context_length": 2048, "license": "MIT",
        "variants": [{"format": "gguf", "quantization": "F32", "architecture": "qwen2", "repo": "sample/tiny-gguf",
                      "revision": "a".repeat(40), "total_bytes": file.len(),
                      "files": [{"name": "tiny.gguf", "size": file.len(), "sha256": checksum}]}]}]});
    let catalog = catalog.to_string();
    let info = json!({"sha": "b".repeat(40)}).to_string();
    let tree = json!([{"type": "file", "path": "tiny.gguf", "size": file.len(), "lfs": {"oid": checksum}}]).to_string();
    let app = Router::new()
        .route("/catalog", get(async move || catalog))
        .route("/api/models/some/repo", get(async move || info))
        .route("/api/models/some/repo/tree/{revision}", get(async move || tree))
        .fallback(async move |uri: Uri| {
            if uri.path().ends_with("/tiny.gguf") {
                (StatusCode::OK, file)
            } else {
                (StatusCode::NOT_FOUND, Vec::new())
            }
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{address}")
}

#[tokio::test]
async fn a_model_is_pulled_used_and_deleted() {
    let folder = tempfile::tempdir().unwrap();
    write_gguf(&folder.path().join("tiny.gguf"), 3);
    let hub = hub(std::fs::read(folder.path().join("tiny.gguf")).unwrap()).await;
    let runner = Runner::with(|config| {
        config.hub = HubConfig { hub_url: format!("{hub}/catalog"), weights_url: hub, token: None };
    })
    .await;
    let catalog = runner.get("/api/v1/catalog").await;
    let entry = async || {
        let models = runner.get("/api/v1/catalog").await["models"].as_array().unwrap().clone();
        models.into_iter().find(|model| model["id"] == "sample:tiny").unwrap()
    };
    assert_eq!((&catalog["from_hub"], &entry().await["installed"]), (&json!(true), &json!(false)));
    // It is small enough for every computer, but only a GPU makes it fast.
    let gpus = runner.get("/api/v1/hardware").await["gpus"].as_array().unwrap().clone();
    let has_gpu = gpus.iter().any(|gpu| gpu["memory_total_bytes"].as_u64() > Some(0));
    assert_eq!(
        (&entry().await["choice"]["quantization"], &entry().await["fit"]["verdict"]),
        (&json!("F32"), &json!(if has_gpu { "fits_fast" } else { "fits_tight" }))
    );

    let pulled = runner.send(Method::POST, "/api/v1/models/pull", Some(json!({"model": "sample:tiny"}))).await;
    assert_eq!(
        (pulled.status(), pulled.json::<Value>().await.unwrap()["model_id"].clone()),
        (StatusCode::ACCEPTED, json!("sample:tiny"))
    );
    until("the download is complete", async || {
        let downloads = runner.get("/api/v1/downloads").await;
        assert_ne!(downloads[0]["state"], "failed", "{downloads}");
        downloads[0]["state"] == "completed"
    })
    .await;
    assert_eq!(entry().await["installed"], true);
    assert_eq!(runner.post("/v1/chat/completions", ask("sample:tiny", "Hi")).await["usage"]["completion_tokens"], 12);
    let models = runner.get("/api/v1/models").await;
    assert_eq!(
        (&models["models"][0]["loaded"]["id"], &models["models"][0]["engine"]),
        (&json!("sample:tiny"), &json!("ggml"))
    );

    assert_eq!(runner.post("/api/v1/models/sample:tiny/unload", json!({})).await, json!({"unloaded": true}));
    assert_eq!(runner.get("/api/v1/status").await["loaded_models"], json!([]));
    assert_eq!(runner.delete("/api/v1/models/sample%3Atiny").await, json!({"deleted": "sample:tiny", "copies": 1}));
    assert_eq!(runner.fails(Method::DELETE, "/api/v1/models/sample:tiny", Value::Null).await.0, 404);
    assert_eq!(runner.fails(Method::POST, "/api/v1/models/pull", json!({"model": "no-such-model"})).await.0, 404);
    assert_eq!(runner.fails(Method::DELETE, "/api/v1/downloads/nothing", Value::Null).await.0, 404);

    // Ollama's route follows the same download to its end.
    let progress =
        runner.send(Method::POST, "/api/pull", Some(json!({"model": "sample:tiny"}))).await.text().await.unwrap();
    assert!(progress.lines().last().unwrap().contains("success"), "{progress}");

    // Names of repositories have a slash, also in paths.
    let progress =
        runner.send(Method::POST, "/api/pull", Some(json!({"model": "hf:some/repo"}))).await.text().await.unwrap();
    assert!(progress.lines().last().unwrap().contains("success"), "{progress}");
    assert_eq!(runner.post("/api/v1/models/hf%3Asome%2Frepo/unload", json!({})).await, json!({"unloaded": false}));
    assert_eq!(runner.delete("/api/v1/models/hf%3Asome%2Frepo").await["deleted"], "hf:some/repo");
}

#[tokio::test]
async fn status_activity_and_cache_follow_the_requests() {
    let runner = Runner::with_model().await;
    let status = runner.get("/api/v1/status").await;
    assert_eq!(
        (&status["listen"], &status["engine_choice"]),
        (&json!(runner.server.address().to_string()), &json!("auto"))
    );
    let hardware = runner.get("/api/v1/hardware").await;
    assert!(hardware["memory"]["total_bytes"].as_u64().unwrap() > 1 << 30);
    let catalog = runner.get("/api/v1/catalog").await;
    assert_eq!((&catalog["from_hub"], catalog["models"].as_array().unwrap().len()), (&json!(false), 19));
    // The engine is one that reads the files which a pull downloads.
    for model in catalog["models"].as_array().unwrap() {
        let (format, engine) = (&model["choice"]["format"], model["fit"]["recommended_engine"].as_str().unwrap());
        assert_eq!(format == "mlx", engine == "mlx", "{}: {engine} for {format}", model["id"]);
    }
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let engine = |id: &str| {
            let model = catalog["models"].as_array().unwrap().iter().find(|model| model["id"] == id).unwrap();
            model["fit"]["recommended_engine"].clone()
        };
        assert_eq!((engine("qwen3:8b"), engine("gemma3:4b")), (json!("mlx"), json!("ggml")));
    }

    let secret = "The password of the lighthouse is swordfish.";
    for _ in 0..2 {
        runner.post("/v1/chat/completions", ask("tiny:1", secret)).await;
    }
    let activity = runner.get("/api/v1/activity?range=7d").await;
    assert_eq!((&activity["requests"], &activity["completion_tokens"]), (&json!(2), &json!(24)));
    let timeline = activity["timeline"].as_array().unwrap();
    assert_eq!((timeline.len(), &timeline.last().unwrap()["requests"]), (28, &json!(2)));
    assert_eq!(
        (&activity["by_model"][0]["model_id"], activity["recent"].as_array().unwrap().len()),
        (&json!("tiny:1"), 2)
    );
    assert_eq!(runner.fails(Method::GET, "/api/v1/activity?range=1y", Value::Null).await.0, 400);
    let cache = runner.get("/api/v1/cache").await;
    assert_eq!((&cache["hits"], &cache["misses"]), (&json!(1), &json!(1)));
    assert!(cache["total_saved_prompt_tokens"].as_u64().unwrap() > 20, "{cache}");

    let metrics = runner.send(Method::GET, "/metrics", None).await;
    assert!(metrics.headers()["content-type"].to_str().unwrap().starts_with("text/plain; version=0.0.4"));
    let metrics = metrics.text().await.unwrap();
    assert!(metrics.contains("pengby_runner_requests_total{status=\"ok\"} 2\n"), "{metrics}");
    assert!(metrics.contains("pengby_runner_tokens_total{model=\"tiny:1\",kind=\"completion\"} 24\n"));

    // The words of a conversation are in none of the files.
    let mut files = vec![runner.dir.path().to_path_buf()];
    while let Some(path) = files.pop() {
        if path.is_dir() {
            files.extend(std::fs::read_dir(path).unwrap().map(|entry| entry.unwrap().path()));
        } else {
            let bytes = std::fs::read(&path).unwrap();
            assert!(!bytes.windows(9).any(|part| part == b"swordfish"), "{} has the prompt", path.display());
        }
    }
    assert_eq!(runner.delete("/api/v1/activity").await["deleted"], 2);
    assert_eq!(runner.get("/api/v1/activity").await["requests"], 0);
    let cleared = runner.delete("/api/v1/cache").await;
    assert_eq!((&cleared["entry_count"], &cleared["ram_used_bytes"]), (&json!(0), &json!(0)));
}

#[tokio::test]
async fn a_benchmark_measures_new_prompts_of_the_wanted_length() {
    let runner = Runner::with_model().await;
    let request = json!({"model": "tiny:1", "prompt_tokens": 200, "output_tokens": 20, "repeats": 2, "concurrency": 2});
    let result = runner.post("/api/v1/bench", request.clone()).await;
    assert_eq!(
        (&result["engine"], &result["output_tokens"], &result["concurrency"]),
        (&json!("ggml"), &json!(20), &json!(2))
    );
    let prompt = result["prompt_tokens"].as_u64().unwrap();
    assert!((170..=230).contains(&prompt), "{prompt}");
    assert_eq!(result["samples"].as_array().unwrap().len(), 2);
    for name in ["median_ttft_ms", "median_prefill_tps", "median_decode_tps", "load_ms"] {
        assert!(result[name].as_f64().unwrap() > 0.0, "{name}: {result}");
    }
    let recent = runner.get("/api/v1/activity").await;
    // A warm-up, and two times two requests. Only the first few tokens may repeat.
    assert_eq!(recent["requests"], 5);
    assert!(recent["cached_tokens"].as_u64().unwrap() < 5 * 32, "{recent}");
    assert_eq!(runner.fails(Method::POST, "/api/v1/bench", with(request, json!({"repeats": 0}))).await.0, 400);
    assert_eq!(runner.fails(Method::POST, "/api/v1/bench", json!({"model": "missing"})).await.0, 404);
}

#[tokio::test]
async fn settings_apply_at_once_and_survive_a_restart() {
    let runner = Runner::with_model().await;
    let change = json!({"keep_alive_seconds": -1, "ram_cache_bytes": 1 << 20, "ssd_cache_bytes": 0, "hub_url": "http://127.0.0.1:9/x"});
    let settings = runner.post("/api/v1/settings", change).await;
    assert_eq!((&settings["keep_alive_seconds"], &settings["ram_cache_bytes"]), (&Value::Null, &json!(1 << 20)));
    assert_eq!(runner.get("/api/v1/cache").await["ram_budget_bytes"], 1 << 20);
    assert_eq!(runner.post("/api/v1/engines", json!({"engine": "ggml"})).await["choice"], "ggml");
    assert_eq!(runner.fails(Method::POST, "/api/v1/settings", json!({"hub_url": "ftp://x"})).await.0, 400);
    assert_eq!(runner.fails(Method::POST, "/api/v1/settings", json!({"unknown": 1})).await.0, 400);
    assert_eq!(runner.fails(Method::POST, "/api/v1/engines", json!({"engine": "warp"})).await.0, 400);

    // A worker is only attached if it answers. This one wants a key.
    let url = worker::serve(Worker::default()).await;
    let (status, body) = runner.fails(Method::POST, "/api/v1/settings", json!({"worker_url": url})).await;
    assert_eq!((status, &body["error"]["code"]), (502, &json!("worker_failed")));
    assert_eq!(runner.get("/api/v1/settings").await["worker_url"], Value::Null);

    let Runner { dir, server, .. } = runner;
    server.stop().await;
    assert!(!dir.path().join("runner.json").exists());
    let again = Server::start(config(dir.path())).await.unwrap();
    let token = load_token(&dir.path().join("token")).unwrap();
    let settings = Client::new().get(format!("http://{}/api/v1/settings", again.address())).bearer_auth(token);
    let settings: Value = settings.send().await.unwrap().json().await.unwrap();
    assert_eq!((&settings["engine"], &settings["keep_alive_seconds"]), (&json!("ggml"), &Value::Null));
    assert_eq!(settings["hub_url"], "http://127.0.0.1:9/x");
}

#[tokio::test]
async fn a_worker_is_attached_and_detached_while_the_server_runs() {
    let runner = Runner::with(|config| config.worker.key = Some(worker::KEY.into())).await;
    let question = ask("big-model", "reason");
    assert_eq!(runner.fails(Method::POST, "/v1/chat/completions", question.clone()).await.0, 404);
    let url = worker::serve(Worker::default()).await;
    assert_eq!(runner.post("/api/v1/settings", json!({"worker_url": url})).await["worker_url"], url);
    assert_eq!(runner.get("/api/v1/models").await["remote"][0], json!({"id": "big-model", "peers": ["vLLM"]}));
    // Programs for Ollama see it too, after the installed ones and only once.
    let names = async || -> Vec<String> {
        let tags = runner.get("/api/tags").await;
        tags["models"].as_array().unwrap().iter().map(|model| model["name"].as_str().unwrap().into()).collect()
    };
    assert_eq!(names().await, ["big-model", "small-model"]);
    assert_eq!(runner.post("/api/show", json!({"model": "big-model"})).await["capabilities"], json!(["completion"]));
    runner.install("tiny:1", 7).await;
    assert_eq!(names().await, ["tiny:1", "big-model", "small-model"]);
    runner.install("Big-Model", 8).await;
    assert_eq!(names().await.iter().filter(|name| name.eq_ignore_ascii_case("big-model")).count(), 1);
    assert_eq!(runner.send(Method::DELETE, "/api/v1/models/Big-Model", None).await.status().as_u16() / 100, 2);
    assert_eq!(runner.post("/v1/chat/completions", question.clone()).await["model"], "big-model");
    runner.post("/api/v1/settings", json!({"worker_url": ""})).await;
    assert_eq!(runner.fails(Method::POST, "/v1/chat/completions", question).await.0, 404);
    assert_eq!(names().await, ["tiny:1"]);
}

#[tokio::test]
async fn one_home_has_one_server_and_only_with_a_token_for_others() {
    let runner = Runner::start().await;
    let running = RunningServer::find(runner.dir.path()).unwrap();
    assert_eq!((running.pid, running.url), (std::process::id(), runner.url("")));
    let second = Server::start(config(runner.dir.path())).await.err().unwrap();
    assert!(second.to_string().contains(&runner.url("")), "{second}");

    let dir = tempfile::tempdir().unwrap();
    let mut open = config(dir.path());
    open.require_token = false;
    open.listen = SocketAddr::from(([0, 0, 0, 0], 0));
    assert!(matches!(Server::start(open.clone()).await, Err(ServerError::OpenToAll(_))));
    open.listen = SocketAddr::from(([127, 0, 0, 1], 0));
    let server = Server::start(open).await.unwrap();
    let url = format!("http://{}/v1/models", server.address());
    assert_eq!(runner.http.get(&url).send().await.unwrap().status(), 200);
    assert_eq!(runner.http.get(&url).header("origin", "http://evil.example").send().await.unwrap().status(), 403);

    runner.post("/api/v1/shutdown", json!({})).await;
    let Runner { dir, server, .. } = runner;
    let left = std::fs::read(dir.path().join("runner.json")).unwrap();
    tokio::time::timeout(Duration::from_secs(10), server.wait()).await.expect("the server did not stop").unwrap();
    // A file that a crash has left behind is not taken for a server.
    std::fs::write(dir.path().join("runner.json"), left).unwrap();
    assert_eq!(RunningServer::find(dir.path()), None);
}

#[tokio::test]
async fn slots_show_what_is_in_use() {
    let runner = Runner::with(|config| {
        (config.ggml.slots, config.mlx.slots, config.ggml.context_length) = (3, 3, Some(1024));
    })
    .await;
    let props = json!({
        "default_generation_settings": {"n_ctx": 1024}, "total_slots": 3, "modalities": {"vision": false},
    });
    let slots = |working: usize| -> Value {
        (0..3).map(|id| json!({"id": id, "n_ctx": 1024, "is_processing": id < working})).collect()
    };
    // Nothing is loaded yet, so this is what a model will get.
    assert_eq!((runner.get("/props").await, runner.get("/slots").await), (props.clone(), slots(0)));
    runner.install("tiny:1", 7).await;
    runner.post("/v1/chat/completions", ask("tiny:1", "Hello")).await;
    assert_eq!((runner.get("/props").await, runner.get("/slots").await), (props, slots(0)));

    // Two answers begin, and nobody reads on. They hold their slots until the client leaves.
    let long = with(ask("tiny:1", "Tell me more"), json!({"stream": true, "max_tokens": 900}));
    let first = runner.send(Method::POST, "/v1/chat/completions", Some(long.clone())).await;
    let second = runner.send(Method::POST, "/v1/chat/completions", Some(long)).await;
    assert!(
        runner.get("/slots").await == slots(2) || runner.get("/api/v1/activity").await["requests"].as_u64() > Some(1)
    );
    drop((first, second));
    until("all slots are free", async || runner.get("/slots").await == slots(0)).await;
}

#[tokio::test]
async fn a_server_without_a_limit_stays() {
    let runner = Runner::with(|config| config.idle_exit = Some(Duration::ZERO)).await;
    assert_eq!(runner.get("/props").await["default_generation_settings"], json!({"n_ctx": null}));
    assert_eq!(runner.get("/slots").await[0], json!({"id": 0, "n_ctx": null, "is_processing": false}));
    tokio::time::sleep(Duration::from_millis(1500)).await;
    runner.get("/api/v1/status").await;
}

#[tokio::test]
async fn an_unused_server_ends_itself() {
    // Requests keep it alive for longer than that. A busy computer may delay some of them.
    let runner = Runner::with(|config| config.idle_exit = Some(Duration::from_secs(2))).await;
    for _ in 0..12 {
        tokio::time::sleep(Duration::from_millis(250)).await;
        runner.get("/api/v1/status").await;
    }
    tokio::time::timeout(Duration::from_secs(10), runner.server.wait())
        .await
        .expect("the server did not stop")
        .unwrap();
}

// ---------------------------------------------------------------- cluster and cloud

#[tokio::test]
async fn two_servers_pair_and_share_a_model() {
    let (a, b) = tokio::join!(
        Runner::with(|config| config.cluster.name = "alpha".into()),
        Runner::with(|config| config.cluster.name = "beta".into())
    );
    let state = a.get("/api/v1/cluster/state").await;
    assert_eq!((&state["enabled"], &state["node_name"]), (&json!(false), &json!("alpha")));
    assert!(a.fails(Method::POST, "/api/v1/cluster/pair", json!({})).await.0 >= 400);
    for runner in [&a, &b] {
        assert_eq!(runner.post("/api/v1/cluster/enable", json!({})).await["enabled"], true);
    }
    let window = a.post("/api/v1/cluster/pair", json!({})).await["pairing"].clone();
    let pin = window["pin"].as_str().unwrap();
    assert!(pin.len() == 6 && pin.bytes().all(|digit| digit.is_ascii_digit()));
    let address = a.get("/api/v1/cluster/state").await["address"].as_str().unwrap().to_owned();
    assert_eq!(address, a.server.cluster_address().unwrap().to_string());
    let wrong = if pin == "000000" { "000001" } else { "000000" };
    let join = |pin: &str| json!({"target": address, "pin": pin});
    assert_eq!(b.fails(Method::POST, "/api/v1/cluster/pair", join(wrong)).await.0, 403);
    assert_eq!(b.fails(Method::POST, "/api/v1/cluster/pair", json!({"target": address})).await.0, 400);
    assert_eq!(b.post("/api/v1/cluster/pair", join(pin)).await["peers"][0]["name"], "alpha");
    until("alpha sees beta", async || a.get("/api/v1/cluster/state").await["peers"][0]["health"] == "online").await;
    assert_eq!(a.get("/api/v1/cluster/discover").await, json!([]));

    a.install("shared:1", 9).await;
    // Beta does not have the model, so alpha answers.
    until("beta knows the model", async || b.get("/api/v1/models").await["remote"][0]["id"] == "shared:1").await;
    let tag = b.get("/api/tags").await["models"][0].clone();
    assert_eq!((&tag["name"], &tag["details"]["format"]), (&json!("shared:1"), &json!("gguf")));
    let answer = b.send(Method::POST, "/v1/chat/completions", Some(ask("shared:1", "Hello"))).await;
    assert_eq!((answer.status(), &answer.headers()["x-runner-peer"]), (StatusCode::OK, &"alpha".parse().unwrap()));
    let text = answer.json::<Value>().await.unwrap()["choices"][0]["message"]["content"].clone();

    let sent = a.send(Method::POST, "/api/v1/cluster/send", Some(json!({"model": "shared:1", "peer": "beta"}))).await;
    assert_eq!(sent.status(), StatusCode::ACCEPTED);
    until("beta has the model", async || b.get("/api/v1/models").await["models"][0]["id"] == "shared:1").await;
    let place = json!({"model": "shared:1", "placement": {"policy": "local_only"}});
    b.post("/api/v1/cluster/placement", place).await;
    assert_eq!(b.get("/api/v1/models").await["models"][0]["placement"], json!({"policy": "local_only"}));
    let answer = b.send(Method::POST, "/v1/chat/completions", Some(ask("shared:1", "Hello"))).await;
    assert!(!answer.headers().contains_key("x-runner-peer"));
    assert_eq!(answer.json::<Value>().await.unwrap()["choices"][0]["message"]["content"], text);

    assert_eq!(b.post("/api/v1/cluster/unpair", json!({"peer": "alpha"})).await["peers"], json!([]));
    assert_eq!(b.fails(Method::POST, "/api/v1/cluster/unpair", json!({"peer": "alpha"})).await.0, 404);
    assert_eq!(b.post("/api/v1/cluster/disable", json!({})).await["enabled"], false);
}

#[tokio::test]
async fn the_cloud_is_only_joined_over_an_encrypted_link() {
    let runner = Runner::start().await;
    assert_eq!(runner.get("/api/v1/cloud/status").await["state"], "disconnected");
    let join = |url: &str| json!({"url": url, "key": "k", "models": []});
    assert_eq!(runner.fails(Method::POST, "/api/v1/cloud/join", join("ws://cloud.example/x")).await.0, 400);
    assert!(runner.fails(Method::POST, "/api/v1/cloud/pause", json!({})).await.0 >= 400);
    // Nothing answers there, but the runner has joined and goes on to try.
    runner.post("/api/v1/cloud/join", join("ws://127.0.0.1:9/x")).await;
    until("a problem is shown", async || runner.get("/api/v1/cloud/status").await["last_error"].is_string()).await;
    assert_eq!(runner.post("/api/v1/cloud/pause", json!({})).await["state"], "paused");
    assert_ne!(runner.post("/api/v1/cloud/resume", json!({})).await["state"], "paused");
    assert_eq!(runner.post("/api/v1/cloud/leave", json!({})).await["state"], "disconnected");
}

#[tokio::test]
async fn a_name_with_a_curly_apostrophe_works_everywhere() {
    const NAME: &str = "robin\u{2019}s Mac Studio";
    let (a, b) = tokio::join!(
        Runner::with(|config| config.cluster.name = NAME.into()),
        Runner::with(|config| config.cluster.name = "B\u{fc}ro \u{2013} \u{1F5A5}".into())
    );
    for runner in [&a, &b] {
        runner.post("/api/v1/cluster/enable", json!({})).await;
    }
    let pin = a.post("/api/v1/cluster/pair", json!({})).await["pairing"]["pin"].clone();
    let address = a.server.cluster_address().unwrap().to_string();
    let paired = b.post("/api/v1/cluster/pair", json!({"target": address, "pin": pin})).await;
    assert_eq!(paired["peers"][0]["name"], NAME);
    a.install("shared:1", 9).await;
    until("the other one knows the model", async || b.get("/api/v1/models").await["remote"][0]["id"] == "shared:1")
        .await;
    let answer = b.send(Method::POST, "/v1/chat/completions", Some(ask("shared:1", "Hello"))).await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(answer.headers()["x-runner-peer"], "robin's Mac Studio");
    drop(answer.text().await.unwrap());
    // The full name is kept wherever it is stored or shown, and can be typed on any keyboard.
    until("the request was recorded", async || b.get("/api/v1/activity").await["recent"][0]["peer_node"] == NAME).await;
    assert_eq!(b.post("/api/v1/cluster/unpair", json!({"peer": "Robin's Mac Studio"})).await["peers"], json!([]));
}
