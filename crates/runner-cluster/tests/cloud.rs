//! The tunnel between a local WebSocket server, which stands for the cloud, and a local HTTP
//! server, which stands for the runner.

use axum::extract::Request;
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use runner_cluster::cloud::{CloudConfig, CloudTunnel, JoinRequest};
use runner_protocol::manage::CloudLinkState;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request as Upgrade, Response};

const KEY: &str = "endpoint-key";

/// Sets a flag when it goes away.
struct Dropped(Arc<Mutex<bool>>);

impl Drop for Dropped {
    fn drop(&mut self) {
        *self.0.lock().unwrap() = true;
    }
}

struct Runner {
    address: String,
    paths: Arc<Mutex<Vec<String>>>,
    /// Whether an endless answer was given up.
    abandoned: Arc<Mutex<bool>>,
}

async fn runner() -> Runner {
    let (paths, abandoned) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(false)));
    let (seen, dropped) = (paths.clone(), abandoned.clone());
    let answer = move |request: Request| {
        let (seen, dropped) = (seen.clone(), dropped.clone());
        async move {
            let path = request.uri().path().to_owned();
            seen.lock().unwrap().push(path.clone());
            if request.headers().get(header::AUTHORIZATION).is_none_or(|value| value != "Bearer local-token") {
                return StatusCode::UNAUTHORIZED.into_response();
            }
            if path == "/v1/models" {
                return Json(json!({"object": "list", "data": [{"id": "shared:1"}, {"id": "private:1"}]}))
                    .into_response();
            }
            let body = axum::body::to_bytes(request.into_body(), 1 << 20).await.unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            let endless = body["endless"] == true;
            let guard = endless.then(|| Dropped(dropped));
            // The second part begins in the middle of a character.
            let parts = [b"data: caf\xc3".to_vec(), b"\xa9\n\n".to_vec()].into_iter();
            let stream =
                futures_util::stream::iter(parts).chain(futures_util::stream::unfold(guard, |guard| async move {
                    guard.as_ref()?;
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    Some((b"data: more\n\n".to_vec(), guard))
                }));
            let body = axum::body::Body::from_stream(stream.map(Ok::<_, std::io::Error>));
            ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
        }
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, Router::new().fallback(answer)).await });
    Runner { address, paths, abandoned }
}

struct Cloud {
    listener: TcpListener,
}

impl Cloud {
    async fn start() -> Self {
        Self { listener: TcpListener::bind("127.0.0.1:0").await.unwrap() }
    }

    fn url(&self) -> String {
        format!("ws://{}/connect", self.listener.local_addr().unwrap())
    }

    /// Waits for the runner, and refuses it if it has the wrong key.
    async fn accept(&self) -> Option<Connection> {
        let (stream, _) = self.listener.accept().await.unwrap();
        let check = |request: &Upgrade, response: Response| -> Result<Response, ErrorResponse> {
            let key = request.headers().get("authorization").and_then(|value| value.to_str().ok());
            if key == Some(&format!("Bearer {KEY}")) {
                return Ok(response);
            }
            let mut refusal = ErrorResponse::new(None);
            *refusal.status_mut() = tokio_tungstenite::tungstenite::http::StatusCode::UNAUTHORIZED;
            Err(refusal)
        };
        let mut connection = Connection(tokio_tungstenite::accept_hdr_async(stream, check).await.ok()?);
        let hello = connection.next().await;
        assert_eq!(
            (&hello["type"], &hello["protocol"], &hello["name"]),
            (&json!("hello"), &json!(1), &json!("studio"))
        );
        let welcome = json!({"type": "welcome", "endpoint_id": "ep-1", "public_url": "https://ep-1.example"});
        connection.send(welcome).await;
        Some(connection)
    }
}

struct Connection(WebSocketStream<TcpStream>);

impl Connection {
    async fn send(&mut self, message: Value) {
        self.0.send(Message::text(message.to_string())).await.unwrap();
    }

    async fn next(&mut self) -> Value {
        loop {
            let message = tokio::time::timeout(Duration::from_secs(10), self.0.next()).await.unwrap();
            if let Message::Text(text) = message.unwrap().unwrap() {
                return serde_json::from_str(&text).unwrap();
            }
        }
    }

    async fn ask(&mut self, id: &str, method: &str, path: &str, body: Value) -> (u64, String, String) {
        self.send(json!({"type": "request", "id": id, "method": method, "path": path, "body": body})).await;
        let start = self.next().await;
        assert_eq!((&start["type"], &start["id"]), (&json!("response"), &json!(id)));
        let mut text = String::new();
        loop {
            let message = self.next().await;
            match message["type"].as_str().unwrap() {
                "chunk" => text.push_str(message["data"].as_str().unwrap()),
                "end" => break,
                other => panic!("{other}"),
            }
        }
        (start["status"].as_u64().unwrap(), start["content_type"].as_str().unwrap().into(), text)
    }
}

fn tunnel(dir: &Path, local: &str) -> Arc<CloudTunnel> {
    CloudTunnel::open(CloudConfig {
        file: dir.join("cloud.json"),
        local: local.into(),
        token: "local-token".into(),
        name: "studio".into(),
        version: "1".into(),
    })
    .unwrap()
}

fn join(url: String, key: &str) -> JoinRequest {
    JoinRequest { url, key: key.into(), models: vec!["shared:1".into()] }
}

async fn until(tunnel: &CloudTunnel, state: CloudLinkState) {
    let began = Instant::now();
    while tunnel.status().state != state {
        assert!(began.elapsed() < Duration::from_secs(10), "{:?} instead of {state:?}", tunnel.status());
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn only_shared_models_and_four_routes_can_be_reached() {
    let (dir, runner, cloud) = (tempfile::tempdir().unwrap(), runner().await, Cloud::start().await);
    let tunnel = tunnel(dir.path(), &runner.address);
    tunnel.join(join(cloud.url(), KEY)).unwrap();
    let mut connection = cloud.accept().await.unwrap();
    until(&tunnel, CloudLinkState::Connected).await;
    let status = tunnel.status();
    assert_eq!(
        (status.endpoint_id.as_deref(), status.public_url.as_deref()),
        (Some("ep-1"), Some("https://ep-1.example"))
    );

    let body = json!({"model": "shared:1", "stream": true});
    for (n, path) in ["/v1/chat/completions", "/v1/embeddings", "/v1/messages"].into_iter().enumerate() {
        let answer = connection.ask(&n.to_string(), "POST", path, body.clone()).await;
        assert_eq!(answer, (200, "text/event-stream".into(), "data: café\n\n".into()), "{path}");
    }
    let (_, _, list) = connection.ask("list", "GET", "/v1/models", Value::Null).await;
    assert_eq!(serde_json::from_str::<Value>(&list).unwrap()["data"], json!([{"id": "shared:1"}]));

    runner.paths.lock().unwrap().clear();
    let forbidden = [
        ("GET", "/api/v1/status"),
        ("DELETE", "/api/v1/models/shared:1"),
        ("POST", "/api/v1/cluster/pair"),
        ("POST", "/api/v1/models/import"),
        ("GET", "/metrics"),
        ("POST", "/v1/completions"),
        ("POST", "/v1/models"),
        ("GET", "/v1/chat/completions"),
        ("POST", "/v1/chat/completions/../../api/v1/shutdown"),
        ("POST", "/v1/chat/completions?x=1"),
        ("POST", "//v1/chat/completions"),
        ("post", "/v1/chat/completions"),
        ("GET", "@example.org/v1/models"),
    ];
    for (n, (method, path)) in forbidden.into_iter().enumerate() {
        assert_eq!(connection.ask(&format!("f{n}"), method, path, body.clone()).await.0, 404, "{method} {path}");
    }
    for (n, body) in [json!({"model": "private:1"}), json!({}), json!([]), Value::Null].into_iter().enumerate() {
        assert_eq!(connection.ask(&format!("m{n}"), "POST", "/v1/chat/completions", body).await.0, 404);
    }
    assert!(runner.paths.lock().unwrap().is_empty(), "nothing of this may arrive at the runner");
}

#[tokio::test]
async fn a_cancelled_request_stops_the_runner() {
    let (dir, runner, cloud) = (tempfile::tempdir().unwrap(), runner().await, Cloud::start().await);
    let tunnel = tunnel(dir.path(), &runner.address);
    tunnel.join(join(cloud.url(), KEY)).unwrap();
    let mut connection = cloud.accept().await.unwrap();
    let body = json!({"model": "shared:1", "endless": true});
    connection
        .send(json!({"type": "request", "id": "1", "method": "POST", "path": "/v1/messages", "body": body}))
        .await;
    while connection.next().await["type"] != "chunk" {}
    assert!(!*runner.abandoned.lock().unwrap());
    connection.send(json!({"type": "cancel", "id": "1"})).await;
    let began = Instant::now();
    while !*runner.abandoned.lock().unwrap() {
        assert!(began.elapsed() < Duration::from_secs(10));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn an_endpoint_is_kept_paused_resumed_and_forgotten() {
    let (dir, runner, cloud) = (tempfile::tempdir().unwrap(), runner().await, Cloud::start().await);
    let first = tunnel(dir.path(), &runner.address);
    assert_eq!(first.status().state, CloudLinkState::Disconnected);
    assert!(first.set_paused(true).is_err());
    assert!(first.join(join("ws://cloud.example".into(), KEY)).is_err());
    first.join(join(cloud.url(), KEY)).unwrap();
    let connection = cloud.accept().await.unwrap();
    until(&first, CloudLinkState::Connected).await;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(dir.path().join("cloud.json")).unwrap().permissions().mode() & 0o777, 0o600);
    }
    // A lost connection is made again.
    drop(connection);
    let mut connection = cloud.accept().await.unwrap();
    until(&first, CloudLinkState::Connected).await;

    first.set_paused(true).unwrap();
    assert_eq!(first.status().state, CloudLinkState::Paused);
    assert!(!matches!(connection.0.next().await, Some(Ok(Message::Text(_)))));
    first.shut_down();
    let second = tunnel(dir.path(), &runner.address);
    assert_eq!(second.status().state, CloudLinkState::Paused);
    second.set_paused(false).unwrap();
    let _connection = cloud.accept().await.unwrap();
    until(&second, CloudLinkState::Connected).await;
    second.leave().unwrap();
    assert_eq!((second.status().state, dir.path().join("cloud.json").exists()), (CloudLinkState::Disconnected, false));
}

#[tokio::test]
async fn a_wrong_key_and_an_unknown_certificate_are_refused() {
    let (dir, cloud) = (tempfile::tempdir().unwrap(), Cloud::start().await);
    let tunnel = tunnel(dir.path(), "http://127.0.0.1:1");
    tunnel.join(join(cloud.url(), "wrong")).unwrap();
    assert!(cloud.accept().await.is_none());
    until(&tunnel, CloudLinkState::Failed).await;
    assert!(tunnel.status().last_error.unwrap().contains("401"));

    // A server with a certificate that no authority has signed never sees the key.
    let identity = runner_cluster::identity::Identity::load_or_create(&dir.path().join("fake")).unwrap();
    let mut config = runner_cluster::tls::server_config(&identity, Arc::new(|_| true), b"http/1.1").unwrap();
    config.alpn_protocols.clear();
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("wss://localhost:{}/connect", listener.local_addr().unwrap().port());
    tunnel.join(join(url, KEY)).unwrap();
    let (stream, _) = listener.accept().await.unwrap();
    assert!(acceptor.accept(stream).await.is_err());
    let began = Instant::now();
    while tunnel.status().last_error.is_none() {
        assert!(began.elapsed() < Duration::from_secs(10));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let error = tunnel.status().last_error.unwrap();
    assert!(error.contains("certificate"), "{error}");
}
