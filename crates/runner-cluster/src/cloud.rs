//! Makes the models of this runner available through a Pengby Cloud endpoint.
//!
//! The runner opens one WebSocket to the cloud, so no port has to be open here. Requests arrive
//! through it as messages, and are passed on to this runner's own HTTP server. Only four of its
//! routes can be reached that way, and only for the models that were shared. Everything that
//! manages the runner, its files or its cluster cannot, whatever the cloud asks for.
//!
//! All messages are JSON in text frames:
//!
//! | From   | Message | Meaning |
//! |--------|---------|---------|
//! | runner | `hello` | which protocol and version this is |
//! | cloud  | `welcome` | the endpoint and its public address |
//! | cloud  | `request` | a method, a path and a JSON body |
//! | cloud  | `cancel` | nobody waits for this answer any more |
//! | runner | `response` | the status and content type of an answer |
//! | runner | `chunk` | a part of its body |
//! | runner | `end` | the body is complete |
//! | runner | `error` | the body ends here because something has failed |

use crate::{ClusterError, Result, at, now_ms, write_private};
use futures_util::{SinkExt, StreamExt};
use runner_protocol::manage::{CloudEndpointStatus, CloudLinkState};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, mpsc};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{HeaderValue, StatusCode, header};
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::{self, Message};
use tokio_util::sync::CancellationToken;
use url::Url;

const PROTOCOL: u32 = 1;
/// The only routes that can be reached from outside.
const ROUTES: [(&str, &str); 4] =
    [("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/embeddings"), ("POST", "/v1/messages")];
const MAX_MESSAGE: usize = 64 << 20;
const MAX_REQUESTS: usize = 64;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const PING: Duration = Duration::from_secs(20);
/// The connection counts as lost after this long without a sign of life.
const SILENCE: Duration = Duration::from_secs(60);
const FIRST_PAUSE: Duration = Duration::from_secs(1);
const LONGEST_PAUSE: Duration = Duration::from_secs(60);

#[derive(Clone)]
pub struct CloudConfig {
    /// Keeps the endpoint and its key.
    pub file: PathBuf,
    /// This runner's own HTTP server, such as `http://127.0.0.1:11440`.
    pub local: String,
    pub token: String,
    pub name: String,
    pub version: String,
}

/// What a person enters to join an endpoint.
#[derive(Clone, Serialize, Deserialize)]
pub struct JoinRequest {
    pub url: String,
    pub key: String,
    /// The models to share. Empty shares all.
    #[serde(default)]
    pub models: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Endpoint {
    #[serde(flatten)]
    join: JoinRequest,
    #[serde(default)]
    paused: bool,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ToCloud<'a> {
    Hello { protocol: u32, name: &'a str, version: &'a str },
    Response { id: &'a str, status: u16, content_type: &'a str },
    Chunk { id: &'a str, data: &'a str },
    End { id: &'a str },
    Error { id: &'a str, message: &'a str },
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum FromCloud {
    Welcome {
        endpoint_id: String,
        public_url: Option<String>,
    },
    Request {
        id: String,
        method: String,
        path: String,
        #[serde(default)]
        body: Option<Value>,
    },
    Cancel {
        id: String,
    },
    #[serde(other)]
    Unknown,
}

/// Why a connection has ended.
enum End {
    /// Trying again would give the same result.
    Refused(String),
    Broken(String),
}

struct Link {
    endpoint: Endpoint,
    stop: CancellationToken,
}

pub struct CloudTunnel {
    config: CloudConfig,
    http: reqwest::Client,
    link: Mutex<Option<Link>>,
    status: Mutex<CloudEndpointStatus>,
    requests: Arc<Semaphore>,
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The key goes through this connection, so it has to be encrypted.
fn check_url(url: &str) -> Result<()> {
    let invalid = |reason: &str| ClusterError::Invalid(format!("`{url}` cannot be used as an endpoint: {reason}"));
    let parsed = Url::parse(url).map_err(|e| invalid(&e.to_string()))?;
    let local = match parsed.host() {
        Some(url::Host::Domain(name)) => name == "localhost",
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => return Err(invalid("it has no host")),
    };
    match parsed.scheme() {
        "wss" => Ok(()),
        "ws" if local => Ok(()),
        _ => Err(invalid("it has to begin with wss://")),
    }
}

impl CloudTunnel {
    /// Reads the endpoint that was joined before, and connects to it unless it is paused.
    pub fn open(config: CloudConfig) -> Result<Arc<Self>> {
        let http = reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build();
        let http = http.map_err(|e| ClusterError::Invalid(e.to_string()))?;
        let endpoint: Option<Endpoint> = match std::fs::read(&config.file) {
            Ok(bytes) => Some(
                serde_json::from_slice(&bytes)
                    .map_err(|e| ClusterError::Invalid(format!("{} is damaged: {e}", config.file.display())))?,
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(at(&config.file)(error)),
        };
        let tunnel = Arc::new(Self {
            config,
            http,
            link: Mutex::default(),
            status: Mutex::default(),
            requests: Arc::new(Semaphore::new(MAX_REQUESTS)),
        });
        if let Some(endpoint) = endpoint {
            tunnel.start(endpoint);
        }
        Ok(tunnel)
    }

    pub fn status(&self) -> CloudEndpointStatus {
        locked(&self.status).clone()
    }

    /// Connects to an endpoint, now and after every restart. It replaces an earlier one.
    pub fn join(self: &Arc<Self>, request: JoinRequest) -> Result<()> {
        check_url(&request.url)?;
        if request.key.is_empty() || HeaderValue::from_str(&request.key).is_err() {
            return Err(ClusterError::Invalid("the endpoint key is not valid".into()));
        }
        let endpoint = Endpoint { join: request, paused: false };
        self.save(&endpoint)?;
        self.start(endpoint);
        Ok(())
    }

    fn save(&self, endpoint: &Endpoint) -> Result<()> {
        write_private(&self.config.file, &serde_json::to_vec_pretty(endpoint).expect("an endpoint is plain data"))
    }

    /// Ends the connection and forgets the endpoint and its key.
    pub fn leave(&self) -> Result<()> {
        self.shut_down();
        *locked(&self.status) = CloudEndpointStatus::default();
        match std::fs::remove_file(&self.config.file) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(at(&self.config.file)(error)),
            _ => Ok(()),
        }
    }

    /// Turns the endpoint off or on again, and remembers that.
    pub fn set_paused(self: &Arc<Self>, paused: bool) -> Result<()> {
        let endpoint = locked(&self.link).as_ref().map(|link| link.endpoint.clone());
        let mut endpoint =
            endpoint.ok_or_else(|| ClusterError::Invalid("this runner has not joined an endpoint".into()))?;
        endpoint.paused = paused;
        self.save(&endpoint)?;
        self.start(endpoint);
        Ok(())
    }

    /// Ends the connection until the next start.
    pub fn shut_down(&self) {
        if let Some(link) = locked(&self.link).take() {
            link.stop.cancel();
        }
    }

    fn start(self: &Arc<Self>, endpoint: Endpoint) {
        let stop = CancellationToken::new();
        let old = locked(&self.link).replace(Link { endpoint: endpoint.clone(), stop: stop.clone() });
        if let Some(old) = old {
            old.stop.cancel();
        }
        let state = if endpoint.paused { CloudLinkState::Paused } else { CloudLinkState::Connecting };
        *locked(&self.status) =
            CloudEndpointStatus { state, shared_models: endpoint.join.models.clone(), ..Default::default() };
        if !endpoint.paused {
            tokio::spawn(self.clone().run(endpoint.join, stop));
        }
    }

    async fn run(self: Arc<Self>, endpoint: JoinRequest, stop: CancellationToken) {
        let mut pause = FIRST_PAUSE;
        loop {
            let began = Instant::now();
            let end = tokio::select! {
                end = self.connect(&endpoint, &stop) => end,
                () = stop.cancelled() => return,
            };
            let (state, reason) = match end {
                End::Refused(reason) => (CloudLinkState::Failed, reason),
                End::Broken(reason) => (CloudLinkState::Connecting, reason),
            };
            tracing::warn!(%reason, "the connection to the cloud endpoint has ended");
            // Someone else may have started a new connection in the meantime.
            if stop.is_cancelled() {
                return;
            }
            {
                let mut status = locked(&self.status);
                (status.state, status.last_error, status.connected_since_ms) = (state, Some(reason), None);
            }
            if state == CloudLinkState::Failed {
                return;
            }
            if began.elapsed() > LONGEST_PAUSE {
                pause = FIRST_PAUSE;
            }
            // Many runners that lose the same server must not all return in the same moment.
            let mut random = [0];
            let _ = getrandom::fill(&mut random);
            tokio::select! {
                () = tokio::time::sleep(pause.mul_f64(0.5 + f64::from(random[0]) / 255.0)) => {}
                () = stop.cancelled() => return,
            }
            pause = (pause * 2).min(LONGEST_PAUSE);
        }
    }

    /// Serves one connection until it ends.
    async fn connect(self: &Arc<Self>, endpoint: &JoinRequest, stop: &CancellationToken) -> End {
        let broken = |e: &dyn std::fmt::Display| End::Broken(e.to_string());
        let mut request = match endpoint.url.as_str().into_client_request() {
            Ok(request) => request,
            Err(error) => return End::Refused(error.to_string()),
        };
        let Ok(mut key) = HeaderValue::from_str(&format!("Bearer {}", endpoint.key)) else {
            return End::Refused("the endpoint key is not valid".into());
        };
        key.set_sensitive(true);
        request.headers_mut().insert(header::AUTHORIZATION, key);
        let limits = WebSocketConfig::default().max_message_size(Some(MAX_MESSAGE)).max_frame_size(Some(MAX_MESSAGE));
        let connecting = tokio_tungstenite::connect_async_with_config(request, Some(limits), true);
        let socket = match tokio::time::timeout(CONNECT_TIMEOUT, connecting).await {
            Ok(Ok((socket, _))) => socket,
            Ok(Err(tungstenite::Error::Http(answer))) => {
                let status = answer.status();
                let reason = format!("the endpoint answered with status {status}");
                return match status {
                    StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                        End::Refused(format!("{reason}; check its key"))
                    }
                    _ => End::Broken(reason),
                };
            }
            Ok(Err(error)) => return broken(&error),
            Err(_) => return End::Broken("the endpoint does not answer".into()),
        };
        let (mut sink, mut source) = socket.split();
        // Requests that produce faster than the network takes it have to wait here.
        let (outbox, mut waiting) = mpsc::channel::<Message>(256);
        let connection = stop.child_token();
        let _guard = connection.clone().drop_guard();
        let writer = connection.clone();
        tokio::spawn(async move {
            loop {
                let message = tokio::select! {
                    message = waiting.recv() => message,
                    () = writer.cancelled() => None,
                };
                let sent = match message {
                    Some(message) => sink.send(message).await,
                    None => break,
                };
                if sent.is_err() {
                    break;
                }
            }
            let _ = sink.close().await;
            writer.cancel();
        });
        let hello = ToCloud::Hello { protocol: PROTOCOL, name: &self.config.name, version: &self.config.version };
        let _ = outbox.send(text(&hello)).await;

        let running: Arc<Mutex<HashMap<String, CancellationToken>>> = Arc::default();
        let (opened, mut welcomed, mut last_sign) = (Instant::now(), false, Instant::now());
        let mut ping = tokio::time::interval(PING);
        loop {
            let message = tokio::select! {
                message = source.next() => message,
                _ = ping.tick() => {
                    if last_sign.elapsed() > SILENCE {
                        return End::Broken("the endpoint does not answer any more".into());
                    }
                    if !welcomed && opened.elapsed() > CONNECT_TIMEOUT {
                        return End::Broken("the endpoint did not welcome this runner".into());
                    }
                    let _ = outbox.try_send(Message::Ping(Vec::new().into()));
                    continue;
                }
                () = connection.cancelled() => return End::Broken("the connection broke".into()),
            };
            last_sign = Instant::now();
            let message = match message {
                Some(Ok(Message::Text(message))) => message,
                Some(Ok(Message::Close(frame))) => {
                    let reason = frame.map(|frame| frame.reason.to_string()).filter(|reason| !reason.is_empty());
                    return End::Broken(reason.unwrap_or_else(|| "the endpoint has closed the connection".into()));
                }
                Some(Ok(_)) => continue,
                Some(Err(error)) => return broken(&error),
                None => return End::Broken("the endpoint has closed the connection".into()),
            };
            match serde_json::from_str(&message) {
                Ok(FromCloud::Welcome { endpoint_id, public_url }) => {
                    welcomed = true;
                    let mut status = locked(&self.status);
                    status.state = CloudLinkState::Connected;
                    (status.endpoint_id, status.public_url) = (Some(endpoint_id), public_url);
                    (status.connected_since_ms, status.last_error) = (Some(now_ms()), None);
                }
                Ok(FromCloud::Request { id, method, path, body }) => {
                    let cancel = connection.child_token();
                    if locked(&running).insert(id.clone(), cancel.clone()).is_some() {
                        // Two requests with one id could not be told apart.
                        return End::Broken("the endpoint used the same request id twice".into());
                    }
                    let (tunnel, outbox, running, models) =
                        (self.clone(), outbox.clone(), running.clone(), endpoint.models.clone());
                    tokio::spawn(async move {
                        tokio::select! {
                            () = tunnel.answer(&id, &method, &path, body, &models, &outbox) => {}
                            () = cancel.cancelled() => {}
                        }
                        locked(&running).remove(&id);
                    });
                }
                Ok(FromCloud::Cancel { id }) => {
                    if let Some(cancel) = locked(&running).get(&id) {
                        cancel.cancel();
                    }
                }
                Ok(FromCloud::Unknown) => {}
                Err(_) => return End::Broken("the endpoint sent a message that is not valid".into()),
            }
        }
    }

    async fn answer(
        &self,
        id: &str,
        method: &str,
        path: &str,
        body: Option<Value>,
        models: &[String],
        outbox: &mpsc::Sender<Message>,
    ) {
        let refuse = async |status: u16, message: &str| {
            let error = json!({"error": {"message": message, "type": "invalid_request_error"}}).to_string();
            let start = ToCloud::Response { id, status, content_type: "application/json" };
            for message in [start, ToCloud::Chunk { id, data: &error }, ToCloud::End { id }] {
                let _ = outbox.send(text(&message)).await;
            }
        };
        // Compared as a whole. A query, a fragment or another spelling is not on the list.
        if !ROUTES.contains(&(method, path)) {
            return refuse(404, "this route is not available through the endpoint").await;
        }
        let shared = |model: &str| models.is_empty() || models.iter().any(|shared| shared.eq_ignore_ascii_case(model));
        let is_list = method == "GET";
        if !is_list {
            let model = body.as_ref().and_then(|body| body.get("model")).and_then(Value::as_str);
            if !model.is_some_and(shared) {
                return refuse(404, "this model is not available through the endpoint").await;
            }
        }
        let Ok(_permit) = self.requests.try_acquire() else {
            return refuse(429, "too many requests at the same time").await;
        };
        let url = format!("{}{path}", self.config.local);
        let mut request = if is_list { self.http.get(url) } else { self.http.post(url) };
        request = request.bearer_auth(&self.config.token);
        if let Some(body) = body.filter(|_| !is_list) {
            request = request.json(&body);
        }
        let response = match request.send().await {
            Ok(response) => response,
            Err(_) => return refuse(502, "the runner does not answer").await,
        };
        let status = response.status().as_u16();
        if is_list {
            let Ok(mut list) = response.json::<Value>().await else {
                return refuse(502, "the runner does not answer").await;
            };
            if let Some(data) = list.get_mut("data").and_then(Value::as_array_mut) {
                data.retain(|model| model.get("id").and_then(Value::as_str).is_some_and(shared));
            }
            let list = list.to_string();
            let start = ToCloud::Response { id, status, content_type: "application/json" };
            for message in [start, ToCloud::Chunk { id, data: &list }, ToCloud::End { id }] {
                let _ = outbox.send(text(&message)).await;
            }
            return;
        }
        let content_type = response.headers().get(reqwest::header::CONTENT_TYPE).and_then(|value| value.to_str().ok());
        let content_type = content_type.unwrap_or("application/json").to_owned();
        let _ = outbox.send(text(&ToCloud::Response { id, status, content_type: &content_type })).await;
        let (mut chunks, mut buffer) = (response.bytes_stream(), Vec::new());
        while let Some(chunk) = chunks.next().await {
            let Ok(chunk) = chunk else {
                let _ = outbox.send(text(&ToCloud::Error { id, message: "the runner ended the answer early" })).await;
                return;
            };
            buffer.extend_from_slice(&chunk);
            let complete = complete_text(&buffer);
            if !complete.is_empty() {
                let (message, length) = (text(&ToCloud::Chunk { id, data: complete }), complete.len());
                if outbox.send(message).await.is_err() {
                    return;
                }
                buffer.drain(..length);
            }
        }
        let _ = outbox.send(text(&ToCloud::End { id })).await;
    }
}

/// The beginning of `bytes` that is valid text. A chunk can end within a character.
fn complete_text(bytes: &[u8]) -> &str {
    match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => std::str::from_utf8(&bytes[..error.valid_up_to()]).unwrap_or_default(),
    }
}

fn text(message: &ToCloud<'_>) -> Message {
    Message::text(serde_json::to_string(message).expect("messages are plain data"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_encrypted_endpoints_are_accepted() {
        for url in ["wss://cloud.example/x", "ws://127.0.0.1:1/x", "ws://localhost:1", "ws://[::1]:1/"] {
            assert!(check_url(url).is_ok(), "{url}");
        }
        for url in ["ws://cloud.example", "https://cloud.example", "ws://127.0.0.1.example", "wss://", "x", "file:///x"]
        {
            assert!(check_url(url).is_err(), "{url}");
        }
    }

    #[test]
    fn a_character_is_never_cut() {
        let bytes = "aé".as_bytes();
        assert_eq!((complete_text(&bytes[..2]), complete_text(bytes)), ("a", "aé"));
    }
}
