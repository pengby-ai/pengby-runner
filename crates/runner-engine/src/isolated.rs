//! Runs a GGUF model in a process of its own.
//!
//! ggml ends its process when a computer that holds a part of a model goes away. For a server
//! that would be the end of every other request too. So a model that spans several computers
//! runs in a child process. If that dies, its requests fail with a reason, and all else goes on.
//!
//! The two processes exchange lines of JSON over the child's standard input and output.

use crate::child::Tail;
use crate::{
    EngineError, EngineEvent, EventStream, GenerateRequest, GgmlConfig, GgmlEngine, InferenceEngine, ModelSession,
    ModelSpec, Result, SessionInfo,
};
use async_trait::async_trait;
use futures_util::StreamExt;
use runner_protocol::manage::{EngineKind, EngineStatus};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// How long the process may take to end on its own.
const GRACE: Duration = Duration::from_secs(10);

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ToChild {
    Load { config: Box<GgmlConfig>, model: Box<ModelSpec> },
    Generate { id: u64, request: Box<GenerateRequest> },
    Cancel { id: u64 },
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FromChild {
    Loaded(SessionInfo),
    Failed(EngineError),
    Event { id: u64, event: EngineEvent },
    Error { id: u64, error: EngineError },
}

/// Gives a better reason than "the process has ended", if there is one.
pub type Explain = Arc<dyn Fn() -> Option<EngineError> + Send + Sync>;

pub struct IsolatedEngine {
    pub config: GgmlConfig,
    /// A program that calls [`serve`] when it is started with `args`.
    pub program: PathBuf,
    pub args: Vec<String>,
    pub explain: Option<Explain>,
}

#[async_trait]
impl InferenceEngine for IsolatedEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Ggml
    }

    fn status(&self) -> EngineStatus {
        GgmlEngine::new(self.config.clone()).status()
    }

    fn check(&self, model: &ModelSpec) -> Result<()> {
        GgmlEngine::new(self.config.clone()).check(model)
    }

    async fn load(&self, model: &ModelSpec) -> Result<Arc<dyn ModelSession>> {
        self.check(model)?;
        let failed = |reason: String| EngineError::Load { model: model.id.clone(), reason };
        let mut command = Command::new(&self.program);
        command.args(&self.args).kill_on_drop(true);
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        runner_hardware::hide_window(command.as_std_mut());
        let mut child =
            command.spawn().map_err(|e| failed(format!("could not start {}: {e}", self.program.display())))?;
        let tail = Tail::default();
        tail.follow(child.stderr.take());
        let (Some(mut stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            return Err(failed("the process has no input or output".into()));
        };
        let load = ToChild::Load { config: Box::new(self.config.clone()), model: Box::new(model.clone()) };
        send(&mut stdin, &load).await.map_err(|e| failed(e.to_string()))?;
        let mut lines = BufReader::new(stdout).lines();
        let info = loop {
            match next(&mut lines).await {
                Some(FromChild::Loaded(info)) => break info,
                Some(FromChild::Failed(error)) => return Err(error),
                Some(_) => {}
                None => {
                    let better = self.explain.as_ref().and_then(|explain| explain());
                    let status = child.wait().await.map_or_else(|e| e.to_string(), |status| status.to_string());
                    return Err(better
                        .unwrap_or_else(|| failed(format!("the process ended with {status}{}", tail.as_reason()))));
                }
            }
        };
        let shared = Arc::new(Shared::default());
        tokio::spawn(receive(lines, shared.clone(), tail, self.explain.clone()));
        let session = IsolatedSession {
            info,
            shared,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            child: tokio::sync::Mutex::new(child),
            next_id: AtomicU64::new(1),
        };
        Ok(Arc::new(session))
    }
}

type Waiting = mpsc::UnboundedSender<Result<EngineEvent>>;

#[derive(Default)]
struct Shared {
    requests: Mutex<HashMap<u64, Waiting>>,
    /// Set when the model is unloaded on purpose.
    closing: AtomicBool,
    ended: AtomicBool,
}

impl Shared {
    fn requests(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Waiting>> {
        self.requests.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct IsolatedSession {
    info: SessionInfo,
    shared: Arc<Shared>,
    stdin: Arc<tokio::sync::Mutex<Option<ChildStdin>>>,
    child: tokio::sync::Mutex<Child>,
    next_id: AtomicU64,
}

#[async_trait]
impl ModelSession for IsolatedSession {
    fn info(&self) -> SessionInfo {
        self.info.clone()
    }

    fn is_usable(&self) -> bool {
        !self.shared.ended.load(Ordering::SeqCst)
    }

    async fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<EventStream> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (events, receiver) = mpsc::unbounded_channel();
        self.shared.requests().insert(id, events);
        let message = ToChild::Generate { id, request: Box::new(request) };
        let sent = match self.stdin.lock().await.as_mut() {
            Some(stdin) if self.is_usable() => send(stdin, &message).await.is_ok(),
            _ => false,
        };
        if !sent {
            self.shared.requests().remove(&id);
            return Err(EngineError::Unloaded);
        }
        // Tells the process as soon as the caller cancels, or drops the stream.
        let (stdin, done, watched) = (self.stdin.clone(), CancellationToken::new(), cancel.clone());
        let finished = done.clone();
        tokio::spawn(async move {
            tokio::select! {
                () = finished.cancelled() => {}
                () = watched.cancelled() => {
                    if let Some(stdin) = stdin.lock().await.as_mut() {
                        let _ = send(stdin, &ToChild::Cancel { id }).await;
                    }
                }
            }
        });
        let state = Some((receiver, cancel.drop_guard(), done));
        let stream = futures_util::stream::unfold(state, |state| async move {
            let (mut receiver, guard, done) = state?;
            let item = receiver.recv().await.unwrap_or(Err(EngineError::Unloaded));
            if matches!(item, Err(_) | Ok(EngineEvent::Finished(_))) {
                done.cancel();
                return Some((item, None));
            }
            Some((item, Some((receiver, guard, done))))
        });
        Ok(stream.boxed())
    }

    async fn unload(&self) {
        self.shared.closing.store(true, Ordering::SeqCst);
        // The process ends when its input does.
        drop(self.stdin.lock().await.take());
        let mut child = self.child.lock().await;
        if tokio::time::timeout(GRACE, child.wait()).await.is_err() {
            tracing::warn!("a model process did not end when asked to");
            let _ = child.kill().await;
        }
    }
}

/// Hands events to the requests they belong to until the process ends.
async fn receive(mut lines: Lines<BufReader<ChildStdout>>, shared: Arc<Shared>, tail: Tail, explain: Option<Explain>) {
    while let Some(message) = next(&mut lines).await {
        let (id, item) = match message {
            FromChild::Event { id, event } => (id, Ok(event)),
            FromChild::Error { id, error } => (id, Err(error)),
            FromChild::Loaded(_) | FromChild::Failed(_) => continue,
        };
        let last = matches!(item, Err(_) | Ok(EngineEvent::Finished(_)));
        let mut requests = shared.requests();
        if let Some(events) = requests.get(&id) {
            let _ = events.send(item);
        }
        if last {
            requests.remove(&id);
        }
    }
    shared.ended.store(true, Ordering::SeqCst);
    let error = if shared.closing.load(Ordering::SeqCst) {
        EngineError::Unloaded
    } else {
        // The connection of a lost computer can take a moment longer to break.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let better = explain.and_then(|explain| explain());
        better.unwrap_or_else(|| EngineError::Runtime(format!("the model's process ended{}", tail.as_reason())))
    };
    for (_, events) in shared.requests().drain() {
        let _ = events.send(Err(error.clone()));
    }
}

async fn send<T: Serialize>(pipe: &mut (impl AsyncWrite + Unpin), message: &T) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(message)?;
    line.push(b'\n');
    pipe.write_all(&line).await?;
    pipe.flush().await
}

/// The next message. Libraries may print lines of their own, which are skipped.
async fn next<T: for<'a> Deserialize<'a>>(lines: &mut Lines<impl Unpin + tokio::io::AsyncBufRead>) -> Option<T> {
    while let Ok(Some(line)) = lines.next_line().await {
        match serde_json::from_str(&line) {
            Ok(message) => return Some(message),
            Err(_) => tracing::debug!(target: "engine_child", "{} bytes that are no message", line.len()),
        }
    }
    None
}

/// The other side: loads the model that it is told to, and answers until the input ends.
pub async fn serve(input: impl AsyncRead + Unpin, output: impl AsyncWrite + Unpin + Send + 'static) {
    let mut lines = BufReader::new(input).lines();
    let (out, mut outbox) = mpsc::unbounded_channel::<FromChild>();
    let writer = tokio::spawn(async move {
        let mut output = output;
        while let Some(message) = outbox.recv().await {
            if send(&mut output, &message).await.is_err() {
                return;
            }
        }
    });
    let mut session: Option<Arc<dyn ModelSession>> = None;
    let running: Arc<Mutex<HashMap<u64, CancellationToken>>> = Arc::default();
    while let Some(message) = next(&mut lines).await {
        match message {
            ToChild::Load { config, model } => match GgmlEngine::new(*config).load(&model).await {
                Ok(loaded) => {
                    let _ = out.send(FromChild::Loaded(loaded.info()));
                    session = Some(loaded);
                }
                Err(error) => {
                    let _ = out.send(FromChild::Failed(error));
                    break;
                }
            },
            ToChild::Generate { id, request } => {
                let Some(session) = session.clone() else { continue };
                let cancel = CancellationToken::new();
                running.lock().unwrap_or_else(PoisonError::into_inner).insert(id, cancel.clone());
                let (out, running) = (out.clone(), running.clone());
                tokio::spawn(async move {
                    match session.generate(*request, cancel).await {
                        Ok(mut events) => {
                            while let Some(item) = events.next().await {
                                let _ = out.send(match item {
                                    Ok(event) => FromChild::Event { id, event },
                                    Err(error) => FromChild::Error { id, error },
                                });
                            }
                        }
                        Err(error) => drop(out.send(FromChild::Error { id, error })),
                    }
                    running.lock().unwrap_or_else(PoisonError::into_inner).remove(&id);
                });
            }
            ToChild::Cancel { id } => {
                if let Some(cancel) = running.lock().unwrap_or_else(PoisonError::into_inner).get(&id) {
                    cancel.cancel();
                }
            }
        }
    }
    if let Some(session) = session {
        session.unload().await;
    }
    drop(out);
    let _ = writer.await;
}
