//! Runs one MLX model on several Macs.
//!
//! The computer that got the request leads. It has the first layers, turns text into vectors
//! before them and vectors into text after the last ones. Each peer has some of the layers in
//! between, called its stage. For every piece of a prompt and every new token, the leading
//! computer sends the hidden states to one stage after the other and gets them back:
//!
//! ```text
//! this runner ==TLS==> stage of peer 1 ==TLS==> this runner ==TLS==> stage of peer 2 ==TLS==> ...
//! ```
//!
//! One connection carries everything for one model and one peer. The stage lives as long as the
//! connection does, so nothing stays behind when either side goes away. Both sides say that they
//! are there whenever they have been quiet for a while, and give up on a side that is silent.
//!
//! A peer that has the same model loads its layers from its own disk. Any other peer gets a file
//! with just these layers, which it deletes as soon as they are in memory.

use crate::identity::Identity;
use crate::node::Link;
use crate::split::Losses;
use crate::{Result, private_dir, tls};
use async_trait::async_trait;
use futures_util::StreamExt;
use runner_engine::{
    EngineError, EventStream, GenerateRequest, InferenceEngine, MlxConfig, MlxEngine, MlxStage, ModelSession,
    ModelSpec, SessionInfo,
};
use runner_mlx::MlxError;
use runner_mlx::config::ModelConfig;
use runner_mlx::pipeline::{FloatType, Hidden, PipelineTail, is_in_stage, layer_of};
use runner_mlx::safetensors::{Slice, StoredTensor, stored_tensors};
use runner_protocol::manage::{EngineKind, EngineStatus, ModelFormat};
use runner_store::download::ensure_room;
use runner_store::library::ModelLibrary;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::{CancellationToken, DropGuard};

/// Who has said nothing for this long says that it is still there.
const QUIET: Duration = Duration::from_secs(2);
/// Who has not been heard for this long is gone. That is also how a pulled cable is noticed.
const SILENCE: Duration = Duration::from_secs(15);
/// Even a long piece of a prompt takes a stage much less than this.
const STEP_TIMEOUT: Duration = Duration::from_secs(300);
/// The description of a model with many exceptions can be long.
const MAX_HEADER: usize = 4 << 20;
/// Hidden states of one step. The largest models need a tenth of this.
const MAX_BODY: usize = 256 << 20;
const CHUNK: usize = 1 << 20;
/// How much of a tensor is compared at its start, its middle and its end.
const SAMPLE: u64 = 4096;
const WEIGHTS: &str = "model.safetensors";

// ---------------------------------------------------------------- the messages

/// The first message to a stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StageHello {
    model_id: String,
    /// Tells whether the peer has the same weights for these layers.
    model_digest: String,
    /// The size of those weights.
    weight_bytes: u64,
    start_layer: usize,
    end_layer: usize,
    config_json: String,
}

/// What the leading computer sends after that. If the stage needs weights, they come first, as
/// their size in eight bytes and then a safetensors file.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Order {
    /// Comes with the hidden states of new positions, and is answered with `Output`.
    Step {
        seq_id: u64,
        cached: usize,
        dtype: FloatType,
        shape: [i32; 3],
    },
    Trim {
        seq_id: u64,
        keep: usize,
    },
    Fork {
        src_id: u64,
        dst_id: u64,
        keep: usize,
    },
    DropSeq {
        seq_id: u64,
    },
    ReleaseBuffers,
    StillHere,
}

/// What a stage sends.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Report {
    /// Answers the hello.
    Found {
        need_weights: bool,
    },
    /// The layers are in memory.
    Ready {
        memory_bytes: u64,
    },
    /// Comes with the hidden states after the last layer of the stage.
    Output {
        dtype: FloatType,
        shape: [i32; 3],
    },
    /// The hello or a step has failed.
    Failed {
        reason: String,
    },
    StillHere,
}

/// A message with what comes with it, ready to be sent at once.
fn frame(message: &impl Serialize, body: &[u8]) -> Vec<u8> {
    let header = serde_json::to_vec(message).expect("messages are plain data");
    let mut out = Vec::with_capacity(8 + header.len() + body.len());
    out.extend((header.len() as u32).to_le_bytes());
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(header);
    out.extend(body);
    out
}

fn silent() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::TimedOut, "it does not answer any more")
}

/// Fills the buffer. A slow connection is fine as long as something arrives.
async fn fill(stream: &mut (impl AsyncRead + Unpin), buffer: &mut [u8]) -> std::io::Result<()> {
    let mut filled = 0;
    while filled < buffer.len() {
        let read = tokio::time::timeout(SILENCE, stream.read(&mut buffer[filled..]));
        match read.await.map_err(|_| silent())?? {
            0 => return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "its connection broke")),
            n => filled += n,
        }
    }
    Ok(())
}

async fn receive<T: DeserializeOwned>(stream: &mut (impl AsyncRead + Unpin)) -> std::io::Result<(T, Vec<u8>)> {
    let mut sizes = [0; 8];
    fill(stream, &mut sizes).await?;
    let size = |at: usize| u32::from_le_bytes(sizes[at..at + 4].try_into().expect("these are four bytes")) as usize;
    let (header, body) = (size(0), size(4));
    if header > MAX_HEADER || body > MAX_BODY {
        return Err(std::io::Error::other("it sent a message that is too long"));
    }
    let (mut header, mut body) = (vec![0; header], vec![0; body]);
    fill(stream, &mut header).await?;
    fill(stream, &mut body).await?;
    Ok((serde_json::from_slice(&header)?, body))
}

/// Sends messages until there will be no more. If there is none for a while, it sends
/// `still_here` instead.
async fn send_all(
    stream: &mut (impl AsyncWrite + Unpin),
    mut messages: mpsc::UnboundedReceiver<Vec<u8>>,
    still_here: &impl Serialize,
) -> std::io::Result<()> {
    let still_here = frame(still_here, &[]);
    loop {
        match tokio::time::timeout(QUIET, messages.recv()).await {
            Ok(Some(message)) => stream.write_all(&message).await?,
            Ok(None) => return stream.shutdown().await,
            Err(_) => stream.write_all(&still_here).await?,
        }
        stream.flush().await?;
    }
}

// ---------------------------------------------------------------- the weights

/// Identifies the weights of some layers without reading all of them: by the name, type and
/// shape of every tensor, and by a few pieces of its content. How they are spread over files
/// makes no difference. Also returns their size.
fn identify(dir: &Path, layers: &Range<usize>, expected_bytes: Option<u64>) -> Result<Option<(String, u64)>, String> {
    let mut tensors = stored_tensors(dir, |name| is_in_stage(name, layers)).map_err(|e| e.to_string())?;
    let total = tensors.iter().map(|tensor| tensor.bytes).sum();
    if tensors.is_empty() || expected_bytes.is_some_and(|expected| expected != total) {
        return Ok(None);
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    let mut hash = Sha256::new();
    let mut files: HashMap<PathBuf, std::fs::File> = HashMap::new();
    let mut piece = Vec::new();
    for StoredTensor { name, dtype, shape, file, offset, bytes } in tensors {
        hash.update(serde_json::to_vec(&(name, dtype, shape)).expect("names and numbers are plain data"));
        let failed = |e: std::io::Error| format!("{}: {e}", file.display());
        let open = match files.entry(file.clone()) {
            std::collections::hash_map::Entry::Occupied(open) => open.into_mut(),
            std::collections::hash_map::Entry::Vacant(new) => new.insert(std::fs::File::open(&file).map_err(failed)?),
        };
        let last = bytes.saturating_sub(SAMPLE);
        for start in [0, last / 2, last] {
            piece.resize(bytes.min(SAMPLE) as usize, 0);
            open.seek(SeekFrom::Start(offset + start)).map_err(failed)?;
            open.read_exact(&mut piece).map_err(failed)?;
            hash.update(&piece);
        }
    }
    Ok(Some((hex::encode(hash.finalize()), total)))
}

/// The folder of an installed model that has the weights which a stage needs.
fn find_local(library: &ModelLibrary, hello: &StageHello) -> Option<PathBuf> {
    let mut models = library.list().unwrap_or_default();
    models.retain(|model| model.format == ModelFormat::Mlx);
    // It usually has the same name.
    models.sort_by_key(|model| !model.id.eq_ignore_ascii_case(&hello.model_id));
    models.iter().find_map(|model| {
        let dir = ModelSpec::from_installed(model).ok()?.path;
        let found = identify(&dir, &(hello.start_layer..hello.end_layer), Some(hello.weight_bytes)).ok()??;
        (found.0 == hello.model_digest).then_some(dir)
    })
}

/// Passes what is written to it on to a connection.
struct ChannelWriter(mpsc::Sender<Vec<u8>>);

impl std::io::Write for ChannelWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        // Fails once nobody receives any more, which ends the reading of the files.
        let gone = |_| std::io::Error::new(std::io::ErrorKind::BrokenPipe, "the connection is closed");
        self.0.blocking_send(bytes.to_vec()).map_err(gone)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Sends the weights of some layers as one file.
async fn send_weights(
    stream: &mut (impl AsyncWrite + Unpin),
    dir: PathBuf,
    layers: Range<usize>,
) -> Result<(), String> {
    let plan = move || Slice::plan(&dir, |name| is_in_stage(name, &layers));
    let slice = tokio::task::spawn_blocking(plan).await.map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
    let (sender, mut chunks) = mpsc::channel(4);
    let size = slice.total_bytes().to_le_bytes();
    let reading = tokio::task::spawn_blocking(move || slice.write(&mut ChannelWriter(sender)));
    let sending = async {
        stream.write_all(&size).await?;
        while let Some(chunk) = chunks.recv().await {
            tokio::time::timeout(SILENCE, stream.write_all(&chunk)).await.map_err(|_| silent())??;
        }
        stream.flush().await
    };
    sending.await.map_err(|e: std::io::Error| e.to_string())?;
    reading.await.map_err(|e| e.to_string())?.map_err(|e| e.to_string())
}

/// A folder for weights that were sent here. It disappears together with this.
struct Staging(PathBuf);

impl Staging {
    fn create(dir: &Path) -> Result<Self> {
        let staging = Self(dir.join(uuid::Uuid::new_v4().simple().to_string()));
        private_dir(&staging.0)?;
        Ok(staging)
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.0)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(%error, path = %self.0.display(), "weights that are not needed any more could not be deleted");
        }
    }
}

// ---------------------------------------------------------------- the peer's side

/// A part of a model that this computer runs for another one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageInfo {
    /// The name of the computer that leads.
    pub leader: String,
    pub model: String,
    pub layers: Range<usize>,
    pub memory_bytes: u64,
    /// How many sequences have something cached here.
    pub sequences: usize,
    /// Whether the weights had to be sent here.
    pub received: bool,
}

struct Active {
    stage: MlxStage,
    /// All but the number of sequences.
    info: StageInfo,
}

/// The stages that compute for other computers.
pub(crate) struct StagePool {
    dir: PathBuf,
    library: ModelLibrary,
    active: Mutex<Vec<Arc<Active>>>,
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Lists a stage for as long as this exists.
struct Listed<'a> {
    pool: &'a StagePool,
    active: Arc<Active>,
}

impl Drop for Listed<'_> {
    fn drop(&mut self) {
        locked(&self.pool.active).retain(|other| !Arc::ptr_eq(other, &self.active));
    }
}

impl StagePool {
    /// `dir` holds weights for a moment. Whatever a runner that was killed has left is deleted.
    pub fn new(dir: PathBuf, library: ModelLibrary) -> Self {
        if let Err(error) = std::fs::remove_dir_all(&dir)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(%error, path = %dir.display(), "old weights could not be deleted");
        }
        Self { dir, library, active: Mutex::default() }
    }

    pub fn list(&self) -> Vec<StageInfo> {
        let describe = |active: &Arc<Active>| StageInfo { sequences: active.stage.sequences(), ..active.info.clone() };
        locked(&self.active).iter().map(describe).collect()
    }

    /// Serves one connection of the peer with this name, which leads.
    pub async fn serve(&self, stream: impl AsyncRead + AsyncWrite, leader: String) -> std::io::Result<()> {
        let (mut read, mut write) = tokio::io::split(stream);
        let (hello, _) = receive::<StageHello>(&mut read).await?;
        let (reports, outgoing) = mpsc::unbounded_channel();
        let mut sending = std::pin::pin!(send_all(&mut write, outgoing, &Report::StillHere));
        let result = tokio::select! {
            result = self.work(&mut read, &hello, leader, &reports) => result,
            result = &mut sending => return result,
        };
        if let Err(reason) = &result {
            tracing::warn!(model = %hello.model_id, %reason, "a part of a peer's model could not run here");
            let _ = reports.send(frame(&Report::Failed { reason: reason.clone() }, &[]));
        }
        // The reason still has to get there. Closing a connection before everything was read could
        // lose it on the way.
        drop(reports);
        let ending = async {
            let _ = sending.await;
            while read.read(&mut [0; 4096]).await.is_ok_and(|n| n > 0) {}
        };
        let _ = tokio::time::timeout(QUIET, ending).await;
        Ok(())
    }

    /// Loads the stage, and does what it is told until the connection ends. Fails if the stage
    /// could not be loaded.
    async fn work(
        &self,
        read: &mut (impl AsyncRead + Unpin),
        hello: &StageHello,
        leader: String,
        reports: &mpsc::UnboundedSender<Vec<u8>>,
    ) -> Result<(), String> {
        let layers = hello.start_layer..hello.end_layer;
        runner_mlx::check_device().map_err(|e| e.to_string())?;
        ModelConfig::parse(&hello.config_json).map_err(|e| e.to_string())?;
        let (library, wanted) = (self.library.clone(), hello.clone());
        let local = tokio::task::spawn_blocking(move || find_local(&library, &wanted)).await;
        let local = local.map_err(|e| e.to_string())?;
        let _ = reports.send(frame(&Report::Found { need_weights: local.is_none() }, &[]));
        let received = local.is_none();
        let (dir, staging) = match local {
            Some(dir) => (dir, None),
            None => {
                let staging = self.receive_weights(read, hello.weight_bytes).await?;
                (staging.0.clone(), Some(staging))
            }
        };
        let (sender, mut orders) = mpsc::unbounded_channel();
        // Ends when the other side does. Until then, it also proves that the other side is there.
        let mut listening = std::pin::pin!(async move {
            while let Ok(message) = receive::<Order>(read).await {
                if sender.send(message).is_err() {
                    break;
                }
            }
        });
        let stage = tokio::select! {
            stage = MlxStage::load(dir, hello.config_json.clone(), layers.clone()) => stage.map_err(|e| e.to_string())?,
            () = &mut listening => return Ok(()),
        };
        // The layers are in memory now.
        drop(staging);
        let (memory_bytes, model) = (stage.memory_bytes(), hello.model_id.clone());
        tracing::info!(%model, ?layers, received, %leader, "this computer runs a part of a peer's model");
        let info = StageInfo { leader, model, layers, memory_bytes, sequences: 0, received };
        let active = Arc::new(Active { stage, info });
        locked(&self.active).push(active.clone());
        let listed = Listed { pool: self, active };
        let stage = &listed.active.stage;
        let _ = reports.send(frame(&Report::Ready { memory_bytes }, &[]));
        let obeying = async {
            while let Some((order, body)) = orders.recv().await {
                // It only fails if the thread of the stage has ended, and nothing works then.
                obey(stage, order, body, reports).map_err(|e| e.to_string())?;
            }
            Ok(())
        };
        let result = tokio::select! {
            result = obeying => result,
            () = &mut listening => Ok(()),
        };
        stage.unload().await;
        result
    }

    async fn receive_weights(&self, read: &mut (impl AsyncRead + Unpin), expected: u64) -> Result<Staging, String> {
        let mut size = [0; 8];
        fill(read, &mut size).await.map_err(|e| e.to_string())?;
        let mut left = u64::from_le_bytes(size);
        // The file has a table of contents on top of the weights.
        if left < expected || left - expected > runner_mlx::safetensors::MAX_TABLE {
            return Err(format!("{left} bytes were announced for {expected} bytes of weights"));
        }
        let staging = Staging::create(&self.dir).map_err(|e| e.to_string())?;
        ensure_room(&staging.0, left).map_err(|e| e.to_string())?;
        let file = staging.0.join(WEIGHTS);
        let failed = |e: std::io::Error| format!("{WEIGHTS}: {e}");
        let mut file = tokio::fs::File::create_new(file).await.map_err(failed)?;
        let mut chunk = vec![0; CHUNK];
        while left > 0 {
            let piece = &mut chunk[..usize::try_from(left).unwrap_or(CHUNK).min(CHUNK)];
            fill(read, piece).await.map_err(|e| e.to_string())?;
            file.write_all(piece).await.map_err(failed)?;
            left -= piece.len() as u64;
        }
        file.flush().await.map_err(failed)?;
        Ok(staging)
    }
}

/// Passes an order on to the stage. Everything happens in the order in which it was sent.
fn obey(
    stage: &MlxStage,
    order: Order,
    body: Vec<u8>,
    reports: &mpsc::UnboundedSender<Vec<u8>>,
) -> Result<(), EngineError> {
    match order {
        Order::Step { seq_id, cached, dtype, shape } => {
            let output = stage.step(seq_id, cached, Hidden { dtype, shape, bytes: body })?;
            let reports = reports.clone();
            tokio::spawn(async move {
                let message = match output.await {
                    Ok(Ok(Hidden { dtype, shape, bytes })) => frame(&Report::Output { dtype, shape }, &bytes),
                    Ok(Err(error)) => frame(&Report::Failed { reason: error.to_string() }, &[]),
                    Err(_) => frame(&Report::Failed { reason: "its engine has stopped".into() }, &[]),
                };
                let _ = reports.send(message);
            });
            Ok(())
        }
        Order::Trim { seq_id, keep } => stage.trim(seq_id, keep),
        Order::Fork { src_id, dst_id, keep } => stage.fork(src_id, dst_id, keep),
        Order::DropSeq { seq_id } => stage.forget(seq_id),
        Order::ReleaseBuffers => stage.release_buffers(),
        Order::StillHere => Ok(()),
    }
}

// ---------------------------------------------------------------- the leading side

/// Runs MLX models on this computer and on `peers` together.
pub(crate) struct MlxSplitEngine {
    pub identity: Identity,
    pub peers: Vec<Arc<Link>>,
    /// The memory that is free on this computer.
    pub free_bytes: u64,
}

/// What has to be divided.
struct Sizes {
    layers: usize,
    layer_bytes: u64,
    /// The embedding and the output layer, which the leading computer always has.
    head_bytes: u64,
    config_json: String,
}

fn measure(dir: &Path) -> Result<Sizes, String> {
    let config_json = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
    let layers = ModelConfig::parse(&config_json).map_err(|e| e.to_string())?.layers;
    let tensors = stored_tensors(dir, |_| true).map_err(|e| e.to_string())?;
    let (inside, outside): (Vec<_>, Vec<_>) = tensors.iter().partition(|tensor| layer_of(&tensor.name).is_some());
    let bytes = |tensors: Vec<&StoredTensor>| tensors.iter().map(|tensor| tensor.bytes).sum::<u64>();
    Ok(Sizes { layers, layer_bytes: bytes(inside) / layers.max(1) as u64, head_bytes: bytes(outside), config_json })
}

/// Divides layers among computers in proportion to their free memory. The first one leads and
/// also needs room for `head_bytes`. Everyone gets at least one layer, so there must be enough.
fn divide(layers: usize, free_bytes: &[u64], head_bytes: u64) -> Vec<usize> {
    let mut room: Vec<f64> = free_bytes.iter().map(|free| *free as f64).collect();
    room[0] = (room[0] - head_bytes as f64).max(0.0);
    let total: f64 = room.iter().sum();
    let fair = |i: usize| {
        let share = if total > 0.0 { room[i] / total } else { 1.0 / room.len() as f64 };
        share * layers as f64
    };
    let mut counts: Vec<usize> = (0..room.len()).map(|i| (fair(i) as usize).max(1)).collect();
    loop {
        let given: usize = counts.iter().sum();
        // How far each one is above its fair share.
        let excess = |i: &usize| counts[*i] as f64 - fair(*i);
        let next = match given.cmp(&layers) {
            std::cmp::Ordering::Equal => return counts,
            std::cmp::Ordering::Less => {
                (0..counts.len()).min_by(|a, b| excess(a).total_cmp(&excess(b))).map(|i| (i, counts[i] + 1))
            }
            std::cmp::Ordering::Greater => (0..counts.len())
                .filter(|i| counts[*i] > 1)
                .max_by(|a, b| excess(a).total_cmp(&excess(b)))
                .map(|i| (i, counts[i] - 1)),
        };
        let Some((i, count)) = next else { return counts };
        counts[i] = count;
    }
}

/// Which layers are where.
struct Plan {
    sizes: Sizes,
    /// The first layers, which stay here.
    local: usize,
    stages: Vec<(Arc<Link>, Range<usize>)>,
}

impl MlxSplitEngine {
    async fn plan(&self, model: &ModelSpec) -> Result<Plan, EngineError> {
        let failed = |reason: String| EngineError::Load { model: model.id.clone(), reason };
        let dir = model.path.clone();
        let sizes = tokio::task::spawn_blocking(move || measure(&dir)).await;
        let sizes = sizes.map_err(|e| failed(e.to_string()))?.map_err(failed)?;
        let mut peers: Vec<_> = self.peers.iter().map(|link| (link.free_memory(), link.clone())).collect();
        if peers.len() >= sizes.layers {
            // There is not even one layer for each. Those with the most room take part.
            peers.sort_by_key(|(free, _)| std::cmp::Reverse(*free));
            peers.truncate(sizes.layers.saturating_sub(1));
        }
        if peers.is_empty() {
            return Err(failed("there is nothing to divide among computers".into()));
        }
        let free: Vec<u64> = std::iter::once(self.free_bytes).chain(peers.iter().map(|(free, _)| *free)).collect();
        let counts = divide(sizes.layers, &free, sizes.head_bytes);
        let mut start = counts[0];
        let stages = peers.into_iter().zip(&counts[1..]).map(|((_, link), count)| {
            let layers = start..start + count;
            start = layers.end;
            (link, layers)
        });
        Ok(Plan { local: counts[0], stages: stages.collect(), sizes })
    }
}

/// What all stages of a loaded model have in common.
#[derive(Default)]
struct Shared {
    losses: Losses,
    /// A peer was lost, so the model is of no use any more.
    broken: CancellationToken,
    /// The model was unloaded.
    done: CancellationToken,
}

impl Shared {
    /// The reason for a failure is that a peer was lost, if one was.
    fn explain(&self, error: EngineError) -> EngineError {
        match error {
            EngineError::Runtime(_) | EngineError::Unloaded | EngineError::Load { .. } => {
                self.losses.first().unwrap_or(error)
            }
            other => other,
        }
    }
}

type Output = Result<Hidden, String>;

/// The step that a stage is working on. There is never more than one.
#[derive(Default)]
struct Waiting {
    since: Option<Instant>,
    output: Option<oneshot::Sender<Output>>,
    /// There will be no output any more.
    closed: bool,
}

/// One peer's part in a running model.
struct Stage {
    link: Arc<Link>,
    layers: Range<usize>,
    shared: Arc<Shared>,
    orders: mpsc::UnboundedSender<Vec<u8>>,
    waiting: Mutex<Waiting>,
}

impl Stage {
    /// How the peer's part is called where people see it.
    fn label(&self) -> String {
        format!("mlx:{}..{}", self.layers.start, self.layers.end)
    }

    fn order(&self, order: &Order, body: &[u8]) {
        // If this fails, the connection has ended, and so will the model.
        let _ = self.orders.send(frame(order, body));
    }

    /// Called on the thread of the engine, which waits for the output.
    fn step(&self, seq_id: u64, cached: usize, hidden: &Hidden) -> Result<Hidden, MlxError> {
        let failed = |reason: &str| MlxError::Remote(format!("peer `{}`: {reason}", self.link.name()));
        let (sender, output) = oneshot::channel();
        {
            let mut waiting = locked(&self.waiting);
            if waiting.closed {
                return Err(failed("it was lost"));
            }
            (waiting.since, waiting.output) = (Some(Instant::now()), Some(sender));
        }
        let Hidden { dtype, shape, bytes } = hidden;
        self.order(&Order::Step { seq_id, cached, dtype: *dtype, shape: *shape }, bytes);
        let output = output.blocking_recv().map_err(|_| failed("it was lost"))?;
        output.map_err(|reason| failed(&reason))
    }

    fn deliver(&self, output: Output) -> bool {
        let mut waiting = locked(&self.waiting);
        waiting.since = None;
        waiting.output.take().is_some_and(|sender| sender.send(output).is_ok())
    }

    /// Ends the waiting for a step.
    fn close(&self) {
        *locked(&self.waiting) = Waiting { closed: true, ..Waiting::default() };
    }

    /// Lets the peer load its layers. Afterwards, the connection has a task of its own.
    async fn open(
        self: &Arc<Self>,
        identity: &Identity,
        dir: PathBuf,
        hello: &StageHello,
        orders: mpsc::UnboundedReceiver<Vec<u8>>,
    ) -> Result<(), String> {
        let address = self.link.address().ok_or("it is offline")?;
        let config = tls::client_config(identity, tls::only(&self.link.fingerprint), tls::STAGE);
        let stream = tls::connect(&address, config.map_err(|e| e.to_string())?).await.map_err(|e| e.to_string())?;
        let (mut read, mut write) = tokio::io::split(stream);
        let broke = |e: std::io::Error| e.to_string();
        write.write_all(&frame(hello, &[])).await.map_err(broke)?;
        write.flush().await.map_err(broke)?;
        let need_weights = loop {
            match receive::<Report>(&mut read).await.map_err(broke)?.0 {
                Report::Found { need_weights } => break need_weights,
                Report::Failed { reason } => return Err(reason),
                Report::StillHere => {}
                Report::Ready { .. } | Report::Output { .. } => return Err("it speaks another protocol".into()),
            }
        };
        if need_weights {
            tracing::info!(peer = %self.link.name(), layers = ?self.layers, bytes = hello.weight_bytes, "sending layers");
            let sent = send_weights(&mut write, dir, self.layers.clone()).await;
            if let Err(error) = sent {
                // It may have said why it does not want them.
                let answer = async {
                    loop {
                        match receive::<Report>(&mut read).await {
                            Ok((Report::Failed { reason }, _)) => return reason,
                            Ok(_) => {}
                            Err(_) => return error.clone(),
                        }
                    }
                };
                return Err(tokio::time::timeout(QUIET, answer).await.unwrap_or(error.clone()));
            }
        }
        let (ready, loaded) = oneshot::channel();
        tokio::spawn(self.clone().attend(read, write, orders, ready));
        let lost = || match self.shared.losses.first() {
            Some(EngineError::PeerLost { reason, .. }) => reason,
            _ => "it was lost".to_owned(),
        };
        loaded.await.map_err(|_| lost())
    }

    /// Keeps the connection until the model is unloaded or the peer is lost.
    async fn attend(
        self: Arc<Self>,
        mut read: impl AsyncRead + Unpin,
        mut write: impl AsyncWrite + Unpin,
        orders: mpsc::UnboundedReceiver<Vec<u8>>,
        ready: oneshot::Sender<()>,
    ) {
        let gone = self.link.gone();
        let lost = tokio::select! {
            biased;
            () = self.shared.done.cancelled() => None,
            reason = self.listen(&mut read, ready) => Some(reason),
            result = send_all(&mut write, orders, &Order::StillHere) => result.err().map(|e| e.to_string()),
            () = gone.cancelled() => Some("it does not answer any more".into()),
            () = self.overdue() => Some("it took too long to compute its layers".into()),
        };
        if let Some(reason) = lost {
            self.shared.losses.note(&self.link.name(), &reason);
            self.shared.broken.cancel();
        }
        self.close();
        let _ = tokio::time::timeout(QUIET, write.shutdown()).await;
    }

    /// Takes in what the stage says. Returns the reason why it is lost.
    async fn listen(&self, read: &mut (impl AsyncRead + Unpin), ready: oneshot::Sender<()>) -> String {
        let mut ready = Some(ready);
        loop {
            let (report, bytes) = match receive::<Report>(read).await {
                Ok(message) => message,
                Err(error) => return error.to_string(),
            };
            match report {
                Report::StillHere => {}
                Report::Ready { memory_bytes } => {
                    tracing::debug!(peer = %self.link.name(), memory_bytes, layers = ?self.layers, "a stage is ready");
                    ready.take().map(|ready| ready.send(()));
                }
                // The stage works on, but not with this sequence.
                Report::Failed { reason } if ready.is_none() => {
                    if !self.deliver(Err(reason.clone())) {
                        return reason;
                    }
                }
                Report::Failed { reason } => return reason,
                Report::Output { dtype, shape } => {
                    self.deliver(Ok(Hidden { dtype, shape, bytes }));
                }
                Report::Found { .. } => return "it speaks another protocol".into(),
            }
        }
    }

    /// Returns when a step takes far too long although the peer is still there.
    async fn overdue(&self) {
        loop {
            tokio::time::sleep(QUIET).await;
            if locked(&self.waiting).since.is_some_and(|since| since.elapsed() > STEP_TIMEOUT) {
                return;
            }
        }
    }
}

/// Leads from the engine of this computer to all stages, one after the other.
struct Stages(Vec<Arc<Stage>>);

impl Stages {
    fn tell(&self, order: &Order) {
        self.0.iter().for_each(|stage| stage.order(order, &[]));
    }
}

impl PipelineTail for Stages {
    fn step(&self, sequence: u64, cached: usize, hidden: Hidden) -> Result<Hidden, MlxError> {
        self.0.iter().try_fold(hidden, |hidden, stage| stage.step(sequence, cached, &hidden))
    }

    fn trim(&self, sequence: u64, keep: usize) {
        self.tell(&Order::Trim { seq_id: sequence, keep });
    }

    fn fork(&self, from: u64, to: u64, keep: usize) {
        self.tell(&Order::Fork { src_id: from, dst_id: to, keep });
    }

    fn forget(&self, sequence: u64) {
        self.tell(&Order::DropSeq { seq_id: sequence });
    }

    fn release_buffers(&self) {
        self.tell(&Order::ReleaseBuffers);
    }
}

#[async_trait]
impl InferenceEngine for MlxSplitEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Mlx
    }

    fn status(&self) -> EngineStatus {
        let names: Vec<String> = self.peers.iter().map(|peer| peer.name()).collect();
        EngineStatus {
            kind: EngineKind::Mlx,
            available: runner_engine::mlx::is_available(),
            detail: format!("native execution together with {}", names.join(", ")),
            version: runner_mlx::runtime_version(),
            devices: names,
        }
    }

    fn check(&self, model: &ModelSpec) -> Result<(), EngineError> {
        MlxEngine::new(MlxConfig::default()).check(model)
    }

    async fn memory_needed(&self, model: &ModelSpec) -> u64 {
        let Ok(plan) = self.plan(model).await else { return 0 };
        let weights = plan.sizes.head_bytes + plan.sizes.layer_bytes * plan.local as u64;
        // Some room for the context, as for a whole model.
        weights + weights / 5
    }

    async fn load(&self, model: &ModelSpec) -> Result<Arc<dyn ModelSession>, EngineError> {
        self.check(model)?;
        let Plan { sizes, local, stages } = self.plan(model).await?;
        let shared = Arc::new(Shared::default());
        // Ends all connections if anything fails, and with them the stages.
        let guard = shared.done.clone().drop_guard();
        let mut lines = Vec::new();
        for (link, layers) in stages {
            let (orders, line) = mpsc::unbounded_channel();
            let stage = Stage { link, layers, shared: shared.clone(), orders, waiting: Mutex::default() };
            lines.push((Arc::new(stage), line));
        }
        let stages: Vec<Arc<Stage>> = lines.iter().map(|(stage, _)| stage.clone()).collect();

        let openings = lines.into_iter().map(|(stage, line)| {
            let (dir, id, config_json) = (model.path.clone(), model.id.clone(), sizes.config_json.clone());
            async move {
                let lost = |reason: String| EngineError::PeerLost { peer: stage.link.name(), reason };
                let layers = stage.layers.clone();
                let identified = {
                    let (dir, layers) = (dir.clone(), layers.clone());
                    tokio::task::spawn_blocking(move || identify(&dir, &layers, None)).await
                };
                let failed = |reason: String| EngineError::Load { model: id.clone(), reason };
                let identified = identified.map_err(|e| failed(e.to_string()))?.map_err(failed)?;
                let (model_digest, weight_bytes) =
                    identified.ok_or_else(|| failed(format!("it has no weights for the layers {layers:?}")))?;
                let hello = StageHello {
                    model_id: id.clone(),
                    model_digest,
                    weight_bytes,
                    start_layer: layers.start,
                    end_layer: layers.end,
                    config_json,
                };
                let gone = stage.link.gone();
                tokio::select! {
                    opened = stage.open(&self.identity, dir, &hello, line) => opened.map_err(lost),
                    () = gone.cancelled() => Err(lost("it does not answer any more".into())),
                }
            }
        });
        // All computers load at the same time. The stages are not used before all are ready.
        let engine = MlxEngine::new(MlxConfig::default());
        let head = engine.load_head(model, local, Box::new(Stages(stages.clone())));
        let (inner, _) = tokio::try_join!(head, futures_util::future::try_join_all(openings))
            .map_err(|error| shared.explain(error))?;

        for stage in &stages {
            stage.link.set_worker(Some(stage.label()));
        }
        let session = MlxSplitSession { inner, shared, stages, guard: Mutex::new(Some(guard)) };
        session.watch();
        Ok(Arc::new(session))
    }
}

struct MlxSplitSession {
    inner: Arc<dyn ModelSession>,
    shared: Arc<Shared>,
    stages: Vec<Arc<Stage>>,
    /// Ends the connections to the stages.
    guard: Mutex<Option<DropGuard>>,
}

impl MlxSplitSession {
    /// Frees the memory on all computers as soon as one of them is lost. Without its layers, the
    /// rest is of no use.
    fn watch(&self) {
        let (inner, shared, stages) = (self.inner.clone(), self.shared.clone(), self.stages.clone());
        tokio::spawn(async move {
            tokio::select! {
                () = shared.done.cancelled() => return,
                () = shared.broken.cancelled() => {}
            }
            inner.unload().await;
            shared.done.cancel();
            clear(&stages);
        });
    }
}

fn clear(stages: &[Arc<Stage>]) {
    stages.iter().for_each(|stage| stage.link.clear_worker(&stage.label()));
}

#[async_trait]
impl ModelSession for MlxSplitSession {
    fn info(&self) -> SessionInfo {
        self.inner.info()
    }

    async fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<EventStream, EngineError> {
        if let Some(error) = self.shared.losses.first() {
            return Err(error);
        }
        let events = self.inner.generate(request, cancel).await.map_err(|error| self.shared.explain(error))?;
        let start = (events, self.shared.clone(), false);
        Ok(Box::pin(futures_util::stream::unfold(start, |(mut events, shared, ended)| async move {
            if ended {
                return None;
            }
            let item = tokio::select! {
                biased;
                item = events.next() => item?,
                // The engine would notice too, but only at its next step.
                () = shared.broken.cancelled() => Err(EngineError::Unloaded),
            };
            let item = item.map_err(|error| shared.explain(error));
            let ended = item.is_err();
            Some((item, (events, shared, ended)))
        })))
    }

    fn is_usable(&self) -> bool {
        self.shared.losses.first().is_none() && self.inner.is_usable()
    }

    async fn unload(&self) {
        // The thread of the engine finishes its step first, so the stages have to stay until then.
        self.inner.unload().await;
        locked(&self.guard).take();
        clear(&self.stages);
    }
}

impl Drop for MlxSplitSession {
    fn drop(&mut self) {
        clear(&self.stages);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    #[test]
    fn layers_are_divided_by_free_memory() {
        assert_eq!(divide(32, &[64 * GB, 64 * GB], 0), [16, 16]);
        assert_eq!(divide(48, &[128 * GB, 32 * GB, 32 * GB], 0), [32, 8, 8]);
        // The leading computer also has the embedding and the output layer.
        assert_eq!(divide(30, &[20 * GB, 20 * GB], 10 * GB), [10, 20]);
        assert_eq!(divide(10, &[GB, 20 * GB], 10 * GB), [1, 9]);
    }

    #[test]
    fn everyone_gets_a_layer_and_no_layer_is_left_over() {
        // Unknown or used up memory is no reason to give up.
        assert_eq!(divide(9, &[0, 0, 0], GB), [3, 3, 3]);
        assert_eq!(divide(3, &[500 * GB, 1, 0], 0), [1, 1, 1]);
        for layers in 4..70 {
            for free in [[1, 1, 1, 1], [7, 5, 3, 2], [900, 1, 1, 1], [0, 0, 0, 5], [1, 0, 1000, 3]] {
                let counts = divide(layers, &free.map(|free| free * GB), 3 * GB);
                assert_eq!(counts.iter().sum::<usize>(), layers, "{layers} {free:?}");
                assert!(counts.iter().all(|count| *count > 0), "{layers} {free:?}: {counts:?}");
            }
        }
    }

    /// Writes a file of tensors with four 32-bit numbers each. All bytes of one have this value.
    fn write_file(path: &Path, tensors: &[(&str, u8)]) {
        let entry = |(i, (name, _)): (usize, &(&str, u8))| {
            let offsets = [i * 16, i * 16 + 16];
            (name.to_string(), serde_json::json!({ "dtype": "F32", "shape": [2, 2], "data_offsets": offsets }))
        };
        let header: serde_json::Map<_, _> = tensors.iter().enumerate().map(entry).collect();
        let header = serde_json::to_vec(&header).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        tensors.iter().for_each(|(_, value)| out.extend([*value; 16]));
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn the_same_weights_are_recognized_however_they_are_stored() {
        let [whole, parts, other] = [(); 3].map(|()| tempfile::tempdir().unwrap());
        let [first, second, third] = [("model.layers.0.a", 1), ("model.layers.1.a", 2), ("model.layers.1.b", 3)];
        write_file(&whole.path().join(WEIGHTS), &[first, second, third, ("model.norm.weight", 4)]);

        write_file(&parts.path().join("model-00001-of-00002.safetensors"), &[third]);
        write_file(&parts.path().join("model-00002-of-00002.safetensors"), &[second, first]);
        let index = serde_json::json!({ "weight_map": {
            first.0: "model-00002-of-00002.safetensors",
            second.0: "model-00002-of-00002.safetensors",
            third.0: "model-00001-of-00002.safetensors",
        }});
        std::fs::write(parts.path().join("model.safetensors.index.json"), index.to_string()).unwrap();

        // Only the second layer is different.
        write_file(&other.path().join(WEIGHTS), &[first, second, ("model.layers.1.b", 9)]);

        let of = |dir: &tempfile::TempDir, layers| identify(dir.path(), &layers, None).unwrap().unwrap();
        assert_eq!(of(&whole, 0..2), of(&parts, 0..2));
        assert_eq!(of(&whole, 0..2).1, 48);
        assert_eq!(of(&whole, 0..1), of(&other, 0..1));
        assert_ne!(of(&whole, 1..2).0, of(&other, 1..2).0);
        assert_ne!(of(&whole, 0..1).0, of(&whole, 1..2).0);

        // Nothing has to be read if the size is different, or if there is no such layer.
        assert_eq!(identify(whole.path(), &(0..2), Some(47)).unwrap(), None);
        assert_eq!(identify(whole.path(), &(2..3), None).unwrap(), None);
    }

    #[tokio::test]
    async fn messages_arrive_with_what_comes_with_them() {
        let order = Order::Step { seq_id: 7, cached: 3, dtype: FloatType::Bf16, shape: [1, 2, 2] };
        let mut sent = frame(&order, &[1, 2, 3, 4, 5, 6, 7, 8]);
        sent.extend(frame(&Order::StillHere, &[]));
        let mut line = &sent[..];
        let (order, body) = receive::<Order>(&mut line).await.unwrap();
        assert!(matches!(order, Order::Step { seq_id: 7, cached: 3, dtype: FloatType::Bf16, shape: [1, 2, 2] }));
        assert_eq!(body, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(matches!(receive::<Order>(&mut line).await.unwrap(), (Order::StillHere, body) if body.is_empty()));
        assert_eq!(receive::<Order>(&mut line).await.unwrap_err().kind(), std::io::ErrorKind::UnexpectedEof);

        // Nobody can make this computer set aside any amount of memory.
        let mut huge = &[[0; 4], u32::MAX.to_le_bytes()].concat()[..];
        assert!(receive::<Order>(&mut huge).await.unwrap_err().to_string().contains("too long"));
    }

    #[tokio::test(start_paused = true)]
    async fn a_quiet_side_is_still_there_and_a_silent_one_is_not() {
        let (mut here, mut there) = tokio::io::duplex(1024);
        let (orders, line) = mpsc::unbounded_channel::<Vec<u8>>();
        let sending = tokio::spawn(async move { send_all(&mut there, line, &Order::StillHere).await });
        // It has nothing to say for much longer than anyone waits for a silent one.
        for _ in 0..20 {
            assert!(matches!(receive::<Order>(&mut here).await.unwrap().0, Order::StillHere));
        }
        drop(orders);
        sending.await.unwrap().unwrap();

        let (mut here, _silent) = tokio::io::duplex(1024);
        let started = tokio::time::Instant::now();
        assert_eq!(receive::<Order>(&mut here).await.unwrap_err().kind(), std::io::ErrorKind::TimedOut);
        assert_eq!(started.elapsed().as_secs(), SILENCE.as_secs());
    }

    #[test]
    fn weights_that_were_sent_here_do_not_stay() {
        let dir = tempfile::tempdir().unwrap();
        let stages = dir.path().join("stages");
        let staging = Staging::create(&stages).unwrap();
        std::fs::write(staging.0.join(WEIGHTS), "weights").unwrap();
        let folder = staging.0.clone();
        drop(staging);
        assert!(!folder.exists());

        // A runner that was killed could not do that, so the next one does.
        let left = Staging::create(&stages).unwrap();
        std::fs::write(left.0.join(WEIGHTS), "weights").unwrap();
        let folder = left.0.clone();
        std::mem::forget(left);
        let pool = StagePool::new(stages, ModelLibrary::open(dir.path().join("models")).unwrap());
        assert!(!folder.exists());
        assert!(pool.list().is_empty());
    }
}
