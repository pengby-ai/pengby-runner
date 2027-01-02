//! The runner's own management, telemetry and cluster types (`/api/v1/*`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// Which backend executes a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    /// Native Apple silicon execution.
    Mlx,
    /// GGUF execution on Metal, CUDA, Vulkan or CPU.
    Ggml,
    /// High-concurrency serving on Linux GPU servers.
    Rack,
}

impl EngineKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::Ggml => "ggml",
            Self::Rack => "rack",
        }
    }
}

impl fmt::Display for EngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A user's engine preference: a fixed engine, or `auto` to let the runner decide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineChoice {
    #[default]
    Auto,
    Mlx,
    Ggml,
    Rack,
}

impl EngineChoice {
    pub fn fixed(self) -> Option<EngineKind> {
        match self {
            Self::Auto => None,
            Self::Mlx => Some(EngineKind::Mlx),
            Self::Ggml => Some(EngineKind::Ggml),
            Self::Rack => Some(EngineKind::Rack),
        }
    }
}

impl FromStr for EngineChoice {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "mlx" => Ok(Self::Mlx),
            "ggml" => Ok(Self::Ggml),
            "rack" => Ok(Self::Rack),
            _ => Err(format!("unknown engine `{text}`; expected auto, mlx, ggml or rack")),
        }
    }
}

// ---------------------------------------------------------------- status

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Status {
    pub version: String,
    pub started_at_ms: i64,
    pub uptime_seconds: u64,
    pub listen: String,
    pub home: String,
    pub engine_choice: EngineChoice,
    pub engines: Vec<EngineStatus>,
    pub loaded_models: Vec<LoadedModel>,
    pub active_requests: u32,
    pub queued_requests: u32,
    pub cache: CacheStats,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineStatus {
    pub kind: EngineKind,
    pub available: bool,
    /// Why the engine cannot run here, or what it is bound to when it can.
    pub detail: String,
    pub version: Option<String>,
    pub devices: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadedModel {
    pub id: String,
    pub engine: EngineKind,
    pub memory_bytes: u64,
    pub context_length: u32,
    pub slots: u32,
    /// Requests may have images.
    #[serde(default)]
    pub vision: bool,
    pub active_requests: u32,
    pub loaded_at_ms: i64,
    pub last_used_ms: i64,
    /// When the idle timer will unload the model. `None` keeps it loaded.
    pub expires_at_ms: Option<i64>,
}

// ---------------------------------------------------------------- hardware

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    pub gpus: Vec<GpuInfo>,
    pub gpu_links: Vec<GpuLink>,
    pub thunderbolt: Vec<NetworkPort>,
    pub storage: Option<StorageInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CpuInfo {
    pub brand: String,
    pub physical_cores: u32,
    pub logical_cores: u32,
    pub performance_cores: Option<u32>,
    pub efficiency_cores: Option<u32>,
    /// Instruction-set extensions that matter for inference, such as `avx2` or `neon`.
    pub simd: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
    /// True when the CPU and the GPU share one pool.
    pub unified: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuBackend {
    Metal,
    Cuda,
    Rocm,
    Vulkan,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub backend: GpuBackend,
    /// Memory the GPU may use. On unified-memory Macs this is the wired limit, not all RAM.
    pub memory_total_bytes: u64,
    pub memory_free_bytes: u64,
    pub cores: Option<u32>,
    pub compute_capability: Option<String>,
    pub driver_version: Option<String>,
}

/// A direct GPU-to-GPU connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLink {
    pub from: u32,
    pub to: u32,
    pub nvlink_lanes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetworkPort {
    pub name: String,
    pub device: String,
    pub is_bridge: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageInfo {
    pub path: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitVerdict {
    FitsFast,
    FitsTight,
    HybridOffload,
    SsdStream,
    ClusterSplit,
    TooLarge,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitAssessment {
    pub verdict: FitVerdict,
    pub explanation: String,
    pub recommended_engine: EngineKind,
    /// Weights, estimated KV cache and working buffers together.
    pub required_bytes: u64,
    pub kv_cache_bytes: u64,
    /// What this machine can give the model on its fastest path.
    pub fast_budget_bytes: u64,
}

// ---------------------------------------------------------------- catalog

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTier {
    Fast,
    Balanced,
    Strong,
    #[serde(alias = "embeddings")]
    Embedding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Capabilities {
    pub tools: bool,
    pub reasoning: bool,
    pub vision: bool,
    pub embeddings: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    Gguf,
    Mlx,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub family: String,
    pub tier: ModelTier,
    pub capabilities: Capabilities,
    pub parameters: u64,
    pub context_length: u32,
    pub license: String,
    #[serde(default)]
    pub is_moe: bool,
    pub variants: Vec<ModelVariant>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelVariant {
    pub format: ModelFormat,
    pub quantization: String,
    /// The architecture name the weights declare, such as `qwen3`.
    pub architecture: String,
    pub repo: String,
    pub revision: String,
    pub total_bytes: u64,
    /// Empty if the hub lists the files separately, under `tag`.
    #[serde(default)]
    pub files: Vec<RemoteFile>,
    /// What the hub calls this variant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteFile {
    pub name: String,
    pub size: u64,
    /// Known for large files only. Small text files are not content-addressed upstream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstalledModel {
    pub id: String,
    pub format: ModelFormat,
    pub quantization: String,
    pub architecture: String,
    /// Directory that holds the model's files.
    pub path: String,
    pub files: Vec<RemoteFile>,
    pub total_bytes: u64,
    pub source: ModelSource,
    pub installed_at_ms: i64,
    #[serde(default)]
    pub capabilities: Capabilities,
    #[serde(default)]
    pub context_length: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSource {
    Hub { repo: String, revision: String },
    Import { origin: String, linked: bool },
}

/// A catalog model, and how it would do on this computer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogEntry {
    #[serde(flatten)]
    pub model: CatalogModel,
    /// The variant that a pull without a format would fetch.
    pub choice: VariantChoice,
    pub fit: FitAssessment,
    pub installed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantChoice {
    pub format: ModelFormat,
    pub quantization: String,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogResponse {
    /// False if the hub did not answer and this is the list in the program.
    pub from_hub: bool,
    pub models: Vec<CatalogEntry>,
}

/// An installed model, and what is known about it at the moment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    #[serde(flatten)]
    pub model: InstalledModel,
    /// The engine that would run it, or `None` with the reason below.
    pub engine: Option<EngineKind>,
    pub problem: Option<String>,
    pub fit: FitAssessment,
    pub loaded: Option<LoadedModel>,
    pub placement: Placement,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RemoteModel {
    pub id: String,
    pub peers: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelsResponse {
    pub models: Vec<ModelEntry>,
    /// Models that only other computers in the cluster, or an attached worker, have.
    pub remote: Vec<RemoteModel>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PullModel {
    pub model: String,
    #[serde(default)]
    pub format: Option<ModelFormat>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportModel {
    pub path: String,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub link: bool,
    /// The GGUF file that lets the model see images, if it is not in the same folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<String>,
}

// ---------------------------------------------------------------- settings

/// What can be changed while the runner works. It is kept across restarts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub engine: EngineChoice,
    /// `None` keeps models loaded until something else needs the memory.
    pub keep_alive_seconds: Option<u64>,
    pub ram_cache_bytes: u64,
    pub ssd_cache_bytes: u64,
    pub hub_url: String,
    /// The address of a vLLM or SGLang server on this computer.
    pub worker_url: Option<String>,
}

// ---------------------------------------------------------------- downloads

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadState {
    Queued,
    Downloading,
    Verifying,
    Completed,
    Cancelled,
    Failed,
}

impl DownloadState {
    pub fn is_final(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub id: String,
    pub model_id: String,
    pub state: DownloadState,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub bytes_per_second: f64,
    pub files_total: u32,
    pub files_done: u32,
    pub error: Option<String>,
}

// ---------------------------------------------------------------- activity

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RequestStatus {
    Ok,
    Cancelled,
    Error,
}

impl RequestStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }
}

/// One finished request. It has no field that could carry prompt or output text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivityRecord {
    pub timestamp_ms: i64,
    pub model_id: String,
    pub engine: EngineKind,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub decode_tps: Option<f64>,
    pub status: RequestStatus,
    pub peer_node: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ActivitySummary {
    pub requests: u64,
    pub errors: u64,
    pub cancelled: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub mean_ttft_ms: Option<f64>,
    pub mean_decode_tps: Option<f64>,
    pub by_model: Vec<ModelActivity>,
    pub recent: Vec<ActivityRecord>,
    /// The same time in equal parts, for a chart.
    #[serde(default)]
    pub timeline: Vec<ActivityBucket>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct ActivityBucket {
    pub start_ms: i64,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub mean_decode_tps: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelActivity {
    pub model_id: String,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    #[serde(default)]
    pub errors: u64,
    #[serde(default)]
    pub mean_ttft_ms: Option<f64>,
    #[serde(default)]
    pub mean_decode_tps: Option<f64>,
}

// ---------------------------------------------------------------- cache

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub total_saved_prompt_tokens: u64,
    pub ram_used_bytes: u64,
    pub ram_budget_bytes: u64,
    pub ssd_used_bytes: u64,
    pub ssd_budget_bytes: u64,
    pub entry_count: u64,
}

// ---------------------------------------------------------------- bench

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchRequest {
    pub model: String,
    #[serde(default)]
    pub engine: EngineChoice,
    #[serde(default = "BenchRequest::default_prompt_tokens")]
    pub prompt_tokens: u32,
    #[serde(default = "BenchRequest::default_output_tokens")]
    pub output_tokens: u32,
    #[serde(default = "BenchRequest::default_repeats")]
    pub repeats: u32,
    #[serde(default = "BenchRequest::default_concurrency")]
    pub concurrency: u32,
}

impl BenchRequest {
    fn default_prompt_tokens() -> u32 {
        512
    }
    fn default_output_tokens() -> u32 {
        128
    }
    fn default_repeats() -> u32 {
        3
    }
    fn default_concurrency() -> u32 {
        1
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchResult {
    pub model: String,
    pub engine: EngineKind,
    pub prompt_tokens: u32,
    pub output_tokens: u32,
    pub concurrency: u32,
    pub load_ms: f64,
    pub samples: Vec<BenchSample>,
    pub median_ttft_ms: f64,
    pub median_prefill_tps: f64,
    pub median_decode_tps: f64,
    pub peak_memory_bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BenchSample {
    pub ttft_ms: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
}

// ---------------------------------------------------------------- cluster and cloud

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ClusterState {
    pub enabled: bool,
    pub node_id: String,
    pub node_name: String,
    pub fingerprint: String,
    /// Where other computers reach this one, if the cluster is on.
    #[serde(default)]
    pub address: Option<String>,
    pub peers: Vec<ClusterPeer>,
    pub discovered: Vec<DiscoveredNode>,
    /// Set while this node is waiting for another one to type its PIN.
    pub pairing: Option<PairingWindow>,
    /// Models that do not use the automatic placement.
    #[serde(default)]
    pub placements: BTreeMap<String, Placement>,
    #[serde(default)]
    pub transfers: Vec<TransferProgress>,
}

/// Where a model runs in a cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum Placement {
    /// On the computer that answers soonest. Split only if it fits on none.
    #[default]
    Auto,
    /// Never on another computer.
    LocalOnly,
    /// Always shared by all computers that are online.
    Split { mode: SplitKind },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SplitKind {
    /// Each computer has some of the layers.
    #[default]
    Pipeline,
    /// Each computer has a part of every layer. Needs a fast connection.
    Tensor,
}

impl fmt::Display for Placement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::LocalOnly => "local",
            Self::Split { mode: SplitKind::Pipeline } => "split-pipeline",
            Self::Split { mode: SplitKind::Tensor } => "split-tensor",
        })
    }
}

impl FromStr for Placement {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "local" => Ok(Self::LocalOnly),
            "split" | "split-pipeline" => Ok(Self::Split { mode: SplitKind::Pipeline }),
            "split-tensor" => Ok(Self::Split { mode: SplitKind::Tensor }),
            _ => Err(format!("unknown placement `{text}`; expected auto, local, split-pipeline or split-tensor")),
        }
    }
}

/// A model on its way to another computer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferProgress {
    pub id: String,
    pub model_id: String,
    pub peer: String,
    pub state: DownloadState,
    pub total_bytes: u64,
    pub sent_bytes: u64,
    pub bytes_per_second: f64,
    pub error: Option<String>,
}

/// With a target and its PIN, this pairs with that computer. Without them it shows a PIN here.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PairPeer {
    /// `host:port`, or the name or id of a computer that was found.
    pub target: Option<String>,
    pub pin: Option<String>,
    /// Takes back the PIN that is shown.
    pub close: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerName {
    pub peer: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaceModel {
    pub model: String,
    pub placement: Placement,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SendModel {
    pub model: String,
    pub peer: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PeerHealth {
    Online,
    Degraded,
    Offline,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterPeer {
    pub node_id: String,
    pub name: String,
    pub address: String,
    pub fingerprint: String,
    pub health: PeerHealth,
    pub round_trip_ms: Option<f64>,
    pub free_memory_bytes: u64,
    pub total_memory_bytes: u64,
    pub installed_models: Vec<String>,
    pub loaded_models: Vec<String>,
    pub active_requests: u32,
    pub decode_tps: Option<f64>,
    pub worker_address: Option<String>,
    pub last_seen_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredNode {
    pub node_id: String,
    pub name: String,
    pub address: String,
    pub paired: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairingWindow {
    pub pin: String,
    pub expires_at_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CloudLinkState {
    #[default]
    Disconnected,
    Connecting,
    Connected,
    /// Joined, but turned off for now.
    Paused,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CloudEndpointStatus {
    pub state: CloudLinkState,
    pub endpoint_id: Option<String>,
    pub public_url: Option<String>,
    pub shared_models: Vec<String>,
    pub connected_since_ms: Option<i64>,
    pub last_error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn engine_choice_parses_every_name_and_rejects_others() {
        for (text, kind) in [
            ("auto", None),
            ("MLX", Some(EngineKind::Mlx)),
            ("ggml", Some(EngineKind::Ggml)),
            ("rack", Some(EngineKind::Rack)),
        ] {
            assert_eq!(text.parse::<EngineChoice>().unwrap().fixed(), kind);
        }
        assert!("gpu".parse::<EngineChoice>().unwrap_err().contains("expected auto"));
    }

    #[test]
    fn placements_read_what_they_write() {
        for text in ["auto", "local", "split-pipeline", "split-tensor"] {
            let placement: Placement = text.parse().unwrap();
            assert_eq!(placement.to_string(), text);
            let value = serde_json::to_value(placement).unwrap();
            assert_eq!(serde_json::from_value::<Placement>(value).unwrap(), placement);
        }
        let split = Placement::Split { mode: SplitKind::Tensor };
        assert_eq!(serde_json::to_value(split).unwrap(), json!({"policy": "split", "mode": "tensor"}));
        assert!("everywhere".parse::<Placement>().is_err());
    }

    #[test]
    fn bench_request_fills_defaults() {
        let bench: BenchRequest = serde_json::from_value(json!({"model": "m"})).unwrap();
        assert_eq!((bench.prompt_tokens, bench.output_tokens, bench.repeats, bench.concurrency), (512, 128, 3, 1));
        assert_eq!(bench.engine, EngineChoice::Auto);
    }

    #[test]
    fn verdicts_and_sources_have_stable_wire_names() {
        assert_eq!(serde_json::to_value(FitVerdict::HybridOffload).unwrap(), json!("hybrid_offload"));
        assert_eq!(
            serde_json::to_value(ModelSource::Import { origin: "/m".into(), linked: true }).unwrap(),
            json!({"kind": "import", "origin": "/m", "linked": true})
        );
    }

    #[test]
    fn activity_records_have_no_room_for_text() {
        let record = ActivityRecord {
            timestamp_ms: 1,
            model_id: "m".into(),
            engine: EngineKind::Ggml,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ttft_ms: None,
            total_ms: 1.0,
            decode_tps: None,
            status: RequestStatus::Ok,
            peer_node: None,
        };
        let value = serde_json::to_value(record).unwrap();
        let mut keys: Vec<&str> = value.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "cached_tokens",
                "completion_tokens",
                "decode_tps",
                "engine",
                "model_id",
                "peer_node",
                "prompt_tokens",
                "status",
                "timestamp_ms",
                "total_ms",
                "ttft_ms"
            ]
        );
    }
}
