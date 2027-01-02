//! What this computer can do by itself: its models, engines and memory.

use async_trait::async_trait;
use runner_cluster::{ModelBrief, NodeHost, NodeSnapshot};
use runner_engine::{
    EmbedRequest, Embeddings, EngineError, EngineManager, GenerateRequest, ManagedStream, ModelSpec, RackEngine,
    RunOptions,
};
use runner_hardware::{assess_fit, detect};
use runner_protocol::manage::{FitAssessment, FitVerdict, HardwareProfile, InstalledModel, ModelFormat};
use runner_store::activity::ActivityLedger;
use runner_store::library::ModelLibrary;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Models can take more, but this is enough for most requests.
const TYPICAL_CONTEXT: u32 = 8192;
/// How old the numbers may be that are sent to other computers and shown in the dashboard.
const SNAPSHOT_AGE: Duration = Duration::from_millis(400);
const HARDWARE_AGE: Duration = Duration::from_secs(5);
const SPEED_WINDOW_MS: i64 = 7 * 24 * 3600 * 1000;

pub(crate) struct Node {
    pub manager: EngineManager,
    pub library: ModelLibrary,
    pub ledger: Arc<ActivityLedger>,
    /// The same engine that the manager uses.
    pub rack: RwLock<Arc<RackEngine>>,
    pub hardware: Hardware,
    /// Models that an attached vLLM or SGLang server offers by itself.
    pub worker_models: RwLock<Vec<String>>,
    snapshot: Mutex<Option<(Instant, NodeSnapshot)>>,
}

/// A description of this computer that is renewed in the background.
pub(crate) struct Hardware {
    models_dir: PathBuf,
    latest: Arc<RwLock<(Instant, HardwareProfile)>>,
    renewing: Arc<AtomicBool>,
}

impl Hardware {
    pub fn detect(models_dir: PathBuf) -> Self {
        let found = detect(&models_dir);
        Self { models_dir, latest: Arc::new(RwLock::new((Instant::now(), found))), renewing: Arc::default() }
    }

    /// Never waits. The free memory can be a few seconds old.
    pub fn profile(&self) -> HardwareProfile {
        let (at, profile) = self.latest.read().unwrap_or_else(PoisonError::into_inner).clone();
        if at.elapsed() > HARDWARE_AGE && !self.renewing.swap(true, Ordering::Relaxed) {
            let (models_dir, latest, renewing) = (self.models_dir.clone(), self.latest.clone(), self.renewing.clone());
            // Some of this asks other programs, which can take a while.
            std::thread::spawn(move || {
                let found = detect(&models_dir);
                *latest.write().unwrap_or_else(PoisonError::into_inner) = (Instant::now(), found);
                renewing.store(false, Ordering::Relaxed);
            });
        }
        profile
    }

    pub fn fit(
        &self,
        format: ModelFormat,
        bytes: u64,
        context: Option<u32>,
        is_moe: bool,
        cluster_free: u64,
    ) -> FitAssessment {
        let context = context.unwrap_or(TYPICAL_CONTEXT).min(TYPICAL_CONTEXT);
        assess_fit(&self.profile(), format, bytes, context, is_moe, cluster_free)
    }
}

/// One line for people, such as `Apple M4 Max · 64 GB`.
pub(crate) fn headline(hardware: &HardwareProfile) -> String {
    let gigabytes = |bytes: u64| (bytes as f64 / f64::from(1 << 30)).round() as u64;
    let gpus: Vec<_> = hardware.gpus.iter().collect();
    match gpus.first() {
        Some(gpu) if !hardware.memory.unified => {
            let count = if gpus.len() > 1 { format!("{} × ", gpus.len()) } else { String::new() };
            format!("{count}{} · {} GB", gpu.name, gigabytes(gpu.memory_total_bytes))
        }
        _ => format!("{} · {} GB", hardware.cpu.brand, gigabytes(hardware.memory.total_bytes)),
    }
}

/// Free and total bytes of the memory that models run in.
fn model_memory(hardware: &HardwareProfile) -> (u64, u64) {
    if hardware.gpus.is_empty() {
        return (hardware.memory.available_bytes, hardware.memory.total_bytes);
    }
    let sum = |bytes: fn(&runner_protocol::manage::GpuInfo) -> u64| hardware.gpus.iter().map(bytes).sum();
    (sum(|gpu| gpu.memory_free_bytes), sum(|gpu| gpu.memory_total_bytes))
}

pub(crate) fn now_ms() -> i64 {
    let elapsed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX)
}

impl Node {
    pub fn new(
        manager: EngineManager,
        rack: Arc<RackEngine>,
        library: ModelLibrary,
        ledger: Arc<ActivityLedger>,
    ) -> Self {
        Self {
            manager,
            hardware: Hardware::detect(library.root().to_path_buf()),
            library,
            ledger,
            rack: RwLock::new(rack),
            worker_models: RwLock::default(),
            snapshot: Mutex::default(),
        }
    }

    /// Asks an attached worker again which models it serves.
    pub async fn refresh_worker(&self) {
        let rack = self.rack.read().unwrap_or_else(PoisonError::into_inner).clone();
        let models = rack.worker_models().await.unwrap_or_else(|error| {
            tracing::debug!(%error, "the rack worker did not list its models");
            Vec::new()
        });
        *self.worker_models.write().unwrap_or_else(PoisonError::into_inner) = models;
    }

    pub fn worker_models(&self) -> Vec<String> {
        self.worker_models.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The name of a model as it is installed. A name without a tag stands for the only model,
    /// or the newest one, that has any.
    pub fn local_name(&self, name: &str) -> Option<String> {
        let name = name.strip_suffix(":latest").unwrap_or(name);
        let installed = self.library.list().unwrap_or_default();
        let names: Vec<String> = installed.into_iter().map(|model| model.id).chain(self.worker_models()).collect();
        find_name(name, &names)
    }

    /// The installed copy of a model that is used. Two formats can have the same name, and then
    /// it is the newest one that the chosen engine can run.
    fn copy_of<'a>(&self, model: &str, installed: &'a [InstalledModel]) -> Option<&'a InstalledModel> {
        let copies: Vec<_> = installed.iter().filter(|known| known.id.eq_ignore_ascii_case(model)).collect();
        let runs = |copy: &InstalledModel| {
            ModelSpec::from_installed(copy).and_then(|spec| self.manager.engine_for(&spec)).is_ok()
        };
        let best = copies.iter().find(|copy| copies.len() > 1 && runs(copy));
        best.or(copies.first()).copied()
    }

    pub fn spec(&self, model: &str) -> Result<ModelSpec, EngineError> {
        if let Some(installed) = self.installed(model) {
            return ModelSpec::from_installed(&installed);
        }
        match self.worker_models().into_iter().find(|id| id.eq_ignore_ascii_case(model)) {
            Some(id) => Ok(ModelSpec::external(id)),
            None => Err(EngineError::InvalidRequest(format!("the model `{model}` is not installed"))),
        }
    }

    fn describe(&self) -> NodeSnapshot {
        let hardware = self.hardware.profile();
        let (free, total) = model_memory(&hardware);
        let loaded = self.manager.loaded();
        let speeds = self.ledger.local_speeds(now_ms() - SPEED_WINDOW_MS).unwrap_or_default();
        let speeds: HashMap<String, f64> = speeds.into_iter().collect();
        let brief = |model: InstalledModel| {
            let running = loaded.iter().find(|loaded| loaded.id == model.id);
            let fit = self.hardware.fit(model.format, model.total_bytes, model.context_length, false, 0);
            ModelBrief {
                format: Some(model.format),
                total_bytes: model.total_bytes,
                needed_bytes: fit.required_bytes,
                // What is loaded has its memory already.
                fits: running.is_some() || matches!(fit.verdict, FitVerdict::FitsFast | FitVerdict::FitsTight),
                loaded: running.is_some(),
                slots: running.map_or(1, |running| running.slots),
                active: running.map_or(0, |running| running.active_requests),
                decode_tps: speeds.get(&model.id).copied(),
                prefill_tps: None,
                embeddings: model.capabilities.embeddings,
                id: model.id,
            }
        };
        let mut models: Vec<ModelBrief> = Vec::new();
        let installed = self.library.list().unwrap_or_default();
        for model in &installed {
            if !models.iter().any(|known| known.id.eq_ignore_ascii_case(&model.id)) {
                models.extend(self.copy_of(&model.id, &installed).cloned().map(brief));
            }
        }
        for id in self.worker_models() {
            if !models.iter().any(|known| known.id.eq_ignore_ascii_case(&id)) {
                let active = loaded.iter().find(|loaded| loaded.id == id).map_or(0, |loaded| loaded.active_requests);
                models.push(ModelBrief {
                    decode_tps: speeds.get(&id).copied(),
                    id,
                    format: None,
                    total_bytes: 0,
                    needed_bytes: 0,
                    fits: true,
                    loaded: true,
                    slots: 256,
                    active,
                    prefill_tps: None,
                    embeddings: false,
                });
            }
        }
        NodeSnapshot {
            version: env!("CARGO_PKG_VERSION").into(),
            hardware: headline(&hardware),
            free_memory_bytes: free,
            total_memory_bytes: total,
            models,
            active_requests: self.manager.load().0,
            mlx_available: runner_engine::mlx::is_available(),
        }
    }
}

pub(crate) fn find_name(name: &str, names: &[String]) -> Option<String> {
    let exact = names.iter().find(|known| known.eq_ignore_ascii_case(name));
    let tagged = |known: &&String| {
        known.len() > name.len()
            && known.as_bytes()[name.len()] == b':'
            && known.as_bytes()[..name.len()].eq_ignore_ascii_case(name.as_bytes())
    };
    let guess = || names.iter().find(tagged).filter(|_| !name.is_empty() && !name.contains(':'));
    exact.or_else(guess).cloned()
}

#[async_trait]
impl NodeHost for Node {
    fn snapshot(&self) -> NodeSnapshot {
        let mut cached = self.snapshot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, snapshot)) = cached.as_ref()
            && at.elapsed() < SNAPSHOT_AGE
        {
            return snapshot.clone();
        }
        let snapshot = self.describe();
        *cached = Some((Instant::now(), snapshot.clone()));
        snapshot
    }

    fn fresh_snapshot(&self) -> NodeSnapshot {
        let mut cached = self.snapshot.lock().unwrap_or_else(PoisonError::into_inner);
        let snapshot = self.describe();
        *cached = Some((Instant::now(), snapshot.clone()));
        snapshot
    }

    fn library(&self) -> &ModelLibrary {
        &self.library
    }

    fn installed(&self, model: &str) -> Option<InstalledModel> {
        self.copy_of(model, &self.library.list().ok()?).cloned()
    }

    async fn generate(
        &self,
        model: &str,
        request: GenerateRequest,
        cancel: CancellationToken,
        options: RunOptions,
    ) -> Result<ManagedStream, EngineError> {
        let spec = self.spec(model)?;
        if spec.embeddings {
            return Err(EngineError::InvalidRequest(format!(
                "`{}` turns text into vectors and cannot answer",
                spec.id
            )));
        }
        self.manager.generate(&spec, request, cancel, options).await
    }

    async fn embed(&self, model: &str, request: EmbedRequest, options: RunOptions) -> Result<Embeddings, EngineError> {
        self.manager.embed(&self.spec(model)?, request, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_engine::{InferenceEngine, ManagerConfig, RackConfig};
    use runner_protocol::manage::{Capabilities, EngineChoice, ModelFormat, ModelSource, RemoteFile};

    #[tokio::test]
    async fn the_engine_decides_between_two_formats_of_a_model() {
        let dir = tempfile::tempdir().unwrap();
        let library = ModelLibrary::open(dir.path().join("models")).unwrap();
        for (format, file, installed_at_ms) in
            [(ModelFormat::Gguf, "m.gguf", 1), (ModelFormat::Mlx, "model.safetensors", 2)]
        {
            let path = library.directory_for("m:1", format, "q");
            std::fs::create_dir_all(&path).unwrap();
            let model = InstalledModel {
                id: "m:1".into(),
                format,
                quantization: "q".into(),
                architecture: "qwen3".into(),
                path: path.to_str().unwrap().into(),
                files: vec![RemoteFile { name: file.into(), size: 1, sha256: None }],
                total_bytes: 1,
                source: ModelSource::Import { origin: String::new(), linked: false },
                installed_at_ms,
                capabilities: Capabilities::default(),
                context_length: None,
            };
            library.register(&model).unwrap();
        }
        let manager = EngineManager::new(ManagerConfig { choice: EngineChoice::Ggml, ..Default::default() });
        let ledger = Arc::new(ActivityLedger::open(&dir.path().join("activity.db")).unwrap());
        let node = Node::new(manager, Arc::new(RackEngine::new(RackConfig::default())), library, ledger);
        // The other one is newer, but this engine cannot run it.
        assert_eq!(node.installed("M:1").unwrap().format, ModelFormat::Gguf);
        assert_eq!(node.spec("m:1").unwrap().format, Some(ModelFormat::Gguf));
        let models = node.snapshot().models;
        assert_eq!((models.len(), models[0].format), (1, Some(ModelFormat::Gguf)));
        if runner_engine::MlxEngine::new(Default::default()).status().available {
            node.manager.set_choice(EngineChoice::Mlx);
            assert_eq!(node.installed("m:1").unwrap().format, ModelFormat::Mlx);
        }
        assert_eq!(node.installed("m:2"), None);
    }

    #[test]
    fn a_name_without_a_tag_is_completed() {
        let names = ["qwen3:8b".to_owned(), "qwen3:0.6b".into(), "hf:a/b".into(), "Plain".into()];
        assert_eq!(find_name("QWEN3:0.6B", &names).as_deref(), Some("qwen3:0.6b"));
        assert_eq!(find_name("qwen3", &names).as_deref(), Some("qwen3:8b"));
        assert_eq!(find_name("plain", &names).as_deref(), Some("Plain"));
        for name in ["qwen", "qwen3:1b", "", "é", "qwen3:"] {
            assert_eq!(find_name(name, &names), None, "{name}");
        }
    }
}
