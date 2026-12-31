//! Settings that can be changed while the runner works, kept in `<home>/settings.json`.

use crate::error::Problem;
use runner_protocol::manage::{EngineChoice, HardwareProfile, Settings};
use serde::{Deserialize, Serialize};
use std::path::Path;

const GIB: u64 = 1 << 30;

/// The settings that someone has made. The others follow the defaults of this computer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Overrides {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineChoice>,
    /// A negative number keeps models loaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_alive_seconds: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_cache_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssd_cache_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hub_url: Option<String>,
    /// Empty detaches the worker.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker_url: Option<String>,
}

impl Overrides {
    pub fn load(path: &Path) -> std::io::Result<Self> {
        match std::fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| std::io::Error::other(format!("{} is damaged: {e}", path.display()))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error),
        }
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let temporary = path.with_extension("json.tmp");
        std::fs::write(&temporary, serde_json::to_vec_pretty(self)?)?;
        runner_hardware::replace_file(&temporary, path)
    }

    /// Everything that `over` says, and this for the rest.
    pub fn with(self, over: Self) -> Self {
        Self {
            engine: over.engine.or(self.engine),
            keep_alive_seconds: over.keep_alive_seconds.or(self.keep_alive_seconds),
            ram_cache_bytes: over.ram_cache_bytes.or(self.ram_cache_bytes),
            ssd_cache_bytes: over.ssd_cache_bytes.or(self.ssd_cache_bytes),
            hub_url: over.hub_url.or(self.hub_url),
            worker_url: over.worker_url.or(self.worker_url),
        }
    }

    pub fn resolve(&self, hardware: &HardwareProfile, hub_url: &str) -> Settings {
        let memory = hardware.memory.total_bytes;
        let free = hardware.storage.as_ref().map_or(0, |storage| storage.free_bytes);
        Settings {
            engine: self.engine.unwrap_or_default(),
            keep_alive_seconds: match self.keep_alive_seconds {
                Some(seconds) => u64::try_from(seconds).ok(),
                None => Some(600),
            },
            // Enough for a few long conversations, without taking memory that models need.
            ram_cache_bytes: self.ram_cache_bytes.unwrap_or((memory / 32).clamp(GIB / 4, 8 * GIB)),
            ssd_cache_bytes: self.ssd_cache_bytes.unwrap_or((free / 20).min(32 * GIB)),
            hub_url: self.hub_url.clone().unwrap_or_else(|| hub_url.to_owned()),
            worker_url: self.worker_url.clone().filter(|url| !url.is_empty()),
        }
    }

    pub(crate) fn check(&self) -> Result<(), Problem> {
        const MOST: u64 = 1 << 50;
        if self.ram_cache_bytes.is_some_and(|bytes| bytes > MOST)
            || self.ssd_cache_bytes.is_some_and(|bytes| bytes > MOST)
        {
            return Err(Problem::bad("the cache cannot be that large"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_protocol::manage::{CpuInfo, MemoryInfo, StorageInfo};

    fn hardware() -> HardwareProfile {
        HardwareProfile {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu: CpuInfo::default(),
            memory: MemoryInfo { total_bytes: 64 * GIB, available_bytes: 32 * GIB, unified: false },
            gpus: Vec::new(),
            gpu_links: Vec::new(),
            thunderbolt: Vec::new(),
            storage: Some(StorageInfo { path: "/".into(), total_bytes: 200 * GIB, free_bytes: 100 * GIB }),
        }
    }

    #[test]
    fn defaults_follow_the_computer_and_later_settings_win() {
        let settings = Overrides::default().resolve(&hardware(), "https://hub.example");
        assert_eq!((settings.ram_cache_bytes, settings.ssd_cache_bytes), (2 * GIB, 5 * GIB));
        assert_eq!((settings.keep_alive_seconds, settings.hub_url.as_str()), (Some(600), "https://hub.example"));
        let saved = Overrides { engine: Some(EngineChoice::Ggml), keep_alive_seconds: Some(5), ..Default::default() };
        let flags = Overrides { keep_alive_seconds: Some(-1), worker_url: Some(String::new()), ..Default::default() };
        let settings = saved.with(flags).resolve(&hardware(), "");
        assert_eq!(
            (settings.engine, settings.keep_alive_seconds, settings.worker_url),
            (EngineChoice::Ggml, None, None)
        );
    }

    #[test]
    fn settings_survive_a_restart_and_mistakes_are_reported() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        assert_eq!(Overrides::load(&path).unwrap(), Overrides::default());
        let saved = Overrides { ram_cache_bytes: Some(1), ..Default::default() };
        saved.save(&path).unwrap();
        assert_eq!(Overrides::load(&path).unwrap(), saved);
        std::fs::write(&path, "{\"engin\": 1}").unwrap();
        assert!(Overrides::load(&path).unwrap_err().to_string().contains("damaged"));
        assert!(Overrides { ram_cache_bytes: Some(u64::MAX), ..Default::default() }.check().is_err());
    }
}
