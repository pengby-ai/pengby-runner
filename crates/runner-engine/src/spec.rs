//! Describes a model on disk to an engine.

use crate::{EngineError, Result};
use runner_protocol::manage::{InstalledModel, ModelFormat, ModelSource};
use runner_store::hub::is_mmproj_name;
use runner_store::library::file_of;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    /// `None` for a model that only a rack worker knows.
    pub format: Option<ModelFormat>,
    /// The architecture that the weights name, such as `qwen3`.
    pub architecture: String,
    pub quantization: String,
    /// The first GGUF file, or the folder of an MLX model.
    pub path: PathBuf,
    /// The GGUF file that turns images into input for the model.
    #[serde(default)]
    pub mmproj: Option<PathBuf>,
    /// Of all files together.
    pub total_bytes: u64,
    /// Changes whenever the weights do, even if the name stays the same.
    pub fingerprint: String,
    /// True for models that turn text into vectors instead of continuing it.
    pub embeddings: bool,
}

impl ModelSpec {
    pub fn from_installed(model: &InstalledModel) -> Result<Self> {
        let failed = |reason: String| EngineError::Load { model: model.id.clone(), reason };
        let dir = PathBuf::from(&model.path);
        let find = |name: &str| file_of(model, name).map_err(|e| failed(e.to_string()));
        let (path, mmproj) = match model.format {
            ModelFormat::Mlx => (dir, None),
            ModelFormat::Gguf => {
                let names = model.files.iter().map(|file| file.name.as_str());
                let names = names.filter(|name| name.to_ascii_lowercase().ends_with(".gguf"));
                let (projectors, parts): (Vec<&str>, Vec<&str>) = names.partition(|name| is_mmproj_name(name));
                // The parts of a split model are numbered, so the first name is the first part.
                let first = parts.into_iter().min().ok_or_else(|| failed("it has no GGUF file".into()))?;
                (find(first)?, projectors.into_iter().min().map(find).transpose()?)
            }
        };
        let fingerprint = match &model.source {
            ModelSource::Hub { revision, .. } => revision.clone(),
            ModelSource::Import { .. } => format!("{}-{}", model.installed_at_ms, model.total_bytes),
        };
        Ok(Self {
            fingerprint,
            id: model.id.clone(),
            format: Some(model.format),
            architecture: model.architecture.clone(),
            quantization: model.quantization.clone(),
            path,
            mmproj,
            total_bytes: model.total_bytes,
            embeddings: model.capabilities.embeddings,
        })
    }

    /// The size of the weights. Zero if they are not on this computer.
    pub fn weight_bytes(&self) -> u64 {
        if self.total_bytes > 0 {
            return self.total_bytes;
        }
        std::fs::metadata(&self.path).map_or(0, |found| if found.is_file() { found.len() } else { 0 })
    }

    /// A model that a rack worker serves under this name.
    pub fn external(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            format: None,
            architecture: String::new(),
            quantization: String::new(),
            path: PathBuf::new(),
            mmproj: None,
            total_bytes: 0,
            fingerprint: String::new(),
            embeddings: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_protocol::manage::{Capabilities, RemoteFile};

    fn installed(dir: &std::path::Path, format: ModelFormat, files: &[&str]) -> InstalledModel {
        InstalledModel {
            id: "m".into(),
            format,
            quantization: "Q8_0".into(),
            architecture: "qwen3".into(),
            path: dir.to_str().unwrap().into(),
            files: files.iter().map(|n| RemoteFile { name: (*n).into(), size: 1, sha256: None }).collect(),
            total_bytes: 1,
            source: ModelSource::Import { origin: String::new(), linked: false },
            installed_at_ms: 0,
            capabilities: Capabilities::default(),
            context_length: None,
        }
    }

    #[test]
    fn split_models_open_their_first_part() {
        let dir = tempfile::tempdir().unwrap();
        let names = ["m-00002-of-00002.gguf", "README.md", "m-00001-of-00002.gguf"];
        for name in names {
            std::fs::write(dir.path().join(name), "x").unwrap();
        }
        let spec = ModelSpec::from_installed(&installed(dir.path(), ModelFormat::Gguf, &names)).unwrap();
        assert!(spec.path.ends_with("m-00001-of-00002.gguf"));
        let spec = ModelSpec::from_installed(&installed(dir.path(), ModelFormat::Mlx, &names)).unwrap();
        assert_eq!(spec.path, dir.path());
        assert!(ModelSpec::from_installed(&installed(dir.path(), ModelFormat::Gguf, &["README.md"])).is_err());
        assert!(ModelSpec::from_installed(&installed(dir.path(), ModelFormat::Gguf, &["../x.gguf"])).is_err());
    }

    #[test]
    fn a_projector_is_never_taken_for_the_model() {
        let dir = tempfile::tempdir().unwrap();
        // In the order of the alphabet, the projectors come first.
        let names = ["RVN-Q4_K_M.gguf", "RVN-Q4_K_M-x.mmproj-Q8_0.gguf", "README.md"];
        let spec = ModelSpec::from_installed(&installed(dir.path(), ModelFormat::Gguf, &names)).unwrap();
        assert_eq!(spec.path, dir.path().join(names[0]));
        assert_eq!(spec.mmproj, Some(dir.path().join(names[1])));
        let model = installed(dir.path(), ModelFormat::Gguf, &["m.gguf"]);
        assert_eq!(ModelSpec::from_installed(&model).unwrap().mmproj, None);
        assert!(ModelSpec::from_installed(&installed(dir.path(), ModelFormat::Gguf, &["mmproj-F16.gguf"])).is_err());
        let outside = installed(dir.path(), ModelFormat::Gguf, &["m.gguf", "../mmproj-F16.gguf"]);
        assert!(ModelSpec::from_installed(&outside).is_err());

        // Another version of the runner may send a description without this field.
        let mut sent = serde_json::to_value(&spec).unwrap();
        sent.as_object_mut().unwrap().remove("mmproj");
        assert_eq!(serde_json::from_value::<ModelSpec>(sent).unwrap(), ModelSpec { mmproj: None, ..spec });
    }

    #[cfg(unix)]
    #[test]
    fn only_a_linked_model_may_consist_of_links() {
        let (dir, elsewhere) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        std::fs::write(elsewhere.path().join("m.gguf"), "x").unwrap();
        std::os::unix::fs::symlink(elsewhere.path().join("m.gguf"), dir.path().join("m.gguf")).unwrap();
        let mut model = installed(dir.path(), ModelFormat::Gguf, &["m.gguf"]);
        assert!(ModelSpec::from_installed(&model).is_err());
        model.source = ModelSource::Import { origin: String::new(), linked: true };
        assert_eq!(ModelSpec::from_installed(&model).unwrap().path, dir.path().join("m.gguf"));
    }
}
