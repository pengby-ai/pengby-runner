//! The models installed under `<home>/models`.
//!
//! Each one has its own directory with a `runner-model.json` that describes it. The
//! description is written last, so a directory without one is an unfinished download.

use crate::{Result, StoreError, paths};
use runner_protocol::manage::{InstalledModel, ModelFormat, ModelSource};
use sha2::{Digest, Sha256};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const MANIFEST: &str = "runner-model.json";

/// Where a file of an installed model is. In a linked model the file is a link that the import
/// has made. In all others a link is not expected, and refused.
pub fn file_of(model: &InstalledModel, name: &str) -> Result<PathBuf> {
    let directory = Path::new(&model.path);
    match model.source {
        ModelSource::Import { linked: true, .. } => Ok(directory.join(paths::plain_name(name)?)),
        _ => paths::safe_join(directory, name),
    }
}

#[derive(Debug, Clone)]
pub struct ModelLibrary {
    root: PathBuf,
}

impl ModelLibrary {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root).map_err(StoreError::io(&root))?;
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The directory for a model. A hash keeps apart ids that look alike once characters
    /// that are not allowed in file names are replaced, or once they are cut.
    pub fn directory_for(&self, id: &str, format: ModelFormat, quantization: &str) -> PathBuf {
        // Engines open files with functions that stop at 260 characters on Windows, and the home
        // folder and the file name need most of them.
        let longest = if cfg!(windows) { 40 } else { 80 };
        let format = match format {
            ModelFormat::Gguf => "gguf",
            ModelFormat::Mlx => "mlx",
        };
        let readable: String = id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') { c.to_ascii_lowercase() } else { '-' })
            .take(longest)
            .collect();
        let digest = hex::encode(Sha256::digest(format!("{}\0{format}\0{quantization}", id.to_ascii_lowercase())));
        self.root.join(format!("{}-{format}-{}", readable.trim_matches('-'), &digest[..10]))
    }

    pub fn register(&self, model: &InstalledModel) -> Result<()> {
        let path = Path::new(&model.path).join(MANIFEST);
        let temporary = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(model).expect("a manifest is plain data");
        fs::write(&temporary, bytes).map_err(StoreError::io(&temporary))?;
        runner_hardware::replace_file(&temporary, &path).map_err(StoreError::io(&path))
    }

    /// Every installed model, newest first. Directories that cannot be read are left out.
    pub fn list(&self) -> Result<Vec<InstalledModel>> {
        let mut models: Vec<InstalledModel> = fs::read_dir(&self.root)
            .map_err(StoreError::io(&self.root))?
            .filter_map(|item| self.read(&item.ok()?.path()))
            .collect();
        models.sort_by(|a, b| b.installed_at_ms.cmp(&a.installed_at_ms).then_with(|| a.id.cmp(&b.id)));
        Ok(models)
    }

    fn read(&self, directory: &Path) -> Option<InstalledModel> {
        let mut model: InstalledModel = serde_json::from_slice(&fs::read(directory.join(MANIFEST)).ok()?).ok()?;
        // Trust the directory over the recorded path, so the home directory can be moved.
        model.path = directory.to_str()?.to_owned();
        Some(model)
    }

    /// Finds a model by id. When both formats are installed, `format` picks one.
    pub fn find(&self, id: &str, format: Option<ModelFormat>) -> Result<Option<InstalledModel>> {
        let models = self.list()?;
        Ok(models.into_iter().find(|m| m.id.eq_ignore_ascii_case(id) && format.is_none_or(|f| m.format == f)))
    }

    /// Deletes a model's files. Returns false if it was not installed.
    ///
    /// For linked models this removes the links and never what they point to.
    pub fn remove(&self, id: &str, format: Option<ModelFormat>) -> Result<bool> {
        let Some(model) = self.find(id, format)? else { return Ok(false) };
        let directory = PathBuf::from(&model.path);
        // Take the description away first: a half-deleted model must not look installed.
        for file in [directory.join(MANIFEST), directory.clone()] {
            let result = if file == directory { fs::remove_dir_all(&file) } else { fs::remove_file(&file) };
            match result {
                Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(StoreError::io(&file)(error)),
                _ => {}
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_protocol::manage::{Capabilities, ModelSource};

    fn install(library: &ModelLibrary, id: &str, format: ModelFormat, at: i64) -> InstalledModel {
        let path = library.directory_for(id, format, "q");
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("weights"), "w").unwrap();
        let model = InstalledModel {
            id: id.into(),
            format,
            quantization: "q".into(),
            architecture: "qwen3".into(),
            path: path.to_str().unwrap().into(),
            files: vec![],
            total_bytes: 1,
            source: ModelSource::Hub { repo: "o/r".into(), revision: "x".into() },
            installed_at_ms: at,
            capabilities: Capabilities::default(),
            context_length: None,
        };
        library.register(&model).unwrap();
        model
    }

    #[test]
    fn lists_finds_and_removes() {
        let dir = tempfile::tempdir().unwrap();
        let library = ModelLibrary::open(dir.path().join("models")).unwrap();
        let old = install(&library, "a:1", ModelFormat::Gguf, 1);
        let new = install(&library, "a:1", ModelFormat::Mlx, 2);
        fs::create_dir(library.root().join("unfinished")).unwrap();
        assert_eq!(library.list().unwrap(), [new.clone(), old.clone()]);
        assert_eq!(library.find("A:1", None).unwrap(), Some(new));
        assert_eq!(library.find("a:1", Some(ModelFormat::Gguf)).unwrap(), Some(old.clone()));
        assert!(library.remove("a:1", Some(ModelFormat::Gguf)).unwrap());
        assert!(!Path::new(&old.path).exists());
        assert!(!library.remove("a:1", Some(ModelFormat::Gguf)).unwrap());
        assert_eq!(library.list().unwrap().len(), 1);
    }

    #[test]
    fn directory_names_are_safe_and_distinct() {
        let library = ModelLibrary::open(tempfile::tempdir().unwrap().path()).unwrap();
        let name = |id: &str| library.directory_for(id, ModelFormat::Gguf, "q");
        for id in ["hf:org/repo:Q4", "../../etc", "a:b", "a-b", "/"] {
            assert_eq!(name(id).parent(), Some(library.root()), "{id}");
        }
        assert_ne!(name("a:b"), name("a-b"));
        let long = "x".repeat(200);
        assert_ne!(name(&format!("{long}1")), name(&format!("{long}2")));
        assert!(name(&long).file_name().unwrap().len() <= 100);
        assert_ne!(name("a:b"), library.directory_for("a:b", ModelFormat::Mlx, "q"));
    }

    #[test]
    fn a_moved_home_directory_still_works() {
        let dir = tempfile::tempdir().unwrap();
        install(&ModelLibrary::open(dir.path().join("before")).unwrap(), "a", ModelFormat::Gguf, 1);
        fs::rename(dir.path().join("before"), dir.path().join("after")).unwrap();
        let found = ModelLibrary::open(dir.path().join("after")).unwrap().find("a", None).unwrap().unwrap();
        assert!(Path::new(&found.path).join("weights").exists());
    }
}
