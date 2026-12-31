//! Adds models that are already on this machine.
//!
//! Files are cloned when the file system can do that, which takes no time and no space.
//! Otherwise they are hard-linked, or copied as a last resort. Link mode leaves the files
//! where they are and only points to them. Where Windows does not allow that, it does the same
//! as without link mode.

use crate::gguf::GgufHeader;
use crate::hub::{gguf_stem, split_part};
use crate::library::ModelLibrary;
use crate::{Result, StoreError, now_ms, paths};
use runner_protocol::manage::{Capabilities, InstalledModel, ModelFormat, ModelSource, RemoteFile};
use serde_json::Value;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    /// Name to install under. Taken from the file or folder name if missing.
    pub id: Option<String>,
    /// Point to the original files instead of bringing them into the library.
    pub link: bool,
}

/// How a file got into the library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    Cloned,
    HardLinked,
    Copied,
    Symlinked,
}

/// What can be learned about a model from its own files.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelFacts {
    pub format: ModelFormat,
    pub architecture: String,
    pub quantization: Option<String>,
    pub context_length: Option<u32>,
    pub capabilities: Capabilities,
}

/// Installs the GGUF file, or the folder of weights, at `source`.
pub fn import(library: &ModelLibrary, source: &Path, options: &ImportOptions) -> Result<InstalledModel> {
    let source = source.canonicalize().map_err(StoreError::io(source))?;
    let (origin, names) = collect(&source)?;
    let facts = inspect(&origin, &names)?;
    let id = match &options.id {
        Some(id) => id.clone(),
        None => default_id(&source),
    };
    if !matches!(id.parse(), Ok(crate::hub::ModelRef::Catalog(_))) {
        return Err(StoreError::BadReference(id));
    }
    let quantization = facts.quantization.unwrap_or_else(|| "unknown".to_owned());
    // Two imports of one model would replace each other's files.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if library.find(&id, Some(facts.format))?.is_some() {
        return Err(StoreError::AlreadyInstalled(id));
    }

    let directory = library.directory_for(&id, facts.format, &quantization);
    if directory.canonicalize().is_ok_and(|directory| origin.starts_with(directory)) {
        return Err(StoreError::NoUsableFiles(format!(
            "{} is in the folder that the runner would import it to; move it elsewhere first",
            paths::readable(&source)
        )));
    }
    fs::create_dir_all(&directory).map_err(StoreError::io(&directory))?;
    let mut placed = Vec::new();
    let mut linked = false;
    let mut place = || -> Result<Vec<RemoteFile>> {
        let mut files = Vec::with_capacity(names.len());
        for name in &names {
            let to = directory.join(paths::plain_name(name)?);
            discard_leftover(&to)?;
            let to = paths::safe_join(&directory, name)?;
            placed.push(to.clone());
            linked |= place_file(&origin.join(name), &to, options.link)? == Placement::Symlinked;
            let size = fs::metadata(&to).map_err(StoreError::io(&to))?.len();
            files.push(RemoteFile { name: name.clone(), size, sha256: None });
        }
        Ok(files)
    };
    let installed = place().and_then(|files| {
        let model = InstalledModel {
            id,
            format: facts.format,
            quantization,
            architecture: facts.architecture,
            path: directory.display().to_string(),
            total_bytes: files.iter().map(|f| f.size).sum(),
            files,
            source: ModelSource::Import { origin: paths::readable(&source), linked },
            installed_at_ms: now_ms(),
            capabilities: facts.capabilities,
            context_length: facts.context_length,
        };
        library.register(&model)?;
        Ok(model)
    });
    if installed.is_err() {
        for file in placed {
            let _ = fs::remove_file(file);
        }
        // This only removes an empty folder. An unfinished download may be waiting in it.
        let _ = fs::remove_dir(&directory);
    }
    installed
}

/// Deletes what an import left behind when the runner was stopped in the middle of it.
///
/// It may be a hard link to the very file that is imported now. Writing to it, as a copy does,
/// would empty the user's own file.
fn discard_leftover(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(StoreError::io(path)(error)),
        _ => Ok(()),
    }
}

/// The folder that holds the model, and the names of the files that belong to it.
fn collect(source: &Path) -> Result<(PathBuf, Vec<String>)> {
    let name_of = |path: &Path| path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_owned();
    if source.is_file() {
        let name = name_of(source);
        if gguf_stem(&name).is_none() {
            return Err(if paths::is_model_data(&name) {
                StoreError::NoUsableFiles(format!("{name} is not a GGUF file; import its folder instead"))
            } else {
                StoreError::Executable(name)
            });
        }
        let folder = source.parent().unwrap_or(Path::new("/")).to_path_buf();
        let names = match split_part(&name) {
            Some((stem, _, count)) => {
                let extension = name.rsplit('.').next().unwrap_or("gguf");
                (1..=count).map(|n| format!("{stem}-{n:05}-of-{count:05}.{extension}")).collect()
            }
            None => vec![name],
        };
        if let Some(missing) = names.iter().find(|n| !folder.join(n).is_file()) {
            return Err(StoreError::NoUsableFiles(format!("{missing} is missing next to {}", paths::readable(source))));
        }
        return Ok((folder, names));
    }

    let mut names = Vec::new();
    for item in fs::read_dir(source).map_err(StoreError::io(source))? {
        let path = item.map_err(StoreError::io(source))?.path();
        let name = name_of(&path);
        if !path.is_file() || !paths::is_model_data(&name) {
            if paths::is_python(&name) {
                tracing::info!(file = %name, "leaving a Python file out of the import");
            }
            continue;
        }
        // A link that leads out of the folder could pull in any file on the machine.
        let real = path.canonicalize().map_err(StoreError::io(&path))?;
        if !real.starts_with(source) {
            let (path, real) = (paths::readable(&path), paths::readable(&real));
            return Err(StoreError::UnsafePath(format!("{path} -> {real}")));
        }
        names.push(name);
    }
    names.sort();
    let gguf: Vec<String> = names
        .iter()
        .filter(|n| gguf_stem(n).is_some() && !n.to_ascii_lowercase().starts_with("mmproj"))
        .cloned()
        .collect();
    if gguf.is_empty() {
        return Ok((source.to_path_buf(), names));
    }
    let single_model = match split_part(&gguf[0]) {
        Some((stem, _, count)) => {
            gguf.len() == count as usize && gguf.iter().all(|n| split_part(n).is_some_and(|(s, _, _)| s == stem))
        }
        None => gguf.len() == 1,
    };
    if !single_model {
        return Err(StoreError::NoUsableFiles(format!(
            "{} does not hold exactly one complete GGUF model; import the file you want",
            paths::readable(source)
        )));
    }
    Ok((source.to_path_buf(), gguf))
}

/// Reads a model's format, architecture and abilities from its files.
pub fn inspect(folder: &Path, names: &[String]) -> Result<ModelFacts> {
    if let Some(first) = names.iter().find(|n| gguf_stem(n).is_some()) {
        let header = GgufHeader::read(&folder.join(first))?;
        let architecture = header.architecture().unwrap_or("unknown").to_owned();
        return Ok(ModelFacts {
            format: ModelFormat::Gguf,
            quantization: header.quantization().map(str::to_owned),
            context_length: header.context_length(),
            capabilities: guess_capabilities(&architecture, header.chat_template().unwrap_or_default(), false),
            architecture,
        });
    }
    let invalid = |reason: &str| StoreError::InvalidModel { path: folder.to_path_buf(), reason: reason.to_owned() };
    let read = |name: &str| -> Option<Value> { serde_json::from_slice(&fs::read(folder.join(name)).ok()?).ok() };
    if !names.iter().any(|n| n.ends_with(".safetensors")) {
        return Err(invalid("it has neither GGUF nor safetensors weights"));
    }
    if !names.iter().any(|n| n == "tokenizer.json") {
        return Err(invalid("tokenizer.json is missing"));
    }
    let config = read("config.json").ok_or_else(|| invalid("config.json is missing or damaged"))?;
    let architecture =
        config["model_type"].as_str().ok_or_else(|| invalid("config.json names no model_type"))?.to_owned();
    let context = config["max_position_embeddings"]
        .as_u64()
        .or_else(|| config["text_config"]["max_position_embeddings"].as_u64());
    let template = fs::read_to_string(folder.join("chat_template.jinja"))
        .ok()
        .or_else(|| read("tokenizer_config.json").and_then(|t| t["chat_template"].as_str().map(str::to_owned)));
    let quantization = match config["quantization"]["bits"].as_u64() {
        Some(bits) => Some(format!("{bits}bit")),
        None => config["torch_dtype"].as_str().or(config["dtype"].as_str()).map(str::to_owned),
    };
    Ok(ModelFacts {
        format: ModelFormat::Mlx,
        quantization,
        context_length: context.and_then(|n| u32::try_from(n).ok()),
        capabilities: guess_capabilities(
            &architecture,
            template.as_deref().unwrap_or_default(),
            !config["vision_config"].is_null(),
        ),
        architecture,
    })
}

/// A chat template reveals which features the model was trained for.
fn guess_capabilities(architecture: &str, template: &str, vision: bool) -> Capabilities {
    Capabilities {
        tools: template.contains("tools"),
        reasoning: ["<think>", "enable_thinking", "reasoning_content"].iter().any(|mark| template.contains(mark)),
        vision,
        embeddings: architecture.contains("bert"),
    }
}

fn default_id(source: &Path) -> String {
    let name = source.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    let stem = match split_part(name) {
        Some((stem, _, _)) => stem,
        None => gguf_stem(name).unwrap_or(name),
    };
    let id: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c.to_ascii_lowercase() } else { '-' })
        .collect();
    id.replace("..", ".").trim_matches(['.', '-']).to_owned()
}

fn place_file(from: &Path, to: &Path, link: bool) -> Result<Placement> {
    // Follow links now, so the library never depends on a chain of them.
    let from = from.canonicalize().map_err(StoreError::io(from))?;
    if link {
        match symlink(&from, to) {
            Ok(()) => return Ok(Placement::Symlinked),
            Err(error) if cfg!(windows) && may_not_link(&error) => {
                tracing::info!(file = %to.display(), "Windows does not allow a link here, so the library keeps the file");
            }
            Err(error) => return Err(StoreError::io(to)(error)),
        }
    }
    place_own(&from, to)
}

/// Brings a file into the library in the cheapest way that works. All but the copy take no space.
fn place_own(from: &Path, to: &Path) -> Result<Placement> {
    if clone_file(from, to).is_ok() {
        return Ok(Placement::Cloned);
    }
    if fs::hard_link(from, to).is_ok() {
        return Ok(Placement::HardLinked);
    }
    fs::copy(from, to).map_err(StoreError::io(to))?;
    Ok(Placement::Copied)
}

/// Whether Windows refused a symbolic link because of who asks, or because of the volume.
/// Only administrators may make one, unless the computer is in developer mode, and only on NTFS.
fn may_not_link(error: &io::Error) -> bool {
    const INVALID_FUNCTION: i32 = 1;
    const NOT_SUPPORTED: i32 = 50;
    const PRIVILEGE_NOT_HELD: i32 = 1314;
    error.kind() == io::ErrorKind::PermissionDenied
        || matches!(error.raw_os_error(), Some(INVALID_FUNCTION | NOT_SUPPORTED | PRIVILEGE_NOT_HELD))
}

/// Makes a copy-on-write clone. Only APFS supports this here.
#[cfg(target_os = "macos")]
fn clone_file(from: &Path, to: &Path) -> io::Result<()> {
    let source = fs::File::open(from)?;
    rustix::fs::fclonefileat(&source, rustix::fs::CWD, to, rustix::fs::CloneFlags::empty())?;
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn clone_file(_: &Path, _: &Path) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(unix)]
fn symlink(from: &Path, to: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(from, to)
}

#[cfg(windows)]
fn symlink(from: &Path, to: &Path) -> io::Result<()> {
    std::os::windows::fs::symlink_file(from, to)?;
    // Windows can make a link and then not follow it, for example when it is on a network drive.
    if fs::metadata(to).is_err() {
        let _ = fs::remove_file(to);
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::sample;

    struct Setup {
        dir: tempfile::TempDir,
        library: ModelLibrary,
    }

    impl Setup {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let library = ModelLibrary::open(dir.path().join("home/models")).unwrap();
            fs::create_dir(dir.path().join("src")).unwrap();
            Self { dir, library }
        }

        fn write(&self, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
            let path = self.dir.path().join("src").join(name);
            fs::write(&path, bytes).unwrap();
            path
        }

        fn mlx_folder(&self) -> PathBuf {
            self.write(
                "config.json",
                r#"{"model_type":"qwen3","max_position_embeddings":4096,"quantization":{"bits":4}}"#,
            );
            self.write("tokenizer.json", "{}");
            self.write("tokenizer_config.json", r#"{"chat_template":"{{ tools }} <think>"}"#);
            self.write("model.safetensors", "weights")
        }

        fn import(&self, source: &Path, link: bool) -> Result<InstalledModel> {
            import(&self.library, source, &ImportOptions { id: None, link })
        }
    }

    #[test]
    fn gguf_files_are_described_from_their_header() {
        let setup = Setup::new();
        let path = setup.write("Tiny Model-Q4_K_M.gguf", sample("qwen3"));
        let model = setup.import(&path, false).unwrap();
        assert_eq!(model.id, "tiny-model-q4_k_m");
        assert_eq!((model.architecture.as_str(), model.quantization.as_str()), ("qwen3", "Q4_K_M"));
        assert_eq!(model.context_length, Some(40960));
        assert!(model.capabilities.tools && model.capabilities.reasoning);
        assert_eq!(setup.library.find("tiny-model-q4_k_m", None).unwrap(), Some(model));
        assert!(matches!(setup.import(&path, false), Err(StoreError::AlreadyInstalled(_))));
    }

    #[test]
    fn changing_a_clone_leaves_the_original_alone() {
        let setup = Setup::new();
        let path = setup.write("m.gguf", sample("llama"));
        let model = setup.import(&path, false).unwrap();
        let installed = Path::new(&model.path).join("m.gguf");
        assert_eq!(fs::read(&installed).unwrap(), sample("llama"));
        assert!(!installed.symlink_metadata().unwrap().is_symlink());
        if cfg!(target_os = "macos") {
            fs::write(&installed, "changed").unwrap();
            assert_eq!(fs::read(&path).unwrap(), sample("llama"));
        }
    }

    #[test]
    fn the_original_survives_an_import_that_was_cut_off() {
        let setup = Setup::new();
        let path = setup.write("m.gguf", sample("llama"));
        let directory = setup.library.directory_for("m", ModelFormat::Gguf, "Q4_K_M");
        fs::create_dir_all(&directory).unwrap();
        // The runner stopped after this step, so the library does not know the model.
        fs::hard_link(&path, directory.join("m.gguf")).unwrap();
        let model = setup.import(&path, false).unwrap();
        assert_eq!(Path::new(&model.path), directory);
        assert_eq!(fs::read(&path).unwrap(), sample("llama"));
        assert_eq!(fs::read(directory.join("m.gguf")).unwrap(), sample("llama"));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_was_left_behind_is_no_obstacle() {
        let setup = Setup::new();
        let path = setup.write("m.gguf", sample("llama"));
        let directory = setup.library.directory_for("m", ModelFormat::Gguf, "Q4_K_M");
        fs::create_dir_all(&directory).unwrap();
        std::os::unix::fs::symlink(&path, directory.join("m.gguf")).unwrap();
        setup.import(&path, true).unwrap();
        assert_eq!(fs::read(&path).unwrap(), sample("llama"));
    }

    #[test]
    fn files_in_the_place_they_would_go_to_are_not_touched() {
        let setup = Setup::new();
        let directory = setup.library.directory_for("m", ModelFormat::Gguf, "Q4_K_M");
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("m.gguf");
        fs::write(&path, sample("llama")).unwrap();
        for link in [false, true] {
            assert!(matches!(setup.import(&path, link), Err(StoreError::NoUsableFiles(_))));
            assert_eq!(fs::read(&path).unwrap(), sample("llama"));
        }
    }

    #[test]
    fn a_failed_import_spares_an_unfinished_download() {
        let setup = Setup::new();
        let path = setup.write("m-00001-of-00002.gguf", sample("llama"));
        setup.write("m-00002-of-00002.gguf", "tail");
        let directory = setup.library.directory_for("m", ModelFormat::Gguf, "Q4_K_M");
        fs::create_dir_all(directory.join("m-00002-of-00002.gguf")).unwrap();
        fs::write(directory.join("m.gguf.part"), "half").unwrap();
        assert!(setup.import(&path, false).is_err(), "a folder is in the way of the second part");
        assert!(!directory.join("m-00001-of-00002.gguf").exists());
        assert_eq!(fs::read(directory.join("m.gguf.part")).unwrap(), b"half");
    }

    #[test]
    fn refused_links_are_told_from_other_errors() {
        for refused in [1314, 1, 50] {
            assert!(may_not_link(&io::Error::from_raw_os_error(refused)), "{refused}");
        }
        assert!(may_not_link(&io::ErrorKind::PermissionDenied.into()));
        assert!(!may_not_link(&io::ErrorKind::NotFound.into()));
        assert!(!may_not_link(&io::ErrorKind::StorageFull.into()));
    }

    #[test]
    fn link_mode_always_gives_a_usable_model_and_says_what_it_did() {
        let setup = Setup::new();
        let path = setup.write("m.gguf", sample("llama"));
        let model = setup.import(&path, true).unwrap();
        let installed = crate::library::file_of(&model, "m.gguf").unwrap();
        assert_eq!(fs::read(&installed).unwrap(), sample("llama"));
        let ModelSource::Import { origin, linked } = &model.source else { panic!("not an import") };
        assert_eq!(*linked, installed.symlink_metadata().unwrap().is_symlink());
        assert!(!origin.starts_with(r"\\?\"));
        setup.library.remove(&model.id, None).unwrap();
        assert_eq!(fs::read(&path).unwrap(), sample("llama"));
    }

    #[test]
    fn extensions_may_be_in_capitals() {
        let setup = Setup::new();
        let path = setup.write("Tiny.GGUF", sample("qwen3"));
        let model = setup.import(&path, false).unwrap();
        assert_eq!((model.id.as_str(), model.format), ("tiny", ModelFormat::Gguf));
        let first = setup.write("m-00001-of-00002.GGUF", sample("qwen2"));
        setup.write("m-00002-of-00002.GGUF", "tail");
        let model = setup.import(&first, false).unwrap();
        assert_eq!((model.id.as_str(), model.files.len()), ("m", 2));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn apfs_clones_are_preferred() {
        let setup = Setup::new();
        let from = setup.write("a.gguf", "x");
        assert_eq!(place_file(&from, &setup.dir.path().join("b"), false).unwrap(), Placement::Cloned);
    }

    #[test]
    fn folders_leave_scripts_behind() {
        let setup = Setup::new();
        let folder = setup.mlx_folder().parent().unwrap().to_path_buf();
        for name in ["modeling.py", "run.sh", "weights.pkl"] {
            setup.write(name, "x");
        }
        let model = setup.import(&folder, false).unwrap();
        assert_eq!((model.format, model.quantization.as_str()), (ModelFormat::Mlx, "4bit"));
        let names: Vec<_> = model.files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]);
        assert!(!Path::new(&model.path).join("modeling.py").exists());
        let script = setup.write("solo.py", "x");
        assert!(matches!(setup.import(&script, false), Err(StoreError::Executable(_))));
    }

    #[cfg(unix)]
    #[test]
    fn link_mode_points_at_the_original_and_removal_spares_it() {
        let setup = Setup::new();
        let path = setup.write("m.gguf", sample("llama"));
        let model = setup.import(&path, true).unwrap();
        let installed = Path::new(&model.path).join("m.gguf");
        assert!(installed.symlink_metadata().unwrap().is_symlink());
        assert!(matches!(model.source, ModelSource::Import { linked: true, .. }));
        setup.library.remove(&model.id, None).unwrap();
        assert!(!installed.exists() && path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn folder_links_to_outside_files_are_refused() {
        let setup = Setup::new();
        let folder = setup.mlx_folder().parent().unwrap().to_path_buf();
        fs::write(setup.dir.path().join("secret.json"), "{}").unwrap();
        std::os::unix::fs::symlink(setup.dir.path().join("secret.json"), folder.join("extra.json")).unwrap();
        for link in [false, true] {
            assert!(matches!(setup.import(&folder, link), Err(StoreError::UnsafePath(_))));
        }
        assert!(setup.library.list().unwrap().is_empty());
    }

    #[test]
    fn split_models_need_every_part() {
        let setup = Setup::new();
        let first = setup.write("m-00001-of-00002.gguf", sample("qwen2"));
        assert!(matches!(setup.import(&first, false), Err(StoreError::NoUsableFiles(_))));
        let second = setup.write("m-00002-of-00002.gguf", "tail");
        let model = setup.import(&second, false).unwrap();
        assert_eq!((model.id.as_str(), model.files.len()), ("m", 2));
    }

    #[test]
    fn ambiguous_or_invalid_sources_leave_nothing_behind() {
        let setup = Setup::new();
        let folder = setup.write("a.gguf", sample("llama")).parent().unwrap().to_path_buf();
        setup.write("b.gguf", sample("llama"));
        assert!(matches!(setup.import(&folder, false), Err(StoreError::NoUsableFiles(_))));
        let fake = setup.write("fake.gguf", "not a model");
        assert!(matches!(setup.import(&fake, false), Err(StoreError::InvalidModel { .. })));
        assert_eq!(fs::read_dir(setup.library.root()).unwrap().count(), 0);
    }
}
