//! Models on disk and the record of what was run.
//!
//! * [`catalog`]: the curated models built into the binary.
//! * [`hub`]: turns a model name into a list of files to fetch, online or offline.
//! * [`download`]: fetches those files, resuming where an earlier attempt stopped.
//! * [`library`]: the models installed under the runner's home directory.
//! * [`import`]: adds models that are already on this machine.
//! * [`pull`]: ties the above together behind one call.
//! * [`activity`]: counts and timings of past requests, never their text.

pub mod activity;
pub mod catalog;
pub mod download;
pub mod gguf;
pub mod hub;
pub mod import;
pub mod library;
pub mod paths;
pub mod pull;

use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("{}", network_problem(.0))]
    Network(#[from] reqwest::Error),
    #[error("the server answered {status} for {url}")]
    HttpStatus { status: u16, url: String },
    #[error("unexpected server reply: {0}")]
    BadReply(String),
    #[error("`{id}` is not in the catalog{}; use hf:org/repo to pull any Hugging Face model", listed(similar))]
    UnknownModel { id: String, similar: Vec<String> },
    #[error(
        "`{0}` is not on Hugging Face, or only people with access can see it; PENGBY_RUNNER_HF_TOKEN can hold a token"
    )]
    UnknownRepository(String),
    #[error("`{0}` is not a valid model reference")]
    BadReference(String),
    #[error("{0}")]
    NoUsableFiles(String),
    #[error("refusing unsafe path `{0}`")]
    UnsafePath(String),
    #[error("`{0}` is a script or program, and the runner only accepts model data")]
    Executable(String),
    #[error("{file} is damaged: expected SHA-256 {expected}, found {found}")]
    ChecksumMismatch { file: String, expected: String, found: String },
    #[error("{file} has {found} bytes, but {expected} were expected")]
    SizeMismatch { file: String, expected: u64, found: u64 },
    #[error("not enough disk space: {needed} bytes needed, {free} free")]
    DiskFull { needed: u64, free: u64 },
    #[error("cancelled")]
    Cancelled,
    #[error("activity database: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("{path} is not a valid model: {reason}")]
    InvalidModel { path: PathBuf, reason: String },
    #[error("`{0}` is already installed")]
    AlreadyInstalled(String),
    #[error("`{0}` is already being downloaded")]
    AlreadyDownloading(String),
}

fn listed(similar: &[String]) -> String {
    if similar.is_empty() { String::new() } else { format!(", which has {}", similar.join(", ")) }
}

/// People who are offline should read that, and not how the request was made.
fn network_problem(error: &reqwest::Error) -> String {
    match error.url().and_then(|url| url.host_str()) {
        Some(host) if error.is_connect() => format!("no connection to {host}; is this computer online?"),
        Some(host) if error.is_timeout() => format!("{host} took too long to answer"),
        _ => format!("network request failed: {error}"),
    }
}

impl StoreError {
    pub(crate) fn io(path: &Path) -> impl FnOnce(std::io::Error) -> Self + '_ {
        move |source| Self::Io { path: path.to_path_buf(), source }
    }
}

pub type Result<T, E = StoreError> = std::result::Result<T, E>;

/// Where the runner keeps its data unless it is told otherwise: `%LOCALAPPDATA%\pengby\runner` on
/// Windows and `~/.local/share/pengby/runner` elsewhere. `PENGBY_RUNNER_HOME` names another folder.
/// `None` for an account without a home folder.
pub fn default_home() -> Option<PathBuf> {
    let folder = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    folder("PENGBY_RUNNER_HOME").or_else(|| home_below(cfg!(windows), folder("LOCALAPPDATA"), std::env::home_dir()))
}

/// A relative folder is no good here: the runner would find other data in every working folder.
fn home_below(is_windows: bool, local_data: Option<PathBuf>, user: Option<PathBuf>) -> Option<PathBuf> {
    let user = user.filter(|path| path.is_absolute());
    let data = if is_windows {
        local_data.filter(|path| path.is_absolute()).or_else(|| Some(user?.join("AppData").join("Local")))
    } else {
        Some(user?.join(".local").join("share"))
    };
    Some(data?.join("pengby").join("runner"))
}

pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_system_has_its_usual_place_for_data() {
        let root = std::env::temp_dir();
        let (local, user) = (root.join("local"), root.join("user"));
        let home = |is_windows, local: Option<&PathBuf>, user: Option<&PathBuf>| {
            home_below(is_windows, local.cloned(), user.cloned())
        };
        let below = |base: &Path| Some(base.join("pengby").join("runner"));
        assert_eq!(home(true, Some(&local), Some(&user)), below(&local));
        assert_eq!(home(true, None, Some(&user)), below(&user.join("AppData").join("Local")));
        // The variable means nothing on other systems, even if something has set it.
        assert_eq!(home(false, Some(&local), Some(&user)), below(&user.join(".local").join("share")));
        let relative = PathBuf::from("somewhere");
        for is_windows in [true, false] {
            assert_eq!(home(is_windows, None, None), None);
            assert_eq!(home(is_windows, Some(&relative), Some(&relative)), None);
        }
    }
}
