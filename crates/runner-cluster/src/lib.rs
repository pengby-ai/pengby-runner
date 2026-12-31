//! Lets several computers work as one.
//!
//! * [`identity`]: the certificate that a computer is known by.
//! * [`trust`]: which other computers may connect, by the hash of their certificate.
//! * [`tls`]: encrypted connections that check that hash on both sides.
//! * [`pairing`]: how two computers begin to trust each other, with a six-digit PIN.
//! * [`discovery`]: finds computers in the local network.
//! * [`node`]: connects to all trusted computers and keeps track of them.
//! * [`route`]: picks the computer that answers a request soonest.
//! * [`split`]: runs one GGUF model on several computers at once, whatever they are.
//! * [`pipeline`]: does the same with an MLX model on several Macs.
//! * [`transfer`]: copies installed models from one computer to another.
//! * [`cloud`]: makes this runner reachable through a Pengby Cloud endpoint.
//!
//! Computers only talk over TLS 1.3 with both certificates pinned. No other program and no
//! certificate authority can join.

pub mod cloud;
pub mod discovery;
pub mod identity;
pub mod node;
pub mod pairing;
pub mod pipeline;
pub mod route;
pub mod split;
pub mod tls;
pub mod transfer;
pub mod trust;
mod wire;

pub use node::{Cluster, ClusterConfig, ModelBrief, NodeHost, NodeSnapshot};
pub use pipeline::StageInfo;
pub use route::{LocalView, PromptKey, Route};
pub use split::ChildProgram;

use runner_engine::EngineError;
use std::path::{Path, PathBuf};

/// The port for connections between runners.
pub const DEFAULT_CLUSTER_PORT: u16 = 11441;
/// The port of the worker that computes parts of models. It is open on this computer only.
pub const DEFAULT_WORKER_PORT: u16 = 11442;

#[derive(Debug, thiserror::Error)]
pub enum ClusterError {
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("the node identity is not usable: {0}")]
    Identity(String),
    #[error("could not listen at {address}: {source}")]
    Listen { address: String, source: std::io::Error },
    #[error("could not connect to {address}: {reason}")]
    Connect { address: String, reason: String },
    #[error("the PIN is wrong, or it has expired")]
    WrongPin,
    #[error("the other computer is not ready to pair; open pairing there first")]
    NotPairing,
    #[error("too many wrong PINs; pairing is locked for {minutes} more minutes")]
    Locked { minutes: u64 },
    #[error("pairing failed: {0}")]
    Pairing(String),
    #[error("no paired computer is called `{0}`")]
    UnknownPeer(String),
    #[error("peer `{peer}` answered: {reason}")]
    Peer { peer: String, reason: String },
    #[error(transparent)]
    Engine(#[from] EngineError),
    #[error(transparent)]
    Store(#[from] runner_store::StoreError),
    #[error("{0}")]
    Invalid(String),
}

pub type Result<T, E = ClusterError> = std::result::Result<T, E>;

fn at(path: &Path) -> impl FnOnce(std::io::Error) -> ClusterError + '_ {
    move |source| ClusterError::Io { path: path.to_path_buf(), source }
}

fn now_ms() -> i64 {
    let elapsed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX)
}

/// Creates a folder that only its owner can open.
fn private_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(at(dir))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(at(dir))?;
    }
    Ok(())
}

/// Replaces a file that only its owner can read. Other programs see the old or the new
/// content, and never a part of it.
fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let temporary = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4().simple()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = options.open(&temporary).and_then(|mut file| {
        file.write_all(bytes)?;
        file.sync_all()?;
        // Windows refuses to rename a file that is open.
        drop(file);
        runner_hardware::replace_file(&temporary, path)
    });
    written.map_err(|source| {
        let _ = std::fs::remove_file(&temporary);
        ClusterError::Io { path: path.to_path_buf(), source }
    })
}
