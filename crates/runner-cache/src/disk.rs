//! Files of the SSD tier: `<key>.pkv` holds the payload and `<key>.json` describes it.
//!
//! The description is written last. A payload without one is a leftover from a crash and
//! is deleted at the next start.

use crate::{CacheError, CacheKey, CacheScope};
use runner_hardware::replace_file;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const FORMAT: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Sidecar {
    pub format: u32,
    pub scope: CacheScope,
    pub trimmable: bool,
    pub payload_bytes: u64,
    pub payload_sha256: String,
    pub last_used_ms: u64,
    pub tokens: Vec<u32>,
}

impl Sidecar {
    pub(crate) fn new(scope: &CacheScope, tokens: &[u32], trimmable: bool, size: u64, sha256: &str) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        Self {
            format: FORMAT,
            scope: scope.clone(),
            trimmable,
            payload_bytes: size,
            payload_sha256: sha256.to_owned(),
            last_used_ms: now,
            tokens: tokens.to_vec(),
        }
    }
}

pub(crate) fn at(path: &Path, source: io::Error) -> CacheError {
    CacheError::Io { path: path.to_path_buf(), source }
}

pub(crate) fn prepare_dir(dir: &Path) -> Result<(), CacheError> {
    fs::create_dir_all(dir).map_err(|e| at(dir, e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| at(dir, e))?;
    }
    Ok(())
}

/// Makes a file that native code wrote readable by its owner only.
pub(crate) fn restrict(path: &Path) -> Result<(), CacheError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|e| at(path, e))?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

pub(crate) fn write_private(path: &Path, bytes: &[u8]) -> Result<(), CacheError> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let write = || -> io::Result<()> {
        let mut file = options.open(path)?;
        file.write_all(bytes)?;
        file.sync_data()
    };
    write().map_err(|e| {
        let _ = fs::remove_file(path);
        at(path, e)
    })
}

/// The hex SHA-256 of a file, and its size.
pub(crate) fn hash_file(path: &Path) -> io::Result<(String, u64)> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut size = 0;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            return Ok((hex::encode(hash.finalize()), size));
        }
        hash.update(&buffer[..n]);
        size += n as u64;
    }
}

/// Renames a staged payload into place, then does the same for its description.
pub(crate) fn commit(staged: &Path, payload: &Path, sidecar: &Sidecar) -> Result<(), CacheError> {
    let description = payload.with_extension("json");
    let staged_description = staged.with_extension("json.tmp");
    // An old description must not vouch for the new payload, even for a moment.
    match fs::remove_file(&description) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(at(&description, e)),
        _ => {}
    }
    replace_file(staged, payload).map_err(|e| at(payload, e))?;
    let finish = || -> Result<(), CacheError> {
        write_private(&staged_description, &serde_json::to_vec(sidecar)?)?;
        replace_file(&staged_description, &description).map_err(|e| at(&description, e))
    };
    finish().inspect_err(|_| {
        let _ = fs::remove_file(&staged_description);
        delete(payload);
    })
}

pub(crate) fn delete(payload: &Path) {
    for path in [payload.with_extension("json"), payload.to_path_buf()] {
        if let Err(error) = fs::remove_file(&path)
            && error.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(path = %path.display(), %error, "could not delete a cache file");
        }
    }
}

/// Lists usable snapshots and deletes what an interrupted run left behind.
///
/// Only names this module creates are ever deleted, in case the directory holds other files.
pub(crate) fn scan(dir: &Path) -> Result<Vec<Sidecar>, CacheError> {
    let mut found = Vec::new();
    let mut leftovers: Vec<PathBuf> = Vec::new();
    for item in fs::read_dir(dir).map_err(|e| at(dir, e))? {
        let path = item.map_err(|e| at(dir, e))?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        if name.starts_with("staged-") {
            leftovers.push(path);
        } else if is_key(name, ".json") {
            match read_sidecar(&path) {
                Some(sidecar) => found.push(sidecar),
                None => leftovers.extend([path.with_extension("pkv"), path]),
            }
        } else if is_key(name, ".pkv") && !path.with_extension("json").exists() {
            leftovers.push(path);
        }
    }
    for path in leftovers {
        let _ = fs::remove_file(path);
    }
    Ok(found)
}

fn is_key(name: &str, suffix: &str) -> bool {
    name.strip_suffix(suffix).is_some_and(|stem| stem.len() == 64 && stem.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn read_sidecar(path: &Path) -> Option<Sidecar> {
    let sidecar: Sidecar = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    let key = CacheKey::new(&sidecar.scope, &sidecar.tokens).to_string();
    let named_after_contents = path.file_stem().and_then(|s| s.to_str()) == Some(key.as_str());
    let size = fs::metadata(path.with_extension("pkv")).ok()?.len();
    (sidecar.format == FORMAT && named_after_contents && size == sidecar.payload_bytes).then_some(sidecar)
}
