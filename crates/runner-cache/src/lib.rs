//! Keeps the attention state of earlier prompts, so a prompt that starts the same way
//! skips straight to its new part.
//!
//! A snapshot is an opaque blob that an engine produced for a list of token ids. Recent
//! snapshots stay in RAM. When the RAM budget runs out, the least recently used ones move
//! to the SSD, and when the SSD quota runs out the oldest are deleted.
//!
//! The SSD tier holds token ids and attention state, and both can reveal a prompt. The
//! cache directory is therefore readable by its owner only.

mod disk;
mod radix;

use disk::Sidecar;
use radix::RadixIndex;
pub use runner_protocol::manage::CacheStats;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    #[error("cache file {path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("cache metadata: {0}")]
    Metadata(#[from] serde_json::Error),
    #[error("a snapshot needs at least one token")]
    EmptyPrefix,
    #[error("the snapshot is {size} bytes, more than either cache tier can hold")]
    TooLarge { size: u64 },
}

#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Usually `<home>/cache/kv`.
    pub dir: PathBuf,
    pub ram_budget_bytes: u64,
    /// Zero turns the SSD tier off.
    pub ssd_budget_bytes: u64,
}

/// Snapshots are only interchangeable within one scope.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct CacheScope {
    pub model_id: String,
    pub engine: String,
    /// The weights' quantization, plus anything else that changes the snapshot's layout.
    pub quant: String,
}

impl CacheScope {
    pub fn new(model_id: impl Into<String>, engine: impl Into<String>, quant: impl Into<String>) -> Self {
        Self { model_id: model_id.into(), engine: engine.into(), quant: quant.into() }
    }
}

/// Identifies one snapshot: a hash over its scope and all of its token ids.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey([u8; 32]);

impl CacheKey {
    fn new(scope: &CacheScope, tokens: &[u32]) -> Self {
        let mut hash = Sha256::new();
        for part in [&scope.model_id, &scope.engine, &scope.quant] {
            // Length prefixes keep ("ab", "c") apart from ("a", "bc").
            hash.update((part.len() as u64).to_le_bytes());
            hash.update(part.as_bytes());
        }
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
        Self(hash.finalize().into())
    }
}

impl fmt::Display for CacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex::encode(self.0))
    }
}

impl fmt::Debug for CacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CacheKey({self})")
    }
}

#[derive(Debug, Clone)]
pub enum CacheLocation {
    Ram(Arc<Vec<u8>>),
    /// Too large to promote to RAM. The checksum has already been verified.
    Ssd(PathBuf),
}

#[derive(Debug, Clone)]
pub struct CacheHit {
    pub key: CacheKey,
    /// How many leading tokens of the query the snapshot covers.
    pub matched_tokens: usize,
    /// How many tokens the snapshot holds. When this is larger than `matched_tokens`,
    /// the engine must trim the restored state.
    pub entry_tokens: usize,
    pub location: CacheLocation,
}

/// What [`PrefixCache::lookup`] would find.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachePeek {
    pub matched_tokens: usize,
    /// The size of the whole snapshot.
    pub bytes: u64,
    /// False if it has to be read from the SSD first.
    pub in_ram: bool,
}

struct Entry {
    /// Tells this entry apart from an earlier or later one with the same key.
    id: u64,
    scope: CacheScope,
    tokens: Vec<u32>,
    trimmable: bool,
    size: u64,
    checksum: String,
    ram: Option<Arc<Vec<u8>>>,
    on_disk: bool,
    /// Set once this process has checked the file against its checksum.
    verified: bool,
    /// Set while the payload is on its way to the SSD. It is still served from RAM.
    moving: bool,
    last_used: u64,
}

#[derive(Default)]
struct State {
    index: HashMap<CacheScope, RadixIndex<CacheKey>>,
    entries: HashMap<CacheKey, Entry>,
    clock: u64,
    ram_used: u64,
    ssd_used: u64,
    hits: u64,
    misses: u64,
    saved_tokens: u64,
}

impl State {
    fn touch(&mut self, key: &CacheKey) {
        self.clock += 1;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.last_used = self.clock;
        }
    }

    /// Forgets an entry and says whether a file is left to delete.
    fn remove(&mut self, key: &CacheKey) -> bool {
        let Some(entry) = self.entries.remove(key) else { return false };
        if let Some(index) = self.index.get_mut(&entry.scope) {
            index.remove(&entry.tokens);
            if index.is_empty() {
                self.index.remove(&entry.scope);
            }
        }
        if entry.ram.is_some() && !entry.moving {
            self.ram_used -= entry.size;
        }
        if entry.on_disk {
            self.ssd_used -= entry.size;
        }
        entry.on_disk
    }

    fn oldest(&self, eligible: impl Fn(&Entry) -> bool) -> Option<CacheKey> {
        self.entries.iter().filter(|(_, e)| eligible(e)).min_by_key(|(_, e)| e.last_used).map(|(key, _)| *key)
    }
}

/// The two-tier prefix cache. Share it between engines with an [`Arc`].
pub struct PrefixCache {
    config: CacheConfig,
    /// Held while files are renamed or deleted, together with the matching change to
    /// `state`, so the two never disagree. Always taken before `state`.
    files: Mutex<()>,
    state: Mutex<State>,
    staged: AtomicU64,
    clears: AtomicU64,
    ram_budget: AtomicU64,
    ssd_budget: AtomicU64,
}

impl PrefixCache {
    /// Opens the cache and picks up the snapshots a previous run left on the SSD.
    pub fn open(config: CacheConfig) -> Result<Self, CacheError> {
        disk::prepare_dir(&config.dir)?;
        let mut state = State::default();
        let mut found = disk::scan(&config.dir)?;
        found.sort_by_key(|sidecar| sidecar.last_used_ms);
        for sidecar in found {
            let key = CacheKey::new(&sidecar.scope, &sidecar.tokens);
            state.clock += 1;
            state.ssd_used += sidecar.payload_bytes;
            state.index.entry(sidecar.scope.clone()).or_default().insert(&sidecar.tokens, key, sidecar.trimmable);
            let entry = Entry {
                id: state.clock,
                scope: sidecar.scope,
                tokens: sidecar.tokens,
                trimmable: sidecar.trimmable,
                size: sidecar.payload_bytes,
                checksum: sidecar.payload_sha256,
                ram: None,
                on_disk: true,
                verified: false,
                moving: false,
                last_used: state.clock,
            };
            state.entries.insert(key, entry);
        }
        let cache = Self {
            ram_budget: AtomicU64::new(config.ram_budget_bytes),
            ssd_budget: AtomicU64::new(config.ssd_budget_bytes),
            config,
            files: Mutex::new(()),
            state: Mutex::new(state),
            staged: AtomicU64::new(0),
            clears: AtomicU64::new(0),
        };
        cache.enforce_ssd_quota();
        Ok(cache)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn lock_files(&self) -> MutexGuard<'_, ()> {
        self.files.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn payload_path(&self, key: &CacheKey) -> PathBuf {
        self.config.dir.join(format!("{key}.pkv"))
    }

    /// Describes the snapshot that shares the longest prefix with `tokens`, without reading or
    /// counting it. So an engine can tell first whether it is worth the time.
    pub fn peek(&self, scope: &CacheScope, tokens: &[u32]) -> Option<CachePeek> {
        let state = self.lock();
        let (matched_tokens, key) = state.index.get(scope)?.longest_prefix(tokens)?;
        let entry = state.entries.get(&key)?;
        Some(CachePeek { matched_tokens, bytes: entry.size, in_ram: entry.ram.is_some() })
    }

    /// Finds the snapshot that shares the longest prefix with `tokens`, provided it covers
    /// more than `better_than` tokens, which is what the engine could reuse without it.
    ///
    /// Counts a hit, and a miss only if `better_than` is 0. Otherwise the engine knows better,
    /// and reports [`PrefixCache::note_reuse`] or [`PrefixCache::note_miss`]. If it fails to
    /// restore the snapshot, it reports that with [`PrefixCache::reject`].
    pub fn lookup(&self, scope: &CacheScope, tokens: &[u32], better_than: usize) -> Option<CacheHit> {
        loop {
            let (key, matched, entry_tokens, pending) = {
                let mut state = self.lock();
                let best = state.index.get(scope).and_then(|index| index.longest_prefix(tokens));
                let Some((matched, key)) = best.filter(|(matched, _)| *matched > better_than) else {
                    if better_than == 0 {
                        state.misses += 1;
                    }
                    return None;
                };
                state.touch(&key);
                let entry = &state.entries[&key];
                let entry_tokens = entry.tokens.len();
                if let Some(bytes) = entry.ram.clone() {
                    state.hits += 1;
                    state.saved_tokens += matched as u64;
                    return Some(CacheHit {
                        key,
                        matched_tokens: matched,
                        entry_tokens,
                        location: CacheLocation::Ram(bytes),
                    });
                }
                (key, matched, entry_tokens, (entry.size, entry.checksum.clone(), entry.verified))
            };
            // Read and hash without holding the lock: snapshots can be gigabytes.
            let (size, checksum, verified) = pending;
            match self.read_back(&key, size, &checksum, verified) {
                Ok(location) => {
                    let mut state = self.lock();
                    state.hits += 1;
                    state.saved_tokens += matched as u64;
                    drop(state);
                    self.make_room_in_ram();
                    return Some(CacheHit { key, matched_tokens: matched, entry_tokens, location });
                }
                Err(reason) => {
                    tracing::warn!(%key, %reason, "dropping an unusable cache snapshot");
                    self.discard(&key);
                }
            }
        }
    }

    /// Loads a snapshot from the SSD, into RAM if it fits there.
    fn read_back(&self, key: &CacheKey, size: u64, checksum: &str, verified: bool) -> Result<CacheLocation, String> {
        let path = self.payload_path(key);
        if size <= self.ram_budget() {
            let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
            if hex::encode(Sha256::digest(&bytes)) != checksum {
                return Err("checksum mismatch".into());
            }
            let bytes = Arc::new(bytes);
            let mut guard = self.lock();
            let state = &mut *guard;
            // Another thread may have replaced the snapshot in the meantime.
            if let Some(entry) = state.entries.get_mut(key).filter(|entry| entry.checksum == checksum) {
                entry.verified = true;
                if entry.ram.is_none() {
                    entry.ram = Some(bytes.clone());
                    state.ram_used += entry.size;
                }
            }
            return Ok(CacheLocation::Ram(bytes));
        }
        if !verified {
            let (found, _) = disk::hash_file(&path).map_err(|e| e.to_string())?;
            if found != checksum {
                return Err("checksum mismatch".into());
            }
            if let Some(entry) = self.lock().entries.get_mut(key) {
                entry.verified = true;
            }
        } else if !path.is_file() {
            return Err("the file is gone".into());
        }
        Ok(CacheLocation::Ssd(path))
    }

    /// Counts prompt tokens an engine reused from state it still had loaded.
    pub fn note_reuse(&self, tokens: usize) {
        let mut state = self.lock();
        state.hits += 1;
        state.saved_tokens += tokens as u64;
    }

    /// Counts a prompt that an engine computes from its first token.
    pub fn note_miss(&self) {
        self.lock().misses += 1;
    }

    /// Drops a snapshot the engine could not restore, and counts its hit as a miss.
    pub fn reject(&self, hit: &CacheHit) {
        {
            let mut state = self.lock();
            state.hits = state.hits.saturating_sub(1);
            state.misses += 1;
            state.saved_tokens = state.saved_tokens.saturating_sub(hit.matched_tokens as u64);
        }
        self.discard(&hit.key);
    }

    /// True when a stored snapshot already covers all of `tokens`, so saving is pointless.
    pub fn covers(&self, scope: &CacheScope, tokens: &[u32]) -> bool {
        let state = self.lock();
        let best = state.index.get(scope).and_then(|index| index.longest_prefix(tokens));
        best.is_some_and(|(matched, _)| matched == tokens.len())
    }

    /// Stores a snapshot in RAM, or on the SSD if it is larger than the RAM budget.
    ///
    /// `trimmable` says whether the engine can cut the restored state back to a shorter
    /// prefix. Snapshots that cannot be trimmed only match queries that contain them whole.
    pub fn insert(
        &self,
        scope: &CacheScope,
        tokens: &[u32],
        payload: Vec<u8>,
        trimmable: bool,
    ) -> Result<CacheKey, CacheError> {
        if tokens.is_empty() {
            return Err(CacheError::EmptyPrefix);
        }
        let size = payload.len() as u64;
        let checksum = hex::encode(Sha256::digest(&payload));
        if size > self.ram_budget() {
            if size > self.ssd_budget() {
                return Err(CacheError::TooLarge { size });
            }
            let staged = self.staging_path("pkv");
            disk::write_private(&staged, &payload)?;
            return self.adopt(scope, tokens, &staged, size, checksum, trimmable);
        }
        let key = CacheKey::new(scope, tokens);
        {
            let _files = self.lock_files();
            let mut state = self.lock();
            let stale = register(&mut state, scope, tokens, key, trimmable, |id| Entry {
                id,
                scope: scope.clone(),
                tokens: tokens.to_vec(),
                trimmable,
                size,
                checksum,
                ram: Some(Arc::new(payload)),
                on_disk: false,
                verified: true,
                moving: false,
                last_used: id,
            });
            state.ram_used += size;
            drop(state);
            self.delete_files(&stale);
        }
        self.make_room_in_ram();
        Ok(key)
    }

    /// A fresh path inside the cache directory for an engine that writes its own files.
    /// Pass the finished file to [`PrefixCache::insert_file`].
    pub fn staging_path(&self, extension: &str) -> PathBuf {
        let n = self.staged.fetch_add(1, Ordering::Relaxed);
        self.config.dir.join(format!("staged-{}-{n}.{extension}", std::process::id()))
    }

    /// Moves a finished snapshot file into the SSD tier. The staged file is gone afterwards,
    /// whether or not this succeeds.
    pub fn insert_file(
        &self,
        scope: &CacheScope,
        tokens: &[u32],
        staged: &Path,
        trimmable: bool,
    ) -> Result<CacheKey, CacheError> {
        let result = (|| {
            if tokens.is_empty() {
                return Err(CacheError::EmptyPrefix);
            }
            disk::restrict(staged)?;
            let (checksum, size) = disk::hash_file(staged).map_err(|e| disk::at(staged, e))?;
            if size > self.ssd_budget() {
                return Err(CacheError::TooLarge { size });
            }
            self.adopt(scope, tokens, staged, size, checksum, trimmable)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(staged);
        }
        result
    }

    fn adopt(
        &self,
        scope: &CacheScope,
        tokens: &[u32],
        staged: &Path,
        size: u64,
        checksum: String,
        trimmable: bool,
    ) -> Result<CacheKey, CacheError> {
        let key = CacheKey::new(scope, tokens);
        let sidecar = Sidecar::new(scope, tokens, trimmable, size, &checksum);
        {
            let _files = self.lock_files();
            disk::commit(staged, &self.payload_path(&key), &sidecar)?;
            let mut state = self.lock();
            let mut stale = register(&mut state, scope, tokens, key, trimmable, |id| Entry {
                id,
                scope: scope.clone(),
                tokens: tokens.to_vec(),
                trimmable,
                size,
                checksum,
                ram: None,
                on_disk: true,
                verified: true,
                moving: false,
                last_used: id,
            });
            state.ssd_used += size;
            drop(state);
            // The new file has already replaced the one this key had before.
            stale.retain(|old| *old != key);
            self.delete_files(&stale);
        }
        self.enforce_ssd_quota();
        Ok(key)
    }

    /// The caller holds the file lock.
    fn delete_files(&self, keys: &[CacheKey]) {
        for key in keys {
            disk::delete(&self.payload_path(key));
        }
    }

    /// Moves cold snapshots to the SSD until RAM use is within budget.
    fn make_room_in_ram(&self) {
        loop {
            let (key, id, payload, sidecar) = {
                let mut guard = self.lock();
                let state = &mut *guard;
                if state.ram_used <= self.ram_budget() {
                    return;
                }
                let Some(key) = state.oldest(|e| e.ram.is_some() && !e.moving) else { return };
                let entry = state.entries.get_mut(&key).expect("the key was just found");
                if entry.on_disk {
                    entry.ram = None;
                    state.ram_used -= entry.size;
                    continue;
                }
                if entry.size > self.ssd_budget() {
                    state.remove(&key);
                    continue;
                }
                entry.moving = true;
                state.ram_used -= entry.size;
                let sidecar = Sidecar::new(&entry.scope, &entry.tokens, entry.trimmable, entry.size, &entry.checksum);
                (key, entry.id, entry.ram.clone().expect("filtered on RAM entries"), sidecar)
            };
            self.write_down(&key, id, &payload, &sidecar);
        }
    }

    /// Writes a payload that was marked as moving, then releases its RAM copy.
    fn write_down(&self, key: &CacheKey, id: u64, payload: &[u8], sidecar: &Sidecar) {
        let staged = self.staging_path("pkv");
        let written = disk::write_private(&staged, payload);
        {
            let _files = self.lock_files();
            // Entries only disappear under the file lock, so this answer stays true below.
            let current = self.lock().entries.get(key).is_some_and(|entry| entry.id == id);
            if !current {
                let _ = std::fs::remove_file(&staged);
                return;
            }
            let written = written.and_then(|()| disk::commit(&staged, &self.payload_path(key), sidecar));
            let mut guard = self.lock();
            let state = &mut *guard;
            if let Err(error) = written {
                tracing::warn!(%key, %error, "could not move a cache snapshot to the SSD");
                let _ = std::fs::remove_file(&staged);
                state.remove(key);
            } else if let Some(entry) = state.entries.get_mut(key) {
                entry.moving = false;
                entry.ram = None;
                entry.on_disk = true;
                state.ssd_used += entry.size;
            }
        }
        self.enforce_ssd_quota();
    }

    fn enforce_ssd_quota(&self) {
        let _files = self.lock_files();
        loop {
            let key = {
                let mut guard = self.lock();
                let state = &mut *guard;
                if state.ssd_used <= self.ssd_budget() {
                    return;
                }
                let Some(key) = state.oldest(|e| e.on_disk) else { return };
                let entry = state.entries.get_mut(&key).expect("the key was just found");
                if entry.ram.is_some() {
                    entry.on_disk = false;
                    state.ssd_used -= entry.size;
                } else {
                    state.remove(&key);
                }
                key
            };
            disk::delete(&self.payload_path(&key));
        }
    }

    /// Deletes one snapshot, if it is still there.
    pub fn discard(&self, key: &CacheKey) {
        let _files = self.lock_files();
        let on_disk = self.lock().remove(key);
        if on_disk {
            disk::delete(&self.payload_path(key));
        }
    }

    /// Writes snapshots that exist only in RAM to the SSD, so the next run can use them.
    /// Runs on drop as well.
    pub fn flush(&self) {
        loop {
            let (key, id, payload, sidecar) = {
                let mut guard = self.lock();
                let state = &mut *guard;
                let budget = self.ssd_budget();
                let Some(key) = state.oldest(|e| e.ram.is_some() && !e.on_disk && !e.moving && e.size <= budget) else {
                    return;
                };
                let entry = state.entries.get_mut(&key).expect("the key was just found");
                entry.moving = true;
                state.ram_used -= entry.size;
                let sidecar = Sidecar::new(&entry.scope, &entry.tokens, entry.trimmable, entry.size, &entry.checksum);
                (key, entry.id, entry.ram.clone().expect("filtered on RAM entries"), sidecar)
            };
            self.write_down(&key, id, &payload, &sidecar);
        }
    }

    fn ram_budget(&self) -> u64 {
        self.ram_budget.load(Ordering::Relaxed)
    }

    fn ssd_budget(&self) -> u64 {
        self.ssd_budget.load(Ordering::Relaxed)
    }

    /// Changes how much each tier may hold. What is over the new budget goes at once.
    pub fn set_budgets(&self, ram_bytes: u64, ssd_bytes: u64) {
        self.ram_budget.store(ram_bytes, Ordering::Relaxed);
        self.ssd_budget.store(ssd_bytes, Ordering::Relaxed);
        self.make_room_in_ram();
        self.enforce_ssd_quota();
    }

    pub fn stats(&self) -> CacheStats {
        let state = self.lock();
        CacheStats {
            hits: state.hits,
            misses: state.misses,
            total_saved_prompt_tokens: state.saved_tokens,
            ram_used_bytes: state.ram_used,
            ram_budget_bytes: self.ram_budget(),
            ssd_used_bytes: state.ssd_used,
            ssd_budget_bytes: self.ssd_budget(),
            entry_count: state.entries.len() as u64,
        }
    }

    /// How often the cache was emptied. An engine that holds state from before the last time
    /// must neither use it for other requests nor save it.
    pub fn clears(&self) -> u64 {
        self.clears.load(Ordering::SeqCst)
    }

    /// Deletes every snapshot in both tiers. Hit and miss counts start over.
    pub fn clear(&self) {
        let _files = self.lock_files();
        // Comes first, so that whoever adds a snapshot after this can tell that it is too old.
        self.clears.fetch_add(1, Ordering::SeqCst);
        let keys: Vec<CacheKey> = {
            let mut state = self.lock();
            let keys = state.entries.iter().filter(|(_, e)| e.on_disk).map(|(key, _)| *key).collect();
            *state = State { clock: state.clock, ..State::default() };
            keys
        };
        self.delete_files(&keys);
    }
}

impl Drop for PrefixCache {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Adds an entry to the index and returns the keys it made redundant: its own older copy,
/// and shorter snapshots that a trimmable longer one covers. The caller holds the file lock.
fn register(
    state: &mut State,
    scope: &CacheScope,
    tokens: &[u32],
    key: CacheKey,
    trimmable: bool,
    entry: impl FnOnce(u64) -> Entry,
) -> Vec<CacheKey> {
    let mut stale = Vec::new();
    if trimmable && let Some(index) = state.index.get(scope) {
        stale = index.entries_on_path(tokens);
    }
    if state.entries.contains_key(&key) && !stale.contains(&key) {
        stale.push(key);
    }
    let on_disk: Vec<CacheKey> = stale.into_iter().filter(|old| state.remove(old)).collect();
    state.clock += 1;
    let clock = state.clock;
    state.index.entry(scope.clone()).or_default().insert(tokens, key, trimmable);
    state.entries.insert(key, entry(clock));
    on_disk
}

#[cfg(test)]
mod tests;
