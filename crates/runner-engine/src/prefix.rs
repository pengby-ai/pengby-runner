//! Connects engines to the prefix cache, with the rules both of them follow.

use crate::ModelSpec;
use runner_cache::{CacheHit, CacheKey, CacheScope, PrefixCache};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// After this long without a request, an engine writes the state of its conversations to
/// the prefix cache and gives back unused memory.
pub(crate) const IDLE: Duration = Duration::from_secs(3);

/// Shorter prefixes are computed again faster than they are restored.
pub(crate) const MIN_TOKENS: usize = 32;

/// Snapshots that may wait to be stored. Each can take gigabytes of memory.
const WAITING: usize = 2;

pub(crate) struct PrefixStore {
    cache: Option<Arc<PrefixCache>>,
    scope: CacheScope,
    keeper: Option<Keeper>,
}

/// Stores snapshots on a thread of its own. Their checksums, and the files if memory is short,
/// take longer than a request should have to wait.
struct Keeper {
    snapshots: Option<Sender<Snapshot>>,
    waiting: Arc<AtomicUsize>,
    thread: Option<JoinHandle<()>>,
}

struct Snapshot {
    tokens: Vec<u32>,
    clears: u64,
    trimmable: bool,
    bytes: Vec<u8>,
}

impl Keeper {
    fn start(cache: Arc<PrefixCache>, scope: CacheScope) -> std::io::Result<Self> {
        let (snapshots, inbox) = channel::<Snapshot>();
        let waiting = Arc::new(AtomicUsize::new(0));
        let left = waiting.clone();
        let work = move || {
            for Snapshot { tokens, clears, trimmable, bytes } in inbox {
                store(&cache, &scope, &tokens, clears, |cache, scope| {
                    cache.insert(scope, &tokens, bytes, trimmable).map_err(|e| e.to_string())
                });
                left.fetch_sub(1, Ordering::AcqRel);
            }
        };
        let thread = std::thread::Builder::new().name("prefix-keeper".into()).spawn(work)?;
        Ok(Self { snapshots: Some(snapshots), waiting, thread: Some(thread) })
    }
}

impl Drop for Keeper {
    /// Waits until everything is stored.
    fn drop(&mut self) {
        drop(self.snapshots.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Lets `write` add a snapshot, unless the cache was emptied since its state began.
fn store(
    cache: &PrefixCache,
    scope: &CacheScope,
    tokens: &[u32],
    clears: u64,
    write: impl FnOnce(&PrefixCache, &CacheScope) -> std::result::Result<CacheKey, String>,
) {
    if cache.clears() != clears || cache.covers(scope, tokens) {
        return;
    }
    match write(cache, scope) {
        // Somebody emptied the cache while this was on its way.
        Ok(key) if cache.clears() != clears => cache.discard(&key),
        Ok(_) => {}
        Err(error) => tracing::warn!(%error, "a prompt could not be saved for later"),
    }
}

impl PrefixStore {
    /// `layout` names every setting that changes how the engine stores its state.
    pub fn new(cache: Option<Arc<PrefixCache>>, model: &ModelSpec, engine: &str, layout: &str) -> Self {
        let quant = format!("{}/{}/{layout}", model.quantization, model.fingerprint);
        Self { cache, scope: CacheScope::new(&model.id, engine, quant), keeper: None }
    }

    /// The best snapshot for a prompt, if it covers more than the `live` tokens that the
    /// engine has at hand. The last token is never covered, since a model needs input to
    /// produce output.
    pub fn find(&self, prompt: &[u32], live: usize) -> Option<CacheHit> {
        let usable = &prompt[..prompt.len().saturating_sub(1)];
        self.cache.as_ref()?.lookup(&self.scope, usable, live.max(MIN_TOKENS - 1))
    }

    /// Like [`Self::find`], but passes over a snapshot that takes longer to restore than its
    /// tokens take to compute. Notes how long it took to bring it into memory.
    pub fn find_faster(&self, prompt: &[u32], live: usize, pace: &Pace) -> Option<Found> {
        let usable = &prompt[..prompt.len().saturating_sub(1)];
        let live = live.max(MIN_TOKENS - 1);
        let known = self.cache.as_ref()?.peek(&self.scope, usable).filter(|known| known.matched_tokens > live)?;
        if !pace.restoring_pays(known.matched_tokens - live, known.bytes, known.in_ram) {
            return None;
        }
        let began = Instant::now();
        let hit = self.find(prompt, live)?;
        Some(Found { hit, bytes: known.bytes, in_ram: known.in_ram, began })
    }

    /// Call if a snapshot could not be restored, so that it is not offered again.
    pub fn reject(&self, hit: &CacheHit) {
        if let Some(cache) = &self.cache {
            cache.reject(hit);
        }
    }

    /// Counts tokens that were reused without a snapshot.
    pub fn note_reuse(&self, tokens: usize) {
        if let Some(cache) = self.cache.as_ref().filter(|_| tokens > 0) {
            cache.note_reuse(tokens);
        }
    }

    /// Counts a prompt that nothing is reused for. A rejected snapshot is counted already.
    pub fn note_miss(&self) {
        if let Some(cache) = &self.cache {
            cache.note_miss();
        }
    }

    /// How often the cache was emptied. Engines note this with all state they keep, because
    /// state from before the last time is to be forgotten as well.
    pub fn clears(&self) -> u64 {
        self.cache.as_ref().map_or(0, |cache| cache.clears())
    }

    /// Lets `write` save the state of these tokens, if that is worthwhile. `clears` is what
    /// [`Self::clears`] was when the state began.
    pub fn save(
        &self,
        tokens: &[u32],
        clears: u64,
        write: impl FnOnce(&PrefixCache, &CacheScope) -> std::result::Result<CacheKey, String>,
    ) {
        if let Some(cache) = self.cache.as_deref().filter(|_| tokens.len() >= MIN_TOKENS) {
            store(cache, &self.scope, tokens, clears, write);
        }
    }

    /// Too many snapshots wait already. Another one would have to wait until they are stored.
    pub fn is_behind(&self) -> bool {
        self.keeper.as_ref().is_some_and(|keeper| keeper.waiting.load(Ordering::Acquire) >= WAITING)
    }

    /// Like [`Self::save`], but only takes the time to `copy` the state. The rest happens on
    /// another thread, which has finished when the store is dropped.
    pub fn save_soon(&mut self, tokens: &[u32], clears: u64, trimmable: bool, copy: impl FnOnce() -> Option<Vec<u8>>) {
        let Some(cache) = self.cache.as_ref().filter(|_| tokens.len() >= MIN_TOKENS) else { return };
        if cache.clears() != clears || cache.covers(&self.scope, tokens) {
            return;
        }
        if self.keeper.is_none() {
            match Keeper::start(cache.clone(), self.scope.clone()) {
                Ok(keeper) => self.keeper = Some(keeper),
                Err(error) => return tracing::warn!(%error, "a prompt could not be saved for later"),
            }
        }
        let Some(bytes) = copy() else {
            return tracing::warn!("the engine could not write its state, so a prompt is not saved for later");
        };
        if let Some(Keeper { snapshots: Some(snapshots), waiting, .. }) = &self.keeper {
            waiting.fetch_add(1, Ordering::AcqRel);
            // The thread only ends after this sender is gone.
            let _ = snapshots.send(Snapshot { tokens: tokens.to_vec(), clears, trimmable, bytes });
        }
    }
}

/// A snapshot in memory that is about to be restored.
pub(crate) struct Found {
    pub hit: CacheHit,
    pub bytes: u64,
    pub in_ram: bool,
    pub began: Instant,
}

/// Compares how long this computer takes to compute tokens and to bring back their state.
///
/// A Mac restores a long prompt many times faster than it computes it. A fast graphics card is
/// the other way around: it computes 10,000 tokens each second, while their state of more than
/// a gigabyte has to pass through a checksum and the bus. So the speeds are measured on the way.
#[derive(Debug, Clone, Default)]
pub(crate) struct Pace {
    /// Tokens computed in a second. `None` until it is known.
    compute: Option<f64>,
    /// Bytes restored in a second, from memory and from the SSD.
    ram: Option<f64>,
    ssd: Option<f64>,
}

impl Pace {
    /// Usual speeds, for as long as nothing was measured. They include the checksums.
    const RAM: f64 = 1.5e9;
    const SSD: f64 = 0.8e9;
    /// Fewer tokens say little, because every request also has fixed costs.
    const MEASURABLE: usize = 256;
    /// State that takes less time to compute again is not worth a delay for somebody else.
    const CHEAP: f64 = 0.25;
    /// The same in tokens, as long as the speed is not known.
    const CHEAP_TOKENS: usize = 512;

    /// `compute` is a guess for the tokens in a second, if there is one.
    pub fn new(compute: Option<f64>) -> Self {
        Self { compute, ..Self::default() }
    }

    pub fn computed(&mut self, tokens: usize, time: Duration) {
        if tokens >= Self::MEASURABLE && !time.is_zero() {
            self.compute = Some(tokens as f64 / time.as_secs_f64());
        }
    }

    pub fn restored(&mut self, bytes: u64, in_ram: bool, time: Duration) {
        // Small ones are done before the clock can tell.
        if bytes >= 1 << 20 && !time.is_zero() {
            let speed = if in_ram { &mut self.ram } else { &mut self.ssd };
            *speed = Some(bytes as f64 / time.as_secs_f64());
        }
    }

    fn restore_seconds(&self, bytes: u64, in_ram: bool) -> f64 {
        let speed = if in_ram { self.ram.unwrap_or(Self::RAM) } else { self.ssd.unwrap_or(Self::SSD) };
        bytes as f64 / speed
    }

    /// Whether `bytes` of state are back sooner than the `tokens` that they save are computed.
    pub fn restoring_pays(&self, tokens: usize, bytes: u64, in_ram: bool) -> bool {
        self.compute.is_none_or(|speed| tokens as f64 / speed > self.restore_seconds(bytes, in_ram))
    }

    /// Whether state is worth a copy while somebody waits. It takes about as long as the way back.
    pub fn keeping_pays(&self, tokens: usize, bytes: u64) -> bool {
        match self.compute {
            None => tokens >= Self::CHEAP_TOKENS,
            Some(speed) => tokens as f64 / speed >= Self::CHEAP && self.restoring_pays(tokens, 2 * bytes, true),
        }
    }
}

pub(crate) fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The last tokens of a prompt only open the answer, and the next prompt may write them in
/// another way.
const OPENING: usize = 16;

/// Whether a new prompt is the next turn of a sequence, so that it may take over its state.
///
/// The sequence has `have` tokens, of which the first `asked` were its own prompt. The new
/// prompt shares the first `shared` of them. Chat templates drop the reasoning of earlier
/// turns, so an answer often differs from the prompt that follows it. That state is of no use
/// to anyone. But a prompt that departs from the earlier *prompt* is a branch: the same start
/// with another continuation. The sequence may still go on, so a branch must not cut it.
pub(crate) fn is_next_turn(shared: usize, have: usize, asked: usize) -> bool {
    shared > 0 && (shared == have || (shared >= MIN_TOKENS && shared + OPENING >= asked))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_cache::CacheConfig;

    /// What a token of an 8B model takes.
    const TOKEN: u64 = 147_456;

    #[test]
    fn a_mac_restores_and_a_fast_graphics_card_computes_again() {
        let pays = |pace: &Pace, tokens: usize, in_ram| pace.restoring_pays(tokens, tokens as u64 * TOKEN, in_ram);
        // Measured with qwen3:8b on an RTX 4090: 1355 tokens in 122 ms.
        let mut card = Pace::default();
        card.computed(1355, Duration::from_millis(122));
        // And with a model of the same size on a Mac.
        let mut mac = Pace::default();
        mac.computed(1758, Duration::from_millis(1400));
        for tokens in [100, 1355, 4316, 8980] {
            assert!(!pays(&card, tokens, false), "{tokens}");
            assert!(pays(&mac, tokens, false) && pays(&mac, tokens, true), "{tokens}");
        }
        // Nothing is known at first. The state may then come from a much longer prompt.
        assert!(pays(&Pace::default(), 100, false));
        assert!(!mac.restoring_pays(100, 20_000 * TOKEN, false));
    }

    #[test]
    fn measured_speeds_replace_the_usual_ones() {
        let mut pace = Pace::new(Some(8000.0));
        assert!(!pace.restoring_pays(1000, 1000 * TOKEN, false));
        pace.restored(1000 * TOKEN, false, Duration::from_millis(20));
        assert!(pace.restoring_pays(1000, 1000 * TOKEN, false));
        // Too little to learn from.
        pace.computed(255, Duration::from_micros(1));
        pace.restored(1000, false, Duration::from_secs(1));
        assert!(pace.restoring_pays(1000, 1000 * TOKEN, false));
        pace.computed(256, Duration::from_micros(1));
        assert!(!pace.restoring_pays(1000, 1000 * TOKEN, false));
    }

    #[test]
    fn only_expensive_state_delays_a_request() {
        let keeps = |pace: &Pace, tokens: usize| pace.keeping_pays(tokens, tokens as u64 * TOKEN);
        let card = Pace::new(Some(11_000.0));
        assert!(!keeps(&card, 500) && !keeps(&card, 9000));
        let mac = Pace::new(Some(1300.0));
        assert!(!keeps(&mac, 300) && keeps(&mac, 400) && keeps(&mac, 9000));
        assert!(!keeps(&Pace::default(), 511) && keeps(&Pace::default(), 512));
    }

    #[test]
    fn snapshots_are_stored_in_the_background_and_none_is_lost() {
        let dir = tempfile::tempdir().unwrap();
        let config = CacheConfig { dir: dir.path().join("kv"), ram_budget_bytes: 1 << 20, ssd_budget_bytes: 0 };
        let cache = Arc::new(PrefixCache::open(config).unwrap());
        let model = ModelSpec::external("m");
        let mut store = PrefixStore::new(Some(cache.clone()), &model, "ggml", "v");
        let tokens = |first: u32| (first..first + 40).collect::<Vec<u32>>();
        store.save_soon(&tokens(0), 0, true, || Some(vec![1; 100]));
        store.save_soon(&tokens(100), 0, true, || Some(vec![2; 100]));
        store.save_soon(&tokens(200), 0, true, || None);
        store.save_soon(&tokens(300)[..31], 0, true, || panic!("this is too short"));
        store.save_soon(&tokens(400), 7, true, || panic!("the cache was emptied since"));
        drop(store);
        assert_eq!(cache.stats().entry_count, 2);

        let mut store = PrefixStore::new(Some(cache.clone()), &model, "ggml", "v");
        store.save_soon(&tokens(0), 0, true, || panic!("this is stored already"));
        assert!(!store.is_behind());
        let mut prompt = tokens(0);
        prompt.push(9);
        let found = store.find_faster(&prompt, 0, &Pace::default()).unwrap();
        assert_eq!((found.hit.matched_tokens, found.bytes, found.in_ram), (40, 100, true));
        assert!(store.find_faster(&prompt, 40, &Pace::default()).is_none());
        assert!(store.find_faster(&prompt, 0, &Pace::new(Some(1e12))).is_none());
    }

    #[test]
    fn branches_are_told_from_next_turns() {
        // Everything is shared, or only the old answer differs.
        assert!(is_next_turn(10, 10, 5) && is_next_turn(100, 400, 100) && is_next_turn(95, 400, 100));
        // The earlier prompt itself differs, or only a few common tokens match.
        assert!(!is_next_turn(75, 143, 113) && !is_next_turn(5, 40, 12) && !is_next_turn(0, 0, 0));
    }
}
