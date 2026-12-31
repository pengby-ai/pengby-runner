use super::*;
use std::fs;

const KB: usize = 1024;

fn open(dir: &Path, ram: usize, ssd: usize) -> PrefixCache {
    PrefixCache::open(CacheConfig {
        dir: dir.to_path_buf(),
        ram_budget_bytes: ram as u64,
        ssd_budget_bytes: ssd as u64,
    })
    .unwrap()
}

fn scope() -> CacheScope {
    CacheScope::new("qwen3:0.6b", "ggml", "Q8_0")
}

fn blob(fill: u8, size: usize) -> Vec<u8> {
    vec![fill; size]
}

fn ram_bytes(hit: &CacheHit) -> &[u8] {
    match &hit.location {
        CacheLocation::Ram(bytes) => bytes,
        CacheLocation::Ssd(path) => panic!("expected RAM, found {}", path.display()),
    }
}

fn files(dir: &Path, extension: &str) -> usize {
    fs::read_dir(dir)
        .unwrap()
        .filter(|f| f.as_ref().unwrap().path().extension().is_some_and(|e| e == extension))
        .count()
}

#[test]
fn returns_the_exact_matched_length() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 64 * KB, 64 * KB);
    cache.insert(&scope(), &[1, 2, 3, 4], blob(7, KB), true).unwrap();

    let longer = cache.lookup(&scope(), &[1, 2, 3, 4, 5, 6], 0).unwrap();
    assert_eq!((longer.matched_tokens, longer.entry_tokens), (4, 4));
    assert_eq!(ram_bytes(&longer), blob(7, KB));
    let diverging = cache.lookup(&scope(), &[1, 2, 9], 0).unwrap();
    assert_eq!((diverging.matched_tokens, diverging.entry_tokens), (2, 4));
    assert!(cache.lookup(&scope(), &[9], 0).is_none());

    let stats = cache.stats();
    assert_eq!((stats.hits, stats.misses, stats.total_saved_prompt_tokens, stats.entry_count), (2, 1, 6, 1));
}

#[test]
fn scopes_never_share_snapshots() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 64 * KB, 64 * KB);
    cache.insert(&scope(), &[1, 2], blob(1, KB), true).unwrap();
    for other in [
        CacheScope::new("other", "ggml", "Q8_0"),
        CacheScope::new("qwen3:0.6b", "mlx", "Q8_0"),
        CacheScope::new("qwen3:0.6b", "ggml", "Q4_K_M"),
    ] {
        assert!(cache.lookup(&other, &[1, 2], 0).is_none());
        assert_ne!(CacheKey::new(&other, &[1, 2]), CacheKey::new(&scope(), &[1, 2]));
    }
    assert_ne!(
        CacheKey::new(&CacheScope::new("ab", "c", ""), &[]),
        CacheKey::new(&CacheScope::new("a", "bc", ""), &[])
    );
}

#[test]
fn a_match_no_better_than_live_state_is_ignored_and_not_a_miss() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 64 * KB, 0);
    cache.insert(&scope(), &[1, 2, 3], blob(1, KB), true).unwrap();
    assert!(cache.lookup(&scope(), &[1, 2, 3, 4], 3).is_none());
    cache.note_reuse(3);
    let stats = cache.stats();
    assert_eq!((stats.hits, stats.misses, stats.total_saved_prompt_tokens), (1, 0, 3));
    assert!(cache.lookup(&scope(), &[1, 2, 3, 4], 2).is_some());
}

#[test]
fn cold_entries_move_to_the_ssd_and_come_back() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 2 * KB, 64 * KB);
    cache.insert(&scope(), &[1], blob(1, KB), true).unwrap();
    cache.insert(&scope(), &[2], blob(2, KB), true).unwrap();
    cache.lookup(&scope(), &[1], 0).unwrap();
    cache.insert(&scope(), &[3], blob(3, KB), true).unwrap();

    // Entry 2 was the least recently used.
    let stats = cache.stats();
    assert_eq!((stats.ram_used_bytes, stats.ssd_used_bytes, stats.entry_count), (2048, 1024, 3));
    assert_eq!(files(dir.path(), "pkv"), 1);
    let back = cache.lookup(&scope(), &[2], 0).unwrap();
    assert_eq!(ram_bytes(&back), blob(2, KB));
    assert!(cache.stats().ram_used_bytes <= 2048);
    assert_eq!(cache.stats().entry_count, 3);
}

#[test]
fn ssd_quota_deletes_the_least_recently_used() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 0, 2 * KB);
    for id in 1..=3u32 {
        cache.insert(&scope(), &[id], blob(id as u8, KB), true).unwrap();
    }
    let stats = cache.stats();
    assert_eq!((stats.ssd_used_bytes, stats.entry_count), (2048, 2));
    assert_eq!((files(dir.path(), "pkv"), files(dir.path(), "json")), (2, 2));
    assert!(cache.lookup(&scope(), &[1], 0).is_none());
    let hit = cache.lookup(&scope(), &[3], 0).unwrap();
    let CacheLocation::Ssd(path) = hit.location else { panic!("nothing fits in RAM here") };
    assert_eq!(fs::read(path).unwrap(), blob(3, KB));
    assert!(matches!(cache.insert(&scope(), &[9], blob(9, 3 * KB), true), Err(CacheError::TooLarge { size: 3072 })));
}

#[test]
fn smaller_budgets_apply_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 8 * KB, 0);
    for n in 0..4 {
        cache.insert(&scope(), &[n, 1, 2], blob(n as u8, KB), true).unwrap();
    }
    cache.set_budgets(2 * KB as u64, 1 << 20);
    let stats = cache.stats();
    assert_eq!((stats.ram_used_bytes, stats.ssd_used_bytes), (2 * KB as u64, 2 * KB as u64));
    assert_eq!((stats.ram_budget_bytes, stats.ssd_budget_bytes, stats.entry_count), (2 * KB as u64, 1 << 20, 4));
    cache.set_budgets(2 * KB as u64, KB as u64);
    assert_eq!((cache.stats().ssd_used_bytes, files(dir.path(), "pkv")), (KB as u64, 1));
    assert!(cache.lookup(&scope(), &[3, 1, 2], 0).is_some());
}

#[test]
fn snapshots_survive_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    {
        let cache = open(dir.path(), 64 * KB, 64 * KB);
        cache.insert(&scope(), &[1, 2, 3], blob(5, KB), true).unwrap();
        assert_eq!(files(dir.path(), "pkv"), 0);
    }
    let cache = open(dir.path(), 64 * KB, 64 * KB);
    assert_eq!(cache.stats().ssd_used_bytes, 1024);
    let hit = cache.lookup(&scope(), &[1, 2, 3, 4], 0).unwrap();
    assert_eq!((hit.matched_tokens, ram_bytes(&hit)), (3, blob(5, KB).as_slice()));
}

#[test]
fn corrupt_files_are_dropped_and_count_as_a_miss() {
    for ram in [0, 64 * KB] {
        let dir = tempfile::tempdir().unwrap();
        let key = open(dir.path(), 0, 64 * KB).insert(&scope(), &[1, 2], blob(5, KB), true).unwrap();
        let path = dir.path().join(format!("{key}.pkv"));
        let mut bytes = fs::read(&path).unwrap();
        bytes[100] ^= 1;
        fs::write(&path, bytes).unwrap();

        let cache = open(dir.path(), ram, 64 * KB);
        assert_eq!(cache.stats().entry_count, 1);
        assert!(cache.lookup(&scope(), &[1, 2], 0).is_none());
        let stats = cache.stats();
        assert_eq!((stats.hits, stats.misses, stats.entry_count, stats.ssd_used_bytes), (0, 1, 0, 0));
        assert!(!path.exists());
    }
}

#[test]
fn leftovers_of_a_crash_are_removed_but_foreign_files_stay() {
    let dir = tempfile::tempdir().unwrap();
    let orphan = dir.path().join(format!("{}.pkv", "ab".repeat(32)));
    for path in [&orphan, &dir.path().join("staged-1-0.pkv"), &dir.path().join("notes.txt")] {
        fs::write(path, "x").unwrap();
    }
    let cache = open(dir.path(), KB, KB);
    assert_eq!(cache.stats().entry_count, 0);
    assert!(!orphan.exists() && !dir.path().join("staged-1-0.pkv").exists());
    assert!(dir.path().join("notes.txt").exists());
}

#[test]
fn a_longer_snapshot_replaces_the_shorter_ones_it_covers() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 64 * KB, 64 * KB);
    cache.insert(&scope(), &[1, 2], blob(1, KB), true).unwrap();
    cache.insert(&scope(), &[1, 5], blob(2, KB), true).unwrap();
    assert!(!cache.covers(&scope(), &[1, 2, 3]));
    cache.insert(&scope(), &[1, 2, 3], blob(3, KB), true).unwrap();
    assert_eq!((cache.stats().entry_count, cache.stats().ram_used_bytes), (2, 2048));
    assert!(cache.covers(&scope(), &[1, 2]) && cache.covers(&scope(), &[1, 2, 3]));

    // State that cannot be trimmed cannot stand in for a shorter prefix.
    cache.insert(&scope(), &[7], blob(1, KB), false).unwrap();
    cache.insert(&scope(), &[7, 8], blob(1, KB), false).unwrap();
    assert_eq!(cache.stats().entry_count, 4);
}

#[test]
fn engine_written_files_are_adopted_or_cleaned_up() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 0, 4 * KB);
    let staged = cache.staging_path("safetensors");
    fs::write(&staged, blob(8, KB)).unwrap();
    let key = cache.insert_file(&scope(), &[4, 5], &staged, true).unwrap();
    assert!(!staged.exists() && dir.path().join(format!("{key}.pkv")).exists());
    assert_eq!(cache.lookup(&scope(), &[4, 5, 6], 0).unwrap().matched_tokens, 2);

    let huge = cache.staging_path("safetensors");
    fs::write(&huge, blob(8, 5 * KB)).unwrap();
    assert!(cache.insert_file(&scope(), &[6], &huge, true).is_err());
    assert!(!huge.exists());
}

#[test]
fn replacing_a_snapshot_keeps_the_new_file() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 0, 64 * KB);
    cache.insert(&scope(), &[1, 2], blob(1, KB), true).unwrap();
    cache.insert(&scope(), &[1, 2], blob(2, 2 * KB), true).unwrap();
    assert_eq!((cache.stats().entry_count, cache.stats().ssd_used_bytes), (1, 2048));
    let CacheLocation::Ssd(path) = cache.lookup(&scope(), &[1, 2], 0).unwrap().location else { panic!() };
    assert_eq!(fs::read(path).unwrap(), blob(2, 2 * KB));
}

#[test]
fn rejected_hits_become_misses() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 64 * KB, 64 * KB);
    cache.insert(&scope(), &[1, 2], blob(1, KB), true).unwrap();
    let hit = cache.lookup(&scope(), &[1, 2], 0).unwrap();
    cache.reject(&hit);
    let stats = cache.stats();
    assert_eq!((stats.hits, stats.misses, stats.total_saved_prompt_tokens, stats.entry_count), (0, 1, 0, 0));
}

#[test]
fn clear_empties_both_tiers() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), KB, 64 * KB);
    cache.insert(&scope(), &[1], blob(1, KB), true).unwrap();
    cache.insert(&scope(), &[2], blob(1, KB), true).unwrap();
    cache.clear();
    let stats = cache.stats();
    assert_eq!((stats.entry_count, stats.ram_used_bytes, stats.ssd_used_bytes, stats.hits), (0, 0, 0, 0));
    assert_eq!(files(dir.path(), "pkv") + files(dir.path(), "json"), 0);
    assert!(cache.lookup(&scope(), &[1], 0).is_none());
    assert_eq!(cache.clears(), 1);
}

#[cfg(unix)]
#[test]
fn files_are_private_to_their_owner() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("cache/kv");
    let cache = open(&home, 0, 64 * KB);
    let staged = cache.staging_path("bin");
    fs::write(&staged, "x").unwrap();
    cache.insert_file(&scope(), &[1], &staged, true).unwrap();
    assert_eq!(fs::metadata(&home).unwrap().permissions().mode() & 0o777, 0o700);
    for file in fs::read_dir(&home).unwrap() {
        assert_eq!(file.unwrap().metadata().unwrap().permissions().mode() & 0o777, 0o600);
    }
}

#[test]
fn many_threads_keep_the_books_balanced() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), 8 * KB, 16 * KB);
    std::thread::scope(|threads| {
        for worker in 0..8u32 {
            let cache = &cache;
            threads.spawn(move || {
                for step in 0..60u32 {
                    let tokens = [worker % 3, step % 7, step % 5];
                    cache.insert(&scope(), &tokens, blob(step as u8, KB), true).unwrap();
                    if let Some(hit) = cache.lookup(&scope(), &tokens, 0) {
                        assert_eq!(ram_bytes(&hit).len(), KB);
                    }
                }
            });
        }
    });
    let stats = cache.stats();
    assert!(stats.ram_used_bytes <= 8 * KB as u64 && stats.ssd_used_bytes <= 16 * KB as u64, "{stats:?}");
    let state = cache.lock();
    let ram: u64 = state.entries.values().filter(|e| e.ram.is_some()).map(|e| e.size).sum();
    let ssd: u64 = state.entries.values().filter(|e| e.on_disk).map(|e| e.size).sum();
    assert_eq!((ram, ssd), (state.ram_used, state.ssd_used));
    drop(state);
    assert_eq!(files(dir.path(), "pkv") as u64 * KB as u64, ssd);
}

#[test]
fn a_peek_tells_where_a_snapshot_is_and_leaves_it_there() {
    let dir = tempfile::tempdir().unwrap();
    let cache = open(dir.path(), KB, 64 * KB);
    cache.insert(&scope(), &[1, 2, 3], blob(1, KB), true).unwrap();
    // The second one needs the memory, so the first one moves.
    cache.insert(&scope(), &[7, 8], blob(2, KB), true).unwrap();
    let peek = |tokens: &[u32]| cache.peek(&scope(), tokens);
    assert_eq!(peek(&[1, 2, 9]), Some(CachePeek { matched_tokens: 2, bytes: KB as u64, in_ram: false }));
    assert_eq!(peek(&[1, 2, 3]), Some(CachePeek { matched_tokens: 3, bytes: KB as u64, in_ram: false }));
    assert_eq!(peek(&[7, 8]), Some(CachePeek { matched_tokens: 2, bytes: KB as u64, in_ram: true }));
    assert_eq!(peek(&[5]), None);
    assert_eq!((cache.stats().hits, cache.stats().misses), (0, 0));
}
