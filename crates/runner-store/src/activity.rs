//! A local ledger of finished requests: how many, how fast, and how they ended.
//!
//! The table has no column for prompts or replies, so neither can be stored by mistake.

use crate::{Result, StoreError};
use runner_protocol::manage::{
    ActivityBucket, ActivityRecord, ActivitySummary, EngineKind, ModelActivity, RequestStatus,
};
use rusqlite::{Connection, Row, params};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS activity (
    id INTEGER PRIMARY KEY,
    timestamp_ms INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    engine TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL,
    ttft_ms REAL,
    total_ms REAL NOT NULL,
    decode_tps REAL,
    status TEXT NOT NULL,
    peer_node TEXT
) STRICT;
CREATE INDEX IF NOT EXISTS activity_by_time ON activity (timestamp_ms);
";

pub struct ActivityLedger {
    db: Mutex<Connection>,
}

impl ActivityLedger {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(StoreError::io(parent))?;
        }
        let db = Connection::open(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).map_err(StoreError::io(path))?;
        }
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.pragma_update(None, "synchronous", "NORMAL")?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        Self::with(db)
    }

    pub fn in_memory() -> Result<Self> {
        Self::with(Connection::open_in_memory()?)
    }

    fn with(db: Connection) -> Result<Self> {
        db.execute_batch(SCHEMA)?;
        Ok(Self { db: Mutex::new(db) })
    }

    fn db(&self) -> MutexGuard<'_, Connection> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn record(&self, entry: &ActivityRecord) -> Result<()> {
        self.db()
            .prepare_cached(
                "INSERT INTO activity (timestamp_ms, model_id, engine, prompt_tokens, completion_tokens, cached_tokens,
             ttft_ms, total_ms, decode_tps, status, peer_node) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
            )?
            .execute(params![
                entry.timestamp_ms,
                entry.model_id,
                entry.engine.as_str(),
                entry.prompt_tokens as i64,
                entry.completion_tokens as i64,
                entry.cached_tokens as i64,
                entry.ttft_ms,
                entry.total_ms,
                entry.decode_tps,
                entry.status.as_str(),
                entry.peer_node,
            ])?;
        Ok(())
    }

    /// Totals since `since_ms`, with the newest `recent` requests listed in full.
    pub fn summary(&self, since_ms: i64, recent: u32) -> Result<ActivitySummary> {
        let db = self.db();
        let mut summary = db.query_row(
            "SELECT COUNT(*), COALESCE(SUM(status = 'error'), 0), COALESCE(SUM(status = 'cancelled'), 0),
                    COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0),
                    COALESCE(SUM(cached_tokens), 0), AVG(ttft_ms), AVG(decode_tps)
             FROM activity WHERE timestamp_ms >= ?1",
            [since_ms],
            |row| {
                Ok(ActivitySummary {
                    requests: count(row, 0)?,
                    errors: count(row, 1)?,
                    cancelled: count(row, 2)?,
                    prompt_tokens: count(row, 3)?,
                    completion_tokens: count(row, 4)?,
                    cached_tokens: count(row, 5)?,
                    mean_ttft_ms: row.get(6)?,
                    mean_decode_tps: row.get(7)?,
                    ..Default::default()
                })
            },
        )?;
        summary.by_model = db
            .prepare_cached(
                "SELECT model_id, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cached_tokens),
                        SUM(status = 'error'), AVG(ttft_ms), AVG(decode_tps)
                 FROM activity WHERE timestamp_ms >= ?1 GROUP BY model_id ORDER BY COUNT(*) DESC, model_id",
            )?
            .query_map([since_ms], |row| {
                Ok(ModelActivity {
                    model_id: row.get(0)?,
                    requests: count(row, 1)?,
                    prompt_tokens: count(row, 2)?,
                    completion_tokens: count(row, 3)?,
                    cached_tokens: count(row, 4)?,
                    errors: count(row, 5)?,
                    mean_ttft_ms: row.get(6)?,
                    mean_decode_tps: row.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        summary.recent = db
            .prepare_cached(
                "SELECT timestamp_ms, model_id, engine, prompt_tokens, completion_tokens, cached_tokens, ttft_ms,
                        total_ms, decode_tps, status, peer_node
                 FROM activity WHERE timestamp_ms >= ?1 ORDER BY timestamp_ms DESC, id DESC LIMIT ?2",
            )?
            .query_map(params![since_ms, recent], read_record)?
            .collect::<rusqlite::Result<_>>()?;
        Ok(summary)
    }

    /// The time from `since_ms` to `until_ms` in equal parts, also those without a request.
    pub fn timeline(&self, since_ms: i64, until_ms: i64, parts: u32) -> Result<Vec<ActivityBucket>> {
        let width = ((until_ms - since_ms) / i64::from(parts.max(1))).max(1);
        let mut buckets: Vec<ActivityBucket> = (0..i64::from(parts.max(1)))
            .map(|n| ActivityBucket { start_ms: since_ms + n * width, ..Default::default() })
            .collect();
        let db = self.db();
        let mut found = db.prepare_cached(
            "SELECT (timestamp_ms - ?1) / ?3 AS part, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens),
                    AVG(decode_tps)
             FROM activity WHERE timestamp_ms >= ?1 AND timestamp_ms <= ?2 GROUP BY part",
        )?;
        let mut rows = found.query(params![since_ms, until_ms, width])?;
        while let Some(row) = rows.next()? {
            // The remainder of the division belongs to the last part.
            let part = usize::try_from(row.get::<_, i64>(0)?).unwrap_or(0).min(buckets.len() - 1);
            let bucket = &mut buckets[part];
            bucket.requests += count(row, 1)?;
            bucket.prompt_tokens += count(row, 2)?;
            bucket.completion_tokens += count(row, 3)?;
            bucket.mean_decode_tps = row.get::<_, Option<f64>>(4)?.or(bucket.mean_decode_tps);
        }
        Ok(buckets)
    }

    /// How fast this computer has written with each model since `since_ms`, in tokens per
    /// second. Answers of other computers do not count.
    pub fn local_speeds(&self, since_ms: i64) -> Result<Vec<(String, f64)>> {
        let db = self.db();
        let mut found = db.prepare_cached(
            "SELECT model_id, AVG(decode_tps) FROM activity
             WHERE timestamp_ms >= ?1 AND peer_node IS NULL AND status = 'ok' AND decode_tps > 0 GROUP BY model_id",
        )?;
        let speeds = found.query_map([since_ms], |row| Ok((row.get(0)?, row.get(1)?)))?;
        Ok(speeds.collect::<rusqlite::Result<_>>()?)
    }

    /// Deletes every record and returns how many there were.
    pub fn clear(&self) -> Result<usize> {
        Ok(self.db().execute("DELETE FROM activity", [])?)
    }

    pub fn delete_before(&self, timestamp_ms: i64) -> Result<usize> {
        Ok(self.db().execute("DELETE FROM activity WHERE timestamp_ms < ?1", [timestamp_ms])?)
    }
}

fn count(row: &Row<'_>, index: usize) -> rusqlite::Result<u64> {
    Ok(row.get::<_, i64>(index)?.max(0) as u64)
}

fn read_record(row: &Row<'_>) -> rusqlite::Result<ActivityRecord> {
    let engine: String = row.get(2)?;
    let status: String = row.get(9)?;
    Ok(ActivityRecord {
        timestamp_ms: row.get(0)?,
        model_id: row.get(1)?,
        engine: match engine.as_str() {
            "mlx" => EngineKind::Mlx,
            "rack" => EngineKind::Rack,
            _ => EngineKind::Ggml,
        },
        prompt_tokens: count(row, 3)?,
        completion_tokens: count(row, 4)?,
        cached_tokens: count(row, 5)?,
        ttft_ms: row.get(6)?,
        total_ms: row.get(7)?,
        decode_tps: row.get(8)?,
        status: match status.as_str() {
            "ok" => RequestStatus::Ok,
            "cancelled" => RequestStatus::Cancelled,
            _ => RequestStatus::Error,
        },
        peer_node: row.get(10)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(at: i64, model: &str, status: RequestStatus) -> ActivityRecord {
        ActivityRecord {
            timestamp_ms: at,
            model_id: model.into(),
            engine: EngineKind::Mlx,
            prompt_tokens: 10,
            completion_tokens: 5,
            cached_tokens: 4,
            ttft_ms: (status == RequestStatus::Ok).then_some(20.0),
            total_ms: 100.0,
            decode_tps: (status == RequestStatus::Ok).then_some(50.0),
            status,
            peer_node: None,
        }
    }

    #[test]
    fn totals_and_recent_rows_match_what_was_recorded() {
        let ledger = ActivityLedger::in_memory().unwrap();
        for item in [
            entry(1, "a", RequestStatus::Ok),
            entry(2, "a", RequestStatus::Cancelled),
            entry(3, "b", RequestStatus::Error),
        ] {
            ledger.record(&item).unwrap();
        }
        let all = ledger.summary(0, 2).unwrap();
        assert_eq!((all.requests, all.errors, all.cancelled), (3, 1, 1));
        assert_eq!((all.prompt_tokens, all.completion_tokens, all.cached_tokens), (30, 15, 12));
        assert_eq!((all.mean_ttft_ms, all.mean_decode_tps), (Some(20.0), Some(50.0)));
        assert_eq!(
            all.by_model.iter().map(|m| (m.model_id.as_str(), m.requests)).collect::<Vec<_>>(),
            [("a", 2), ("b", 1)]
        );
        assert_eq!(all.recent, [entry(3, "b", RequestStatus::Error), entry(2, "a", RequestStatus::Cancelled)]);
        assert_eq!(ledger.summary(3, 10).unwrap().requests, 1);
    }

    #[test]
    fn the_timeline_has_a_part_for_every_moment() {
        let ledger = ActivityLedger::in_memory().unwrap();
        for at in [99, 100, 149, 150, 299, 300] {
            ledger.record(&entry(at, "a", RequestStatus::Ok)).unwrap();
        }
        let parts = ledger.timeline(100, 300, 4).unwrap();
        assert_eq!(parts.iter().map(|part| part.start_ms).collect::<Vec<_>>(), [100, 150, 200, 250]);
        assert_eq!(parts.iter().map(|part| part.requests).collect::<Vec<_>>(), [2, 1, 0, 2]);
        assert_eq!(
            (parts[0].completion_tokens, parts[0].mean_decode_tps, parts[2].mean_decode_tps),
            (10, Some(50.0), None)
        );
        let far = ActivityRecord {
            peer_node: Some("x".into()),
            decode_tps: Some(500.0),
            ..entry(300, "a", RequestStatus::Ok)
        };
        ledger.record(&far).unwrap();
        assert_eq!(ledger.local_speeds(0).unwrap(), [("a".to_owned(), 50.0)]);
        let model = &ledger.summary(0, 0).unwrap().by_model[0];
        assert_eq!((model.errors, model.mean_ttft_ms, model.mean_decode_tps), (0, Some(20.0), Some(800.0 / 7.0)));
    }

    #[test]
    fn an_empty_ledger_has_no_averages() {
        let ledger = ActivityLedger::in_memory().unwrap();
        assert_eq!(ledger.summary(0, 10).unwrap(), ActivitySummary::default());
    }

    #[test]
    fn records_persist_until_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state/activity.db");
        ActivityLedger::open(&path).unwrap().record(&entry(1, "a", RequestStatus::Ok)).unwrap();
        let ledger = ActivityLedger::open(&path).unwrap();
        ledger.record(&entry(9, "a", RequestStatus::Ok)).unwrap();
        assert_eq!(ledger.delete_before(5).unwrap(), 1);
        assert_eq!(ledger.clear().unwrap(), 1);
        assert_eq!(ledger.summary(0, 1).unwrap().requests, 0);
    }

    #[test]
    fn the_table_has_no_column_for_text_content() {
        let ledger = ActivityLedger::in_memory().unwrap();
        let db = ledger.db();
        let columns: Vec<String> = db
            .prepare("SELECT name FROM pragma_table_info('activity') WHERE type = 'TEXT'")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(columns, ["model_id", "engine", "status", "peer_node"]);
    }
}
