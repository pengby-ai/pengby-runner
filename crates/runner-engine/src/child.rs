//! Keeps the last output of a child process, to explain why it ended.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::task::JoinHandle;

const KEEP_LINES: usize = 12;

/// Processes that the child left behind can keep its pipes open.
const DRAIN: Duration = Duration::from_secs(1);

#[derive(Clone, Default)]
pub(crate) struct Tail {
    lines: Arc<Mutex<VecDeque<String>>>,
    readers: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl Tail {
    /// Reads a pipe until it closes. A pipe that nobody reads would block the process.
    pub fn follow(&self, pipe: Option<impl AsyncRead + Unpin + Send + 'static>) {
        let Some(pipe) = pipe else { return };
        let kept = self.lines.clone();
        let reader = tokio::spawn(async move {
            let mut lines = BufReader::new(pipe).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::debug!(target: "engine_child", "{line}");
                let mut kept = kept.lock().unwrap_or_else(PoisonError::into_inner);
                if kept.len() == KEEP_LINES {
                    kept.pop_front();
                }
                kept.push_back(line.chars().take(300).collect());
            }
        });
        self.readers.lock().unwrap_or_else(PoisonError::into_inner).push(reader);
    }

    /// Waits until the output of a process that has ended is read. Its end can be known earlier.
    pub async fn drained(&self) {
        let readers = std::mem::take(&mut *self.readers.lock().unwrap_or_else(PoisonError::into_inner));
        let _ = tokio::time::timeout(DRAIN, futures_util::future::join_all(readers)).await;
    }

    /// The last lines after a colon, or nothing.
    pub fn as_reason(&self) -> String {
        let lines = self.lines.lock().unwrap_or_else(PoisonError::into_inner);
        if lines.is_empty() {
            return String::new();
        }
        format!(": {}", lines.iter().cloned().collect::<Vec<_>>().join(" | "))
    }
}
