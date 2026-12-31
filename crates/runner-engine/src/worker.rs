//! Runs a loaded model on a thread of its own.
//!
//! MLX and llama.cpp contexts belong to one thread and compute for a long time without a
//! pause, so they must not run on the async runtime.

use crate::{EngineError, Result};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::Duration;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

/// How long the end of the program waits for threads that still free a model.
const EXIT_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) struct Worker<J> {
    line: Arc<Line<J>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// The way to a thread.
struct Line<J> {
    jobs: Mutex<Option<Sender<J>>>,
    stop: CancellationToken,
}

trait Close: Send + Sync {
    /// Lets the thread end all requests, free the model and return.
    fn close(&self);
}

impl<J: Send> Close for Line<J> {
    fn close(&self) {
        self.stop.cancel();
        // The thread waits for jobs. Dropping the sender wakes it up.
        drop(locked(&self.jobs).take());
    }
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The threads of this process that may hold a model.
static RUNNING: Mutex<Vec<(u64, Weak<dyn Close>)>> = Mutex::new(Vec::new());
static ENDED: Condvar = Condvar::new();

/// Lists a thread in `RUNNING` until it has returned.
struct Running(u64);

impl Running {
    fn new(line: Weak<dyn Close>) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        locked(&RUNNING).push((id, line));
        Self(id)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        locked(&RUNNING).retain(|(id, _)| *id != self.0);
        ENDED.notify_all();
    }
}

/// Frees all models before the engines take down what they share, which happens when the
/// program ends. llama.cpp ends the process with an error if a model is still on the GPU then.
extern "C" fn free_all() {
    let lines: Vec<_> = locked(&RUNNING).iter().filter_map(|(_, line)| line.upgrade()).collect();
    lines.iter().for_each(|line| line.close());
    let _ = ENDED.wait_timeout_while(locked(&RUNNING), EXIT_TIMEOUT, |running| !running.is_empty());
}

/// Such functions run in reverse order, so this must happen after an engine has set itself up.
#[allow(unsafe_code)]
fn free_all_at_exit(engine: &str) {
    // SAFETY: This is the signature in the C standard, and the function can run at any time.
    unsafe extern "C" {
        safe fn atexit(function: extern "C" fn()) -> std::ffi::c_int;
    }
    static KNOWN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut known = locked(&KNOWN);
    if !known.iter().any(|name| name == engine) {
        known.push(engine.to_owned());
        atexit(free_all);
    }
}

/// What the thread gets to work with.
pub(crate) struct Inbox<J> {
    pub jobs: Receiver<J>,
    /// Set when the model is to be unloaded. The thread then ends all requests and returns.
    pub stop: CancellationToken,
}

impl<J: Send + 'static> Worker<J> {
    /// Starts the thread and waits until it reports that the model is loaded.
    pub async fn start<I: Send + 'static>(
        name: &str,
        body: impl FnOnce(Inbox<J>, oneshot::Sender<Result<I>>) + Send + 'static,
    ) -> Result<(Self, I)> {
        let (jobs, inbox) = channel();
        let (ready, loaded) = oneshot::channel();
        let stop = CancellationToken::new();
        let inbox = Inbox { jobs: inbox, stop: stop.clone() };
        let line = Arc::new(Line { jobs: Mutex::new(Some(jobs)), stop });
        let weak: Weak<Line<J>> = Arc::downgrade(&line);
        let running = Running::new(weak);
        let thread = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                let _running = running;
                body(inbox, ready);
            })
            .map_err(|e| EngineError::Runtime(format!("could not start a thread: {e}")))?;
        let worker = Self { line, thread: Mutex::new(Some(thread)) };
        let info = loaded.await.map_err(|_| EngineError::Runtime("the engine failed while loading".into()))??;
        free_all_at_exit(name);
        Ok((worker, info))
    }

    pub fn submit(&self, job: J) -> Result<()> {
        locked(&self.line.jobs).as_ref().ok_or(EngineError::Unloaded)?.send(job).map_err(|_| EngineError::Unloaded)
    }

    /// Ends all requests and waits until the thread has freed the model.
    pub async fn shut_down(&self) {
        self.line.close();
        let thread = locked(&self.thread).take();
        if let Some(thread) = thread {
            let joined = tokio::task::spawn_blocking(move || thread.join()).await;
            if !matches!(joined, Ok(Ok(()))) {
                tracing::error!("an engine thread ended with a panic");
            }
        }
    }
}

impl<J> Drop for Worker<J> {
    fn drop(&mut self) {
        // The thread frees the model on its own. Waiting here could block the async runtime.
        self.line.stop.cancel();
        drop(locked(&self.line.jobs).take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[tokio::test]
    async fn shutting_down_waits_for_the_thread() {
        let freed = Arc::new(AtomicBool::new(false));
        let flag = freed.clone();
        let (worker, info) = Worker::<oneshot::Sender<u32>>::start("test", move |inbox, ready| {
            ready.send(Ok(7)).unwrap();
            while let Ok(job) = inbox.jobs.recv() {
                job.send(1).unwrap();
            }
            assert!(inbox.stop.is_cancelled());
            std::thread::sleep(std::time::Duration::from_millis(50));
            flag.store(true, Ordering::SeqCst);
        })
        .await
        .unwrap();
        assert_eq!(info, 7);
        let (job, answer) = oneshot::channel();
        worker.submit(job).unwrap();
        assert_eq!(answer.await.unwrap(), 1);
        worker.shut_down().await;
        assert!(freed.load(Ordering::SeqCst));
        assert_eq!(worker.submit(oneshot::channel().0), Err(EngineError::Unloaded));
    }

    #[tokio::test]
    async fn a_failed_load_is_reported() {
        let failed = EngineError::Runtime("no".into());
        let error = failed.clone();
        let result = Worker::<()>::start::<()>("test", move |_, ready| drop(ready.send(Err(error)))).await;
        assert_eq!(result.err(), Some(failed));
        let result = Worker::<()>::start::<()>("test", |_, ready| drop(ready)).await;
        assert!(matches!(result.err(), Some(EngineError::Runtime(_))));
    }
}
