//! Starts a worker program for one model, and makes sure that it ends.

use super::upstream::Upstream;
use super::{LaunchConfig, WorkerKind};
use crate::child::Tail;
use crate::{EngineError, ModelSpec, Result};
use std::ffi::OsString;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};
use uuid::Uuid;

/// How long a worker may take to end on its own.
const GRACE: Duration = Duration::from_secs(10);

/// How long the end of a process may stay unknown after its connections have closed.
const SETTLE: Duration = Duration::from_secs(1);

pub(super) struct WorkerProcess {
    child: tokio::sync::Mutex<Child>,
    group: Option<u32>,
    output: Tail,
}

impl WorkerProcess {
    /// Starts the program and waits until it answers.
    pub async fn start(kind: WorkerKind, config: &LaunchConfig, model: &ModelSpec) -> Result<(Self, Upstream)> {
        let failed = |reason: String| EngineError::Load { model: model.id.clone(), reason };
        // The port is free now. If another program takes it first, the worker fails to start.
        let port = std::net::TcpListener::bind("127.0.0.1:0").and_then(|listener| listener.local_addr());
        let port = port.map_err(|e| failed(format!("there is no free port: {e}")))?.port();
        let key = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let mut command = Command::new(&config.program);
        command.args(arguments(kind, config, model, port));
        match kind {
            WorkerKind::Vllm => command.env("VLLM_API_KEY", &key),
            WorkerKind::Sglang => command.args(["--api-key", &key]),
        };
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        // Workers start a process for each GPU. In a group of their own, all of them can be
        // ended together.
        #[cfg(unix)]
        command.process_group(0);
        runner_hardware::hide_window(command.as_std_mut());
        let mut child =
            command.spawn().map_err(|e| failed(format!("could not start {}: {e}", config.program.display())))?;
        let output = Tail::default();
        output.follow(child.stdout.take());
        output.follow(child.stderr.take());
        let process = Self { group: child.id(), child: tokio::sync::Mutex::new(child), output };
        let upstream = Upstream::new(&format!("http://127.0.0.1:{port}"), Some(key))?;
        let began = Instant::now();
        loop {
            if upstream.models().await.is_ok() {
                return Ok((process, upstream));
            }
            if let Some(status) = process.ended().await {
                process.output.drained().await;
                return Err(failed(format!("{kind} ended with {status}{}", process.output.as_reason())));
            }
            if began.elapsed() > config.start_timeout {
                process.stop().await;
                let seconds = config.start_timeout.as_secs();
                return Err(failed(format!(
                    "{kind} was not ready after {seconds} seconds{}",
                    process.output.as_reason()
                )));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    /// How the program ended, if it did.
    pub async fn ended(&self) -> Option<String> {
        self.child.lock().await.try_wait().ok().flatten().map(|status| status.to_string())
    }

    /// Like [`Self::ended`], but for a connection that broke this moment. The system closes the
    /// connections of a process a little before it reports its end.
    pub async fn ended_just_now(&self) -> Option<String> {
        let mut child = self.child.lock().await;
        let status = tokio::time::timeout(SETTLE, child.wait()).await.ok()?;
        status.ok().map(|status| status.to_string())
    }

    /// Asks the worker to end, and ends it if it does not.
    pub async fn stop(&self) {
        let mut child = self.child.lock().await;
        self.signal(false);
        if tokio::time::timeout(GRACE, child.wait()).await.is_err() {
            tracing::warn!("a rack worker did not end when asked to");
            let _ = child.kill().await;
        }
        // Whatever it started and left behind. On Windows the first signal has ended all of it, and
        // the number may already belong to another process.
        #[cfg(unix)]
        self.signal(true);
    }

    #[cfg(unix)]
    fn signal(&self, kill: bool) {
        use rustix::process::{Pid, Signal, kill_process_group};
        let signal = if kill { Signal::KILL } else { Signal::TERM };
        if let Some(group) = self.group.and_then(|id| Pid::from_raw(id as i32)) {
            // It fails if the group has ended already, which is fine.
            let _ = kill_process_group(group, signal);
        }
    }

    /// Windows has no polite way to end a program without a window. `taskkill` also ends what the
    /// program has started, as long as the program itself still runs.
    #[cfg(windows)]
    fn signal(&self, _: bool) {
        let Some(id) = self.group else { return };
        let mut command = std::process::Command::new("taskkill");
        command.args(["/PID", &id.to_string(), "/T", "/F"]);
        command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        // It fails if the program has ended already, which is fine.
        let _ = runner_hardware::hide_window(&mut command).status();
    }

    #[cfg(not(any(unix, windows)))]
    fn signal(&self, _: bool) {}
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        // `stop` was not called, so nobody waits. The child itself is killed on drop as well.
        if self.child.get_mut().try_wait().ok().flatten().is_none() {
            self.signal(true);
        }
    }
}

/// The command line. It never allows a model to bring its own program code.
fn arguments(kind: WorkerKind, config: &LaunchConfig, model: &ModelSpec, port: u16) -> Vec<OsString> {
    let mut args: Vec<OsString> = Vec::new();
    let mut add = |items: &[&str]| args.extend(items.iter().map(OsString::from));
    let (port, gpus) = (port.to_string(), config.gpus.max(1).to_string());
    match kind {
        WorkerKind::Vllm => add(&["serve"]),
        WorkerKind::Sglang => add(&["-m", "sglang.launch_server", "--model-path"]),
    }
    args.push(model.path.clone().into());
    let mut add = |items: &[&str]| args.extend(items.iter().map(OsString::from));
    add(&["--host", "127.0.0.1", "--port", &port, "--served-model-name", &model.id]);
    match kind {
        WorkerKind::Vllm => {
            add(&["--tensor-parallel-size", &gpus, "--enable-prompt-tokens-details"]);
            // Without a parser, vLLM refuses requests that have tools.
            if let Some(parser) = vllm_tool_parser(&model.architecture) {
                add(&["--enable-auto-tool-choice", "--tool-call-parser", parser]);
            }
        }
        WorkerKind::Sglang => add(&["--tp-size", &gpus]),
    }
    args.extend(config.args.iter().filter(|arg| !arg.starts_with("--trust-remote-code")).map(OsString::from));
    args
}

fn vllm_tool_parser(architecture: &str) -> Option<&'static str> {
    match architecture {
        "qwen2" | "qwen3" | "qwen3_moe" => Some("hermes"),
        "llama" => Some("llama3_json"),
        "mistral" | "ministral" => Some("mistral"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_listen_on_this_computer_only_and_run_no_foreign_code() {
        let mut config = LaunchConfig::new("vllm");
        config.args = vec!["--trust-remote-code".into(), "--dtype".into(), "auto".into()];
        config.gpus = 4;
        let model = ModelSpec { architecture: "qwen3".into(), path: "/m".into(), ..ModelSpec::external("a:b") };
        let line = |kind| {
            let args = arguments(kind, &config, &model, 7000);
            args.iter().map(|arg| arg.to_str().unwrap()).collect::<Vec<_>>().join(" ")
        };
        let vllm = line(WorkerKind::Vllm);
        assert!(vllm.starts_with("serve /m --host 127.0.0.1 --port 7000 --served-model-name a:b"), "{vllm}");
        assert!(vllm.contains("--tensor-parallel-size 4") && vllm.contains("--tool-call-parser hermes"), "{vllm}");
        let sglang = line(WorkerKind::Sglang);
        assert!(sglang.starts_with("-m sglang.launch_server --model-path /m --host 127.0.0.1"), "{sglang}");
        for line in [vllm, sglang] {
            assert!(line.ends_with("--dtype auto") && !line.contains("trust"), "{line}");
        }
    }
}
