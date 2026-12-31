//! Runs small system tools with a deadline, so a hung driver cannot hang the runner.

use std::ffi::OsStr;
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const DEADLINE: Duration = Duration::from_secs(5);

/// The tool's standard output, or `None` if it is missing, fails or takes too long.
pub(crate) fn output_of(program: impl AsRef<OsStr>, args: &[&str]) -> Option<String> {
    let mut command = Command::new(program);
    command.args(args).env("LC_ALL", "C").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = crate::hide_window(&mut command).spawn().ok()?;
    let mut pipe = child.stdout.take()?;
    // Drain on another thread: a full pipe would otherwise block the child forever.
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        pipe.read_to_end(&mut bytes).ok().map(|_| bytes)
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < DEADLINE => std::thread::sleep(Duration::from_millis(3)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    if !status.success() {
        return None;
    }
    let bytes = reader.join().ok()??;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn returns_output_only_on_success() {
        assert_eq!(output_of("/bin/echo", &["ready"]).as_deref(), Some("ready\n"));
        assert_eq!(output_of("/bin/sh", &["-c", "echo partial; exit 3"]), None);
        assert_eq!(output_of("/no/such/tool", &[]), None);
    }

    #[test]
    fn survives_output_larger_than_a_pipe_buffer() {
        let text = output_of("/bin/sh", &["-c", "head -c 300000 /dev/zero | tr '\\0' x"]).unwrap();
        assert_eq!(text.len(), 300_000);
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn returns_output_only_on_success() {
        assert_eq!(output_of("cmd", &["/C", "echo ready"]).as_deref(), Some("ready\r\n"));
        assert_eq!(output_of("cmd", &["/C", "echo partial& exit 3"]), None);
        assert_eq!(output_of("no-such-tool-anywhere", &[]), None);
    }
}
