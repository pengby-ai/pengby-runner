//! Speaks to the runner: the one in the background, or the one that `PENGBY_RUNNER_URL` names.

use crate::Result;
use crate::show::{self, DIM};
use reqwest::{Method, Response};
use runner_server::{RunningServer, load_token};
use serde::Serialize;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

/// How long a runner that was started by another command stays without work.
const IDLE_EXIT: &str = "15m";
const START_TIMEOUT: Duration = Duration::from_secs(60);

pub struct Client {
    http: reqwest::Client,
    base: String,
    token: String,
}

/// What the runner had against a request.
#[derive(Debug)]
pub struct Refusal {
    pub message: String,
    pub code: Option<String>,
}

impl Refusal {
    /// The code in `error`, if it is a refusal that has one.
    pub fn code_of<'a>(error: &'a (dyn std::error::Error + Send + Sync + 'static)) -> Option<&'a str> {
        error.downcast_ref::<Self>()?.code.as_deref()
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Refusal {}

/// A model name as a part of a path.
pub fn escape(name: &str) -> String {
    let mut out = String::new();
    for byte in name.bytes() {
        if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|value| value.trim().to_owned()).filter(|value| !value.is_empty())
}

impl Client {
    fn new(base: &str, token: String) -> Result<Self> {
        // The token must not go through a proxy.
        let http = reqwest::Client::builder().no_proxy().connect_timeout(Duration::from_secs(5)).build()?;
        Ok(Self { http, base: base.trim_end_matches('/').to_owned(), token })
    }

    /// The runner, if it works already.
    pub async fn find(home: &Path) -> Result<Option<Self>> {
        if let Some(url) = setting("PENGBY_RUNNER_URL") {
            return Self::new(&url, setting("PENGBY_RUNNER_TOKEN").unwrap_or_default()).map(Some);
        }
        let Some(running) = RunningServer::find(home) else { return Ok(None) };
        let client = Self::new(&running.url, load_token(&home.join("token"))?)?;
        let healthy = client.http.get(format!("{}/healthz", client.base)).timeout(Duration::from_secs(2)).send().await;
        Ok(healthy.is_ok_and(|answer| answer.status().is_success()).then_some(client))
    }

    /// The runner. It is started in the background if necessary, and later ends by itself.
    pub async fn connect(home: &Path) -> Result<Self> {
        if let Some(client) = Self::find(home).await? {
            return Ok(client);
        }
        // One that starts or stops right now holds the folder but does not answer.
        let began = Instant::now();
        while runner_server::is_in_use(home) {
            if began.elapsed() > START_TIMEOUT {
                return Err(format!("a runner uses {}, but it does not answer", home.display()).into());
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
            if let Some(client) = Self::find(home).await? {
                return Ok(client);
            }
        }
        show::note(show::paint(DIM, "Starting the runner in the background…"));
        std::fs::create_dir_all(home)?;
        let log = home.join("runner.log");
        let mut child = start(home, &log)?;
        let began = Instant::now();
        loop {
            // Another command may have started one at the same time, and then that one is used.
            if let Some(client) = Self::find(home).await? {
                return Ok(client);
            }
            let ended = child.try_wait()?;
            if ended.is_some() || began.elapsed() > START_TIMEOUT {
                let text = std::fs::read_to_string(&log).unwrap_or_default();
                let last: Vec<&str> = text.lines().rev().take(3).collect();
                let last = last.into_iter().rev().collect::<Vec<_>>().join("\n");
                return Err(format!("the runner did not start; {} says:\n{last}", log.display()).into());
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    pub async fn send(&self, method: Method, path: &str, body: Option<&impl Serialize>) -> Result<Response> {
        let mut request = self.http.request(method, format!("{}{path}", self.base));
        if !self.token.is_empty() {
            request = request.bearer_auth(&self.token);
        }
        if let Some(body) = body {
            request = request.json(body);
        }
        let response = request.send().await.map_err(|error| {
            let reason = if error.is_connect() { "it does not answer".to_owned() } else { error.to_string() };
            format!("no connection to the runner at {}: {reason}", self.base)
        })?;
        if response.status().is_success() {
            return Ok(response);
        }
        let status = response.status();
        let body: Value = response.json().await.unwrap_or_default();
        let message =
            body["error"]["message"].as_str().map_or_else(|| format!("the runner answered {status}"), Into::into);
        Err(Refusal { message, code: body["error"]["code"].as_str().map(Into::into) }.into())
    }

    pub async fn get(&self, path: &str) -> Result<Value> {
        Ok(self.send(Method::GET, &format!("/api/v1{path}"), None::<&()>).await?.json().await?)
    }

    pub async fn post(&self, path: &str, body: &impl Serialize) -> Result<Value> {
        Ok(self.send(Method::POST, &format!("/api/v1{path}"), Some(body)).await?.json().await?)
    }

    pub async fn delete(&self, path: &str) -> Result<Value> {
        Ok(self.send(Method::DELETE, &format!("/api/v1{path}"), None::<&()>).await?.json().await?)
    }
}

fn start(home: &Path, log: &PathBuf) -> Result<tokio::process::Child> {
    let output = std::fs::File::create(log)?;
    let mut command = tokio::process::Command::new(std::env::current_exe()?);
    command.arg("serve").arg("--home").arg(home).args(["--idle-exit", IDLE_EXIT]);
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(output);
    // It must not end with this command, or when somebody presses Ctrl-C.
    #[cfg(unix)]
    command.process_group(0);
    #[cfg(windows)]
    {
        use crate::win32;
        command.creation_flags(win32::CREATE_NO_WINDOW | win32::CREATE_NEW_PROCESS_GROUP);
        win32::keep_handles_private();
    }
    Ok(command.spawn()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_fit_into_paths() {
        assert_eq!(escape("hf:org/Repo-1.5_x~"), "hf%3Aorg%2FRepo-1.5_x~");
        assert_eq!(escape("ü?"), "%C3%BC%3F");
    }
}
