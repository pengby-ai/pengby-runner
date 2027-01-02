//! The program as people use it: every test starts real processes with their own home folder.

#[path = "../../runner-engine/tests/common/mod.rs"]
mod common;

use common::{write_gguf, write_hybrid, write_projector};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

/// Neither the hub nor the weights are on the internet in these tests.
const NOWHERE: &str = "http://127.0.0.1:9";

fn command(home: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_pengby-runner"));
    for (name, _) in std::env::vars().filter(|(name, _)| name.starts_with("PENGBY_RUNNER_")) {
        command.env_remove(name);
    }
    command
        .env("PENGBY_RUNNER_HOME", home)
        .env("PENGBY_RUNNER_HUB_URL", NOWHERE)
        .env("PENGBY_RUNNER_WEIGHTS_URL", NOWHERE);
    // For runners that start in the background.
    command.env("PENGBY_RUNNER_PORT", "0").env("PENGBY_RUNNER_CLUSTER_PORT", "0").env("PENGBY_RUNNER_WORKER_PORT", "0");
    command.stdin(Stdio::null());
    command
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).trim().to_owned()
}

/// A home folder. The runner that uses it ends with the test.
struct Home(TempDir);

impl Home {
    fn new() -> Self {
        Self(tempfile::tempdir().unwrap())
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = command(self.0.path());
        command.args(args);
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    /// The standard output of a command that has to work.
    fn good(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert!(output.status.success(), "{args:?}: {}", text(&output.stderr));
        text(&output.stdout)
    }

    fn json(&self, args: &[&str]) -> Value {
        serde_json::from_str(&self.good(&[args, &["--json"]].concat())).unwrap()
    }

    /// The message of a command that has to fail.
    fn fails(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert!(!output.status.success(), "{args:?} should have failed");
        text(&output.stderr)
    }

    fn import(&self, name: &str, seed: u64) {
        let path = self.0.path().join(format!("{seed}.gguf"));
        write_gguf(&path, seed);
        self.good(&["import", path.to_str().unwrap(), "--name", name]);
    }

    /// Runs `serve` in the foreground, and returns it with its address.
    fn serve(&self, args: &[&str]) -> (Served, String) {
        let mut child = self.command(&[&["serve", "--json", "--no-discovery"], args].concat());
        let mut child = child.stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut told = String::new();
        for line in output.lines() {
            told.push_str(&line.unwrap());
            if told.ends_with('}') {
                break;
            }
        }
        let told: Value = serde_json::from_str(&told).unwrap();
        (Served(child), told["url"].as_str().unwrap().to_owned())
    }

    fn token(&self) -> String {
        std::fs::read_to_string(self.0.path().join("token")).unwrap().trim().to_owned()
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = self.run(&["stop"]);
    }
}

struct Served(Child);

impl Drop for Served {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn until(what: &str, condition: impl Fn() -> bool) {
    let began = Instant::now();
    while !condition() {
        assert!(began.elapsed() < Duration::from_secs(60), "this never happened: {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

const ASK: [&str; 6] = ["run", "tiny:1", "Hello there", "--max-tokens", "24", "--temperature=0"];

#[test]
fn commands_work_without_a_runner_and_leave_nothing_behind() {
    let home = Home::new();
    let folder = home.0.path().join("new");
    let run = |args: &[&str]| command(&folder).args(args).output().unwrap();
    assert_eq!(text(&run(&["version"]).stdout), format!("pengby-runner {}", env!("CARGO_PKG_VERSION")));
    assert_eq!(text(&run(&["--version"]).stdout), format!("pengby-runner {}", env!("CARGO_PKG_VERSION")));
    let help = text(&run(&["--help"]).stdout);
    for command in
        ["serve", "run", "pull", "catalog", "ls", "ps", "rm", "unload", "import", "send", "status", "hardware"]
    {
        assert!(help.contains(&format!("\n  {command} ")), "{command}");
    }
    for command in ["activity", "cache", "bench", "cluster", "cloud", "open", "doctor", "stop", "version"] {
        assert!(help.contains(&format!("\n  {command} ")), "{command}");
    }

    let status = run(&["status", "--json"]);
    assert_eq!((status.status.code(), text(&status.stdout).contains("false")), (Some(3), true));
    let hardware: Value = serde_json::from_slice(&run(&["hardware", "--json"]).stdout).unwrap();
    assert!(hardware["memory"]["total_bytes"].as_u64().unwrap() > 1 << 30);
    assert_eq!(serde_json::from_slice::<Value>(&run(&["ps", "--json"]).stdout).unwrap(), json!([]));
    let doctor = run(&["doctor", "--json"]);
    let doctor: Value = serde_json::from_slice(&doctor.stdout).unwrap();
    let engine = doctor["checks"].as_array().unwrap().iter().find(|check| check["name"] == "Engine ggml").unwrap();
    assert_eq!((&doctor["healthy"], &engine["health"]), (&json!(true), &json!("good")), "{doctor}");
    assert!(run(&["stop"]).status.success());
    assert_eq!(run(&["unload", "x"]).status.code(), Some(1));
    assert_eq!(run(&["serve", "--host", "somewhere"]).status.code(), Some(2));
    assert!(!folder.exists());
}

#[test]
fn a_question_starts_the_runner_and_gets_an_answer() {
    let home = Home::new();
    // Importing starts the runner in the background, and the rest uses the same one.
    home.import("tiny:1", 7);
    let answer = home.run(&ASK);
    let (words, beside) = (String::from_utf8(answer.stdout).unwrap(), text(&answer.stderr));
    // Only the answer is in the output, and the speed is beside it.
    assert_eq!(words.trim_end_matches('\n').len(), 24, "{words:?} {beside}");
    assert!(beside.contains("tokens/s") && beside.contains("24 written"), "{beside}");

    let answer = home.json(&ASK);
    assert_eq!(
        (answer["content"].as_str().unwrap(), &answer["model"]),
        (words.trim_end_matches('\n'), &json!("tiny:1"))
    );
    assert!(answer["usage"]["completion_tokens"] == 24 && answer["timings"]["decode_tps"].as_f64().unwrap() > 0.0);

    // Piped text belongs to the question.
    let mut piped = home.command(&["run", "tiny:1", "Hello", "--max-tokens", "3", "--json"]);
    let mut piped = piped.stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    piped.stdin.take().unwrap().write_all("x".repeat(500).as_bytes()).unwrap();
    let piped: Value = serde_json::from_slice(&piped.wait_with_output().unwrap().stdout).unwrap();
    assert!(piped["usage"]["prompt_tokens"].as_u64().unwrap() > 500, "{piped}");
    assert!(home.fails(&["run", "tiny:1"]).contains("no question"));

    let listed = home.json(&["ls"]);
    assert_eq!(
        (&listed["models"][0]["id"], &listed["models"][0]["loaded"]["engine"]),
        (&json!("tiny:1"), &json!("ggml"))
    );
    assert!(home.good(&["ls"]).contains("● loaded") && home.good(&["ps"]).contains("tiny:1"));
    assert_eq!(home.json(&["ps"])[0]["id"], "tiny:1");
    let status = home.run(&["status"]);
    assert!(status.status.success() && text(&status.stdout).contains("The runner works at http://127.0.0.1:"));

    let bench =
        ["bench", "tiny:1", "--prompt-tokens", "100", "--gen-tokens", "10", "--repeats", "2", "--concurrency", "2"];
    let result = home.json(&bench);
    assert_eq!(
        (&result["output_tokens"], &result["concurrency"], &result["load_ms"]),
        (&json!(10), &json!(2), &json!(0.0))
    );
    assert!(home.good(&bench).contains("Median of"));
    let activity = home.json(&["activity", "--range", "7d"]);
    assert_eq!((&activity["requests"], &activity["by_model"][0]["model_id"]), (&json!(13), &json!("tiny:1")));
    assert!(home.good(&["activity"]).contains("REQUESTS"));
    assert!(home.json(&["cache"])["entry_count"].is_u64());
    assert_eq!(home.json(&["cache", "clear"])["entry_count"], 0);

    let catalog = home.json(&["catalog", "qwen3 tools"]);
    let models = catalog["models"].as_array().unwrap();
    assert!(!models.is_empty() && models.iter().all(|model| model["id"].as_str().unwrap().contains("qwen3")));
    assert!(home.good(&["catalog"]).lines().count() >= 19);
    assert!(home.good(&["unload", "tiny:1"]).is_empty());
    assert_eq!(home.json(&["ps"]), json!([]));
    assert_eq!(home.json(&["rm", "tiny:1"]), json!({"deleted": "tiny:1", "copies": 1}));
    assert!(home.fails(&["rm", "tiny:1"]).contains("not installed"));
    // What is not installed is pulled, and this name is in no catalog.
    assert!(home.fails(&["run", "no-such-model", "hi"]).contains("not in the catalog"));
    let vague = home.fails(&["run", "qwen3", "hi"]);
    assert!(vague.contains("which has qwen3:0.6b"), "{vague}");
    // Neither do other people's names for files and options become downloads.
    for name in ["../qwen3:4b", "a b", "hf:qwen3", "hf:o/../r", "x:y:z"] {
        assert!(home.fails(&["run", name, "hi"]).contains("not a valid model reference"), "{name}");
    }
    let offline = home.fails(&["run", "hf:some/repo", "hi"]);
    assert!(offline.contains("no connection to 127.0.0.1"), "{offline}");
    assert_eq!(home.json(&["ls"])["models"], json!([]));
    assert!(home.fails(&["pull", "hf:some/repo"]).contains("Error:"));

    assert!(home.run(&["stop"]).status.success());
    assert_eq!(home.run(&["status"]).status.code(), Some(3));
}

/// Answers every connection with what `reply` makes of its path, and returns the address.
fn web(reply: impl Fn(&str) -> Option<Vec<u8>> + Send + 'static) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming().map_while(Result::ok) {
            let mut lines = BufReader::new(&stream).lines().map_while(Result::ok);
            let first = lines.next().unwrap_or_default();
            lines.take_while(|line| !line.is_empty()).for_each(drop);
            let (status, body) = match reply(first.split(' ').nth(1).unwrap_or_default()) {
                Some(body) => ("200 OK", body),
                None => ("404 Not Found", Vec::new()),
            };
            let head = format!("HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
            let _ = (&stream).write_all(&[head.as_bytes(), &body].concat());
        }
    });
    url
}

#[test]
fn a_model_that_is_missing_is_pulled_first() {
    let home = Home::new();
    let path = home.0.path().join("source.gguf");
    write_gguf(&path, 7);
    let file = std::fs::read(&path).unwrap();
    let catalog = |checksum: &str| {
        let variant = json!({"format": "gguf", "quantization": "F32", "architecture": "qwen2", "repo": "sample/tiny-gguf",
            "revision": "a".repeat(40), "total_bytes": file.len(),
            "files": [{"name": "tiny.gguf", "size": file.len(), "sha256": checksum}]});
        json!({"id": "sample:tiny", "name": "Sample", "family": "sample", "tier": "fast", "capabilities": {},
            "parameters": 100_000, "context_length": 2048, "license": "MIT", "variants": [variant]})
    };
    let mut damaged = catalog(&"0".repeat(64));
    damaged["id"] = json!("sample:damaged");
    let checksum = runner_store::download::hash_file(&path).unwrap();
    let models = json!({"models": [catalog(&checksum), damaged]}).to_string();
    let url = web(move |path| match path {
        "/catalog" => Some(models.clone().into_bytes()),
        path => path.ends_with("/tiny.gguf").then(|| file.clone()),
    });
    let run = |args: &[&str]| {
        let mut command = home.command(args);
        command.env("PENGBY_RUNNER_HUB_URL", format!("{url}/catalog")).env("PENGBY_RUNNER_WEIGHTS_URL", &url);
        command.output().unwrap()
    };
    let answer = run(&["run", "sample:tiny", "Hello", "--max-tokens", "5"]);
    let beside = text(&answer.stderr);
    assert!(beside.contains("sample:tiny is installed") && beside.contains("SHA-256 verified"), "{beside}");
    assert_eq!(answer.stdout.len(), 6, "five characters and the end of the line");
    let again = run(&["pull", "sample:tiny"]);
    assert!(again.status.success() && text(&again.stderr).contains("already installed"), "{}", text(&again.stderr));
    let refused = run(&["pull", "sample:damaged"]);
    assert!(!refused.status.success() && !home.good(&["ls"]).contains("damaged"), "{}", text(&refused.stderr));
}

#[tokio::test]
async fn the_served_api_answers_every_kind_of_client() {
    let home = Home::new();
    let (served, url) = home.serve(&[]);
    home.import("tiny:1", 7);
    let http = reqwest::Client::builder().no_proxy().build().unwrap();
    let token = home.token();
    let get = async |path: &str| http.get(format!("{url}{path}")).bearer_auth(&token).send().await.unwrap();
    let post = async |path: &str, body: Value| {
        http.post(format!("{url}{path}")).bearer_auth(&token).json(&body).send().await.unwrap()
    };
    assert_eq!(http.get(format!("{url}/v1/models")).send().await.unwrap().status(), 401);
    let body = json!({"model": "tiny:1", "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}]});
    let chat: Value = post("/v1/chat/completions", body.clone()).await.json().await.unwrap();
    assert_eq!(chat["usage"]["completion_tokens"], 8);
    // This model has no vectors, and says so.
    assert_eq!(post("/v1/embeddings", json!({"model": "tiny:1", "input": "a"})).await.status(), 400);
    let mut streamed = body;
    streamed["stream"] = json!(true);
    let events = post("/v1/messages", streamed).await.text().await.unwrap();
    let names: Vec<_> =
        events.lines().filter_map(|line| line.strip_prefix("event: ")).filter(|name| *name != "ping").collect();
    assert_eq!((names[0], names[1], *names.last().unwrap()), ("message_start", "content_block_start", "message_stop"));
    for (path, field) in [
        ("/api/tags", "/models/0/name"),
        ("/api/v1/status", "/version"),
        ("/api/v1/catalog", "/models/0/id"),
        ("/api/v1/cache", "/hits"),
        ("/api/v1/cluster/state", "/node_id"),
        ("/api/v1/cloud/status", "/state"),
    ] {
        let answer: Value = get(path).await.json().await.unwrap();
        assert!(answer.pointer(field).is_some(), "{path}: {answer}");
    }
    let bench = json!({"model": "tiny:1", "prompt_tokens": 50, "output_tokens": 5, "repeats": 1});
    assert_eq!(post("/api/v1/bench", bench).await.json::<Value>().await.unwrap()["output_tokens"], 5);
    let page = http.get(format!("{url}/ui")).send().await.unwrap();
    assert!(
        page.headers().contains_key("content-security-policy") && page.text().await.unwrap().contains("/ui/app.js")
    );

    // The browser gets an address that works without the token.
    let ticket = home.good(&["open", "--print"]);
    assert!(ticket.starts_with(&url) && !ticket.contains(&token));
    let opened = reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).build().unwrap();
    assert!(opened.get(&ticket).send().await.unwrap().headers().contains_key("set-cookie"));

    // Programs on other computers name the runner.
    let elsewhere = Home::new();
    let remote = |token: &str| {
        let mut command = elsewhere.command(&["ls", "--json"]);
        command.env("PENGBY_RUNNER_URL", &url).env("PENGBY_RUNNER_TOKEN", token).output().unwrap()
    };
    assert!(text(&remote(&token).stdout).contains("tiny:1"));
    assert!(text(&remote("wrong").stderr).contains("the token is not valid"));

    let second = home.command(&["serve"]).output().unwrap();
    assert!(text(&second.stderr).contains("a runner is already using"), "{}", text(&second.stderr));
    drop(served);
    // It was killed, so its files are still there. They do not count.
    assert!(home.0.path().join("runner.json").exists());
    assert_eq!(home.run(&["status"]).status.code(), Some(3));
}

#[test]
#[cfg(unix)]
fn a_signal_ends_the_runner_in_order() {
    let home = Home::new();
    let (mut served, _) = home.serve(&["--idle-exit", "1h"]);
    assert!(home.0.path().join("runner.json").exists());
    let killed = Command::new("kill").arg(served.0.id().to_string()).status().unwrap();
    assert!(killed.success() && served.0.wait().unwrap().success());
    assert!(!home.0.path().join("runner.json").exists());
}

#[test]
fn a_runner_that_cannot_load_its_models_reports_a_failure() {
    let home = Home::new();
    let error = home.fails(&["serve", "--no-discovery", "--preload", "missing:1"]);
    assert!(error.contains("`missing:1` could not be loaded at the start"), "{error}");
    assert!(!home.0.path().join("runner.json").exists());
}

#[test]
fn a_projector_is_imported_from_another_folder() {
    let home = Home::new();
    let folder = home.0.path().join("files");
    std::fs::create_dir(&folder).unwrap();
    write_hybrid(&folder.join("m.gguf"), 7);
    write_projector(&folder.join("sight.gguf"), 5);
    // The runner has another working folder than this command.
    let import = |args: &[&str]| home.command(&[&["import"], args].concat()).current_dir(&folder).output().unwrap();
    let output = import(&["m.gguf", "--name", "m:1", "--mmproj", "sight.gguf"]);
    assert!(output.status.success(), "{}", text(&output.stderr));
    let models = home.json(&["ls"]);
    assert!(models.to_string().contains("mmproj-sight.gguf"), "{models}");
    let missing = import(&["m.gguf", "--name", "m:2", "--mmproj", "none.gguf"]);
    assert!(!missing.status.success() && text(&missing.stderr).contains("none.gguf"), "{}", text(&missing.stderr));
}

/// Pairs two runners through their commands.
fn pair(a: &Home, b: &Home) {
    for home in [a, b] {
        assert_eq!(home.json(&["cluster", "on"])["enabled"], true);
    }
    // The first shows a PIN and waits until it was used.
    let mut waiting = a.command(&["cluster", "pair"]);
    let mut waiting = waiting.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut pin = String::new();
    BufReader::new(waiting.stdout.take().unwrap()).read_line(&mut pin).unwrap();
    let pin = pin.trim().strip_prefix("PIN").unwrap().trim().to_owned();
    let port = a.json(&["cluster"])["address"].as_str().unwrap().rsplit(':').next().unwrap().to_owned();
    let wrong = if pin == "123 456" { "654321" } else { "123456" };
    let target = format!("127.0.0.1:{port}");
    assert!(b.fails(&["cluster", "pair", &target, "--pin", wrong]).contains("PIN"));
    assert!(b.good(&["cluster", "pair", &target, "--pin", &pin]).contains("alpha"));
    let waited = waiting.wait_with_output().unwrap();
    assert!(waited.status.success() && text(&waited.stderr).contains("Paired with beta"), "{}", text(&waited.stderr));
}

#[test]
fn two_runners_pair_send_a_model_and_split_it() {
    let (a, b) = (Home::new(), Home::new());
    let _a = a.serve(&["--name", "alpha"]);
    let (second, _) = b.serve(&["--name", "beta"]);
    a.import("tiny:1", 7);
    let alone = a.json(&ASK)["content"].clone();
    pair(&a, &b);
    until("both are online", || a.good(&["cluster"]).contains("● online"));

    assert_eq!(a.json(&["send", "tiny:1", "--to", "beta"])["state"], "completed");
    assert_eq!(b.json(&["ls"])["models"][0]["id"], "tiny:1");
    assert!(a.fails(&["send", "tiny:1", "--to", "gamma"]).contains("gamma"));

    for place in ["split-pipeline", "split-tensor"] {
        a.good(&["unload", "tiny:1"]);
        assert_eq!(a.json(&["cluster", "placement", "tiny:1", place])["tiny:1"]["policy"], "split");
        // The words are the same, although each computer has only a part of the model.
        assert_eq!(a.json(&ASK)["content"], alone, "{place}");
        assert_eq!(workers(&second.0), 1, "beta has a part");
    }
    // Beta is killed. Its worker does not stay behind, and alpha goes on alone.
    let worker = worker_ids(&second.0);
    drop(second);
    until("the worker has ended", || worker.iter().all(|id| !is_alive(*id)));
    until("alpha notices", || a.good(&["cluster"]).contains("○ offline"));
    assert_eq!(a.json(&ASK)["content"], alone);
}

/// Every process with its number, that of its parent, and its command line.
fn processes() -> String {
    let list = if cfg!(windows) {
        let each = r#"Get-CimInstance Win32_Process | % { "$($_.ProcessId) $($_.ParentProcessId) $($_.CommandLine)" }"#;
        Command::new("powershell").args(["-NoProfile", "-Command", each]).output()
    } else {
        Command::new("ps").args(["-axo", "pid=,ppid=,command="]).output()
    };
    text(&list.unwrap().stdout)
}

fn worker_ids(parent: &Child) -> Vec<u32> {
    let of = |line: &str| {
        let mut words = line.split_whitespace();
        let (id, by) = (words.next()?.parse().ok()?, words.next()?.parse::<u32>().ok()?);
        (by == parent.id() && line.contains("cluster worker")).then_some(id)
    };
    processes().lines().filter_map(of).collect()
}

fn workers(parent: &Child) -> usize {
    worker_ids(parent).len()
}

fn is_alive(id: u32) -> bool {
    // One that has ended but was not waited for yet has no command line any more.
    let is_it = |line: &str| line.split_whitespace().next() == Some(&id.to_string()) && line.contains("cluster worker");
    processes().lines().any(is_it)
}
