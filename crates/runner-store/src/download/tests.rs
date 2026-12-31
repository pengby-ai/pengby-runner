//! Runs real downloads against a small HTTP server that can misbehave on purpose.

use super::*;
use crate::StoreError;
use crate::hub::{HubClient, HubConfig};
use crate::library::ModelLibrary;
use crate::pull::{ModelPuller, PullOptions};
use runner_protocol::manage::ModelFormat;
use std::collections::HashMap;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::net::TcpListener;

#[derive(Default)]
struct Behavior {
    /// Replies to cut off, and after how many bytes.
    drop_after: Mutex<Vec<usize>>,
    ignore_ranges: bool,
    stall: bool,
    etag: Mutex<String>,
    /// Paths that answer with the address of another one.
    redirects: HashMap<String, String>,
}

#[derive(Clone)]
struct Request {
    path: String,
    range: Option<String>,
    token: Option<String>,
}

struct Server {
    base: Url,
    behavior: Arc<Behavior>,
    log: Arc<Mutex<Vec<Request>>>,
}

impl Server {
    async fn start(files: HashMap<String, Vec<u8>>, behavior: Behavior) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let (files, behavior, log) = (Arc::new(files), Arc::new(behavior), Arc::new(Mutex::new(Vec::new())));
        let server = Self { base, behavior: behavior.clone(), log: log.clone() };
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let (files, behavior, log) = (files.clone(), behavior.clone(), log.clone());
                tokio::spawn(async move {
                    let _ = answer(socket, &files, &behavior, &log).await;
                });
            }
        });
        server
    }

    fn requests(&self) -> Vec<Request> {
        self.log.lock().unwrap().clone()
    }
}

async fn answer(
    mut socket: tokio::net::TcpStream,
    files: &HashMap<String, Vec<u8>>,
    behavior: &Behavior,
    log: &Mutex<Vec<Request>>,
) -> std::io::Result<()> {
    let (reader, mut writer) = socket.split();
    let mut lines = BufReader::new(reader).lines();
    let first = lines.next_line().await?.unwrap_or_default();
    let path = first.split(' ').nth(1).unwrap_or_default().to_owned();
    let (mut range, mut token) = (None, None);
    while let Some(line) = lines.next_line().await? {
        if line.is_empty() {
            break;
        }
        match line.split_once(": ") {
            Some((name, value)) if name.eq_ignore_ascii_case("range") => range = Some(value.to_owned()),
            Some((name, value)) if name.eq_ignore_ascii_case("authorization") => token = Some(value.to_owned()),
            _ => {}
        }
    }
    log.lock().unwrap().push(Request { path: path.clone(), range: range.clone(), token });
    if let Some(target) = behavior.redirects.get(&path) {
        let head =
            format!("HTTP/1.1 302 Found\r\nlocation: {target}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
        return writer.write_all(head.as_bytes()).await;
    }
    let Some(body) = files.get(&path) else {
        return writer.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n").await;
    };
    let etag = behavior.etag.lock().unwrap().clone();
    let (head, body) = match range.filter(|_| !behavior.ignore_ranges) {
        Some(range) => {
            let (from, to) = range.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
            let (from, to): (usize, usize) = (from.parse().unwrap(), to.parse().unwrap());
            let total = body.len();
            (format!("206 Partial Content\r\ncontent-range: bytes {from}-{to}/{total}"), &body[from..=to])
        }
        None => ("200 OK".to_owned(), &body[..]),
    };
    let head =
        format!("HTTP/1.1 {head}\r\ncontent-length: {}\r\netag: \"{etag}\"\r\nconnection: close\r\n\r\n", body.len());
    writer.write_all(head.as_bytes()).await?;
    let cut = behavior.drop_after.lock().unwrap().pop();
    writer.write_all(&body[..cut.unwrap_or(body.len()).min(body.len())]).await?;
    writer.flush().await?;
    if behavior.stall {
        let mut sink = [0u8; 1];
        let _ = lines.into_inner().read(&mut sink).await;
    }
    Ok(())
}

fn noise(len: usize) -> Vec<u8> {
    let mut seed = 0x1234_5678_9abc_def1u64;
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        })
        .collect()
}

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn planned(server: &Server, name: &str, bytes: &[u8], checksum: bool) -> PlannedFile {
    PlannedFile {
        urls: vec![server.base.join(name).unwrap()],
        name: name.into(),
        size: bytes.len() as u64,
        sha256: checksum.then(|| sha(bytes)),
    }
}

fn plan(directory: &Path, files: Vec<PlannedFile>) -> DownloadPlan {
    DownloadPlan { id: "dl-1".into(), model_id: "m".into(), directory: directory.into(), files, bearer: None }
}

fn options(segment_bytes: u64) -> DownloadOptions {
    DownloadOptions { connections: 4, segment_bytes, attempts: 3, retry_delay: Duration::from_millis(1) }
}

async fn fetch(plan: &DownloadPlan, options: &DownloadOptions) -> (Result<()>, DownloadProgress) {
    let (sender, progress) = watch::channel(initial_progress(plan));
    let result = run(&reqwest::Client::new(), plan, options, &sender, &CancellationToken::new()).await;
    let last = progress.borrow().clone();
    (result, last)
}

fn names_in(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> =
        std::fs::read_dir(directory).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

#[tokio::test]
async fn segments_are_fetched_in_parallel_and_joined() {
    let body = noise(100_000);
    let server = Server::start([("/m.gguf".into(), body.clone())].into(), Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let plan = plan(dir.path(), vec![planned(&server, "m.gguf", &body, true)]);
    let (result, progress) = fetch(&plan, &options(30_000)).await;
    result.unwrap();
    assert_eq!(std::fs::read(dir.path().join("m.gguf")).unwrap(), body);
    assert_eq!(names_in(dir.path()), ["m.gguf"]);
    let mut ranges: Vec<_> = server.requests().into_iter().filter_map(|r| r.range).collect();
    ranges.sort();
    assert_eq!(ranges, ["bytes=0-29999", "bytes=30000-59999", "bytes=60000-89999", "bytes=90000-99999"]);
    assert_eq!(
        (progress.state, progress.downloaded_bytes, progress.files_done),
        (DownloadState::Completed, 100_000, 1)
    );

    // Running the same plan again only checks what is there.
    fetch(&plan, &options(30_000)).await.0.unwrap();
    assert_eq!(server.requests().len(), 4);
}

#[tokio::test]
async fn dropped_connections_resume_at_the_exact_byte() {
    let body = noise(50_000);
    let behavior = Behavior { drop_after: Mutex::new(vec![9_000, 20_000]), ..Behavior::default() };
    let server = Server::start([("/m.gguf".into(), body.clone())].into(), behavior).await;
    let dir = tempfile::tempdir().unwrap();
    let (result, progress) =
        fetch(&plan(dir.path(), vec![planned(&server, "m.gguf", &body, true)]), &options(1 << 20)).await;
    result.unwrap();
    assert_eq!(std::fs::read(dir.path().join("m.gguf")).unwrap(), body);
    let ranges: Vec<_> = server.requests().into_iter().map(|r| r.range).collect();
    assert_eq!(ranges, [None, Some("bytes=20000-49999".into()), Some("bytes=29000-49999".into())]);
    assert_eq!(progress.downloaded_bytes, 50_000);
}

#[tokio::test]
async fn a_failed_run_leaves_a_part_file_the_next_run_continues() {
    let body = noise(40_000);
    let behavior = Behavior { drop_after: Mutex::new(vec![0, 0, 15_000]), ..Behavior::default() };
    let server = Server::start([("/m.gguf".into(), body.clone())].into(), behavior).await;
    let dir = tempfile::tempdir().unwrap();
    let plan = plan(dir.path(), vec![planned(&server, "m.gguf", &body, true)]);
    let (result, progress) = fetch(&plan, &options(1 << 20)).await;
    assert!(result.is_err());
    assert_eq!((progress.state, progress.downloaded_bytes), (DownloadState::Failed, 15_000));
    assert_eq!(names_in(dir.path()), ["m.gguf.part", "m.gguf.part.json"]);

    fetch(&plan, &options(1 << 20)).await.0.unwrap();
    assert_eq!(server.requests().last().unwrap().range.as_deref(), Some("bytes=15000-39999"));
    assert_eq!(std::fs::read(dir.path().join("m.gguf")).unwrap(), body);
}

#[tokio::test]
async fn cancelling_stops_at_once_and_keeps_the_part_file() {
    let body = noise(40_000);
    let behavior = Behavior { drop_after: Mutex::new(vec![10_000]), stall: true, ..Behavior::default() };
    let server = Server::start([("/m.gguf".into(), body.clone())].into(), behavior).await;
    let dir = tempfile::tempdir().unwrap();
    let plan = plan(dir.path(), vec![planned(&server, "m.gguf", &body, true)]);
    let (sender, mut progress) = watch::channel(initial_progress(&plan));
    let cancel = CancellationToken::new();
    let token = cancel.clone();
    let task =
        tokio::spawn(async move { run(&reqwest::Client::new(), &plan, &options(1 << 20), &sender, &token).await });
    progress.wait_for(|p| p.downloaded_bytes == 10_000).await.unwrap();
    cancel.cancel();
    let result = tokio::time::timeout(Duration::from_secs(2), task).await.unwrap().unwrap();
    assert!(matches!(result, Err(StoreError::Cancelled)));
    assert_eq!(progress.borrow().state, DownloadState::Cancelled);
    assert!(dir.path().join("m.gguf.part").exists() && !dir.path().join("m.gguf").exists());
}

#[tokio::test]
async fn damaged_content_never_gets_its_final_name() {
    let body = noise(1_000);
    let server = Server::start([("/m.gguf".into(), body.clone())].into(), Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let mut file = planned(&server, "m.gguf", &body, true);
    file.sha256 = Some(sha(b"something else"));
    let (result, _) = fetch(&plan(dir.path(), vec![file]), &options(1 << 20)).await;
    assert!(matches!(result, Err(StoreError::ChecksumMismatch { .. })));
    assert!(names_in(dir.path()).is_empty());
}

#[tokio::test]
async fn servers_without_range_support_still_work_for_small_files() {
    let body = noise(9_000);
    let behavior = Behavior { ignore_ranges: true, drop_after: Mutex::new(vec![4_000]), ..Behavior::default() };
    let server = Server::start([("/config.json".into(), body.clone())].into(), behavior).await;
    let dir = tempfile::tempdir().unwrap();
    let (result, progress) =
        fetch(&plan(dir.path(), vec![planned(&server, "config.json", &body, true)]), &options(1 << 20)).await;
    result.unwrap();
    assert_eq!(std::fs::read(dir.path().join("config.json")).unwrap(), body);
    assert_eq!(progress.downloaded_bytes, 9_000);
    // Joining whole replies as if they were segments would corrupt the file.
    let (result, _) =
        fetch(&plan(&dir.path().join("b"), vec![planned(&server, "config.json", &body, true)]), &options(4_000)).await;
    assert!(matches!(result, Err(StoreError::BadReply(_))));
}

#[tokio::test]
async fn a_changed_file_without_a_checksum_is_not_stitched_together() {
    let body = noise(20_000);
    let behavior =
        Behavior { drop_after: Mutex::new(vec![0, 0, 8_000]), etag: Mutex::new("one".into()), ..Behavior::default() };
    let server = Server::start([("/config.json".into(), body.clone())].into(), behavior).await;
    let dir = tempfile::tempdir().unwrap();
    let plan = plan(dir.path(), vec![planned(&server, "config.json", &body, false)]);
    assert!(fetch(&plan, &options(1 << 20)).await.0.is_err());
    *server.behavior.etag.lock().unwrap() = "two".into();
    assert!(matches!(fetch(&plan, &options(1 << 20)).await.0, Err(StoreError::BadReply(_))));
    fetch(&plan, &options(1 << 20)).await.0.unwrap();
    assert_eq!(std::fs::read(dir.path().join("config.json")).unwrap(), body);
}

#[tokio::test]
async fn unsafe_names_stop_the_plan_and_python_is_skipped() {
    let body = noise(10);
    let server = Server::start([("/config.json".into(), body.clone())].into(), Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let good = planned(&server, "config.json", &body, false);
    for (name, python) in [("../escape.json", false), ("/abs.json", false), ("run.sh", false), ("model.py", true)] {
        let bad = PlannedFile { name: name.into(), ..good.clone() };
        let (result, _) = fetch(&plan(&dir.path().join("m"), vec![good.clone(), bad]), &options(1 << 20)).await;
        assert_eq!(result.is_ok(), python, "{name}");
        if !python {
            assert!(names_in(&dir.path().join("m")).is_empty(), "{name}");
        }
    }
    assert!(server.requests().iter().all(|r| r.path == "/config.json"));
    assert_eq!(names_in(&dir.path().join("m")), ["config.json"]);
}

#[tokio::test]
async fn missing_files_fail_without_retries() {
    let server = Server::start(HashMap::new(), Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let (result, progress) =
        fetch(&plan(dir.path(), vec![planned(&server, "gone.json", b"x", false)]), &options(1 << 20)).await;
    assert!(matches!(result, Err(StoreError::HttpStatus { status: 404, .. })));
    assert_eq!(server.requests().len(), 1);
    assert!(progress.error.unwrap().contains("404"));
}

#[tokio::test]
async fn pulls_a_repository_from_listing_to_installed_model() {
    let gguf = crate::gguf::tests::sample("qwen3");
    let revision = "a".repeat(40);
    let tree = format!(
        r#"[{{"type":"directory","path":"sub","size":0}},
            {{"type":"file","path":"tiny-Q4_K_M.gguf","size":{},"lfs":{{"oid":"{}"}}}},
            {{"type":"file","path":"evil.py","size":3}}]"#,
        gguf.len(),
        sha(&gguf)
    );
    let files = HashMap::from([
        ("/api/models/o/tiny".to_owned(), format!(r#"{{"sha":"{revision}"}}"#).into_bytes()),
        (format!("/api/models/o/tiny/tree/{revision}?recursive=true"), tree.into_bytes()),
        (format!("/o/tiny/resolve/{revision}/tiny-Q4_K_M.gguf"), gguf.clone()),
    ]);
    let server = Server::start(files, Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let base = server.base.to_string();
    let hub = HubClient::new(HubConfig { hub_url: format!("{base}missing"), weights_url: base, token: None }).unwrap();
    let library = ModelLibrary::open(dir.path()).unwrap();
    let puller = Arc::new(ModelPuller::new(hub, library, options(1 << 20)));

    // The hub answers 404 here, so names come from the built-in catalog.
    let (origin, models) = puller.hub().catalog().await;
    assert_eq!((origin, models.len()), (crate::hub::CatalogOrigin::BuiltIn, 19));
    let problem = async |name: &str| puller.start(name, PullOptions::default()).await.err().unwrap();
    assert!(matches!(problem("no-such-model").await, StoreError::UnknownModel { similar, .. } if similar.is_empty()));
    let vague = problem("Qwen3").await.to_string();
    assert!(vague.contains("which has qwen3:0.6b, qwen3:4b"), "{vague}");
    assert!(matches!(problem("hf:o/gone").await, StoreError::UnknownRepository(repo) if repo == "o/gone"));
    assert!(matches!(problem("../qwen3").await, StoreError::BadReference(_)));

    let mut handle = puller.start("hf:o/tiny", PullOptions::default()).await.unwrap();
    // Whoever asks for the model as soon as it is reported as complete has to get it.
    handle.progress.wait_for(|p| p.state == DownloadState::Completed).await.unwrap();
    assert!(puller.library().find("hf:o/tiny", None).unwrap().is_some());
    let model = handle.task.await.unwrap().unwrap();
    assert_eq!((model.id.as_str(), model.format), ("hf:o/tiny", ModelFormat::Gguf));
    assert_eq!((model.architecture.as_str(), model.quantization.as_str()), ("qwen3", "Q4_K_M"));
    assert_eq!(puller.library().find("hf:o/tiny", None).unwrap(), Some(model));
    assert_eq!(puller.list()[0].state, DownloadState::Completed);
    assert!(matches!(puller.start("hf:o/tiny", PullOptions::default()).await, Err(StoreError::AlreadyInstalled(_))));
    assert!(puller.cancel("dl-1") && !puller.cancel("dl-99"));
}

#[tokio::test]
async fn a_download_that_is_no_model_is_not_reported_as_complete() {
    let body = noise(500);
    let revision = "a".repeat(40);
    let tree = format!(r#"[{{"type":"file","path":"tiny-Q4_K_M.gguf","size":500,"lfs":{{"oid":"{}"}}}}]"#, sha(&body));
    let files = HashMap::from([
        ("/api/models/o/tiny".to_owned(), format!(r#"{{"sha":"{revision}"}}"#).into_bytes()),
        (format!("/api/models/o/tiny/tree/{revision}?recursive=true"), tree.into_bytes()),
        (format!("/o/tiny/resolve/{revision}/tiny-Q4_K_M.gguf"), body),
    ]);
    let server = Server::start(files, Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let base = server.base.to_string();
    let hub = HubClient::new(HubConfig { hub_url: format!("{base}missing"), weights_url: base, token: None }).unwrap();
    let puller = Arc::new(ModelPuller::new(hub, ModelLibrary::open(dir.path()).unwrap(), options(1 << 20)));
    let handle = puller.start("hf:o/tiny", PullOptions::default()).await.unwrap();
    assert!(matches!(handle.task.await.unwrap(), Err(StoreError::InvalidModel { .. })));
    let shown = puller.list().remove(0);
    assert_eq!(shown.state, DownloadState::Failed);
    assert!(shown.error.unwrap().contains("not a valid model"));
    assert!(puller.library().list().unwrap().is_empty());
}

#[tokio::test]
async fn people_who_are_offline_are_told_so() {
    // Nothing listens at this port.
    let nowhere = "http://127.0.0.1:1".to_owned();
    let hub = HubClient::new(HubConfig { hub_url: nowhere.clone(), weights_url: nowhere, token: None }).unwrap();
    let error = hub.resolve(&"hf:o/tiny".parse().unwrap(), None, false).await.unwrap_err();
    assert_eq!(error.to_string(), "no connection to 127.0.0.1; is this computer online?");
}

// ---------------------------------------------------------------- Pengby Cloud

const LIST: &str = "/api/v1/local-models";
const REVISION: &str = "bc640142c66e1fdd12af0bd68f40445458f3869b";

/// One entry of the list, letter for letter as Pengby Cloud writes it.
fn cloud_model(slug: &str, bytes: usize) -> serde_json::Value {
    serde_json::json!({
        "slug": slug, "displayName": "Sample 4B", "family": "qwen3", "publisher": "Qwen", "license": "Apache-2.0",
        "summary": "A sample.", "tier": "fast",
        "capabilities": {"tools": true, "reasoning": true, "vision": false, "embeddings": false},
        "contextLength": 40960, "parameterLabel": "4B", "featured": true, "pullsCount": 0,
        "variants": [cloud_variant("q4_k_m", "gguf", "Q4_K_M", bytes)]
    })
}

fn cloud_variant(tag: &str, format: &str, quantization: &str, bytes: usize) -> serde_json::Value {
    serde_json::json!({
        "tag": tag, "format": format, "quantization": quantization, "totalBytes": bytes,
        "minRamBytes": 6_442_450_944u64, "recommendedRamBytes": 8_589_934_592u64,
        "upstreamRepo": "o/sample-GGUF", "upstreamRevision": REVISION,
        "mirrorStatus": "mirrored", "sha256Root": "c".repeat(64)
    })
}

fn cloud_list(items: &[serde_json::Value]) -> Vec<u8> {
    serde_json::json!({"total": items.len(), "items": items}).to_string().into_bytes()
}

fn cloud_manifest(slug: &str, body: &[u8], checksum: &str, url: &str) -> Vec<u8> {
    serde_json::json!({
        "slug": slug, "license": "Apache-2.0", "variant": cloud_variant("q4_k_m", "gguf", "Q4_K_M", body.len()),
        "files": [{"filename": "sample-Q4_K_M.gguf", "sizeBytes": body.len(), "sha256": checksum, "url": url,
                   "mirrored": true}]
    })
    .to_string()
    .into_bytes()
}

fn puller(directory: &Path, hub: &Server, weights: &Server, token: Option<&str>) -> Arc<ModelPuller> {
    let config = HubConfig {
        hub_url: hub.base.join(LIST).unwrap().into(),
        weights_url: weights.base.to_string(),
        token: token.map(Into::into),
    };
    let library = ModelLibrary::open(directory).unwrap();
    Arc::new(ModelPuller::new(HubClient::new(config).unwrap(), library, options(1 << 20)))
}

fn paths_of(server: &Server) -> Vec<String> {
    server.requests().into_iter().map(|request| request.path).collect()
}

#[tokio::test]
async fn pengby_cloud_lists_a_model_and_sends_its_files() {
    let body = crate::gguf::tests::sample("qwen3");
    let blob = format!("{LIST}/sample:4b/blobs/{}", sha(&body));
    let stored = "/bucket/local-models/sample?X-Signature=abc";
    let manifest = format!("{LIST}/sample:4b/manifests/q4_k_m?format=gguf");
    let files = HashMap::from([
        (LIST.to_owned(), cloud_list(&[cloud_model("sample:4b", body.len())])),
        // The address of the file is relative to the hub.
        (manifest.clone(), cloud_manifest("sample:4b", &body, &sha(&body), &blob)),
        (stored.to_owned(), body.clone()),
    ]);
    // As in the cloud, the file itself is in object storage.
    let behavior = Behavior { redirects: [(blob.clone(), stored.to_owned())].into(), ..Behavior::default() };
    let hub = Server::start(files, behavior).await;
    let weights = Server::start(HashMap::new(), Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let puller = puller(dir.path(), &hub, &weights, Some("secret"));

    let (origin, models) = puller.hub().catalog().await;
    // The built-in models that the hub does not list stay.
    assert_eq!((origin, models.len()), (crate::hub::CatalogOrigin::Hub, 20));
    let listed = &models[0];
    assert_eq!((listed.id.as_str(), listed.name.as_str()), ("sample:4b", "Sample 4B"));
    assert_eq!((listed.parameters, listed.context_length), (4_000_000_000, 40960));
    assert!(listed.capabilities.tools && listed.capabilities.reasoning && !listed.capabilities.vision);

    let model = puller.start("sample:4b", PullOptions::default()).await.unwrap().task.await.unwrap().unwrap();
    assert_eq!((model.architecture.as_str(), model.quantization.as_str()), ("qwen3", "Q4_K_M"));
    assert_eq!(model.files[0].sha256.as_deref(), Some(sha(&body).as_str()));
    assert_eq!(std::fs::read(Path::new(&model.path).join("sample-Q4_K_M.gguf")).unwrap(), body);
    let source = runner_protocol::manage::ModelSource::Hub { repo: "o/sample-GGUF".into(), revision: REVISION.into() };
    assert_eq!(model.source, source);
    assert_eq!(puller.library().find("sample:4b", None).unwrap(), Some(model));
    assert_eq!(paths_of(&hub), [LIST, &manifest, &blob, stored]);
    assert!(weights.requests().is_empty());
    // The token is for the server of the weights, and nobody else.
    assert!(hub.requests().iter().all(|request| request.token.is_none()));
}

#[tokio::test]
async fn a_file_from_the_hub_that_is_not_what_it_says_is_not_installed() {
    let body = crate::gguf::tests::sample("qwen3");
    let blob = format!("{LIST}/sample:4b/blobs/x");
    let mut damaged = body.clone();
    *damaged.last_mut().unwrap() ^= 1;
    let files = HashMap::from([
        (LIST.to_owned(), cloud_list(&[cloud_model("sample:4b", body.len())])),
        (
            format!("{LIST}/sample:4b/manifests/q4_k_m?format=gguf"),
            cloud_manifest("sample:4b", &body, &sha(&body), &blob),
        ),
        (blob, damaged),
    ]);
    let hub = Server::start(files, Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let puller = puller(dir.path(), &hub, &hub, None);
    let result = puller.start("sample:4b", PullOptions::default()).await.unwrap().task.await.unwrap();
    assert!(matches!(result, Err(StoreError::ChecksumMismatch { .. })), "{result:?}");
    assert_eq!(puller.library().list().unwrap(), []);
}

#[tokio::test]
async fn a_file_that_the_hub_has_lost_comes_from_where_it_was_copied() {
    let body = crate::gguf::tests::sample("qwen3");
    let blob = format!("{LIST}/sample:4b/blobs/{}", sha(&body));
    let files = HashMap::from([
        (LIST.to_owned(), cloud_list(&[cloud_model("sample:4b", body.len())])),
        (
            format!("{LIST}/sample:4b/manifests/q4_k_m?format=gguf"),
            cloud_manifest("sample:4b", &body, &sha(&body), &blob),
        ),
    ]);
    let hub = Server::start(files, Behavior::default()).await;
    let upstream = format!("/o/sample-GGUF/resolve/{REVISION}/sample-Q4_K_M.gguf");
    let weights = Server::start([(upstream.clone(), body)].into(), Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let puller = puller(dir.path(), &hub, &weights, Some("secret"));
    puller.start("sample:4b", PullOptions::default()).await.unwrap().task.await.unwrap().unwrap();
    assert_eq!(paths_of(&hub).last(), Some(&blob));
    assert_eq!(paths_of(&weights), [upstream]);
    assert_eq!(weights.requests()[0].token.as_deref(), Some("Bearer secret"));
    assert!(hub.requests().iter().all(|request| request.token.is_none()));
}

#[tokio::test]
async fn without_a_file_list_the_built_in_one_is_used() {
    let own = crate::catalog::find("qwen3:4b").unwrap();
    let own = crate::catalog::choose_variant(own, Some(ModelFormat::Gguf), false).unwrap();
    let mut listed = cloud_model("qwen3:4b", 5);
    // The hub is ahead of this version, and calls the repository by an older name of the field.
    let variant = listed["variants"][0].as_object_mut().unwrap();
    variant.remove("upstreamRepo");
    variant.insert("upstreamHfRepo".into(), "o/newer-GGUF".into());
    let list = cloud_list(&[listed, cloud_model("only-there:1b", 5)]);
    let address = format!("{LIST}/qwen3:4b/manifests/q4_k_m?format=gguf");
    let good = cloud_manifest("qwen3:4b", b"x", &"d".repeat(64), "https://huggingface.co/o/r/resolve/a/x.gguf");
    let change = |from: &str, to: &str| {
        let text = String::from_utf8(good.clone()).unwrap();
        assert!(text.contains(from), "{from}");
        Some(text.replace(from, to).into_bytes())
    };
    for (what, manifest) in [
        ("missing", None),
        ("not JSON", Some(b"<html>".to_vec())),
        ("a script", change("sample-Q4_K_M.gguf", "setup.py")),
        ("a path out of the folder", change("\"sample-Q4_K_M.gguf", "\"../../.x.sh")),
        ("no checksum", change(&"d".repeat(64), "")),
        ("another kind of address", change("https://huggingface.co", "file://")),
        ("another format", change("\"format\":\"gguf\"", "\"format\":\"mlx\"")),
        ("an impossible repository", change("o/sample-GGUF", "../x")),
    ] {
        let mut files = HashMap::from([(LIST.to_owned(), list.clone())]);
        files.extend(manifest.map(|manifest| (address.clone(), manifest)));
        let server = Server::start(files, Behavior::default()).await;
        let dir = tempfile::tempdir().unwrap();
        let puller = puller(dir.path(), &server, &server, None);
        let resolve = async |id: &str| puller.hub().resolve(&id.parse().unwrap(), Some(ModelFormat::Gguf), false).await;
        let model = resolve("qwen3:4b").await.unwrap();
        assert_eq!((&model.repo, &model.revision, &model.files), (&own.repo, &own.revision, &own.files), "{what}");
        assert!(model.links.is_empty() && paths_of(&server).contains(&address), "{what}");
        // Nobody else knows the files of this one.
        assert!(resolve("only-there:1b").await.is_err(), "{what}");
    }
}

#[tokio::test]
async fn the_list_of_the_cloud_is_read_entry_by_entry() {
    let mut mixed = cloud_model("qwen3:0.6b", 5);
    let same = |tag, format, quantization, repo: &str| {
        let mut variant = cloud_variant(tag, format, quantization, 5);
        variant["upstreamRepo"] = repo.into();
        variant
    };
    mixed["variants"] = serde_json::json!([
        same("bf16", "safetensors", "BF16", "Qwen/Qwen3-0.6B"),
        same("4bit", "mlx", "4-bit", "mlx-community/Qwen3-0.6B-4bit"),
    ]);
    let mut embedding = cloud_model("nomic-embed:v1.5", 5);
    embedding["tier"] = "embeddings".into();
    embedding["parameterLabel"] = "137M".into();
    let mut raw = cloud_model("raw:1b", 5);
    raw["variants"] = serde_json::json!([same("bf16", "safetensors", "BF16", "o/r")]);
    let items = [mixed, embedding, raw, serde_json::json!({"slug": "broken"}), cloud_model("../bad", 5)];
    let server = Server::start([(LIST.to_owned(), cloud_list(&items))].into(), Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let (origin, models) = puller(dir.path(), &server, &server, None).hub().catalog().await;
    assert_eq!((origin, models.len()), (crate::hub::CatalogOrigin::Hub, 19));
    assert_eq!((models[0].id.as_str(), models[1].id.as_str()), ("qwen3:0.6b", "nomic-embed:v1.5"));
    assert_eq!(models[1].tier, runner_protocol::manage::ModelTier::Embedding);
    // What the hub leaves out is known from the built-in entry for the same files.
    let [mlx] = models[0].variants.as_slice() else { panic!("only one format is of use") };
    assert_eq!((mlx.architecture.as_str(), mlx.quantization.as_str()), ("qwen3", "4bit"));
    assert_eq!((mlx.format, mlx.tag.as_deref()), (ModelFormat::Mlx, Some("4bit")));
    assert_eq!(models[0].parameters, 596_049_920);
}

#[tokio::test]
async fn weights_from_a_chosen_server_are_preferred_to_the_public_one() {
    let body = crate::gguf::tests::sample("qwen3");
    let upstream = format!("/o/sample-GGUF/resolve/{REVISION}/sample-Q4_K_M.gguf");
    let manifest = cloud_manifest("sample:4b", &body, &sha(&body), &format!("https://huggingface.co{upstream}"));
    let files = HashMap::from([
        (LIST.to_owned(), cloud_list(&[cloud_model("sample:4b", body.len())])),
        (format!("{LIST}/sample:4b/manifests/q4_k_m?format=gguf"), manifest),
        (upstream.clone(), body),
    ]);
    let server = Server::start(files, Behavior::default()).await;
    let dir = tempfile::tempdir().unwrap();
    let puller = puller(dir.path(), &server, &server, None);
    puller.start("sample:4b", PullOptions::default()).await.unwrap().task.await.unwrap().unwrap();
    assert_eq!(paths_of(&server).last(), Some(&upstream));
}
