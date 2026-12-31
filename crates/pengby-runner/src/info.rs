//! Commands that tell how the runner and this computer do.

use crate::args::Bench;
use crate::client::Client;
use crate::show::{self, ACCENT, BAD, DIM, GOOD, Live, STRONG, Side, WARN, paint};
use crate::{Context, Result};
use runner_engine::{EngineManager, GgmlConfig, ManagerConfig, MlxConfig, RackConfig};
use runner_protocol::manage::*;
use runner_store::hub::{CatalogOrigin, HubClient, HubConfig};
use serde_json::json;
use std::process::ExitCode;
use std::time::Duration;

pub async fn status(context: &Context) -> Result<ExitCode> {
    let Some(client) = Client::find(&context.home).await? else {
        if context.json {
            show::json(&json!({"running": false}));
        } else {
            show::line(format!("{} The runner is not running", paint(DIM, "○")));
        }
        // As with system services, so that scripts can tell.
        return Ok(ExitCode::from(3));
    };
    let mut answer = client.get("/status").await?;
    if context.json {
        answer["running"] = json!(true);
        show::json(&answer);
        return Ok(ExitCode::SUCCESS);
    }
    let status: Status = serde_json::from_value(answer)?;
    let up = show::duration(status.uptime_seconds);
    show::line(format!(
        "{} The runner works at {}",
        paint(GOOD, "●"),
        paint(STRONG, format!("http://{}", status.listen))
    ));
    let engines = status.engines.iter().filter(|engine| engine.available).map(|engine| engine.kind.to_string());
    let choice = match status.engine_choice.fixed() {
        Some(engine) => engine.to_string(),
        None => format!("auto, from {}", engines.collect::<Vec<_>>().join(", ")),
    };
    let models: Vec<_> = status.loaded_models.iter().map(|model| model.id.clone()).collect();
    show::facts(&[
        ("  Version", format!("{}, up {up}", status.version)),
        ("  Home", status.home),
        ("  Engine", choice),
        ("  Loaded", if models.is_empty() { "nothing".into() } else { models.join(", ") }),
        ("  Requests", format!("{} active, {} waiting", status.active_requests, status.queued_requests)),
        (
            "  Cache",
            format!(
                "{} in memory, {} on the disk",
                show::bytes(status.cache.ram_used_bytes),
                show::bytes(status.cache.ssd_used_bytes)
            ),
        ),
    ]);
    Ok(ExitCode::SUCCESS)
}

pub fn hardware(context: &Context) {
    let hardware = runner_hardware::detect(&context.home);
    if context.json {
        show::json(&hardware);
        return;
    }
    let cpu = &hardware.cpu;
    let cores = match (cpu.performance_cores, cpu.efficiency_cores) {
        (Some(fast), Some(small)) => format!("{} cores, {fast} fast and {small} efficient", cpu.physical_cores),
        _ => format!("{} cores, {} threads", cpu.physical_cores, cpu.logical_cores),
    };
    let kind = if hardware.memory.unified { ", shared by CPU and GPU" } else { "" };
    let memory = &hardware.memory;
    let mut facts = vec![
        ("System", format!("{} on {}", hardware.os, hardware.arch)),
        ("CPU", format!("{} {}", paint(STRONG, &cpu.brand), paint(DIM, format!("({cores})")))),
        (
            "Memory",
            format!("{}, {} available{kind}", show::bytes(memory.total_bytes), show::bytes(memory.available_bytes)),
        ),
    ];
    for gpu in &hardware.gpus {
        let mut details = vec![format!("{:?}", gpu.backend)];
        details.extend(gpu.cores.map(|cores| format!("{cores} cores")));
        details.extend(gpu.driver_version.as_ref().map(|driver| format!("driver {driver}")));
        let memory = format!("{} of {} free", show::bytes(gpu.memory_free_bytes), show::bytes(gpu.memory_total_bytes));
        facts.push((
            "GPU",
            format!("{} {} {memory}", paint(STRONG, &gpu.name), paint(DIM, format!("({})", details.join(", ")))),
        ));
    }
    if hardware.gpus.is_empty() {
        facts.push(("GPU", "none that the runner can use".into()));
    }
    let links =
        hardware.gpu_links.iter().map(|link| format!("{}–{} ({} lanes)", link.from, link.to, link.nvlink_lanes));
    let links: Vec<_> = links.collect();
    if !links.is_empty() {
        facts.push(("NVLink", links.join(", ")));
    }
    let ports: Vec<_> = hardware.thunderbolt.iter().map(|port| format!("{} ({})", port.name, port.device)).collect();
    if !ports.is_empty() {
        facts.push(("Thunderbolt", ports.join(", ")));
    }
    if let Some(storage) = &hardware.storage {
        facts.push((
            "Disk",
            format!("{} of {} free", show::bytes(storage.free_bytes), show::bytes(storage.total_bytes)),
        ));
    }
    show::facts(&facts);
}

pub async fn activity(context: &Context, range: &str) -> Result<()> {
    let answer = context.connect().await?.get(&format!("/activity?range={range}&recent=0")).await?;
    if context.json {
        show::json(&answer);
        return Ok(());
    }
    let summary: ActivitySummary = serde_json::from_value(answer)?;
    if summary.requests == 0 {
        show::note(format!("No requests in the last {range}."));
        return Ok(());
    }
    let most = summary.timeline.iter().map(|bucket| bucket.requests).max().unwrap_or(0).max(1);
    let steps = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let line: String = summary
        .timeline
        .iter()
        .map(|bucket| if bucket.requests == 0 { ' ' } else { steps[(bucket.requests * 7 / most) as usize] })
        .collect();
    show::facts(&[
        (
            "Requests",
            format!("{} ({} failed, {} cancelled)", show::count(summary.requests), summary.errors, summary.cancelled),
        ),
        ("Over time", paint(ACCENT, line)),
        (
            "Tokens read",
            format!(
                "{} ({} from the cache)",
                show::count(summary.prompt_tokens),
                show::percent(summary.cached_tokens, summary.prompt_tokens)
            ),
        ),
        ("Tokens written", show::count(summary.completion_tokens)),
        ("First token", summary.mean_ttft_ms.map_or_else(|| "–".into(), show::milliseconds)),
        ("Tokens/s", show::speed(summary.mean_decode_tps)),
    ]);
    show::line("");
    let rows: Vec<Vec<String>> = summary
        .by_model
        .iter()
        .map(|model| {
            vec![
                paint(STRONG, &model.model_id),
                show::count(model.requests),
                show::count(model.prompt_tokens),
                show::percent(model.cached_tokens, model.prompt_tokens),
                show::count(model.completion_tokens),
                model.mean_ttft_ms.map_or_else(|| "–".into(), show::milliseconds),
                show::speed(model.mean_decode_tps),
            ]
        })
        .collect();
    use Side::{Left, Right};
    let columns = [
        ("MODEL", Left),
        ("REQUESTS", Right),
        ("READ", Right),
        ("CACHED", Right),
        ("WRITTEN", Right),
        ("FIRST TOKEN", Right),
        ("TOKENS/S", Right),
    ];
    show::table(&columns, &rows);
    Ok(())
}

pub async fn cache(context: &Context, clear: bool) -> Result<()> {
    let client = context.connect().await?;
    let answer = if clear { client.delete("/cache").await? } else { client.get("/cache").await? };
    if context.json {
        show::json(&answer);
        return Ok(());
    }
    if clear {
        show::note("The cache is empty.");
        return Ok(());
    }
    let cache: CacheStats = serde_json::from_value(answer)?;
    let place =
        |used, budget| format!("{}  {} of {}", show::bar(used, budget, 24), show::bytes(used), show::bytes(budget));
    show::facts(&[
        ("Memory", place(cache.ram_used_bytes, cache.ram_budget_bytes)),
        ("Disk", place(cache.ssd_used_bytes, cache.ssd_budget_bytes)),
        (
            "Hits",
            format!(
                "{} of {} prompts",
                show::percent(cache.hits, cache.hits + cache.misses),
                show::count(cache.hits + cache.misses)
            ),
        ),
        ("Saved", format!("{} tokens", show::count(cache.total_saved_prompt_tokens))),
        ("States", show::count(cache.entry_count)),
    ]);
    Ok(())
}

pub async fn bench(context: &Context, args: Bench) -> Result<()> {
    let client = context.connect().await?;
    let request = BenchRequest {
        model: args.model,
        engine: EngineChoice::Auto,
        prompt_tokens: args.prompt_tokens,
        output_tokens: args.gen_tokens,
        repeats: args.repeats,
        concurrency: args.concurrency,
    };
    let mut live = Live::new();
    live.show("Measuring", &paint(DIM, format!("Measuring {}…", request.model)));
    let answer = tokio::select! {
        answer = client.post("/bench", &request) => answer,
        _ = tokio::signal::ctrl_c() => Err("stopped".into()),
    };
    live.clear();
    let answer = answer?;
    if context.json {
        show::json(&answer);
        return Ok(());
    }
    let result: BenchResult = serde_json::from_value(answer)?;
    show::line(format!(
        "{} {}",
        paint(STRONG, &result.model),
        paint(DIM, format!("with the {} engine", result.engine))
    ));
    let together =
        if result.concurrency > 1 { format!(", {} at the same time", result.concurrency) } else { String::new() };
    show::facts(&[
        (
            "  Requests",
            format!(
                "{} tokens read, {} written{together}",
                show::count(result.prompt_tokens.into()),
                show::count(result.output_tokens.into())
            ),
        ),
        ("  Load", if result.load_ms > 0.0 { show::milliseconds(result.load_ms) } else { "it was loaded".into() }),
        ("  First token", show::milliseconds(result.median_ttft_ms)),
        ("  Reading", format!("{:.1} tokens/s", result.median_prefill_tps)),
        ("  Writing", paint(ACCENT.bold(), format!("{:.1} tokens/s", result.median_decode_tps))),
        ("  Memory", result.peak_memory_bytes.map_or_else(|| "–".into(), show::bytes)),
        ("  Median of", format!("{} runs", result.samples.len())),
    ]);
    Ok(())
}

// ---------------------------------------------------------------- doctor

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Health {
    Good,
    Notice,
    Problem,
}

#[derive(serde::Serialize)]
struct Check {
    name: &'static str,
    health: Health,
    detail: String,
}

/// Whether this user may create files in a folder.
fn can_write(folder: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        rustix::fs::access(folder, rustix::fs::Access::WRITE_OK).is_ok()
    }
    // Only a try gives the answer on Windows. The file is gone as soon as it is closed.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const DELETE_ON_CLOSE: u32 = 0x0400_0000;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true).custom_flags(DELETE_ON_CLOSE);
        options.open(folder.join(format!("pengby-runner-{}.tmp", std::process::id()))).is_ok()
    }
    #[cfg(not(any(unix, windows)))]
    {
        folder.is_dir()
    }
}

/// Looks at everything that is needed, without changing anything.
pub async fn doctor(context: &Context) -> Result<ExitCode> {
    use Health::{Good, Notice, Problem};
    let mut checks = Vec::new();
    let mut check = |name, health, detail: String| checks.push(Check { name, health, detail });
    let home = &context.home;

    let existing = home.ancestors().find(|folder| folder.exists()).unwrap_or(home);
    if existing.is_dir() && can_write(existing) {
        let new = if existing == home { "" } else { " (it will be created)" };
        check("Home", Good, format!("{}{new}", home.display()));
    } else {
        check("Home", Problem, format!("{} cannot be written", existing.display()));
    }
    match crate::serve::token_problem(home) {
        Some(problem) => check("Token", Problem, problem),
        None if home.join("token").exists() => check("Token", Good, "only you can read it".into()),
        None => check("Token", Good, "is made when the runner starts".into()),
    }

    let client = Client::find(home).await?;
    match &client {
        Some(client) => {
            let status: Status = serde_json::from_value(client.get("/status").await?)?;
            check("Runner", Good, format!("version {} works at http://{}", status.version, status.listen));
            if status.version != env!("CARGO_PKG_VERSION") {
                check(
                    "Version",
                    Notice,
                    format!("this command has version {}; stop the runner to update it", env!("CARGO_PKG_VERSION")),
                );
            }
        }
        None => {
            let port = std::env::var("PENGBY_RUNNER_PORT").ok().and_then(|port| port.parse().ok());
            let port: u16 = port.unwrap_or(runner_server::DEFAULT_PORT);
            match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
                Ok(_) => check("Runner", Good, format!("is not running; port {port} is free")),
                Err(error) => {
                    check("Runner", Problem, format!("is not running, and port {port} cannot be used: {error}"))
                }
            }
        }
    }

    let engines = match &client {
        Some(client) => serde_json::from_value(client.get("/engines").await?["engines"].take())?,
        None => {
            let config = ManagerConfig {
                mlx: MlxConfig::default(),
                ggml: GgmlConfig::default(),
                rack: RackConfig::default(),
                ..ManagerConfig::default()
            };
            tokio::task::spawn_blocking(move || EngineManager::new(config).engines()).await?
        }
    };
    let works = engines.iter().any(|engine: &EngineStatus| engine.available);
    for engine in &engines {
        let name = match engine.kind {
            EngineKind::Mlx => "Engine mlx",
            EngineKind::Ggml => "Engine ggml",
            EngineKind::Rack => "Engine rack",
        };
        let devices =
            if engine.devices.is_empty() { String::new() } else { format!(" ({})", engine.devices.join(", ")) };
        // It is normal that a computer has only some of them.
        check(name, if engine.available { Good } else { Notice }, format!("{}{devices}", engine.detail));
    }
    if !works {
        check("Engines", Problem, "no engine works on this computer".into());
    }

    let hardware = runner_hardware::detect(existing);
    match &hardware.storage {
        Some(storage) if storage.free_bytes < 10 << 30 => {
            check("Disk", Notice, format!("only {} are free, and models are large", show::bytes(storage.free_bytes)));
        }
        Some(storage) => check("Disk", Good, format!("{} are free", show::bytes(storage.free_bytes))),
        None => check("Disk", Notice, "its free space is not known".into()),
    }

    if let Some(client) = &client {
        let ModelsResponse { models, .. } = serde_json::from_value(client.get("/models").await?)?;
        let broken = models.iter().filter_map(|entry| Some((&entry.model.id, entry.problem.as_ref()?)));
        for (id, problem) in broken {
            check("Models", Problem, format!("{id}: {problem}"));
        }
        let CatalogResponse { from_hub, .. } = serde_json::from_value(client.get("/catalog").await?)?;
        check_hub(&mut check, from_hub);
        let cluster: ClusterState = serde_json::from_value(client.get("/cluster/state").await?)?;
        for peer in cluster.peers.iter().filter(|_| cluster.enabled) {
            let online = peer.health != PeerHealth::Offline;
            check(
                "Cluster",
                if online { Good } else { Problem },
                format!("{} {}", peer.name, if online { "answers" } else { "does not answer" }),
            );
        }
    } else {
        let hub = HubClient::new(HubConfig::from_env())?;
        let catalog = tokio::time::timeout(Duration::from_secs(10), hub.catalog()).await;
        check_hub(&mut check, catalog.is_ok_and(|(origin, _)| origin == CatalogOrigin::Hub));
    }

    let healthy = checks.iter().all(|check| check.health != Problem);
    if context.json {
        show::json(&json!({"healthy": healthy, "checks": checks}));
    } else {
        let widest = checks.iter().map(|check| check.name.len()).max().unwrap_or(0);
        for Check { name, health, detail } in &checks {
            let sign = match health {
                Good => paint(GOOD, "✓"),
                Notice => paint(WARN, "!"),
                Problem => paint(BAD, "✗"),
            };
            show::line(format!("{sign} {name:widest$}  {detail}"));
        }
        show::line(if healthy {
            paint(GOOD, "\nEverything the runner needs is there.")
        } else {
            paint(BAD, "\nThe runner cannot work like this.")
        });
    }
    Ok(if healthy { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

fn check_hub(check: &mut impl FnMut(&'static str, Health, String), answers: bool) {
    if answers {
        check("Pengby Hub", Health::Good, "answers".into());
    } else {
        check("Pengby Hub", Health::Notice, "does not answer; the list that came with the runner is used".into());
    }
}
