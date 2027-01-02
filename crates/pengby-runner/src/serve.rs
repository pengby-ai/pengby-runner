//! `serve`: the runner itself.

use crate::args::{Engine, Keep, Serve};
use crate::show::{self, ACCENT, DIM, STRONG, WARN, paint};
use crate::{Result, browse};
use runner_cluster::ChildProgram;
use runner_engine::{LaunchConfig, WorkerKind};
use runner_protocol::manage::EngineChoice;
use runner_server::{Overrides, Server, ServerConfig, load_token};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The program that this process was started from. It also does the work of split models.
fn program() -> std::io::Result<ChildProgram> {
    let words = |words: &[&str]| words.iter().map(|word| (*word).to_owned()).collect();
    Ok(ChildProgram {
        program: std::env::current_exe()?,
        worker_args: words(&["cluster", "worker", "--owned", "--listen"]),
        engine_args: words(&["cluster", "engine"]),
    })
}

pub fn config(home: PathBuf, args: &Serve) -> Result<ServerConfig> {
    let mut config = ServerConfig::new(home, program()?);
    config.listen = SocketAddr::new(args.host, args.port);
    config.require_token = !args.no_auth;
    config.names.clone_from(&args.allow_host);
    config.idle_exit = args.idle_exit;
    // An empty variable in a service file stands for no model.
    let preload = args.preload.iter().map(|model| model.trim()).filter(|model| !model.is_empty());
    config.preload = preload.map(str::to_owned).collect();
    if let Some(dir) = &args.models_dir {
        config.models_dir = std::path::absolute(dir)?;
    }
    let (engine, kind) = match args.engine {
        Some(Engine::Own(choice)) => (Some(choice), None),
        Some(Engine::Worker(kind)) => (Some(EngineChoice::Rack), Some(kind)),
        None => (None, None),
    };
    config.worker.kind = kind.unwrap_or_default();
    config.worker.key.clone_from(&args.vllm_key);
    if let Some(kind) = kind.filter(|_| args.vllm_url.is_none()) {
        // The runner starts one for each model.
        let program = match kind {
            WorkerKind::Vllm => std::env::var_os("PENGBY_RUNNER_VLLM_PROGRAM").unwrap_or_else(|| "vllm".into()),
            WorkerKind::Sglang => std::env::var_os("PENGBY_RUNNER_SGLANG_PYTHON").unwrap_or_else(|| "python3".into()),
        };
        config.worker.launch = Some(LaunchConfig::new(program));
    }
    config.overrides = Overrides {
        engine,
        keep_alive_seconds: args.keep_alive.map(|Keep(time)| time.map_or(-1, |time| time.as_secs() as i64)),
        hub_url: args.hub_url.clone(),
        worker_url: args.vllm_url.clone(),
        ..Overrides::default()
    };
    if let Some(slots) = args.parallel {
        (config.ggml.slots, config.mlx.slots, config.rack.slots) = (slots, slots, slots);
    }
    if let Some(tokens) = args.context {
        config.ggml.context_length = Some(tokens);
        config.mlx.context_length = Some(tokens);
        config.rack.context_length = Some(tokens);
    }
    (config.ggml.kv_precision, config.rack.kv_precision) = (args.kv_precision, args.kv_precision);
    if let Some(name) = &args.name {
        config.cluster.name.clone_from(name);
    }
    config.cluster.listen.set_port(args.cluster_port);
    config.cluster.worker_port = args.worker_port;
    config.cluster.discovery = !args.no_discovery;
    Ok(config)
}

/// The address that this computer itself can use.
fn local(address: SocketAddr) -> SocketAddr {
    let ip = match address.ip() {
        ip if !ip.is_unspecified() => ip,
        std::net::IpAddr::V4(_) => std::net::Ipv4Addr::LOCALHOST.into(),
        std::net::IpAddr::V6(_) => std::net::Ipv6Addr::LOCALHOST.into(),
    };
    SocketAddr::new(ip, address.port())
}

pub async fn serve(home: &Path, args: &Serve, json: bool) -> Result<()> {
    let config = config(home.to_path_buf(), args)?;
    // Whoever reads below that the runner is ready may end it at once.
    let mut signals = Signals::new();
    let server = Server::start(config).await?;
    let url = format!("http://{}", local(server.address()));
    if json {
        show::json(&serde_json::json!({"url": url, "home": home, "pid": std::process::id()}));
    } else {
        show::note(format!("{} {}", paint(ACCENT.bold(), "Pengby Model Runner"), env!("CARGO_PKG_VERSION")));
        show::note(format!("  {}  {}", paint(DIM, "Dashboard"), paint(STRONG, format!("{url}/ui"))));
        show::note(format!("  {}       {url}/v1", paint(DIM, "APIs")));
        show::note(format!("  {}      {}", paint(DIM, "Token"), home.join("token").display()));
        if args.no_auth {
            show::note(paint(WARN, "  Every program on this computer can use the runner without the token."));
        } else if !server.address().ip().is_loopback() {
            show::note(paint(WARN, "  Other computers can connect, and nothing encrypts it. Use a network you trust."));
        }
        show::note(paint(DIM, "  Ctrl-C ends it."));
    }
    let stop = server.stopper();
    tokio::spawn(async move {
        signals.next().await;
        stop.cancel();
        // Whoever is in a hurry asks twice.
        signals.next().await;
        std::process::exit(130);
    });
    if args.open {
        let client = crate::client::Client::find(home).await?.ok_or("the runner does not answer")?;
        browse(&client, false).await?;
    }
    Ok(server.wait().await?)
}

/// Ctrl-C, or what a service manager sends. On Windows also Ctrl-Break, and the end of the console
/// window or of the whole system. Nothing is missed from the moment this exists, even if nobody
/// waits yet.
struct Signals {
    #[cfg(unix)]
    known: Option<[tokio::signal::unix::Signal; 2]>,
    #[cfg(windows)]
    known: Option<(
        tokio::signal::windows::CtrlC,
        tokio::signal::windows::CtrlBreak,
        tokio::signal::windows::CtrlClose,
        tokio::signal::windows::CtrlShutdown,
    )>,
}

impl Signals {
    fn new() -> Self {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let known = signal(SignalKind::interrupt()).and_then(|a| Ok([a, signal(SignalKind::terminate())?]));
            Self { known: known.ok() }
        }
        #[cfg(windows)]
        {
            use tokio::signal::windows::{ctrl_break, ctrl_c, ctrl_close, ctrl_shutdown};
            let known = || std::io::Result::Ok((ctrl_c()?, ctrl_break()?, ctrl_close()?, ctrl_shutdown()?));
            Self { known: known().ok() }
        }
        #[cfg(not(any(unix, windows)))]
        Self {}
    }

    async fn next(&mut self) {
        #[cfg(unix)]
        {
            let Some([interrupt, end]) = &mut self.known else { return std::future::pending().await };
            tokio::select! {
                _ = interrupt.recv() => {}
                _ = end.recv() => {}
            }
        }
        #[cfg(windows)]
        {
            let Some((interrupt, stop, close, shutdown)) = &mut self.known else {
                return std::future::pending().await;
            };
            tokio::select! {
                _ = interrupt.recv() => {}
                _ = stop.recv() => {}
                _ = close.recv() => {}
                _ = shutdown.recv() => {}
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
}

/// Shares the devices of this computer until the process ends.
pub fn worker(listen: &str, owned: bool) -> Result<()> {
    let address: SocketAddr =
        listen.parse().map_err(|_| format!("`{listen}` is not an address such as 127.0.0.1:11442"))?;
    if owned {
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
            runner_engine::ggml::end_sharing();
        });
    } else {
        show::note(format!("Sharing the devices of this computer at {}", paint(STRONG, address)));
        if !address.ip().is_loopback() {
            show::note(paint(WARN, "Everyone who reaches this address can use them, and nothing is encrypted."));
        }
    }
    Err(runner_engine::ggml::share_devices(&address.to_string())
        .err()
        .map_or_else(|| "the worker has ended".into(), Into::into))
}

/// The token in the home folder, if there is one.
pub fn token_problem(home: &Path) -> Option<String> {
    let path = home.join("token");
    if !path.exists() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).ok()?.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            return Some(format!("{} can be read by others (mode {mode:o})", path.display()));
        }
    }
    load_token(&path).err().map(|error| error.to_string())
}

pub const GRACE: Duration = Duration::from_secs(20);
