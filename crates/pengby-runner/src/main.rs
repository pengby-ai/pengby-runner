//! `pengby-runner`: runs open models on your own computers.

mod args;
mod client;
mod cluster;
mod info;
mod models;
mod run;
mod serve;
mod show;
#[cfg(windows)]
mod win32;

use args::{CacheAction, Cli, ClusterAction, Command};
use clap::Parser;
use client::Client;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub type Result<T, E = Box<dyn std::error::Error + Send + Sync>> = std::result::Result<T, E>;

/// What every command gets.
pub struct Context {
    pub home: PathBuf,
    pub json: bool,
}

impl Context {
    pub async fn connect(&self) -> Result<Client> {
        Client::connect(&self.home).await
    }

    /// The runner, for commands that make no sense without one.
    pub async fn running(&self) -> Result<Client> {
        Client::find(&self.home).await?.ok_or_else(|| "the runner is not running".into())
    }
}

/// Shows the dashboard in the browser, or only its address.
pub async fn browse(client: &Client, print: bool) -> Result<()> {
    let ticket = client.post("/ui/ticket", &serde_json::json!({})).await?;
    let url = ticket["url"].as_str().ok_or("the runner did not send an address")?;
    if print {
        show::line(url);
        return Ok(());
    }
    if opens(url).await {
        show::note("The dashboard is open in your browser.");
    } else {
        show::note("No browser could be started. This address works once, for one minute:");
        show::line(url);
    }
    Ok(())
}

/// Hands an address to the browser. It never goes through a shell, where `?` and `&` have a meaning.
async fn opens(url: &str) -> bool {
    let (program, first) = if cfg!(target_os = "macos") {
        ("open", None)
    } else if cfg!(windows) {
        ("rundll32", Some("url.dll,FileProtocolHandler"))
    } else {
        ("xdg-open", None)
    };
    let mut command = tokio::process::Command::new(program);
    command.args(first).arg(url);
    let quiet = std::process::Stdio::null;
    let Ok(mut started) = command.stdin(quiet()).stdout(quiet()).stderr(quiet()).spawn() else { return false };
    // Some systems keep this program until the browser is closed again.
    let patience = std::time::Duration::from_secs(5);
    match tokio::time::timeout(patience, started.wait()).await {
        Ok(status) => status.is_ok_and(|status| status.success()),
        Err(_) => true,
    }
}

fn log(command: &Command) {
    let default = match command {
        Command::Serve(_) => "warn,runner_server=info,runner_cluster=info,runner_store=info,runner_engine=info",
        // The parent keeps the last line that its worker has written.
        _ => "error",
    };
    let filter = tracing_subscriber::EnvFilter::try_from_env("PENGBY_RUNNER_LOG");
    let filter = filter.unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default));
    let colors = std::io::IsTerminal::is_terminal(&std::io::stderr()) && std::env::var_os("NO_COLOR").is_none();
    // Standard output is for results only. An engine even speaks to its parent there.
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(colors)
        // Whoever read standard error may be gone. Complaining about that there would panic.
        .log_internal_errors(false)
        .init();
}

async fn execute(cli: Cli) -> Result<ExitCode> {
    // The variable may be set to nothing.
    let home = cli.home.filter(|home| !home.as_os_str().is_empty()).or_else(runner_store::default_home);
    let home = home.ok_or("there is no home folder; choose a folder with --home or PENGBY_RUNNER_HOME")?;
    let home = std::path::absolute(home)?;
    let context = Context { home, json: cli.json };
    match cli.command {
        Command::Serve(args) => serve::serve(&context.home, &args, context.json).await?,
        Command::Run(args) => run::run(&context, args).await?,
        Command::Pull { model, format } => models::pull(&context, &model, format).await?,
        Command::Catalog { search } => models::catalog(&context, search.as_deref()).await?,
        Command::Ls => models::list(&context).await?,
        Command::Ps => models::loaded(&context).await?,
        Command::Rm { model, format } => models::remove(&context, &model, format).await?,
        Command::Unload { model } => models::unload(&context, &model).await?,
        Command::Import { path, name, mmproj, copy } => {
            models::import(&context, &path, name, mmproj.as_deref(), copy).await?;
        }
        Command::Send { model, to } => models::send(&context, &model, &to).await?,
        Command::Status => return info::status(&context).await,
        Command::Hardware => info::hardware(&context),
        Command::Activity { range } => info::activity(&context, &range).await?,
        Command::Cache { action } => info::cache(&context, matches!(action, Some(CacheAction::Clear))).await?,
        Command::Bench(args) => info::bench(&context, args).await?,
        Command::Cluster { action: Some(ClusterAction::Worker { listen, owned }) } => {
            tokio::task::spawn_blocking(move || serve::worker(&listen, owned)).await??;
        }
        Command::Cluster { action: Some(ClusterAction::Engine) } => {
            runner_engine::isolated::serve(tokio::io::stdin(), tokio::io::stdout()).await;
        }
        Command::Cluster { action } => cluster::cluster(&context, action.unwrap_or(ClusterAction::Status)).await?,
        Command::Cloud { action } => cluster::cloud(&context, action.unwrap_or(args::CloudAction::Status)).await?,
        Command::Open { print } => browse(&context.connect().await?, print).await?,
        Command::Doctor => return info::doctor(&context).await,
        Command::Stop => stop(&context).await?,
        Command::Version if context.json => show::json(&serde_json::json!({"version": env!("CARGO_PKG_VERSION")})),
        Command::Version => show::line(format!("pengby-runner {}", env!("CARGO_PKG_VERSION"))),
    }
    Ok(ExitCode::SUCCESS)
}

async fn stop(context: &Context) -> Result<()> {
    let Some(client) = Client::find(&context.home).await? else {
        show::note("The runner is not running.");
        return Ok(());
    };
    client.post("/shutdown", &serde_json::json!({})).await?;
    let began = std::time::Instant::now();
    while Client::find(&context.home).await?.is_some() || is_locked(&context.home) {
        if began.elapsed() > serve::GRACE {
            return Err("the runner still finishes its work".into());
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    show::note("The runner has stopped.");
    Ok(())
}

/// Whether a runner that no longer answers still saves something.
fn is_locked(home: &Path) -> bool {
    std::env::var_os("PENGBY_RUNNER_URL").is_none() && runner_server::is_in_use(home)
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    log(&cli.command);
    match execute(cli).await {
        Ok(code) => code,
        Err(error) => {
            show::note(format!("{} {error}", show::paint(show::BAD.bold(), "Error:")));
            ExitCode::FAILURE
        }
    }
}
