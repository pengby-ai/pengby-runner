//! What can be written on the command line.

use clap::{Args, Parser, Subcommand};
use runner_engine::KvPrecision;
use runner_protocol::manage::{ModelFormat, Placement};
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::time::Duration;

const HOME: &str = if cfg!(windows) {
    r"Where the runner keeps its models, settings and token [default: %LOCALAPPDATA%\pengby\runner]"
} else {
    "Where the runner keeps its models, settings and token [default: ~/.local/share/pengby/runner]"
};

/// Runs open models on your own computers.
///
/// Programs reach the models through APIs in the style of OpenAI, Anthropic and Ollama, and people
/// through this command or the dashboard, which `pengby-runner open` shows.
#[derive(Parser)]
#[command(name = "pengby-runner", version, propagate_version = false, disable_help_subcommand = true, styles = crate::show::HELP)]
pub struct Cli {
    #[arg(long, global = true, help = HOME, env = "PENGBY_RUNNER_HOME", hide_env_values = true, value_name = "FOLDER")]
    pub home: Option<PathBuf>,
    /// Print the result as JSON
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Start the runner and keep it in the foreground
    Serve(Box<Serve>),
    /// Talk to a model, or ask it one thing
    Run(Run),
    /// Download a model from Pengby Hub or Hugging Face
    Pull {
        /// A name from the catalog, or `hf:owner/repository`
        model: String,
        /// Take this format instead of the best one for this computer
        #[arg(long, value_parser = format)]
        format: Option<ModelFormat>,
    },
    /// Show the models of Pengby Hub and how well they fit here
    Catalog {
        /// Only show models with this in their name or abilities
        search: Option<String>,
    },
    /// Show the installed models
    #[command(visible_alias = "list")]
    Ls,
    /// Show the models that are in memory
    Ps,
    /// Delete a model
    Rm {
        model: String,
        /// Only delete the copy in this format
        #[arg(long, value_parser = format)]
        format: Option<ModelFormat>,
    },
    /// Take a model out of memory
    Unload { model: String },
    /// Install a model that is already on this computer
    Import {
        /// A GGUF file, or a folder in MLX format
        path: PathBuf,
        /// What to call it. The default follows the file name
        #[arg(long)]
        name: Option<String>,
        /// The GGUF file that lets the model see images. One in the same folder is found if you import the folder
        #[arg(long, value_name = "PATH")]
        mmproj: Option<PathBuf>,
        /// Copy the files instead of linking to them
        #[arg(long)]
        copy: bool,
    },
    /// Copy a model to another computer of the cluster
    Send {
        model: String,
        /// The name of the computer
        #[arg(long, value_name = "PEER")]
        to: String,
    },
    /// Show whether the runner works, and on what
    Status,
    /// Show what this computer has for running models
    Hardware,
    /// Count requests, tokens and speeds
    Activity {
        #[arg(long, default_value = "24h", value_parser = ["24h", "7d", "30d"])]
        range: String,
    },
    /// Show the prompt cache, or empty it
    Cache {
        #[command(subcommand)]
        action: Option<CacheAction>,
    },
    /// Measure how fast a model is
    Bench(Bench),
    /// Let several computers work together
    Cluster {
        #[command(subcommand)]
        action: Option<ClusterAction>,
    },
    /// Reach the models of this computer through Pengby Cloud
    Cloud {
        #[command(subcommand)]
        action: Option<CloudAction>,
    },
    /// Show the dashboard in the browser
    Open {
        /// Print its address, which works once and for one minute
        #[arg(long)]
        print: bool,
    },
    /// Look for problems
    Doctor,
    /// End the runner
    Stop,
    /// Show the version
    Version,
}

#[derive(Args)]
pub struct Serve {
    /// The address to listen at. Other computers can only connect if it is not 127.0.0.1
    #[arg(long, env = "PENGBY_RUNNER_HOST", default_value = "127.0.0.1", value_parser = host)]
    pub host: IpAddr,
    #[arg(long, env = "PENGBY_RUNNER_PORT", default_value_t = runner_server::DEFAULT_PORT)]
    pub port: u16,
    /// Where the models are [default: `models` in the home folder]
    #[arg(long, env = "PENGBY_RUNNER_MODELS_DIR", value_name = "FOLDER")]
    pub models_dir: Option<PathBuf>,
    /// The catalog to use instead of Pengby Hub
    #[arg(long, env = "PENGBY_RUNNER_HUB_URL", value_name = "URL")]
    pub hub_url: Option<String>,
    /// auto, mlx, ggml or rack. With vllm or sglang, such a server runs the models
    #[arg(long, env = "PENGBY_RUNNER_ENGINE", value_name = "ENGINE")]
    pub engine: Option<Engine>,
    /// A vLLM or SGLang server that already runs
    #[arg(long, env = "PENGBY_RUNNER_VLLM_URL", value_name = "URL")]
    pub vllm_url: Option<String>,
    /// The key of that server
    #[arg(long, env = "PENGBY_RUNNER_VLLM_KEY", value_name = "KEY", hide_env_values = true)]
    pub vllm_key: Option<String>,
    /// How long an unused model stays loaded, such as 10m, or `forever`
    #[arg(long, env = "PENGBY_RUNNER_KEEP_ALIVE", value_name = "TIME", value_parser = keep_alive)]
    pub keep_alive: Option<Keep>,
    /// End the runner after this time without requests. 0 keeps it running
    #[arg(long, env = "PENGBY_RUNNER_IDLE_EXIT", value_name = "TIME", value_parser = duration)]
    pub idle_exit: Option<Duration>,
    /// Requests that one model answers at the same time
    #[arg(long, visible_alias = "slots", env = "PENGBY_RUNNER_PARALLEL", value_name = "N", value_parser = clap::value_parser!(u32).range(1..=256))]
    pub parallel: Option<u32>,
    /// Tokens that each of these requests can have [default: as many as fit]
    #[arg(long, visible_alias = "ctx-size", env = "PENGBY_RUNNER_CONTEXT", value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(256..))]
    pub context: Option<u32>,
    /// How exactly GGUF models remember the conversation: f16, or q8 or q4 to save memory
    /// [default: q8 for long contexts and large models, otherwise f16]
    #[arg(long, env = "PENGBY_RUNNER_KV_PRECISION", value_name = "PRECISION", value_parser = kv_precision)]
    pub kv_precision: Option<KvPrecision>,
    /// Load this model at the start. Until then `/health` answers 503, and if it fails the runner ends.
    /// Can be given more than once
    #[arg(long, env = "PENGBY_RUNNER_PRELOAD", value_name = "MODEL", value_delimiter = ',')]
    pub preload: Vec<String>,
    /// A further name under which browsers may open the dashboard
    #[arg(long, env = "PENGBY_RUNNER_ALLOWED_HOSTS", value_name = "NAME", value_delimiter = ',')]
    pub allow_host: Vec<String>,
    /// How this computer is called in the cluster [default: its host name]
    #[arg(long, env = "PENGBY_RUNNER_NAME", value_name = "NAME")]
    pub name: Option<String>,
    /// Where paired computers connect to, if the cluster is on
    #[arg(long, env = "PENGBY_RUNNER_CLUSTER_PORT", default_value_t = runner_cluster::DEFAULT_CLUSTER_PORT)]
    pub cluster_port: u16,
    /// Used on this computer only, when it runs a part of a model
    #[arg(long, env = "PENGBY_RUNNER_WORKER_PORT", default_value_t = runner_cluster::DEFAULT_WORKER_PORT)]
    pub worker_port: u16,
    /// Do not look for other computers, and do not show this one to them
    #[arg(long)]
    pub no_discovery: bool,
    /// Show the dashboard as soon as the runner works
    #[arg(long)]
    pub open: bool,
    /// Accept requests from this computer without the token
    #[arg(long)]
    pub no_auth: bool,
}

#[derive(Args)]
pub struct Run {
    pub model: String,
    /// The question. Without one, a conversation begins
    pub prompt: Vec<String>,
    /// Instructions for the model
    #[arg(long, value_name = "TEXT")]
    pub system: Option<String>,
    #[arg(long, value_name = "NUMBER")]
    pub temperature: Option<f32>,
    /// The longest answer
    #[arg(long, value_name = "TOKENS")]
    pub max_tokens: Option<u32>,
    /// Whether the model thinks before it answers, if it can
    #[arg(long, value_name = "BOOL", num_args = 0..=1, default_missing_value = "true")]
    pub think: Option<bool>,
}

#[derive(Args)]
pub struct Bench {
    pub model: String,
    #[arg(long, default_value_t = 512, value_name = "N")]
    pub prompt_tokens: u32,
    #[arg(long, default_value_t = 128, value_name = "N")]
    pub gen_tokens: u32,
    /// Requests at the same time
    #[arg(long, default_value_t = 1, value_name = "N")]
    pub concurrency: u32,
    #[arg(long, default_value_t = 3, value_name = "N")]
    pub repeats: u32,
}

#[derive(Subcommand)]
pub enum CacheAction {
    /// Delete everything that is cached
    Clear,
}

#[derive(Subcommand)]
pub enum ClusterAction {
    /// Show all computers of the cluster
    Status,
    /// Accept connections from paired computers
    On,
    /// Stop working with other computers
    Off,
    /// Show runners in this network
    Discover,
    /// Show a PIN, or pair with the computer that shows one
    Pair {
        /// The other computer: `host:port`, or its name if it was discovered
        target: Option<String>,
        /// The PIN that it shows. Without it, this command asks
        #[arg(long, requires = "target")]
        pin: Option<String>,
    },
    /// End the trust between this computer and another one
    Unpair { peer: String },
    /// Show or choose where a model runs
    Placement {
        #[arg(requires = "place")]
        model: Option<String>,
        /// auto, local, split-pipeline or split-tensor
        place: Option<Placement>,
    },
    /// Share the GPUs of this computer directly, in a network where everyone is trusted
    Worker {
        /// This connection is neither encrypted nor protected
        #[arg(long, value_name = "HOST:PORT", default_value_t = format!("127.0.0.1:{}", runner_cluster::DEFAULT_WORKER_PORT))]
        listen: String,
        /// Ends with the standard input, which its parent holds.
        #[arg(long, hide = true)]
        owned: bool,
    },
    /// Runs one model for the runner, which speaks to it through the standard input and output.
    #[command(hide = true)]
    Engine,
}

#[derive(Subcommand)]
pub enum CloudAction {
    /// Show the connection to Pengby Cloud
    Status,
    /// Connect to an endpoint
    Join {
        /// Its address, which begins with wss://
        url: String,
        /// The key of the endpoint. Without it, this command asks
        #[arg(long, env = "PENGBY_RUNNER_CLOUD_KEY", hide_env_values = true)]
        key: Option<String>,
        /// Share only this model. Can be repeated
        #[arg(long = "model", value_name = "MODEL")]
        models: Vec<String>,
    },
    /// Disconnect and forget the endpoint
    Leave,
    /// Disconnect for now
    Pause,
    /// Connect again
    Resume,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    Own(runner_protocol::manage::EngineChoice),
    Worker(runner_engine::WorkerKind),
}

impl std::str::FromStr for Engine {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        if let Ok(kind) = text.parse() {
            return Ok(Self::Worker(kind));
        }
        let unknown = |_| format!("unknown engine `{text}`; expected auto, mlx, ggml, rack, vllm or sglang");
        text.parse().map(Self::Own).map_err(unknown)
    }
}

/// How long unused models stay. `None` is forever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Keep(pub Option<Duration>);

fn format(text: &str) -> Result<ModelFormat, String> {
    match text.to_ascii_lowercase().as_str() {
        "gguf" => Ok(ModelFormat::Gguf),
        "mlx" => Ok(ModelFormat::Mlx),
        _ => Err("expected gguf or mlx".into()),
    }
}

fn kv_precision(text: &str) -> Result<KvPrecision, String> {
    match text.to_ascii_lowercase().as_str() {
        "f16" => Ok(KvPrecision::F16),
        "q8" => Ok(KvPrecision::Q8),
        "q4" => Ok(KvPrecision::Q4),
        _ => Err("expected f16, q8 or q4".into()),
    }
}

fn host(text: &str) -> Result<IpAddr, String> {
    match text {
        "localhost" => Ok(Ipv4Addr::LOCALHOST.into()),
        _ => text.trim_matches(['[', ']']).parse().map_err(|_| "expected an IP address, such as 0.0.0.0".into()),
    }
}

fn duration(text: &str) -> Result<Duration, String> {
    let problem = || "expected a time such as 90s, 10m or 1h".to_owned();
    let digits = text.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let unit = match &text[digits.len()..] {
        "" | "s" => 1,
        "m" | "min" => 60,
        "h" => 3600,
        "d" => 86400,
        _ => return Err(problem()),
    };
    let number: u64 = digits.parse().map_err(|_| problem())?;
    number.checked_mul(unit).filter(|seconds| *seconds < 1 << 32).map(Duration::from_secs).ok_or_else(problem)
}

fn keep_alive(text: &str) -> Result<Keep, String> {
    if matches!(text, "forever" | "-1") { Ok(Keep(None)) } else { duration(text).map(|time| Keep(Some(time))) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use runner_protocol::manage::EngineChoice;

    #[test]
    fn the_definition_is_sound() {
        Cli::command().debug_assert();
    }

    #[test]
    fn times_and_engines_are_understood() {
        assert_eq!(duration("90"), Ok(Duration::from_secs(90)));
        assert_eq!(duration("2h"), Ok(Duration::from_secs(7200)));
        for wrong in ["", "m", "-5m", "1 h", "5é", "99999999999h", "1.5h"] {
            assert!(duration(wrong).is_err(), "{wrong}");
        }
        assert_eq!((keep_alive("forever"), keep_alive("0")), (Ok(Keep(None)), Ok(Keep(Some(Duration::ZERO)))));
        assert_eq!("rack".parse(), Ok(Engine::Own(EngineChoice::Rack)));
        assert_eq!("vllm".parse(), Ok(Engine::Worker(runner_engine::WorkerKind::Vllm)));
        assert!("cuda".parse::<Engine>().unwrap_err().contains("sglang"));
    }

    #[test]
    fn a_model_gets_the_wanted_room() {
        let serve = |args: &[&str]| {
            let cli = Cli::try_parse_from([&["pengby-runner", "serve", "--home", "/x"], args].concat())?;
            let Command::Serve(serve) = cli.command else { panic!("this is `serve`") };
            Ok::<_, clap::Error>(crate::serve::config("/x".into(), &serve).unwrap())
        };
        let config =
            serve(&["--slots", "3", "--ctx-size", "8192", "--kv-precision", "q8", "--idle-exit", "0"]).unwrap();
        assert_eq!((config.ggml.slots, config.mlx.slots, config.rack.slots), (3, 3, 3));
        for context in [config.ggml.context_length, config.mlx.context_length, config.rack.context_length] {
            assert_eq!(context, Some(8192));
        }
        assert_eq!(
            (config.ggml.kv_precision, config.rack.kv_precision),
            (Some(KvPrecision::Q8), Some(KvPrecision::Q8))
        );
        assert_eq!(config.idle_exit, Some(Duration::ZERO));
        // The older names of the same options.
        let config = serve(&["--parallel", "2", "--context", "512"]).unwrap();
        assert_eq!((config.ggml.slots, config.ggml.context_length), (2, Some(512)));
        // Servers for many users have more slots, unless someone wants another number.
        let config = serve(&[]).unwrap();
        assert_eq!((config.ggml.kv_precision, config.rack.slots > config.ggml.slots), (None, true));
        assert!(config.preload.is_empty());
        let config = serve(&["--preload", "a:1,b", "--preload", "hf:c/d", "--preload", ""]).unwrap();
        assert_eq!(config.preload, ["a:1", "b", "hf:c/d"]);
        for wrong in [["--slots", "0"], ["--ctx-size", "1"], ["--kv-precision", "q5"]] {
            assert!(serve(&wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn options_work_before_and_after_the_command() {
        let cli = Cli::try_parse_from(["pengby-runner", "bench", "m", "--gen-tokens", "9", "--json", "--home", "/x"])
            .unwrap();
        assert!(cli.json && cli.home == Some("/x".into()));
        assert!(matches!(cli.command, Command::Bench(Bench { gen_tokens: 9, prompt_tokens: 512, .. })));
        assert!(Cli::try_parse_from(["pengby-runner", "cluster", "pair", "--pin", "123456"]).is_err());
        assert!(Cli::try_parse_from(["pengby-runner", "cluster", "placement", "m"]).is_err());
        let Command::Run(run) = Cli::try_parse_from(["pengby-runner", "run", "m", "two", "words"]).unwrap().command
        else {
            panic!("this is `run`")
        };
        assert_eq!((run.prompt.join(" ").as_str(), run.think), ("two words", None));
    }
}
