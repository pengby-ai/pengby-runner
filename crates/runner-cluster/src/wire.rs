//! What runners say to each other. Fields that are added later need a default.

use crate::node::NodeSnapshot;
use runner_engine::{EmbedRequest, EngineError, EngineEvent, GenerateRequest};
use runner_protocol::manage::InstalledModel;
use serde::{Deserialize, Serialize};

pub const STATE: &str = "/peer/v1/state";
pub const GENERATE: &str = "/peer/v1/generate";
pub const EMBED: &str = "/peer/v1/embed";
pub const GOODBYE: &str = "/peer/v1/goodbye";
pub const MODELS: &str = "/peer/v1/models";

/// Sent every half second. The answer has the same form.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct State {
    pub name: String,
    /// Where the sender accepts connections.
    pub port: u16,
    pub snapshot: NodeSnapshot,
    /// All addresses at which the sender accepts connections, if it knows them. One of them may
    /// be a faster way to it than the one in use.
    #[serde(default)]
    pub addresses: Vec<String>,
    /// The other computers that the sender trusts.
    #[serde(default)]
    pub peers: Vec<Introduction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Introduction {
    pub fingerprint: String,
    pub name: String,
    pub addresses: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Generate {
    pub model: String,
    pub request: GenerateRequest,
    /// The sender understands the parts of a call. Without this it only gets whole ones.
    #[serde(default)]
    pub call_parts: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Embed {
    pub model: String,
    pub request: EmbedRequest,
}

/// One line of the answer to [`Generate`].
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Line {
    Event(EngineEvent),
    Error(EngineError),
}

/// What comes with every status that is not a success.
#[derive(Debug, Serialize, Deserialize)]
pub struct Refusal {
    pub message: String,
    /// Set if the reason lies in the model or in the request.
    #[serde(default)]
    pub error: Option<EngineError>,
}

/// Offers a model. All of its files have a hash.
#[derive(Debug, Serialize, Deserialize)]
pub struct Offer {
    pub model: InstalledModel,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Accepted {
    pub transfer: String,
    /// How much of each file is there already.
    pub received: Vec<u64>,
    /// Nothing needs to be sent.
    pub installed: bool,
}

/// The first line of a connection to a worker. Connections with the same session share one.
#[derive(Debug, Serialize, Deserialize)]
pub struct WorkerHello {
    pub session: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WorkerReady {
    #[serde(default)]
    pub error: Option<String>,
}
