//! Picks the computer that answers a request soonest.
//!
//! For each computer that has the model, this estimates in seconds how long the answer takes:
//! loading the model, waiting for a slot, computing the part of the prompt that is not cached
//! there, and writing the answer at the speed that was measured. The smallest time wins.

use crate::node::ModelBrief;
use runner_engine::{ChatPrompt, Prompt};
use std::collections::VecDeque;
use std::hash::{BuildHasher, DefaultHasher, Hash, Hasher, RandomState};
use std::sync::{Mutex, PoisonError};

use runner_protocol::manage::SplitKind;

/// Bytes of a prompt that are compared as one, about 64 tokens.
const BLOCK: usize = 256;
/// Prompts can be longer. This much is enough to tell which one it continues.
const MAX_BLOCKS: usize = 8192;
/// How many earlier prompts are remembered.
const REMEMBERED: usize = 1024;
const BYTES_PER_TOKEN: f64 = 4.0;

/// Assumed until there is a measurement.
const DECODE_TPS: f64 = 30.0;
/// Reading is faster than writing by about this factor.
const PREFILL_FACTOR: f64 = 15.0;
const LOAD_BYTES_PER_SECOND: f64 = 2e9;
/// The length of a typical answer.
const ANSWER_TOKENS: f64 = 300.0;
/// Another computer has to be this much faster to be worth the detour.
const DETOUR: f64 = 0.05;

/// Where a request goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Route {
    Local,
    /// To the peer with this certificate.
    Peer(String),
    /// To all computers together.
    Split(SplitKind),
}

/// What this computer knows about itself and the model.
pub type LocalView = Option<ModelBrief>;

/// The beginning of a prompt as a list of hashes. Each covers everything up to its block, so
/// two prompts share as much as their lists do. The text cannot be recovered from them, and
/// they never leave the process.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PromptKey {
    blocks: Vec<u64>,
    bytes: usize,
}

impl PromptKey {
    fn shared_blocks(&self, other: &Self) -> usize {
        self.blocks.iter().zip(&other.blocks).take_while(|(a, b)| a == b).count()
    }

    fn tokens(&self) -> f64 {
        self.bytes as f64 / BYTES_PER_TOKEN
    }
}

/// Remembers which computer has seen which prompts.
#[derive(Default)]
pub struct Affinity {
    seeds: RandomState,
    seen: Mutex<VecDeque<Seen>>,
}

struct Seen {
    model: String,
    /// The certificate of a peer. `None` is this computer.
    node: Option<String>,
    key: PromptKey,
}

struct Blocks {
    hasher: DefaultHasher,
    key: PromptKey,
    open: usize,
}

impl Blocks {
    fn write(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() && self.key.blocks.len() < MAX_BLOCKS {
            let (now, later) = bytes.split_at(bytes.len().min(BLOCK - self.open));
            self.hasher.write(now);
            self.open += now.len();
            if self.open == BLOCK {
                self.key.blocks.push(self.hasher.clone().finish());
                self.open = 0;
            }
            bytes = later;
        }
    }
}

impl Affinity {
    pub fn key(&self, model: &str, prompt: &Prompt) -> PromptKey {
        let mut blocks = Blocks { hasher: self.seeds.build_hasher(), key: PromptKey::default(), open: 0 };
        model.to_ascii_lowercase().hash(&mut blocks.hasher);
        let mut write = |bytes: &[u8]| {
            blocks.key.bytes += bytes.len();
            blocks.write(bytes);
        };
        match prompt {
            Prompt::Text(text) => write(text.as_bytes()),
            Prompt::Tokens(tokens) => tokens.iter().for_each(|token| write(&token.to_le_bytes())),
            Prompt::Chat(ChatPrompt { messages, tools, variables, .. }) => {
                // In the order in which chat templates usually have them.
                let json = |value: serde_json::Result<Vec<u8>>| value.unwrap_or_default();
                write(&json(serde_json::to_vec(&(tools, variables))));
                messages.iter().for_each(|message| write(&json(serde_json::to_vec(message))));
            }
        }
        blocks.key
    }

    pub fn remember(&self, model: &str, node: Option<&str>, key: &PromptKey) {
        if key.blocks.is_empty() {
            return;
        }
        let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        // The next turn of a conversation replaces the one before.
        seen.retain(|old| {
            let same = old.node.as_deref() == node && old.model.eq_ignore_ascii_case(model);
            !(same && old.key.shared_blocks(key) == old.key.blocks.len())
        });
        seen.push_back(Seen { model: model.to_owned(), node: node.map(str::to_owned), key: key.clone() });
        while seen.len() > REMEMBERED {
            seen.pop_front();
        }
    }

    /// The share of a prompt that a computer has probably cached.
    fn cached(&self, model: &str, node: Option<&str>, key: &PromptKey) -> f64 {
        let seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        let same = |old: &&Seen| old.node.as_deref() == node && old.model.eq_ignore_ascii_case(model);
        let best = seen.iter().filter(same).map(|old| old.key.shared_blocks(key)).max().unwrap_or(0);
        ((best * BLOCK) as f64 / key.bytes.max(1) as f64).min(1.0)
    }

    pub fn forget(&self, node: &str) {
        self.seen.lock().unwrap_or_else(PoisonError::into_inner).retain(|old| old.node.as_deref() != Some(node));
    }
}

/// A computer that could answer.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// The certificate of a peer. `None` is this computer.
    pub node: Option<String>,
    pub model: ModelBrief,
    /// Requests that the model has now, including those that were sent there since the
    /// computer last reported.
    pub active: u32,
    pub round_trip_ms: f64,
}

/// The seconds until the answer is complete.
fn cost(candidate: &Candidate, affinity: &Affinity, key: &PromptKey) -> f64 {
    let model = &candidate.model;
    let decode = model.decode_tps.filter(|speed| *speed > 0.0).unwrap_or(DECODE_TPS);
    let prefill = model.prefill_tps.filter(|speed| *speed > 0.0).unwrap_or(decode * PREFILL_FACTOR);
    let load = if model.loaded { 0.0 } else { 1.0 + model.needed_bytes as f64 / LOAD_BYTES_PER_SECOND };
    // Requests that run together share the speed. Those beyond the slots wait for an end.
    let slots = f64::from(model.slots.max(1));
    let together = (f64::from(candidate.active) + 1.0).min(slots);
    let write = ANSWER_TOKENS / decode * (1.0 + (together - 1.0) * 0.5);
    let rounds = ((f64::from(candidate.active) + 1.0 - slots) / slots).max(0.0);
    let read = key.tokens() * (1.0 - affinity.cached(&model.id, candidate.node.as_deref(), key)) / prefill;
    let detour = if candidate.node.is_some() { DETOUR + candidate.round_trip_ms / 1e3 } else { 0.0 };
    load + rounds * write + read + write + detour
}

/// The best of all candidates that can run the model, or `None` if there is none.
pub fn choose<'a>(candidates: &'a [Candidate], affinity: &Affinity, key: &PromptKey) -> Option<&'a Candidate> {
    let able = candidates.iter().filter(|candidate| candidate.model.fits);
    able.min_by(|a, b| cost(a, affinity, key).total_cmp(&cost(b, affinity, key)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_protocol::openai::ChatMessage;

    fn brief(tps: f64) -> ModelBrief {
        ModelBrief {
            id: "m".into(),
            format: None,
            total_bytes: 4_000_000_000,
            needed_bytes: 4_000_000_000,
            fits: true,
            loaded: true,
            slots: 4,
            active: 0,
            decode_tps: Some(tps),
            prefill_tps: None,
            embeddings: false,
        }
    }

    fn candidate(node: Option<&str>, tps: f64, active: u32) -> Candidate {
        Candidate { node: node.map(str::to_owned), model: brief(tps), active, round_trip_ms: 1.0 }
    }

    fn pick(candidates: &[Candidate], affinity: &Affinity, key: &PromptKey) -> Option<String> {
        choose(candidates, affinity, key).unwrap().node.clone()
    }

    fn chat(messages: &[&str]) -> Prompt {
        let message = |text: &&str| -> ChatMessage {
            serde_json::from_value(serde_json::json!({"role": "user", "content": text})).unwrap()
        };
        Prompt::Chat(ChatPrompt { messages: messages.iter().map(message).collect(), ..Default::default() })
    }

    #[test]
    fn speed_load_and_a_loaded_model_decide() {
        let affinity = Affinity::default();
        let key = affinity.key("m", &chat(&["hi"]));
        assert_eq!(
            pick(&[candidate(None, 50.0, 0), candidate(Some("fast"), 100.0, 0)], &affinity, &key),
            Some("fast".into())
        );
        // The same speed is not worth the way.
        assert_eq!(pick(&[candidate(Some("same"), 50.0, 0), candidate(None, 50.0, 0)], &affinity, &key), None);
        // A busy computer loses to an idle one that is a little slower.
        assert_eq!(
            pick(&[candidate(None, 50.0, 6), candidate(Some("idle"), 40.0, 0)], &affinity, &key),
            Some("idle".into())
        );
        // Loading takes longer than the slower one needs.
        let mut cold = candidate(None, 60.0, 0);
        cold.model.loaded = false;
        assert_eq!(pick(&[cold, candidate(Some("warm"), 50.0, 0)], &affinity, &key), Some("warm".into()));
        let mut full = candidate(None, 50.0, 0);
        full.model.fits = false;
        assert_eq!(pick(&[full.clone(), candidate(Some("slow"), 1.0, 0)], &affinity, &key), Some("slow".into()));
        assert!(choose(&[full], &affinity, &key).is_none());
    }

    #[test]
    fn a_conversation_stays_where_its_prefix_is() {
        let affinity = Affinity::default();
        let long = "x".repeat(40_000);
        let first = affinity.key("m", &chat(&[&long]));
        let both = [candidate(None, 50.0, 0), candidate(Some("peer"), 50.0, 0)];
        assert_eq!(pick(&both, &affinity, &first), None);
        affinity.remember("m", Some("peer"), &first);
        let next = affinity.key("m", &chat(&[&long, "and then?"]));
        assert_eq!(pick(&both, &affinity, &next), Some("peer".into()));
        // Another conversation, or another model, has nothing cached there.
        assert_eq!(pick(&both, &affinity, &affinity.key("m", &chat(&[&"y".repeat(40_000)]))), None);
        assert_eq!(pick(&both, &affinity, &affinity.key("n", &chat(&[&long]))), None);
        // The cache does not outweigh a long queue.
        assert_eq!(pick(&[candidate(None, 50.0, 0), candidate(Some("peer"), 50.0, 40)], &affinity, &next), None);
        affinity.forget("peer");
        assert_eq!(pick(&both, &affinity, &next), None);
    }

    #[test]
    fn the_next_turn_replaces_the_one_before() {
        let affinity = Affinity::default();
        let turns: Vec<String> = (0..10).map(|n| format!("{n}").repeat(500)).collect();
        for n in 1..=10 {
            let messages: Vec<&str> = turns[..n].iter().map(String::as_str).collect();
            affinity.remember("m", None, &affinity.key("m", &chat(&messages)));
        }
        assert_eq!(affinity.seen.lock().unwrap().len(), 1);
        for n in 0..REMEMBERED + 50 {
            affinity.remember("m", None, &affinity.key("m", &Prompt::Text(format!("{n:<1000}"))));
        }
        assert_eq!(affinity.seen.lock().unwrap().len(), REMEMBERED);
    }
}
