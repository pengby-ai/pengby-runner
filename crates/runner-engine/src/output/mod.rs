//! Splits a model's raw output into reasoning, answer and tool calls while it streams.
//!
//! Text arrives in pieces that can end anywhere, also in the middle of a tag. Each stage
//! holds back only what could still become a tag, and passes on everything else at once.

mod channels;
mod live;
mod reasoning;
mod stop;
mod tools;
mod utf8;

pub(crate) use live::VALUE_ENDS;
pub(crate) use reasoning::{closing_tag, open_block};
pub use tools::ToolInvocation;
pub use utf8::Utf8Stream;

use channels::Channels;
use reasoning::Reasoning;
use runner_protocol::openai::Tool;
use serde_json::Value;
use std::collections::HashMap;
use stop::StopMatcher;
use tools::ToolScanner;

/// Part of a model's output.
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Reasoning(String),
    Content(String),
    /// A call begins whose arguments come in pieces. `index` counts the calls of an answer.
    ToolCallStart {
        index: u32,
        id: String,
        name: String,
    },
    /// The next part of the JSON with the arguments.
    ToolCallDelta {
        index: u32,
        arguments: String,
    },
    /// A complete call. It has the ID it began with, or it comes without a beginning.
    ToolCall(ToolInvocation),
}

#[derive(Debug, Clone, Default)]
pub struct ParserOptions {
    /// The model labels each part of its output with a channel, as gpt-oss does.
    pub channels: bool,
    /// The tag of a reasoning block that the prompt has opened, so the output begins in it.
    pub open_block: Option<&'static str>,
    /// Names of the tools the model may call. Without any, calls are not looked for.
    pub tools: Vec<String>,
    /// The JSON schemas of their parameters, where there are any.
    pub schemas: HashMap<String, Value>,
    /// The answer ends with its first call.
    pub single_call: bool,
    /// Text that ends the answer. It is not part of the output.
    pub stop: Vec<String>,
}

impl ParserOptions {
    /// Looks for calls of these tools.
    pub fn expect_calls<'t>(&mut self, tools: impl IntoIterator<Item = &'t Tool>, parallel: bool) {
        for Tool { function, .. } in tools {
            self.tools.push(function.name.clone());
            self.schemas.extend(function.parameters.clone().map(|schema| (function.name.clone(), schema)));
        }
        self.single_call = !parallel;
    }
}

pub struct OutputParser {
    format: Format,
    stop: StopMatcher,
    /// `None` if the request has no tools.
    tools: Option<ToolScanner>,
    single_call: bool,
    /// Nothing that follows is part of the answer.
    complete: bool,
    stopped: Option<String>,
    /// What the prompt has begun already.
    early: Vec<Piece>,
}

enum Format {
    Tagged(Reasoning),
    Channels(Channels),
}

/// What the first stage makes of the text.
#[derive(Debug, Clone, PartialEq)]
enum Part {
    Reasoning(String),
    Answer(String),
    Call(ToolInvocation),
}

impl OutputParser {
    pub fn new(options: ParserOptions) -> Self {
        Self {
            format: if options.channels {
                Format::Channels(Channels::default())
            } else {
                Format::Tagged(Reasoning::new(options.open_block, !options.tools.is_empty()))
            },
            stop: StopMatcher::new(options.stop),
            tools: (!options.tools.is_empty()).then(|| ToolScanner::new(options.tools, options.schemas)),
            single_call: options.single_call,
            complete: false,
            stopped: None,
            early: Vec::new(),
        }
    }

    /// Adds the start of the output, which was written for the model. What it contains comes
    /// with the output that follows.
    pub fn begin_with(&mut self, text: &str) {
        self.early = self.push(text);
    }

    /// Adds raw output and returns the parts that are now certain.
    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        let parts = match &mut self.format {
            Format::Tagged(stage) => stage.push(text),
            Format::Channels(stage) => stage.push(text),
        };
        self.advance(parts)
    }

    /// Ends the output and returns what was held back.
    pub fn finish(&mut self) -> Vec<Piece> {
        let parts = match &mut self.format {
            Format::Tagged(stage) => stage.finish(),
            Format::Channels(stage) => stage.finish(),
        };
        let mut out = self.advance(parts);
        if self.complete {
            return out;
        }
        let rest = if self.stopped.is_none() { self.stop.finish() } else { String::new() };
        self.answer(&rest, &mut out);
        if let Some(tools) = &mut self.tools {
            out.extend(tools.finish());
        }
        self.limit(&mut out);
        merge(out)
    }

    /// Whether the answer is over, whatever else the model writes.
    pub fn is_complete(&self) -> bool {
        self.complete || self.stopped.is_some()
    }

    /// The stop sequence that ended the answer, if one did. Later output is ignored.
    pub fn stopped_by(&self) -> Option<&str> {
        self.stopped.as_deref()
    }

    fn advance(&mut self, parts: Vec<Part>) -> Vec<Piece> {
        let mut out = std::mem::take(&mut self.early);
        for part in parts {
            if self.is_complete() {
                break;
            }
            match part {
                Part::Reasoning(text) => out.push(Piece::Reasoning(text)),
                Part::Call(call) => out.push(match &mut self.tools {
                    Some(tools) => tools.whole(call),
                    None => Piece::Content(call.arguments_json()),
                }),
                Part::Answer(text) => {
                    let (text, stopped) = self.stop.push(&text);
                    self.stopped = stopped;
                    self.answer(&text, &mut out);
                }
            }
            self.limit(&mut out);
        }
        merge(out)
    }

    /// Ends the answer with its first call, if there may be only one.
    fn limit(&mut self, out: &mut Vec<Piece>) {
        if self.single_call
            && let Some(at) = out.iter().position(|piece| matches!(piece, Piece::ToolCall(_)))
        {
            out.truncate(at + 1);
            self.complete = true;
        }
    }

    fn answer(&mut self, text: &str, out: &mut Vec<Piece>) {
        if text.is_empty() {
            return;
        }
        match &mut self.tools {
            Some(tools) => out.extend(tools.push(text)),
            None => out.push(Piece::Content(text.to_owned())),
        }
    }
}

/// Joins neighboring text of the same kind, so that clients get fewer events.
fn merge(pieces: Vec<Piece>) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::with_capacity(pieces.len());
    for piece in pieces {
        match (out.last_mut(), piece) {
            (_, Piece::Content(text) | Piece::Reasoning(text) | Piece::ToolCallDelta { arguments: text, .. })
                if text.is_empty() => {}
            (Some(Piece::Content(last)), Piece::Content(text)) => last.push_str(&text),
            (Some(Piece::Reasoning(last)), Piece::Reasoning(text)) => last.push_str(&text),
            // Nothing can come between the pieces of a call, so they belong to the same one.
            (Some(Piece::ToolCallDelta { arguments: last, .. }), Piece::ToolCallDelta { arguments, .. }) => {
                last.push_str(&arguments);
            }
            (_, piece) => out.push(piece),
        }
    }
    out
}

/// Where one of several markers occurs in a text.
#[derive(Debug, PartialEq)]
enum Marker<'m> {
    /// The whole marker starts at this byte.
    Found(usize, &'m str),
    /// The text from this byte on could be the start of one.
    Possible(usize),
    None,
}

/// Finds the first marker, or the point from which more text is needed to decide.
fn find_marker<'m>(text: &str, markers: &[&'m str]) -> Marker<'m> {
    let found = markers.iter().filter_map(|m| text.find(m).map(|at| (at, *m)));
    // At the same place the longer marker is the more specific one.
    let first = found.min_by_key(|(at, m)| (*at, std::cmp::Reverse(m.len())));
    let limit = first.map_or(text.len(), |(at, _)| at);
    let longest = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    let mut start = text.len().saturating_sub(longest.saturating_sub(1));
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    for (at, _) in text[start..].char_indices().map(|(at, c)| (start + at, c)) {
        if at >= limit {
            break;
        }
        if markers.iter().any(|m| m.len() > text.len() - at && m.starts_with(&text[at..])) {
            return Marker::Possible(at);
        }
    }
    first.map_or(Marker::None, |(at, m)| Marker::Found(at, m))
}

#[cfg(test)]
mod tests;
