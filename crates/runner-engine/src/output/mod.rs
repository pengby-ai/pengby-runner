//! Splits a model's raw output into reasoning, answer and tool calls while it streams.
//!
//! Text arrives in pieces that can end anywhere, also in the middle of a tag. Each stage
//! holds back only what could still become a tag, and passes on everything else at once.

mod channels;
mod reasoning;
mod stop;
mod tools;
mod utf8;

pub(crate) use reasoning::{closing_tag, open_block};
pub use tools::ToolInvocation;
pub use utf8::Utf8Stream;

use channels::Channels;
use reasoning::Reasoning;
use stop::StopMatcher;
use tools::ToolScanner;

/// Part of a model's output.
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Reasoning(String),
    Content(String),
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
    /// Text that ends the answer. It is not part of the output.
    pub stop: Vec<String>,
}

pub struct OutputParser {
    format: Format,
    stop: StopMatcher,
    /// `None` if the request has no tools.
    tools: Option<ToolScanner>,
    stopped: Option<String>,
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
            tools: (!options.tools.is_empty()).then(|| ToolScanner::new(options.tools)),
            stopped: None,
        }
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
        let rest = if self.stopped.is_none() { self.stop.finish() } else { String::new() };
        self.answer(&rest, &mut out);
        if let Some(tools) = &mut self.tools {
            out.extend(tools.finish());
        }
        merge(out)
    }

    /// The stop sequence that ended the answer, if one did. Later output is ignored.
    pub fn stopped_by(&self) -> Option<&str> {
        self.stopped.as_deref()
    }

    fn advance(&mut self, parts: Vec<Part>) -> Vec<Piece> {
        let mut out = Vec::new();
        for part in parts {
            if self.stopped.is_some() {
                break;
            }
            match part {
                Part::Reasoning(text) => out.push(Piece::Reasoning(text)),
                Part::Call(call) if self.tools.is_some() => out.push(Piece::ToolCall(call)),
                Part::Call(call) => out.push(Piece::Content(call.arguments_json())),
                Part::Answer(text) => {
                    let (text, stopped) = self.stop.push(&text);
                    self.stopped = stopped;
                    self.answer(&text, &mut out);
                }
            }
        }
        merge(out)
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
            (_, Piece::Content(text) | Piece::Reasoning(text)) if text.is_empty() => {}
            (Some(Piece::Content(last)), Piece::Content(text)) => last.push_str(&text),
            (Some(Piece::Reasoning(last)), Piece::Reasoning(text)) => last.push_str(&text),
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
