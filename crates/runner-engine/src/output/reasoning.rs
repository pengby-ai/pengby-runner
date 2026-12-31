//! Separates a model's reasoning from its answer.

use super::{Marker, Part, find_marker};

struct Tags {
    open: &'static str,
    close: &'static str,
    /// The tags are control tokens, which ordinary text cannot contain. They then count
    /// anywhere. A plain tag counts only at the start, since an answer may mention it.
    anywhere: bool,
}

const TAGS: [Tags; 3] = [
    Tags { open: "<think>", close: "</think>", anywhere: false },
    Tags { open: "[THINK]", close: "[/THINK]", anywhere: true },
    Tags { open: "<|channel>thought", close: "<channel|>", anywhere: true },
];

/// The opening tag of a reasoning block that `prompt` leaves open at its end.
pub fn open_block(prompt: &str) -> Option<&'static str> {
    TAGS.iter().find(|tags| prompt.trim_end().ends_with(tags.open)).map(|tags| tags.open)
}

/// The tag that closes a block opened with `open`.
pub fn closing_tag(open: &str) -> &'static str {
    TAGS.iter().find(|tags| tags.open == open).map_or("</think>", |tags| tags.close)
}

/// Some models call a tool in the middle of a block and never close it.
const CALL: (&str, &str) = ("<tool_call>", "</tool_call>");

pub struct Reasoning {
    state: State,
    /// The request has tools, so a block can contain a call.
    calls: bool,
    held: String,
    /// Some of the answer was passed on already.
    answered: bool,
}

enum State {
    /// Nothing but white space so far.
    Start,
    /// `blank` until the block has any text.
    Thinking { close: &'static str, blank: bool },
    /// `trim` until the answer has any text after a reasoning block.
    Answer { trim: bool },
}

/// Whether the tag that `text` starts with, after white space, really begins a call. `None` if
/// more text is needed to tell.
fn call_follows(text: &str) -> Option<bool> {
    let Some(body) = text.trim_start().strip_prefix(CALL.0) else { return Some(false) };
    let body = body.trim_start();
    if ["{", "<function="].iter().any(|start| body.starts_with(start)) {
        return Some(true);
    }
    if "<function=".starts_with(body) { None } else { Some(false) }
}

/// Separates calls from the text between them.
fn made_in(text: &str) -> Vec<Part> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(CALL.0) {
        let end = rest[at..].find(CALL.1).map_or(rest.len(), |end| at + end + CALL.1.len());
        out.push(Part::Reasoning(rest[..at].trim_end().to_owned()));
        out.push(Part::Answer(rest[at..end].to_owned()));
        rest = &rest[end..];
    }
    out.push(Part::Reasoning(rest.trim_end().to_owned()));
    out
}

impl Reasoning {
    /// `open` is the tag of a block that the prompt has opened.
    pub fn new(open: Option<&str>, calls: bool) -> Self {
        let state = open.map_or(State::Start, |open| State::Thinking { close: closing_tag(open), blank: true });
        Self { state, calls, held: String::new(), answered: false }
    }

    pub fn push(&mut self, text: &str) -> Vec<Part> {
        self.held.push_str(text);
        let mut out = Vec::new();
        while self.step(&mut out) {}
        out
    }

    pub fn finish(&mut self) -> Vec<Part> {
        let rest = std::mem::take(&mut self.held);
        match self.state {
            // The block was never closed, so the calls in it are all there will be.
            State::Thinking { .. } if self.calls && call_follows(&rest) == Some(true) => made_in(&rest),
            State::Thinking { .. } => vec![Part::Reasoning(rest.trim_end().to_owned())],
            State::Answer { trim: true } => vec![Part::Answer(rest.trim_start().to_owned())],
            State::Start | State::Answer { trim: false } => vec![Part::Answer(rest)],
        }
    }

    /// Makes one move and returns true if there may be another one.
    fn step(&mut self, out: &mut Vec<Part>) -> bool {
        match self.state {
            State::Start => {
                let text = self.held.trim_start();
                if text.is_empty() {
                    return false;
                }
                if let Some(tags) = TAGS.iter().find(|tags| text.starts_with(tags.open)) {
                    self.held = text[tags.open.len()..].to_owned();
                    self.state = State::Thinking { close: tags.close, blank: true };
                    return true;
                }
                if TAGS.iter().any(|tags| tags.open.starts_with(text)) {
                    return false;
                }
                self.state = State::Answer { trim: false };
                true
            }
            State::Thinking { close, blank } => {
                if blank {
                    let text = self.held.trim_start();
                    // Some models repeat a tag that the prompt has opened already.
                    if "<think>".starts_with(text) && close == "</think>" && text != "<think>" {
                        return false;
                    }
                    let text = text.strip_prefix("<think>").map_or(text, str::trim_start);
                    self.held = text.to_owned();
                    if self.held.is_empty() {
                        return false;
                    }
                    self.state = State::Thinking { close, blank: false };
                }
                let markers = [close, CALL.0];
                match find_marker(&self.held, &markers[..if self.calls { 2 } else { 1 }]) {
                    Marker::Found(at, marker) if marker == CALL.0 => {
                        self.release(at, out);
                        let at = self.held.find(CALL.0).unwrap_or(0);
                        match call_follows(&self.held[at..]) {
                            // If the block still ends, this was a draft of a call that follows.
                            Some(true) => {
                                let Some(end) = self.held.find(close) else { return false };
                                let draft: String = self.held.drain(..end).collect();
                                out.push(Part::Reasoning(draft.trim_end().to_owned()));
                            }
                            // The model only writes about the tag.
                            Some(false) => {
                                let text: String = self.held.drain(..at + CALL.0.len()).collect();
                                out.push(Part::Reasoning(text));
                            }
                            None => return false,
                        }
                        true
                    }
                    Marker::Found(at, _) => {
                        out.push(Part::Reasoning(self.held[..at].trim_end().to_owned()));
                        self.held.drain(..at + close.len());
                        self.state = State::Answer { trim: !self.answered };
                        true
                    }
                    Marker::Possible(at) => {
                        self.release(at, out);
                        false
                    }
                    Marker::None => {
                        self.release(self.held.len(), out);
                        false
                    }
                }
            }
            State::Answer { trim } => {
                if trim {
                    self.held = self.held.trim_start().to_owned();
                    if self.held.is_empty() {
                        return false;
                    }
                }
                let tags = || TAGS.iter().filter(|tags| tags.anywhere);
                let markers: Vec<&str> = tags().flat_map(|tags| [tags.open, tags.close]).collect();
                let (end, found) = match find_marker(&self.held, &markers) {
                    Marker::Found(at, marker) => (at, Some(marker)),
                    Marker::Possible(at) => (at, None),
                    Marker::None => (self.held.len(), None),
                };
                if end > 0 {
                    out.push(Part::Answer(self.held.drain(..end).collect()));
                    self.state = State::Answer { trim: false };
                    self.answered = true;
                }
                let Some(marker) = found else { return false };
                self.held.drain(..marker.len());
                // A closing tag without an opening one has no meaning and is dropped.
                if let Some(tags) = tags().find(|tags| tags.open == marker) {
                    self.state = State::Thinking { close: tags.close, blank: true };
                }
                true
            }
        }
    }

    /// Passes on reasoning up to `end`, except for white space that may turn out to be the
    /// end of the block.
    fn release(&mut self, end: usize, out: &mut Vec<Part>) {
        let end = self.held[..end].trim_end().len();
        if end > 0 {
            out.push(Part::Reasoning(self.held.drain(..end).collect()));
        }
    }
}
