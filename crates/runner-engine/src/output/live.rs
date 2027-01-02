//! Passes on a call while the model still writes it.
//!
//! What was passed on cannot be taken back, so this only reads calls that say their name before
//! their arguments. The pieces of the arguments always add up to the JSON of the whole call.

use super::tools::{ToolInvocation, read_json};
use super::{Marker, Piece, find_marker};
use crate::parameters::{Text, parameter, text};
use serde_json::{Map, Value, json};
use std::collections::HashMap;

const FUNCTION: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER: &str = "<parameter=";

/// What ends the value of a parameter inside of `<tool_call>`. The right one is the first, and
/// models sometimes forget it.
pub(crate) const VALUE_ENDS: [&str; 4] = ["</parameter>", PARAMETER, FUNCTION_END, "</tool_call>"];

enum State {
    /// The name of the tool is not complete yet.
    Head,
    /// Between the parameters of a call.
    Between,
    /// In a parameter that is text. It is `fresh` until its first character.
    Text { key: String, value: String, fresh: bool },
    /// In any other parameter. Its type is only known at its end.
    Typed { key: String },
    /// In arguments that are JSON. They start at this byte of `read`.
    Json { start: usize, depth: usize, quoted: bool, escaped: bool },
    /// After a call, where another one may follow.
    After { json: bool },
}

pub(super) enum Step {
    /// More text is needed.
    Wait,
    Again,
    /// The closing tag was read.
    Closed,
    /// This cannot be passed on early. It has to be read at once when it is complete.
    Whole,
}

/// Reads what is between two tags.
pub(super) struct LiveCall {
    close: &'static str,
    state: State,
    /// The text since the opening tag, or since the last complete call.
    read: String,
    call: ToolInvocation,
    /// How many calls of the whole answer have begun.
    begun: u32,
}

impl LiveCall {
    pub fn new(close: &'static str, begun: u32) -> Self {
        Self { close, state: State::Head, read: String::new(), call: ToolInvocation::new("", Map::new()), begun }
    }

    pub fn begun(&self) -> u32 {
        self.begun
    }

    /// The text that was read, if it has to be read again in another way.
    pub fn into_text(self) -> String {
        self.read
    }

    /// Reads more of `held`, which has the text that was not read yet.
    pub fn step(&mut self, held: &mut String, schemas: &HashMap<String, Value>, out: &mut Vec<Piece>) -> Step {
        let [value_end, next, function_end, _] = VALUE_ENDS;
        let value_ends = [value_end, next, function_end, self.close];
        match &mut self.state {
            State::Head => match read_head(held) {
                Head::Unknown if !held.contains(self.close) => return Step::Wait,
                Head::Unknown | Head::Other => return Step::Whole,
                Head::Function { name, end } => {
                    self.take(held, end);
                    self.begin(name, out);
                    self.state = State::Between;
                }
                Head::Json { name, end } => {
                    self.take(held, end);
                    self.begin(name, out);
                    self.state = State::Json { start: self.read.len(), depth: 0, quoted: false, escaped: false };
                }
            },
            State::Between => match find_marker(held, &[PARAMETER, FUNCTION_END, self.close]) {
                Marker::Found(at, PARAMETER) => {
                    let Some((key, end)) = tag_value(&held[at + PARAMETER.len()..]) else { return Step::Wait };
                    let Some(key) = key.map(str::to_owned) else { return Step::Whole };
                    self.take(held, at + PARAMETER.len() + end);
                    let first = self.call.arguments.is_empty();
                    self.send(format!("{}{}:", if first { '{' } else { ',' }, json!(key)), out);
                    let tool = schemas.get(&self.call.name);
                    let schema = tool.and_then(|tool| Some((tool, parameter(tool, &key)?)));
                    self.state = if schema.is_some_and(|(tool, schema)| text(tool, schema) == Text::Always) {
                        self.send("\"".into(), out);
                        State::Text { key, value: String::new(), fresh: true }
                    } else {
                        State::Typed { key }
                    };
                }
                Marker::Found(at, marker) => {
                    self.take(held, at + marker.len());
                    let end = if self.call.arguments.is_empty() { "{}" } else { "}" };
                    self.send(end.into(), out);
                    self.complete(out);
                    if marker == self.close {
                        return Step::Closed;
                    }
                    self.state = State::After { json: false };
                }
                Marker::Possible(at) => {
                    self.take(held, at);
                    return Step::Wait;
                }
                Marker::None => {
                    self.take(held, held.len());
                    return Step::Wait;
                }
            },
            State::Text { key, value, fresh } => {
                if *fresh && !held.is_empty() {
                    *fresh = false;
                    if held.starts_with('\n') {
                        self.take(held, 1);
                        return Step::Again;
                    }
                }
                let (end, ends) = match find_marker(held, &value_ends) {
                    Marker::Found(at, _) => (at, true),
                    Marker::Possible(at) => (at, false),
                    Marker::None => (held.len(), false),
                };
                // A line break before the end is not a part of the value.
                let part = held[..end].strip_suffix('\n').unwrap_or(&held[..end]).to_owned();
                value.push_str(&part);
                let complete = ends.then(|| (std::mem::take(key), std::mem::take(value)));
                let quoted = json!(part).to_string();
                self.take(held, if ends { end } else { part.len() });
                self.send(quoted[1..quoted.len() - usize::from(!ends)].to_owned(), out);
                let Some((key, value)) = complete else { return Step::Wait };
                self.call.arguments.insert(key, Value::String(value));
                self.state = State::Between;
            }
            State::Typed { key } => {
                let Marker::Found(at, _) = find_marker(held, &value_ends) else { return Step::Wait };
                let key = std::mem::take(key);
                let value = read_value(&self.take(held, at));
                self.send(value.to_string(), out);
                self.call.arguments.insert(key, value);
                self.state = State::Between;
            }
            State::Json { start, depth, quoted, escaped } => {
                let mut end = None;
                for (at, c) in held.char_indices() {
                    match c {
                        _ if *escaped => *escaped = false,
                        '\\' if *quoted => *escaped = true,
                        '"' => *quoted = !*quoted,
                        // JSON has neither of these, so the closing tag cannot be missed.
                        '\0'..' ' if *quoted => return Step::Whole,
                        '<' if !*quoted => return Step::Whole,
                        '{' | '[' if !*quoted => *depth += 1,
                        '}' | ']' if !*quoted => *depth -= 1,
                        _ => {}
                    }
                    if *depth == 0 {
                        end = Some(at + 1);
                        break;
                    }
                }
                let start = *start;
                let part = self.take(held, end.unwrap_or(held.len()));
                self.send(part, out);
                if end.is_none() {
                    return Step::Wait;
                }
                let Ok(arguments) = serde_json::from_str(&self.read[start..]) else { return Step::Whole };
                self.call.arguments = arguments;
                self.complete(out);
                self.state = State::After { json: true };
            }
            State::After { json } => {
                let markers = [self.close, FUNCTION];
                let Marker::Found(at, marker) = find_marker(held, &markers[..if *json { 1 } else { 2 }]) else {
                    return Step::Wait;
                };
                if marker == FUNCTION {
                    held.drain(..at);
                    self.state = State::Head;
                    return Step::Again;
                }
                let rest: String = held.drain(..at + marker.len()).collect();
                self.end(&rest[..at], out);
                return Step::Closed;
            }
        }
        Step::Again
    }

    /// Ends the output in the middle of this. Returns false if nothing was passed on since the
    /// last complete call, so that `rest` has to be shown. A call that was cut off stays open.
    pub fn finish(&mut self, rest: &str, out: &mut Vec<Piece>) -> bool {
        self.end(rest, out);
        !matches!(self.state, State::Head)
    }

    /// The object around the arguments ends here, and sometimes more calls follow.
    fn end(&mut self, rest: &str, out: &mut Vec<Piece>) {
        if let State::After { json: true } = self.state {
            let calls = rest.trim_start().strip_prefix('}').and_then(read_json).unwrap_or_default();
            self.begun += calls.len() as u32;
            out.extend(calls.into_iter().map(Piece::ToolCall));
        }
    }

    fn take(&mut self, held: &mut String, end: usize) -> String {
        let text: String = held.drain(..end).collect();
        self.read.push_str(&text);
        text
    }

    fn begin(&mut self, name: String, out: &mut Vec<Piece>) {
        self.call = ToolInvocation::new(name, Map::new());
        out.push(Piece::ToolCallStart { index: self.begun, id: self.call.id.clone(), name: self.call.name.clone() });
        self.begun += 1;
    }

    fn send(&self, arguments: String, out: &mut Vec<Piece>) {
        out.push(Piece::ToolCallDelta { index: self.begun - 1, arguments });
    }

    fn complete(&mut self, out: &mut Vec<Piece>) {
        out.push(Piece::ToolCall(self.call.clone()));
        self.read.clear();
    }
}

enum Head {
    /// More text is needed to tell.
    Unknown,
    Other,
    /// `end` is where the parameters start.
    Function {
        name: String,
        end: usize,
    },
    /// `end` is where the object with the arguments starts.
    Json {
        name: String,
        end: usize,
    },
}

fn read_head(text: &str) -> Head {
    let body = text.trim_start();
    if FUNCTION.starts_with(body) {
        return Head::Unknown;
    }
    let Some(rest) = body.strip_prefix(FUNCTION) else { return read_json_head(text) };
    match tag_value(rest) {
        None => Head::Unknown,
        Some((Some(name), end)) if !name.is_empty() => {
            Head::Function { name: name.to_owned(), end: text.len() - rest.len() + end }
        }
        Some(_) => Head::Other,
    }
}

/// What stands between `=` and the end of a tag, and where the tag ends. There is no value if
/// this is no tag after all.
fn tag_value(text: &str) -> Option<(Option<&str>, usize)> {
    let end = text.find(['>', '<', '\n'])?;
    let value = text[end..].starts_with('>').then(|| text[..end].trim());
    Some((value, end + 1))
}

/// Reads `{"name": "…", "arguments": {`.
fn read_json_head(text: &str) -> Head {
    let (mut rest, mut name) = (text, String::new());
    for expected in ["{", "\"name\"", ":", "", ",", "\"arguments\"", ":"] {
        let Some((token, tail)) = json_token(rest) else { return Head::Unknown };
        match expected {
            "" => match serde_json::from_str::<String>(token) {
                Ok(text) if !text.is_empty() => name = text,
                _ => return Head::Other,
            },
            "\"arguments\"" if token == "\"parameters\"" => {}
            _ if token == expected => {}
            _ => return Head::Other,
        }
        rest = tail;
    }
    match rest.trim_start() {
        "" => Head::Unknown,
        rest if rest.starts_with('{') => Head::Json { name, end: text.len() - rest.len() },
        _ => Head::Other,
    }
}

/// The first string or character of some JSON, and the text after it. `None` if more is needed.
fn json_token(text: &str) -> Option<(&str, &str)> {
    let text = text.trim_start();
    let first = text.chars().next()?;
    if first != '"' {
        return Some(text.split_at(first.len_utf8()));
    }
    let mut escaped = false;
    let end = text[1..].find(|c| {
        let ends = c == '"' && !escaped;
        escaped = c == '\\' && !escaped;
        ends
    })?;
    Some(text.split_at(end + 2))
}

/// Values have no quotes, so only what is clearly JSON counts as something else than text.
fn read_value(text: &str) -> Value {
    let text = text.strip_prefix('\n').unwrap_or(text);
    let text = text.strip_suffix('\n').unwrap_or(text);
    let typed = serde_json::from_str(text).ok().filter(|value: &Value| !value.is_string());
    typed.unwrap_or_else(|| Value::String(text.to_owned()))
}
