//! Finds tool calls in the forms that different model families write them.

use super::live::{LiveCall, Step};
use super::{Marker, Piece, find_marker};
use runner_protocol::{anthropic, openai};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use uuid::Uuid;

/// A call the model asks for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolInvocation {
    /// Unique for each call. Clients send it back with the result.
    pub id: String,
    pub name: String,
    pub arguments: Map<String, Value>,
}

impl ToolInvocation {
    pub fn new(name: impl Into<String>, arguments: Map<String, Value>) -> Self {
        let id = Uuid::new_v4().simple().to_string();
        Self { id: id[..24].to_owned(), name: name.into(), arguments }
    }

    pub fn arguments_json(&self) -> String {
        serde_json::to_string(&self.arguments).expect("a JSON object can always be written")
    }

    pub fn openai_id(&self) -> String {
        format!("call_{}", self.id)
    }

    pub fn to_openai(&self) -> openai::ToolCall {
        openai::ToolCall {
            id: self.openai_id(),
            kind: "function".into(),
            function: openai::FunctionCall { name: self.name.clone(), arguments: self.arguments_json() },
        }
    }

    /// The same call as one streamed chunk. `index` counts the calls of a reply.
    pub fn to_openai_delta(&self, index: u32) -> openai::ToolCallDelta {
        openai::ToolCallDelta {
            index,
            id: Some(self.openai_id()),
            kind: Some("function".into()),
            function: openai::FunctionCallDelta {
                name: Some(self.name.clone()),
                arguments: Some(self.arguments_json()),
            },
        }
    }

    pub fn to_anthropic(&self) -> anthropic::ContentBlock {
        anthropic::ContentBlock::ToolUse {
            id: format!("toolu_{}", self.id),
            name: self.name.clone(),
            input: Value::Object(self.arguments.clone()),
            cache_control: None,
        }
    }
}

struct Form {
    open: &'static str,
    /// Answers can look like this as well. Only the name of a given tool then tells that it is
    /// a call.
    loose: bool,
    /// Empty if the call goes on until the output ends.
    close: &'static str,
    /// Calls are passed on while they are written, if they have the usual order.
    live: bool,
    read: Read,
}

const FORMS: [Form; 8] = [
    Form { live: true, ..strict("<tool_call>", "</tool_call>", read_json) },
    Form { live: true, ..strict("<|tool_call|>", "<|/tool_call|>", read_json) },
    strict("<|tool_call>", "<tool_call|>", read_gemma),
    strict("[TOOL_CALLS]", "", read_mistral),
    strict("<|python_tag|>", "", read_json),
    // Qwen 2.5 Coder often writes these two in place of its tag. A string in JSON cannot hold a
    // line break, so the fence that ends the block is never part of an argument.
    loose("```json", "\n```", read_json),
    loose("<tools>", "</tools>", read_json),
    // Phi says what it is going to do, and then writes the list without any tag.
    loose(LISTED, "", |rest| read_json(&format!("{LISTED}{rest}"))),
];
const LISTED: &str = "[{\"name\"";

/// Llama models write a call as bare JSON, without any tag, and Phi a list of them.
const BARE: Form = loose("", "", read_json);

/// Qwen 2.5 Coder makes up tags such as `<response>` to put around a call.
const WRAPPED: Form = loose("", "", read_wrapped);

type Read = fn(&str) -> Option<Vec<ToolInvocation>>;

const fn strict(open: &'static str, close: &'static str, read: Read) -> Form {
    Form { open, loose: false, close, live: false, read }
}

const fn loose(open: &'static str, close: &'static str, read: Read) -> Form {
    Form { open, loose: true, close, live: false, read }
}

pub struct ToolScanner {
    names: Vec<String>,
    /// What the parameters of each tool look like, where that is known.
    schemas: HashMap<String, Value>,
    held: String,
    /// The form of the call that is being read.
    inside: Option<&'static Form>,
    /// Reads that call as long as it can be passed on early.
    live: Option<LiveCall>,
    /// How many calls have begun.
    begun: u32,
    /// The white space before that call. It is only shown if it was no call after all.
    blank: String,
    /// Nothing but white space so far.
    at_start: bool,
}

impl ToolScanner {
    pub fn new(names: Vec<String>, schemas: HashMap<String, Value>) -> Self {
        Self {
            names,
            schemas,
            held: String::new(),
            inside: None,
            live: None,
            begun: 0,
            blank: String::new(),
            at_start: true,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        self.held.push_str(text);
        let mut out = Vec::new();
        while self.step(&mut out) {}
        out
    }

    pub fn finish(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.held);
        if let Some(mut live) = self.live.take()
            && live.finish(&rest, &mut out)
        {
            self.inside = None;
            return out;
        }
        match self.inside.take() {
            Some(form) => self.close(form, &rest, "", &mut out),
            None => out.push(Piece::Content(rest)),
        }
        out
    }

    /// Passes on a call that came in one piece.
    pub fn whole(&mut self, call: ToolInvocation) -> Piece {
        self.begun += 1;
        Piece::ToolCall(call)
    }

    fn step(&mut self, out: &mut Vec<Piece>) -> bool {
        if let Some(mut live) = self.live.take() {
            let step = live.step(&mut self.held, &self.schemas, out);
            self.begun = live.begun();
            match step {
                Step::Whole => self.held.insert_str(0, &live.into_text()),
                Step::Closed => {
                    self.inside = None;
                    self.blank.clear();
                }
                Step::Wait | Step::Again => self.live = Some(live),
            }
            return !matches!(step, Step::Wait);
        }
        if let Some(form) = self.inside {
            if form.close.is_empty() {
                return false;
            }
            let Some(at) = self.held.find(form.close) else { return false };
            let body: String = self.held.drain(..at + form.close.len()).collect();
            self.inside = None;
            self.close(form, &body[..at], form.close, out);
            return true;
        }
        if self.at_start {
            let text = self.held.trim_start();
            if text.is_empty() {
                return false;
            }
            self.at_start = false;
            // An answer that starts like this may be a call. That is known at its end.
            let listed = text.strip_prefix('[').map(str::trim_start);
            let tagged = FORMS.iter().any(|form| text.starts_with(form.open));
            let within = if tagged { Some(text) } else { after_tags(text) };
            if !self.names.is_empty() && (listed == Some("") || within.is_none()) {
                self.at_start = true;
                return false;
            }
            if text.starts_with('<') && within.is_some_and(|text| text.starts_with('{')) {
                self.inside = Some(&WRAPPED);
                return false;
            }
            if text.starts_with('{') || listed.is_some_and(|text| text.starts_with('{')) {
                self.inside = Some(&BARE);
                return false;
            }
        }
        let forms = FORMS.iter().filter(|form| !form.loose || !self.names.is_empty());
        let markers: Vec<_> = forms.map(|form| form.open).collect();
        let (end, marker) = match find_marker(&self.held, &markers) {
            Marker::Found(at, marker) => (at, Some(marker)),
            Marker::Possible(at) => (at, None),
            Marker::None => (self.held.len(), None),
        };
        // White space before a call belongs to the call's layout and not to the answer, so
        // it waits until something else follows.
        let end = self.held[..end].trim_end().len();
        if end > 0 {
            out.push(Piece::Content(self.held.drain(..end).collect()));
        }
        let Some(marker) = marker else { return false };
        let blank = self.held.find(marker).unwrap_or(0);
        self.blank = self.held.drain(..blank).collect();
        self.held.drain(..marker.len());
        self.inside = FORMS.iter().find(|form| form.open == marker);
        self.live = self.inside.filter(|form| form.live).map(|form| LiveCall::new(form.close, self.begun));
        true
    }

    /// `end` is the closing tag, or nothing if the output ended without it.
    fn close(&mut self, form: &Form, body: &str, end: &str, out: &mut Vec<Piece>) {
        let calls = (form.read)(body)
            .filter(|calls| !calls.is_empty() && (!form.loose || calls.iter().all(|c| self.names.contains(&c.name))));
        let blank = std::mem::take(&mut self.blank);
        match calls {
            Some(calls) => out.extend(calls.into_iter().map(|call| self.whole(call))),
            // Never drop output: what cannot be read as a call is shown as it was written.
            None => out.push(Piece::Content(format!("{blank}{}{body}{end}", form.open))),
        }
    }
}

/// Reads calls written as JSON: one object, a list, or several objects in a row.
pub(super) fn read_json(text: &str) -> Option<Vec<ToolInvocation>> {
    let mut calls = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        let mut values = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let value = values.next()?.ok()?;
        rest = rest[values.byte_offset()..].trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ';' | ','));
        match value {
            Value::Array(items) => {
                for item in items {
                    calls.push(from_value(item)?);
                }
            }
            value => calls.push(from_value(value)?),
        }
    }
    Some(calls)
}

/// What follows the plain tags at the start of `text`, or `None` if more text is needed to tell.
fn after_tags(text: &str) -> Option<&str> {
    let mut rest = text.trim_start();
    while let Some(tag) = rest.strip_prefix('<') {
        let end = tag.find(|c: char| !c.is_ascii_alphanumeric() && c != '_')?;
        if end == 0 || !tag[end..].starts_with('>') {
            break;
        }
        rest = tag[end + 1..].trim_start();
    }
    (!rest.is_empty()).then_some(rest)
}

fn read_wrapped(text: &str) -> Option<Vec<ToolInvocation>> {
    let body = after_tags(text)?;
    let end = body.rfind('}')? + 1;
    // Nothing but closing tags may follow.
    let mut rest = body[end..].trim();
    while let Some(tag) = rest.strip_prefix("</") {
        rest = tag.split_once('>').map_or("", |(_, rest)| rest.trim_start());
    }
    if rest.is_empty() { read_json(&body[..end]) } else { None }
}

fn from_value(value: Value) -> Option<ToolInvocation> {
    let Value::Object(mut fields) = value else { return None };
    if let Some(inner @ Value::Object(_)) = fields.remove("function") {
        return from_value(inner);
    }
    let name = fields.remove("name")?.as_str().filter(|n| !n.is_empty())?.to_owned();
    let arguments = fields.remove("arguments").or_else(|| fields.remove("parameters")).unwrap_or(Value::Null);
    as_arguments(arguments).map(|arguments| ToolInvocation::new(name, arguments))
}

fn as_arguments(value: Value) -> Option<Map<String, Value>> {
    match value {
        Value::Object(fields) => Some(fields),
        Value::Null => Some(Map::new()),
        // Some models write the object as a string that contains JSON.
        Value::String(text) if text.trim().is_empty() => Some(Map::new()),
        Value::String(text) => serde_json::from_str(&text).ok(),
        _ => None,
    }
}

/// `[TOOL_CALLS]` holds a JSON list, or in newer models `name[ARGS]{…}` for each call.
fn read_mistral(text: &str) -> Option<Vec<ToolInvocation>> {
    if !text.contains("[ARGS]") {
        return read_json(text);
    }
    let mut calls = Vec::new();
    for call in text.split("[TOOL_CALLS]").filter(|call| !call.trim().is_empty()) {
        let (head, arguments) = call.split_once("[ARGS]")?;
        let name = head.split("[CALL_ID]").next()?.trim();
        let Value::Object(arguments) = serde_json::from_str(arguments.trim()).ok()? else { return None };
        calls.push(ToolInvocation::new(name, arguments));
    }
    Some(calls)
}

/// `call:name{key:value,…}`, with `<|"|>` around strings and no quotes around keys.
fn read_gemma(text: &str) -> Option<Vec<ToolInvocation>> {
    let text = text.trim().strip_prefix("call:")?;
    let brace = text.find('{')?;
    let mut reader = GemmaReader { rest: &text[brace..] };
    let Value::Object(arguments) = reader.value(0)? else { return None };
    reader.rest.trim().is_empty().then(|| vec![ToolInvocation::new(text[..brace].trim(), arguments)])
}

struct GemmaReader<'t> {
    rest: &'t str,
}

impl<'t> GemmaReader<'t> {
    const QUOTE: &'static str = "<|\"|>";

    fn eat(&mut self, token: &str) -> bool {
        self.rest = self.rest.trim_start();
        match self.rest.strip_prefix(token) {
            Some(rest) => {
                self.rest = rest;
                true
            }
            None => false,
        }
    }

    fn until(&mut self, end: impl Fn(&str) -> Option<usize>) -> Option<&'t str> {
        let (text, rest) = self.rest.split_at(end(self.rest)?);
        self.rest = rest;
        Some(text)
    }

    fn value(&mut self, depth: usize) -> Option<Value> {
        if depth > 64 {
            return None;
        }
        if self.eat(Self::QUOTE) {
            let text = self.until(|t| t.find(Self::QUOTE))?;
            self.eat(Self::QUOTE);
            return Some(Value::String(text.to_owned()));
        }
        if self.eat("{") {
            let mut fields = Map::new();
            while !self.eat("}") {
                let quoted = self.eat(Self::QUOTE);
                let key = if quoted { self.until(|t| t.find(Self::QUOTE))? } else { self.until(|t| t.find(':'))? };
                if quoted {
                    self.eat(Self::QUOTE);
                }
                if !self.eat(":") {
                    return None;
                }
                fields.insert(key.trim().to_owned(), self.value(depth + 1)?);
                self.eat(",");
            }
            return Some(Value::Object(fields));
        }
        if self.eat("[") {
            let mut items = Vec::new();
            while !self.eat("]") {
                items.push(self.value(depth + 1)?);
                self.eat(",");
            }
            return Some(Value::Array(items));
        }
        // A number, true, false or null.
        let word = self.until(|t| Some(t.find([',', '}', ']']).unwrap_or(t.len())))?;
        serde_json::from_str(word.trim()).ok()
    }
}
