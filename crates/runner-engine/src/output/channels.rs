//! Reads output in which every part is a message with a channel, as gpt-oss writes it:
//! `<|channel|>analysis<|message|>…<|end|><|start|>assistant<|channel|>final<|message|>…`

use super::tools::ToolInvocation;
use super::{Marker, Part, find_marker};
use serde_json::Value;

const BODY: &str = "<|message|>";
const ENDS: [&str; 4] = ["<|end|>", "<|return|>", "<|call|>", "<|start|>"];

#[derive(Default)]
pub struct Channels {
    held: String,
    /// `None` while the header of a message is read.
    message: Option<Message>,
}

enum Message {
    Reasoning,
    Answer,
    /// Arguments for the named tool, collected until the message ends.
    Call {
        name: String,
        arguments: String,
    },
}

impl Channels {
    pub fn push(&mut self, text: &str) -> Vec<Part> {
        self.held.push_str(text);
        let mut out = Vec::new();
        while self.step(&mut out) {}
        out
    }

    pub fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.held);
        match &self.message {
            // Output that never named a channel is not in this format. Show it as it is.
            None if !rest.contains("<|") => out.push(Part::Answer(rest)),
            None => {}
            Some(_) => self.body(rest, &mut out),
        }
        self.end(&mut out);
        out
    }

    fn step(&mut self, out: &mut Vec<Part>) -> bool {
        if self.message.is_none() {
            let Some(at) = self.held.find(BODY) else { return false };
            let header: String = self.held.drain(..at + BODY.len()).collect();
            self.message = Some(read_header(&header[..at]));
            return true;
        }
        let (end, marker) = match find_marker(&self.held, &ENDS) {
            Marker::Found(at, marker) => (at, Some(marker)),
            Marker::Possible(at) => (at, None),
            Marker::None => (self.held.len(), None),
        };
        let text: String = self.held.drain(..end).collect();
        self.body(text, out);
        let Some(marker) = marker else { return false };
        self.held.drain(..marker.len());
        self.end(out);
        true
    }

    fn body(&mut self, text: String, out: &mut Vec<Part>) {
        match &mut self.message {
            Some(Message::Call { arguments, .. }) => arguments.push_str(&text),
            Some(Message::Answer) => out.push(Part::Answer(text)),
            Some(Message::Reasoning) => out.push(Part::Reasoning(text)),
            None => {}
        }
    }

    fn end(&mut self, out: &mut Vec<Part>) {
        if let Some(Message::Call { name, arguments }) = self.message.take() {
            match serde_json::from_str::<Value>(arguments.trim()) {
                Ok(Value::Object(arguments)) => out.push(Part::Call(ToolInvocation::new(name, arguments))),
                // Arguments that are not an object cannot be passed to a tool.
                _ => out.push(Part::Answer(arguments)),
            }
        }
    }
}

/// The receiver can stand before or after the channel name.
fn read_header(header: &str) -> Message {
    // Tags separate words here just like spaces do.
    let header = header.replace("<|", " <|").replace("|>", "|> ");
    let words: Vec<&str> = header.split_whitespace().collect();
    let receiver = words.iter().rev().find_map(|w| w.strip_prefix("to=")).filter(|r| *r != "assistant");
    if let Some(receiver) = receiver {
        let name = receiver.strip_prefix("functions.").unwrap_or(receiver).to_owned();
        return Message::Call { name, arguments: String::new() };
    }
    // The model sometimes starts one channel and then changes to another. The last one counts.
    let channel = words.windows(2).rev().find(|pair| pair[0] == "<|channel|>").map(|pair| pair[1]);
    if channel == Some("analysis") { Message::Reasoning } else { Message::Answer }
}
