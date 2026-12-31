//! `run`: a question, or a whole conversation. Nothing of it is written to disk.

use crate::args::Run;
use crate::client::{Client, Refusal};
use crate::models::pull_with;
use crate::show::{self, ACCENT, BAD, DIM, STRONG, paint};
use crate::{Context, Result};
use futures_util::StreamExt;
use reqwest::Method;
use runner_protocol::manage::ModelsResponse;
use runner_protocol::openai::*;
use rustyline::error::ReadlineError;
use serde_json::{Value, json};
use std::io::{IsTerminal, Read, Write};

const HELP: &str = "\
/new             forget the conversation
/system <text>   give the model instructions
/model <name>    go on with another model
/think on|off    let the model think first, or not
/quit            leave (also Ctrl-D)
Ctrl-C stops an answer. A line that ends with \\ continues in the next one.";

struct Talk {
    client: Client,
    model: String,
    system: Option<String>,
    messages: Vec<ChatMessage>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    think: Option<bool>,
}

#[derive(Default)]
struct Answer {
    text: String,
    reasoning: String,
    usage: Usage,
    timings: Timings,
    model: String,
    stopped: bool,
}

pub async fn run(context: &Context, args: Run) -> Result<()> {
    let mut prompt = args.prompt.join(" ");
    if !std::io::stdin().is_terminal() && (prompt.is_empty() || has_piped_text()) {
        // `cat notes.txt | pengby-runner run model "Summarize this"`
        let piped = piped_text().await?;
        let piped = piped.trim();
        if !piped.is_empty() {
            prompt = if prompt.is_empty() { piped.to_owned() } else { format!("{prompt}\n\n{piped}") };
        }
        if prompt.is_empty() {
            return Err("there is no question; write it after the model's name".into());
        }
    }
    let client = context.connect().await?;
    let mut talk = Talk {
        client,
        model: args.model,
        system: args.system,
        messages: Vec::new(),
        temperature: args.temperature,
        max_tokens: args.max_tokens,
        think: args.think,
    };
    if prompt.is_empty() {
        if context.json {
            return Err("--json needs a question".into());
        }
        // Before the first question, so that nobody writes one and then waits for a download.
        talk.fetch().await?;
        return talk.converse().await;
    }
    let answer = talk.ask(prompt, context.json).await?;
    if context.json {
        show::json(&json!({
            "model": answer.model, "content": answer.text, "reasoning_content": answer.reasoning,
            "usage": answer.usage, "timings": answer.timings,
        }));
    }
    if answer.stopped { Err("stopped".into()) } else { Ok(()) }
}

/// Whether the standard input is a pipe or a file. Programs that start others often leave them
/// some other input that never ends, and nothing in it is meant for the model.
fn has_piped_text() -> bool {
    #[cfg(unix)]
    {
        use std::os::fd::AsFd;
        let input = std::io::stdin();
        let kind = rustix::fs::fstat(input.as_fd()).map(|stat| rustix::fs::FileType::from_raw_mode(stat.st_mode));
        kind.is_ok_and(|kind| kind.is_fifo() || kind.is_file())
    }
    #[cfg(windows)]
    {
        !std::io::stdin().is_terminal() && crate::win32::input_is_pipe_or_file()
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

async fn piped_text() -> Result<String> {
    let mut reading = tokio::task::spawn_blocking(|| {
        let mut text = String::new();
        std::io::stdin().read_to_string(&mut text).map(|_| text)
    });
    let patience = std::time::Duration::from_secs(2);
    let text = match tokio::time::timeout(patience, &mut reading).await {
        Ok(text) => text,
        Err(_) => {
            show::note(paint(DIM, "Waiting for the end of the standard input…"));
            reading.await
        }
    };
    Ok(text??)
}

/// Splits a stream into its events. A character can be spread over two parts.
#[derive(Default)]
struct Events(Vec<u8>);

impl Events {
    fn push(&mut self, part: &[u8]) -> Vec<Value> {
        self.0.extend_from_slice(part);
        let mut events = Vec::new();
        while let Some(end) = self.0.windows(2).position(|pair| pair == b"\n\n") {
            let event: Vec<u8> = self.0.drain(..end + 2).collect();
            let text = String::from_utf8_lossy(&event);
            let data = text.lines().filter_map(|line| line.strip_prefix("data:"));
            events.extend(data.filter_map(|data| serde_json::from_str(data.trim()).ok()));
        }
        events
    }
}

/// The answer goes to the standard output. Thoughts and speeds go beside it, so that
/// `pengby-runner run … > file` keeps only the answer.
struct Printer {
    quiet: bool,
    thinking: bool,
    ends_line: bool,
}

impl Printer {
    fn thought(&mut self, text: &str) {
        if !self.quiet {
            self.thinking = true;
            let _ = write!(anstream::stderr(), "{}", paint(DIM, text));
            let _ = std::io::stderr().flush();
        }
    }

    fn text(&mut self, text: &str) {
        if self.quiet || text.is_empty() {
            return;
        }
        if std::mem::take(&mut self.thinking) {
            show::note("\n");
        }
        let mut out = std::io::stdout();
        if out.write_all(text.as_bytes()).and_then(|()| out.flush()).is_err() {
            std::process::exit(0);
        }
        self.ends_line = text.ends_with('\n');
    }

    fn end(&mut self) {
        if !self.quiet && !self.ends_line {
            let _ = writeln!(std::io::stdout());
        }
    }
}

/// Whether the runner takes `name` for the model `id`. The part behind the colon may be left out.
fn is_called(id: &str, name: &str) -> bool {
    id.eq_ignore_ascii_case(name) || id.split_once(':').is_some_and(|(family, _)| family.eq_ignore_ascii_case(name))
}

impl Talk {
    /// Downloads the model if neither this computer nor another one of the cluster has it.
    async fn fetch(&mut self) -> Result<()> {
        let ModelsResponse { models, remote } = serde_json::from_value(self.client.get("/models").await?)?;
        let mut ids = models.iter().map(|known| &known.model.id).chain(remote.iter().map(|known| &known.id));
        if !ids.any(|id| is_called(id, &self.model)) {
            self.model = pull_with(&self.client, &self.model, None).await?.model_id;
        }
        Ok(())
    }

    async fn ask(&mut self, prompt: String, quiet: bool) -> Result<Answer> {
        self.messages.push(ChatMessage::new(Role::User, prompt));
        let result = self.answer(quiet).await;
        match &result {
            Ok(answer) if !answer.text.is_empty() => {
                self.messages.push(ChatMessage::new(Role::Assistant, answer.text.clone()));
            }
            // Two questions in a row confuse many models.
            _ => drop(self.messages.pop()),
        }
        result
    }

    async fn answer(&mut self, quiet: bool) -> Result<Answer> {
        let system = self.system.iter().map(|text| ChatMessage::new(Role::System, text.clone()));
        let mut request = ChatCompletionRequest {
            model: self.model.clone(),
            messages: system.chain(self.messages.iter().cloned()).collect(),
            stream: true,
            stream_options: Some(StreamOptions { include_usage: true }),
            temperature: self.temperature,
            max_tokens: self.max_tokens,
            reasoning_effort: self.think.map(|think| if think { "high" } else { "none" }.to_owned()),
            ..Default::default()
        };
        let path = "/v1/chat/completions";
        let response = match self.client.send(Method::POST, path, Some(&request)).await {
            Err(error) if Refusal::code_of(&*error) == Some("model_not_found") => {
                let pulled = pull_with(&self.client, &self.model, None).await?;
                self.model.clone_from(&pulled.model_id);
                request.model = pulled.model_id;
                self.client.send(Method::POST, path, Some(&request)).await?
            }
            other => other?,
        };
        let mut parts = response.bytes_stream();
        let mut events = Events::default();
        let mut printer = Printer { quiet, thinking: false, ends_line: false };
        let mut answer = Answer::default();
        loop {
            let part = tokio::select! {
                part = parts.next() => part,
                _ = tokio::signal::ctrl_c() => {
                    answer.stopped = true;
                    break;
                }
            };
            let Some(part) = part else { break };
            for event in events.push(&part?) {
                if let Some(message) = event["error"]["message"].as_str() {
                    printer.end();
                    return Err(message.to_owned().into());
                }
                let chunk: ChatCompletionChunk = serde_json::from_value(event)?;
                answer.model = chunk.model;
                (answer.usage, answer.timings) =
                    (chunk.usage.unwrap_or(answer.usage), chunk.timings.unwrap_or(answer.timings));
                for choice in chunk.choices {
                    if let Some(thought) = choice.delta.reasoning_content {
                        printer.thought(&thought);
                        answer.reasoning.push_str(&thought);
                    }
                    if let Some(text) = choice.delta.content {
                        printer.text(&text);
                        answer.text.push_str(&text);
                    }
                }
            }
        }
        printer.end();
        if !quiet && !answer.stopped {
            show::note(paint(DIM, summary(&answer)));
        }
        Ok(answer)
    }

    async fn converse(&mut self) -> Result<()> {
        show::note(format!(
            "{} {}",
            paint(STRONG, &self.model),
            paint(DIM, "· /help shows what you can do besides asking")
        ));
        // The history is only in memory, because questions are nobody else's business.
        let mut editor = rustyline::DefaultEditor::new()?;
        loop {
            let read = tokio::task::spawn_blocking(move || {
                let question = read(&mut editor);
                (editor, question)
            });
            let question;
            (editor, question) = read.await?;
            let question = match question {
                Ok(question) => question,
                Err(ReadlineError::Interrupted | ReadlineError::Eof) => return Ok(()),
                Err(error) => return Err(error.into()),
            };
            let (word, rest) = question.trim().split_once(char::is_whitespace).unwrap_or((question.trim(), ""));
            let rest = rest.trim();
            match word {
                "" => {}
                "/quit" | "/exit" | "/bye" => return Ok(()),
                "/help" | "/?" => show::note(HELP),
                "/new" => {
                    self.messages.clear();
                    show::note(paint(DIM, "A new conversation."));
                }
                "/system" => {
                    self.system = (!rest.is_empty()).then(|| rest.to_owned());
                    show::note(paint(
                        DIM,
                        if rest.is_empty() { "No instructions any more." } else { "The model will follow this." },
                    ));
                }
                "/model" if !rest.is_empty() => {
                    let before = std::mem::replace(&mut self.model, rest.to_owned());
                    match self.fetch().await {
                        Ok(()) => show::note(paint(DIM, format!("{} answers from now on.", self.model))),
                        Err(error) => {
                            self.model = before;
                            show::note(format!("{} {error}", paint(BAD, "Error:")));
                        }
                    }
                }
                "/think" if matches!(rest, "on" | "off") => {
                    self.think = Some(rest == "on");
                    show::note(paint(DIM, format!("Thinking is {rest}.")));
                }
                _ if word.starts_with('/') && !word[1..].contains('/') => {
                    show::note(format!("{} There is no `{word}` like this.\n{HELP}", paint(BAD, "?")));
                }
                _ => match self.ask(question, false).await {
                    Ok(answer) if answer.stopped => show::note(paint(DIM, "Stopped.")),
                    Ok(_) => {}
                    Err(error) => show::note(format!("{} {error}", paint(BAD, "Error:"))),
                },
            }
        }
    }
}

fn read(editor: &mut rustyline::DefaultEditor) -> rustyline::Result<String> {
    let mut question = String::new();
    loop {
        let sign = if question.is_empty() { "› " } else { "… " };
        let line = editor.readline(&(sign, &*paint(ACCENT, sign)))?;
        match line.strip_suffix('\\') {
            Some(line) => {
                question.push_str(line);
                question.push('\n');
            }
            None => {
                question.push_str(&line);
                if !question.trim().is_empty() {
                    let _ = editor.add_history_entry(&question);
                }
                return Ok(question);
            }
        }
    }
}

fn summary(answer: &Answer) -> String {
    let cached = answer.usage.prompt_tokens_details.map_or(0, |details| details.cached_tokens);
    let cached = if cached > 0 { format!(" ({} cached)", show::count(cached)) } else { String::new() };
    format!(
        "{:.1} tokens/s · first token {} · {} read{cached} · {} written",
        answer.timings.decode_tps,
        show::milliseconds(answer.timings.ttft_ms),
        show::count(answer.usage.prompt_tokens),
        show::count(answer.usage.completion_tokens),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_are_known_without_the_part_behind_the_colon() {
        for (id, name, is_it) in [
            ("qwen3:4b", "qwen3:4b", true),
            ("qwen3:4b", "Qwen3", true),
            ("qwen3:4b", "qwen3:8b", false),
            ("qwen3:4b", "qwen", false),
            ("hf:o/r", "HF:o/r", true),
        ] {
            assert_eq!(is_called(id, name), is_it, "{id} {name}");
        }
    }

    #[test]
    fn events_may_arrive_in_any_parts() {
        let stream = "data: {\"a\": \"ü\"}\n\n: keep\n\nevent: x\ndata: {\"b\": 2}\n\ndata: [DONE]\n\n".as_bytes();
        for size in 1..stream.len() {
            let mut events = Events::default();
            let seen: Vec<Value> = stream.chunks(size).flat_map(|part| events.push(part)).collect();
            assert_eq!(seen, [json!({"a": "ü"}), json!({"b": 2})], "{size}");
        }
    }
}
