//! Talks to a worker by the OpenAI protocol, and turns its answers into engine events.

use super::process::WorkerProcess;
use crate::output::{OutputParser, ParserOptions, ToolInvocation};
use crate::sse::SseDecoder;
use crate::turn::{End, Turn};
use crate::{
    ChatPrompt, EmbedInput, EmbedRequest, Embeddings, EngineError, EngineEvent, EventStream, GenerateRequest,
    ModelSession, OutputFormat, Prompt, Result, Sampling, SessionInfo,
};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::{RequestBuilder, Response, StatusCode, Url};
use runner_protocol::openai::{EmbeddingResponse, EmbeddingVector, ToolCallDelta, ToolChoice, ToolChoiceMode, Usage};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// A long prompt can keep a worker busy for a while before the first token.
const SILENCE: Duration = Duration::from_secs(600);

#[derive(Clone)]
pub(super) struct Upstream {
    http: reqwest::Client,
    base: Url,
    key: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct ServedModel {
    pub id: String,
    /// The folder or repository the worker has loaded the model from.
    #[serde(default)]
    pub root: Option<String>,
    #[serde(default)]
    pub max_model_len: Option<u32>,
}

impl Upstream {
    /// Prompts travel without encryption, so only addresses of this computer are allowed.
    pub fn new(url: &str, key: Option<String>) -> Result<Self> {
        let refused = |reason: &str| EngineError::Worker(format!("`{url}` is not a usable worker address: {reason}"));
        let base = url.trim().trim_end_matches('/').trim_end_matches("/v1");
        let base = Url::parse(&format!("{base}/")).map_err(|e| refused(&e.to_string()))?;
        let host = base.host_str().unwrap_or_default().trim_matches(['[', ']']);
        let local = host.eq_ignore_ascii_case("localhost")
            || host.parse::<std::net::IpAddr>().is_ok_and(|address| address.is_loopback());
        if base.scheme() != "http" || !local {
            return Err(refused("it must be an http address of this computer, such as http://127.0.0.1:8000"));
        }
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(SILENCE)
            .build()
            .map_err(|e| refused(&e.to_string()))?;
        Ok(Self { http, base, key })
    }

    fn authorized(&self, request: RequestBuilder) -> RequestBuilder {
        match &self.key {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    fn url(&self, path: &str) -> Url {
        self.base.join(path).expect("the paths are fixed and valid")
    }

    pub async fn models(&self) -> Result<Vec<ServedModel>> {
        #[derive(Deserialize)]
        struct List {
            data: Vec<ServedModel>,
        }
        let request = self.authorized(self.http.get(self.url("v1/models"))).timeout(Duration::from_secs(10));
        let list: List = accepted(self.send(request).await?).await?.json().await.map_err(broken)?;
        Ok(list.data)
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Response> {
        accepted(self.send(self.authorized(self.http.post(self.url(path))).json(body)).await?).await
    }

    async fn send(&self, request: RequestBuilder) -> Result<Response> {
        request.send().await.map_err(|error| {
            let at = self.base.origin().ascii_serialization();
            // The error of the library names the address again and hides the reason in its chain.
            let mut reason: &dyn std::error::Error = &error;
            while let Some(source) = reason.source() {
                reason = source;
            }
            EngineError::Worker(format!("no answer from {at}: {reason}"))
        })
    }
}

fn broken(error: impl std::fmt::Display) -> EngineError {
    EngineError::Worker(format!("it sent something unexpected: {error}"))
}

/// Turns a refusal into the matching error.
async fn accepted(response: Response) -> Result<Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    let message = serde_json::from_str::<Value>(&body).ok().and_then(|value| error_message(&value));
    let message = message.unwrap_or_else(|| {
        let text: String = body.trim().chars().take(300).collect();
        if text.is_empty() { status.to_string() } else { text }
    });
    Err(match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY | StatusCode::PAYLOAD_TOO_LARGE => {
            EngineError::InvalidRequest(message)
        }
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => EngineError::Overloaded,
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            EngineError::Worker(format!("it refused the access key: {message}"))
        }
        _ => EngineError::Worker(message),
    })
}

/// `{"error": {"message": …}}`, `{"error": "…"}` or `{"message": …}`, depending on the version.
fn error_message(value: &Value) -> Option<String> {
    let error = value.get("error").unwrap_or(value);
    let text = error.as_str().or_else(|| error.get("message").and_then(Value::as_str));
    text.map(str::to_owned)
}

pub(super) struct UpstreamSession {
    upstream: Upstream,
    model: String,
    info: SessionInfo,
    /// Set when the model is unloaded.
    closed: CancellationToken,
    process: Option<WorkerProcess>,
    lost: AtomicBool,
}

impl UpstreamSession {
    /// `process` is the worker, if it was started for this session.
    pub fn new(upstream: Upstream, model: ServedModel, slots: u32, process: Option<WorkerProcess>) -> Self {
        // The memory belongs to the worker, which does not say how much it uses. Nor does it say
        // whether the model can see, but it gets all images.
        let context_length = model.max_model_len.unwrap_or(0);
        let info = SessionInfo { memory_bytes: 0, context_length, slots, vision: false };
        let (closed, lost) = (CancellationToken::new(), AtomicBool::new(false));
        Self { upstream, model: model.id, info, closed, process, lost }
    }

    /// A worker that has ended explains a failure better than a broken connection does.
    async fn explain(&self, error: EngineError) -> EngineError {
        let ended = match (&error, &self.process) {
            (EngineError::Worker(_), Some(process)) => process.ended_just_now().await,
            _ => None,
        };
        match ended {
            Some(status) => {
                self.lost.store(true, Ordering::Relaxed);
                EngineError::Worker(format!("it ended with {status}"))
            }
            None => error,
        }
    }
}

#[async_trait]
impl ModelSession for UpstreamSession {
    fn info(&self) -> SessionInfo {
        self.info.clone()
    }

    fn is_usable(&self) -> bool {
        !self.lost.load(Ordering::Relaxed)
    }

    async fn generate(&self, request: GenerateRequest, cancel: CancellationToken) -> Result<EventStream> {
        if self.closed.is_cancelled() {
            return Err(EngineError::Unloaded);
        }
        let (path, body) = encode(&self.model, &request)?;
        let (mut turn, stream) = Turn::new(cancel.clone());
        turn.report_progress(request.progress);
        turn.start_clock();
        // The caller learns about a refusal at once and not in the middle of an answer.
        let response = tokio::select! {
            biased;
            () = self.closed.cancelled() => return Err(EngineError::Unloaded),
            () = cancel.cancelled() => return Err(EngineError::Cancelled),
            response = self.upstream.post(path, &body) => response,
        };
        let response = match response {
            Ok(response) => response,
            Err(error) => return Err(self.explain(error).await),
        };
        let closed = self.closed.clone();
        tokio::spawn(async move {
            let mut answer = Answer::new(&request);
            // Dropping the response closes the connection, and the worker stops at once.
            let result = tokio::select! {
                biased;
                () = closed.cancelled() => Err(EngineError::Unloaded),
                () = cancel.cancelled() => Err(EngineError::Cancelled),
                result = answer.read(response, &mut turn) => result,
            };
            match result {
                Ok(()) => answer.finish(turn),
                Err(error) => turn.fail(error),
            }
        });
        Ok(stream)
    }

    async fn embed(&self, request: EmbedRequest) -> Result<Embeddings> {
        let body = encode_embedding(&self.model, &request)?;
        let work = async {
            let response = self.upstream.post("v1/embeddings", &body).await?;
            let response: EmbeddingResponse = response.json().await.map_err(broken)?;
            decode_embeddings(response, request.inputs.len())
        };
        let result = tokio::select! {
            biased;
            () = self.closed.cancelled() => return Err(EngineError::Unloaded),
            result = work => result,
        };
        match result {
            Err(error) => Err(self.explain(error).await),
            vectors => vectors,
        }
    }

    async fn unload(&self) {
        self.closed.cancel();
        if let Some(process) = &self.process {
            process.stop().await;
        }
    }
}

/// The path and body for a request.
fn encode(model: &str, request: &GenerateRequest) -> Result<(&'static str, Value)> {
    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    let path = match &request.prompt {
        Prompt::Chat(chat) => {
            encode_chat(chat, &mut body);
            "v1/chat/completions"
        }
        Prompt::Text(text) => {
            body.insert("prompt".into(), json!(text));
            "v1/completions"
        }
        Prompt::Tokens(tokens) => {
            body.insert("prompt".into(), json!(tokens));
            "v1/completions"
        }
    };
    body.insert("stream".into(), json!(true));
    // With the second option, the first event tells the length of the prompt already.
    body.insert("stream_options".into(), json!({"include_usage": true, "continuous_usage_stats": true}));
    encode_sampling(&request.sampling, &mut body);
    if let Some(limit) = request.max_tokens {
        body.insert("max_tokens".into(), json!(limit));
    }
    if !request.stop.is_empty() {
        body.insert("stop".into(), json!(request.stop));
    }
    if request.ignore_end {
        body.insert("ignore_eos".into(), json!(true));
    }
    match &request.format {
        None => {}
        Some(OutputFormat::Json) => {
            body.insert("response_format".into(), json!({"type": "json_object"}));
        }
        Some(OutputFormat::Schema(schema)) => {
            let format = json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}});
            body.insert("response_format".into(), format);
        }
    }
    Ok((path, Value::Object(body)))
}

fn encode_chat(chat: &ChatPrompt, body: &mut Map<String, Value>) {
    body.insert("messages".into(), json!(chat.messages));
    // Workers refuse a choice without tools.
    if !chat.tools.is_empty() && chat.tool_choice != Some(ToolChoice::Mode(ToolChoiceMode::None)) {
        body.insert("tools".into(), json!(chat.tools));
        if let Some(choice) = &chat.tool_choice {
            body.insert("tool_choice".into(), json!(choice));
        }
        if !chat.parallel_tool_calls {
            body.insert("parallel_tool_calls".into(), json!(false));
        }
    }
    if !chat.variables.is_empty() {
        body.insert("chat_template_kwargs".into(), Value::Object(chat.variables.clone()));
    }
}

/// Passes on what the caller has set. For the rest, a worker uses the settings that come with
/// the model.
fn encode_sampling(given: &Sampling, body: &mut Map<String, Value>) {
    // Written as text first, a value such as 0.7 stays short.
    let number = |value: f32| value.to_string().parse::<f64>().unwrap_or(f64::from(value));
    for (name, value) in [
        ("temperature", given.temperature),
        ("top_p", given.top_p),
        ("min_p", given.min_p),
        ("repetition_penalty", given.repeat_penalty),
        ("presence_penalty", given.presence_penalty),
        ("frequency_penalty", given.frequency_penalty),
    ] {
        if let Some(value) = value {
            body.insert(name.into(), json!(number(value)));
        }
    }
    if let Some(k) = given.top_k {
        // Newer workers want -1 for "all", and older ones know nothing else.
        body.insert("top_k".into(), if k == 0 { json!(-1) } else { json!(k) });
    }
    if let Some(seed) = given.seed {
        // Workers store it as a signed number.
        body.insert("seed".into(), json!(seed & (u64::MAX >> 1)));
    }
}

#[derive(Deserialize)]
struct Chunk {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Delta,
    /// Takes the place of `delta` if the prompt was no chat.
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    finish_reason: Option<String>,
    /// The stop sequence, or a number if the model ended the answer itself.
    #[serde(default, alias = "matched_stop")]
    stop_reason: Option<Value>,
}

/// Some versions send the reasoning under both names at once.
#[derive(Deserialize, Default)]
struct Delta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallDelta>>,
}

/// What is known of an answer while it arrives.
struct Answer {
    options: Option<ParserOptions>,
    /// Calls by their index: the name and the text of the arguments so far.
    calls: BTreeMap<u32, (String, String)>,
    /// Not every worker keeps to a limit of one call.
    single_call: bool,
    called: bool,
    end: Option<End>,
    usage: Option<Usage>,
    pieces: u64,
}

impl Answer {
    fn new(request: &GenerateRequest) -> Self {
        // Without a parser of its own for the model, a worker passes on reasoning and calls as
        // plain text. The runner then reads them like those of its own engines.
        let mut options = ParserOptions::default();
        if let Prompt::Chat(chat) = &request.prompt {
            options.expect_calls(&chat.tools, chat.parallel_tool_calls);
        }
        let single_call = options.single_call;
        let (options, calls) = (Some(options), BTreeMap::new());
        Self { options, calls, single_call, called: false, end: None, usage: None, pieces: 0 }
    }

    async fn read(&mut self, response: Response, turn: &mut Turn) -> Result<()> {
        let mut decoder = SseDecoder::default();
        let mut bytes = response.bytes_stream();
        while let Some(part) = bytes.next().await {
            let part =
                part.map_err(|_| EngineError::Worker("the connection broke in the middle of an answer".into()))?;
            for event in decoder.push(&part).map_err(broken)? {
                if event.trim() == "[DONE]" {
                    return self.complete();
                }
                self.event(&event, turn)?;
            }
        }
        // Without the end marker, the answer is only whole if its last part has a reason.
        self.complete()
    }

    fn complete(&self) -> Result<()> {
        match self.end {
            Some(_) => Ok(()),
            None => Err(EngineError::Worker("it closed the connection before the answer was complete".into())),
        }
    }

    fn event(&mut self, event: &str, turn: &mut Turn) -> Result<()> {
        let value: Value = serde_json::from_str(event).map_err(broken)?;
        if value.get("error").is_some_and(|error| !error.is_null()) || value["object"] == "error" {
            return Err(EngineError::Worker(error_message(&value).unwrap_or_else(|| "it reported an error".into())));
        }
        let chunk: Chunk = serde_json::from_value(value).map_err(broken)?;
        self.usage = chunk.usage.or(self.usage);
        if let Some(options) = self.options.take() {
            let usage = self.usage.unwrap_or_default();
            let cached = usage.prompt_tokens_details.map_or(0, |details| details.cached_tokens);
            turn.begin(OutputParser::new(options), usage.prompt_tokens as usize, cached as usize, usize::MAX);
        }
        for choice in chunk.choices {
            self.choice(choice, turn)?;
        }
        Ok(())
    }

    fn choice(&mut self, choice: Choice, turn: &mut Turn) -> Result<()> {
        let some = |text: Option<String>| text.filter(|text| !text.is_empty());
        let reasoning = some(choice.delta.reasoning_content).or_else(|| some(choice.delta.reasoning));
        let content = some(choice.delta.content).or_else(|| some(choice.text));
        let calls = choice.delta.tool_calls.unwrap_or_default();
        if reasoning.is_some() || content.is_some() || !calls.is_empty() {
            self.pieces += 1;
            turn.count_token();
        }
        if let Some(text) = reasoning {
            turn.event(EngineEvent::Reasoning(text));
        }
        if let Some(text) = content {
            turn.text(&text);
        }
        for call in calls {
            // A call is complete when the next one begins.
            if !self.calls.contains_key(&call.index) {
                self.send_calls(turn);
            }
            let (name, arguments) = self.calls.entry(call.index).or_default();
            name.push_str(&call.function.name.unwrap_or_default());
            arguments.push_str(&call.function.arguments.unwrap_or_default());
        }
        if let Some(reason) = choice.finish_reason {
            self.send_calls(turn);
            if let Some(Value::String(stop)) = choice.stop_reason {
                turn.stopped_by(stop);
            }
            self.end = Some(match reason.as_str() {
                "length" => End::Length,
                "abort" | "error" => return Err(EngineError::Worker("it gave up on the request".into())),
                _ => End::Stop,
            });
        }
        Ok(())
    }

    fn send_calls(&mut self, turn: &mut Turn) {
        for (name, arguments) in std::mem::take(&mut self.calls).into_values() {
            if self.single_call && self.called {
                break;
            }
            let parsed = if arguments.trim().is_empty() { Ok(Map::new()) } else { serde_json::from_str(&arguments) };
            self.called |= parsed.is_ok();
            turn.event(match parsed {
                Ok(parsed) => EngineEvent::ToolCall(ToolInvocation::new(name, parsed)),
                // Never drop output: what cannot be read as a call is shown as it was written.
                Err(_) => EngineEvent::Content(format!("{name}({arguments})")),
            });
        }
    }

    fn finish(self, turn: Turn) {
        let usage = self.usage.unwrap_or_default();
        let cached = usage.prompt_tokens_details.map_or(0, |details| details.cached_tokens);
        let generated = if usage.completion_tokens > 0 { usage.completion_tokens } else { self.pieces };
        turn.finish_with(self.end.unwrap_or(End::Stop), Usage::new(usage.prompt_tokens, generated, cached));
    }
}

fn encode_embedding(model: &str, request: &EmbedRequest) -> Result<Value> {
    let texts: Vec<_> =
        request.inputs.iter().filter_map(|i| if let EmbedInput::Text(t) = i { Some(t) } else { None }).collect();
    let tokens: Vec<_> =
        request.inputs.iter().filter_map(|i| if let EmbedInput::Tokens(t) = i { Some(t) } else { None }).collect();
    let input = match (texts.is_empty(), tokens.is_empty()) {
        (false, true) => json!(texts),
        (true, false) => json!(tokens),
        (true, true) => return Err(EngineError::InvalidRequest("there is no input".into())),
        (false, false) => return Err(EngineError::InvalidRequest("text and tokens cannot be mixed".into())),
    };
    let mut body = json!({"model": model, "input": input, "encoding_format": "float"});
    if let Some(dimensions) = request.dimensions {
        body["dimensions"] = json!(dimensions);
    }
    Ok(body)
}

fn decode_embeddings(mut response: EmbeddingResponse, expected: usize) -> Result<Embeddings> {
    response.data.sort_by_key(|item| item.index);
    if response.data.len() != expected {
        return Err(broken(format!("{} vectors for {expected} inputs", response.data.len())));
    }
    let vectors = response.data.into_iter().map(|item| {
        let EmbeddingVector::Float(mut vector) = item.embedding else { return Err(broken("a vector is not a list")) };
        let length = vector.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        if !length.is_finite() || length == 0.0 {
            return Err(broken("a vector has no direction"));
        }
        vector.iter_mut().for_each(|x| *x = (f64::from(*x) / length) as f32);
        Ok(vector)
    });
    Ok(Embeddings { vectors: vectors.collect::<Result<_>>()?, prompt_tokens: response.usage.prompt_tokens })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_addresses_of_this_computer_are_accepted() {
        for url in
            ["http://127.0.0.1:8000", "http://localhost:8000/v1", "http://[::1]:8000/", " http://127.0.0.1:1/v1/ "]
        {
            let upstream = Upstream::new(url, None).unwrap();
            assert!(upstream.url("v1/models").path() == "/v1/models", "{url}");
        }
        for url in ["http://10.0.0.8:8000", "https://example.com", "http://localhost.example.com", "file:///x", "8000"]
        {
            assert!(Upstream::new(url, None).is_err(), "{url}");
        }
    }

    #[test]
    fn a_worker_learns_that_only_one_call_is_wanted() {
        let sent = |extra: Value| {
            let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "U"}]});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let request = GenerateRequest::from_chat(&serde_json::from_value(body).unwrap()).unwrap();
            encode("m", &request).unwrap().1.get("parallel_tool_calls").cloned()
        };
        let tools = json!([{"type": "function", "function": {"name": "f"}}]);
        assert_eq!(sent(json!({"tools": tools, "parallel_tool_calls": false})), Some(json!(false)));
        assert_eq!(sent(json!({"tools": tools, "parallel_tool_calls": true})), None);
        assert_eq!(sent(json!({"tools": tools})), None);
        // Workers refuse the setting without tools.
        assert_eq!(sent(json!({"parallel_tool_calls": false})), None);
    }

    #[test]
    fn only_what_the_caller_has_set_is_sent() {
        let mut request = GenerateRequest::new(Prompt::Tokens(vec![1, 2]));
        let (path, body) = encode("m", &request).unwrap();
        assert_eq!((path, &body["prompt"]), ("v1/completions", &json!([1, 2])));
        for name in ["temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed", "stop", "max_tokens"] {
            assert!(body.get(name).is_none(), "{name}");
        }
        assert!(body.get("ignore_eos").is_none() && body.get("tools").is_none());
        // A value that changes nothing here can still differ from what the worker would use.
        request.sampling = Sampling {
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            seed: Some(u64::MAX),
            ..Default::default()
        };
        let (_, body) = encode("m", &request).unwrap();
        assert_eq!((&body["temperature"], &body["top_p"]), (&json!(0.0), &json!(1.0)));
        assert_eq!((&body["top_k"], &body["seed"]), (&json!(-1), &json!(i64::MAX)));
    }
}
