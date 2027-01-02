//! `/v1/messages`.

use crate::answer::{Full, arguments, collect, describe, id, sse, stream};
use crate::app::{App, Started};
use crate::error::{Body, Dialect, Problem};
use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use runner_engine::output::ToolInvocation;
use runner_engine::{EngineEvent, GenerateRequest, KeepLoaded, Outcome};
use runner_protocol::OneOrMany;
use runner_protocol::anthropic::*;
use runner_protocol::openai::{self, ChatCompletionRequest, ChatMessage, FinishReason, MessageContent, Role};
use serde_json::{Map, Value, json};
use std::sync::Arc;

const PING: &str = "event: ping\ndata: {\"type\": \"ping\"}\n\n";

/// Translates a request into the form that the engines read.
fn to_chat(request: MessagesRequest) -> Result<ChatCompletionRequest, Problem> {
    let mut messages = Vec::new();
    if let Some(system) = &request.system {
        messages.push(ChatMessage::new(Role::System, system.plain_text()));
    }
    for message in request.messages {
        let role = match message.role {
            MessageRole::User => Role::User,
            MessageRole::Assistant => Role::Assistant,
        };
        let blocks = match message.content {
            BlockContent::Text(text) => {
                messages.push(ChatMessage::new(role, text));
                continue;
            }
            BlockContent::Blocks(blocks) => blocks,
        };
        let (mut parts, mut calls, mut thoughts) = (Vec::new(), Vec::new(), String::new());
        for block in blocks {
            match block {
                ContentBlock::Text { text, .. } => parts.push(openai::ContentPart::Text { text }),
                ContentBlock::Image { source, .. } => parts.push(image(source)),
                ContentBlock::ToolUse { id, name, input, .. } => calls.push(openai::ToolCall {
                    id,
                    kind: "function".into(),
                    function: openai::FunctionCall { name, arguments: input.to_string() },
                }),
                // Results come before whatever else the user says.
                ContentBlock::ToolResult { tool_use_id, content, is_error, .. } => {
                    let mut text = content.map(|content| content.plain_text()).unwrap_or_default();
                    if is_error == Some(true) {
                        text = format!("Error: {text}");
                    }
                    let result = ChatMessage::new(Role::Tool, text);
                    messages.push(ChatMessage { tool_call_id: Some(tool_use_id), ..result });
                }
                ContentBlock::Thinking { thinking, .. } => thoughts.push_str(&thinking),
                ContentBlock::RedactedThinking { .. } => {}
            }
        }
        if parts.is_empty() && calls.is_empty() {
            continue;
        }
        let only_text = parts.iter().all(|part| matches!(part, openai::ContentPart::Text { .. }));
        let content = MessageContent::Parts(parts);
        let content = if only_text { MessageContent::Text(content.plain_text()) } else { content };
        messages.push(ChatMessage {
            content: Some(content),
            tool_calls: (!calls.is_empty()).then_some(calls),
            reasoning_content: (!thoughts.is_empty()).then_some(thoughts),
            ..ChatMessage::new(role, "")
        });
    }
    let tool = |tool: ToolDefinition| openai::Tool {
        kind: "function".into(),
        function: openai::FunctionSpec {
            name: tool.name,
            description: tool.description,
            parameters: Some(tool.input_schema),
            strict: None,
        },
    };
    let choice = request.tool_choice.map(|choice| match choice {
        ToolChoice::Auto { .. } => openai::ToolChoice::Mode(openai::ToolChoiceMode::Auto),
        ToolChoice::Any { .. } => openai::ToolChoice::Mode(openai::ToolChoiceMode::Required),
        ToolChoice::None => openai::ToolChoice::Mode(openai::ToolChoiceMode::None),
        ToolChoice::Tool { name, .. } => openai::ToolChoice::Named(openai::NamedToolChoice {
            kind: "function".into(),
            function: openai::FunctionName { name },
        }),
    });
    let thinks = matches!(request.thinking, Some(ThinkingConfig::Enabled { .. } | ThinkingConfig::Adaptive));
    if request.max_tokens == 0 {
        return Err(Problem::bad("`max_tokens` must be at least 1"));
    }
    Ok(ChatCompletionRequest {
        model: request.model,
        messages,
        stream: request.stream,
        max_tokens: Some(request.max_tokens),
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        stop: request.stop_sequences.map(OneOrMany::Many),
        tools: request.tools.map(|tools| tools.into_iter().map(tool).collect()),
        tool_choice: choice,
        chat_template_kwargs: Some(Map::from_iter([("enable_thinking".to_owned(), json!(thinks))])),
        ..Default::default()
    })
}

fn image(source: ImageSource) -> openai::ContentPart {
    let url = match source {
        ImageSource::Url { url } => url,
        ImageSource::Base64 { media_type, data } => format!("data:{media_type};base64,{data}"),
    };
    openai::ContentPart::ImageUrl { image_url: openai::ImageUrl { url, detail: None } }
}

fn stop_reason(outcome: &Outcome) -> StopReason {
    match outcome.reason {
        FinishReason::ToolCalls => StopReason::ToolUse,
        FinishReason::Length => StopReason::MaxTokens,
        _ if outcome.stop_sequence.is_some() => StopReason::StopSequence,
        _ => StopReason::EndTurn,
    }
}

fn tool_use(id: &str, name: &str, input: Value) -> ContentBlock {
    ContentBlock::ToolUse { id: format!("toolu_{id}"), name: name.to_owned(), input, cache_control: None }
}

pub(crate) async fn messages(State(app): State<Arc<App>>, Body(request): Body<MessagesRequest>) -> Response {
    // This API only shows reasoning to those who have asked for it.
    let shows_thoughts = matches!(request.thinking, Some(ThinkingConfig::Enabled { .. } | ThinkingConfig::Adaptive));
    let answered = async {
        let request = to_chat(request)?;
        let started =
            app.generate(&request.model, GenerateRequest::from_chat(&request)?, KeepLoaded::Unchanged).await?;
        if request.stream {
            Ok(stream_events(&app, started, shows_thoughts))
        } else {
            complete(&app, started, shows_thoughts).await
        }
    };
    answered.await.unwrap_or_else(|problem: Problem| problem.respond(Dialect::Anthropic))
}

fn message(model: String, content: Vec<ContentBlock>, usage: MessagesUsage) -> MessagesResponse {
    MessagesResponse {
        id: id("msg_"),
        kind: "message".into(),
        role: MessageRole::Assistant,
        model,
        content,
        stop_reason: None,
        stop_sequence: None,
        usage,
    }
}

async fn complete(app: &Arc<App>, mut started: Started, shows_thoughts: bool) -> Result<Response, Problem> {
    let _busy = app.busy();
    let headers = describe(&started);
    let Full { text, reasoning, calls, outcome } = collect(&mut started).await?;
    let mut content = Vec::new();
    if shows_thoughts && !reasoning.is_empty() {
        content.push(ContentBlock::Thinking { thinking: reasoning, signature: String::new() });
    }
    if !text.is_empty() {
        content.push(ContentBlock::text(text));
    }
    content.extend(calls.into_iter().map(|call| tool_use(&call.id, &call.name, Value::Object(call.arguments))));
    let cached = outcome.usage.prompt_tokens_details.map_or(0, |details| details.cached_tokens);
    let usage = MessagesUsage {
        input_tokens: outcome.usage.prompt_tokens.saturating_sub(cached),
        output_tokens: outcome.usage.completion_tokens,
        cache_read_input_tokens: cached,
        cache_creation_input_tokens: 0,
    };
    let body = MessagesResponse {
        stop_reason: Some(stop_reason(&outcome)),
        stop_sequence: outcome.stop_sequence,
        ..message(started.model.clone(), content, usage)
    };
    Ok((headers, Json(body)).into_response())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Open {
    Nothing,
    Thinking,
    Text,
    Call,
}

/// Numbers the blocks of an answer, and closes each before the next one begins.
struct Blocks {
    open: Open,
    next: u32,
}

impl Blocks {
    fn send(out: &mut Vec<u8>, event: &StreamEvent) {
        out.extend(sse(Some(event.name()), event));
    }

    fn close(&mut self, out: &mut Vec<u8>) {
        if self.open != Open::Nothing {
            Self::send(out, &StreamEvent::ContentBlockStop { index: self.next });
            self.next += 1;
            self.open = Open::Nothing;
        }
    }

    fn begin(&mut self, out: &mut Vec<u8>, kind: Open, content_block: ContentBlock) {
        self.close(out);
        Self::send(out, &StreamEvent::ContentBlockStart { index: self.next, content_block });
        self.open = kind;
    }

    fn delta(&mut self, out: &mut Vec<u8>, kind: Open, text: String) {
        if self.open != kind {
            let content_block = match kind {
                Open::Thinking => ContentBlock::Thinking { thinking: String::new(), signature: String::new() },
                _ => ContentBlock::text(""),
            };
            self.begin(out, kind, content_block);
        }
        let delta = match kind {
            Open::Thinking => BlockDelta::ThinkingDelta { thinking: text },
            Open::Call => BlockDelta::InputJsonDelta { partial_json: text },
            _ => BlockDelta::TextDelta { text },
        };
        Self::send(out, &StreamEvent::ContentBlockDelta { index: self.next, delta });
    }

    /// Ends a call, or sends all of it if it did not come in parts.
    fn call(&mut self, out: &mut Vec<u8>, call: &ToolInvocation) {
        if self.open != Open::Call {
            self.begin(out, Open::Call, tool_use(&call.id, &call.name, json!({})));
            self.delta(out, Open::Call, arguments(call));
        }
        self.close(out);
    }
}

fn stream_events(app: &Arc<App>, started: Started, shows_thoughts: bool) -> Response {
    let usage = MessagesUsage {
        input_tokens: started.prompt_tokens.saturating_sub(started.cached_tokens),
        output_tokens: 0,
        cache_read_input_tokens: started.cached_tokens,
        cache_creation_input_tokens: 0,
    };
    let mut first = Vec::new();
    Blocks::send(&mut first, &StreamEvent::MessageStart { message: message(started.model.clone(), Vec::new(), usage) });
    let mut blocks = Blocks { open: Open::Nothing, next: 0 };
    stream(app, started, "text/event-stream", Some(PING), first, move |event| {
        let mut out = Vec::new();
        match event {
            Ok(EngineEvent::Started { .. } | EngineEvent::Progress(_)) => {}
            Ok(EngineEvent::Reasoning(text)) if shows_thoughts => blocks.delta(&mut out, Open::Thinking, text),
            Ok(EngineEvent::Reasoning(_)) => {}
            Ok(EngineEvent::Content(text)) => blocks.delta(&mut out, Open::Text, text),
            Ok(EngineEvent::ToolCallStart { id, name, .. }) => {
                blocks.begin(&mut out, Open::Call, tool_use(&id, &name, json!({})));
            }
            Ok(EngineEvent::ToolCallDelta { arguments, .. }) => blocks.delta(&mut out, Open::Call, arguments),
            Ok(EngineEvent::ToolCall(call)) => blocks.call(&mut out, &call),
            Ok(EngineEvent::Finished(outcome)) => {
                blocks.close(&mut out);
                let reason = Some(stop_reason(&outcome));
                let usage = DeltaUsage { output_tokens: outcome.usage.completion_tokens };
                let delta = MessageDeltaBody { stop_reason: reason, stop_sequence: outcome.stop_sequence };
                Blocks::send(&mut out, &StreamEvent::MessageDelta { delta, usage });
                Blocks::send(&mut out, &StreamEvent::MessageStop);
            }
            Err(problem) => Blocks::send(&mut out, &StreamEvent::Error { error: problem.anthropic_body().error }),
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_with_tools_keeps_its_order() {
        let request = serde_json::from_value(json!({
            "model": "m", "max_tokens": 10, "system": "be brief", "stop_sequences": ["x"],
            "tool_choice": {"type": "tool", "name": "f"},
            "tools": [{"name": "f", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm", "signature": ""},
                    {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}}]},
                {"role": "user", "content": [
                    {"type": "text", "text": "here"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "no", "is_error": true},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QQ=="}}]}
            ]
        }));
        let chat = to_chat(request.unwrap()).unwrap();
        let roles: Vec<_> = chat.messages.iter().map(|message| message.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "user"]);
        let call = &chat.messages[2].tool_calls.as_ref().unwrap()[0];
        assert_eq!((call.id.as_str(), call.function.arguments.as_str()), ("toolu_1", "{\"a\":1}"));
        assert_eq!(chat.messages[2].reasoning_content.as_deref(), Some("hm"));
        assert_eq!(chat.messages[3].content, Some("Error: no".into()));
        assert!(chat.messages[4].content.as_ref().unwrap().has_media());
        assert_eq!(chat.chat_template_kwargs.unwrap()["enable_thinking"], false);
        assert_eq!((chat.stop.unwrap().into_vec(), chat.max_tokens), (vec!["x".to_owned()], Some(10)));
    }
}
