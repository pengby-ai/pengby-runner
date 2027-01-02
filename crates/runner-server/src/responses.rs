//! `/v1/responses`. Nothing is stored, so each request has to bring the whole conversation.

use crate::answer::{Full, arguments, collect, describe, id, sse, stream};
use crate::app::{App, Started};
use crate::error::{Body, Problem};
use crate::node::now_ms;
use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use runner_engine::output::ToolInvocation;
use runner_engine::{EngineEvent, GenerateRequest, KeepLoaded, Outcome};
use runner_protocol::openai::*;
use serde_json::Value;
use std::sync::Arc;

fn text_of(content: ResponsesContent) -> MessageContent {
    let parts = match content {
        ResponsesContent::Text(text) => return MessageContent::Text(text),
        ResponsesContent::Parts(parts) => parts,
    };
    let part = |part| match part {
        ResponsesContentPart::InputText { text }
        | ResponsesContentPart::OutputText { text, .. }
        | ResponsesContentPart::SummaryText { text } => ContentPart::Text { text },
        ResponsesContentPart::InputImage { image_url, detail } => {
            ContentPart::ImageUrl { image_url: ImageUrl { url: image_url.unwrap_or_default(), detail } }
        }
    };
    let content = MessageContent::Parts(parts.into_iter().map(part).collect());
    if content.has_media() { content } else { MessageContent::Text(content.plain_text()) }
}

fn to_chat(request: ResponsesRequest) -> Result<ChatCompletionRequest, Problem> {
    if request.previous_response_id.is_some() {
        let reason = "`previous_response_id` is not supported, because this server stores no conversations; \
                      send all earlier messages in `input`";
        return Err(Problem::bad(reason));
    }
    let mut messages: Vec<ChatMessage> = Vec::new();
    messages.extend(request.instructions.map(|text| ChatMessage::new(Role::System, text)));
    let items = match request.input {
        ResponsesInput::Text(text) => {
            messages.push(ChatMessage::new(Role::User, text));
            Vec::new()
        }
        ResponsesInput::Items(items) => items,
    };
    let mut thoughts: Option<String> = None;
    for item in items {
        let item = match item {
            ResponsesInputItem::Message { role, content } => ResponsesTypedItem::Message { id: None, role, content },
            ResponsesInputItem::Typed(item) => item,
        };
        match item {
            ResponsesTypedItem::Message { role, content, .. } => messages.push(ChatMessage {
                content: Some(text_of(content)),
                reasoning_content: thoughts.take().filter(|_| role == Role::Assistant),
                ..ChatMessage::new(role, "")
            }),
            ResponsesTypedItem::FunctionCall { call_id, name, arguments, .. } => {
                let call =
                    ToolCall { id: call_id, kind: "function".into(), function: FunctionCall { name, arguments } };
                // Calls that were made together belong to one message.
                let last = messages.last_mut().filter(|last| last.role == Role::Assistant);
                match last {
                    Some(last) => last.tool_calls.get_or_insert_default().push(call),
                    None => messages.push(ChatMessage {
                        content: None,
                        reasoning_content: thoughts.take(),
                        tool_calls: Some(vec![call]),
                        ..ChatMessage::new(Role::Assistant, "")
                    }),
                }
            }
            ResponsesTypedItem::FunctionCallOutput { call_id, output } => {
                let text = output.as_str().map_or_else(|| output.to_string(), str::to_owned);
                messages.push(ChatMessage { tool_call_id: Some(call_id), ..ChatMessage::new(Role::Tool, text) });
            }
            ResponsesTypedItem::Reasoning { summary, .. } => {
                thoughts = Some(text_of(ResponsesContent::Parts(summary)).plain_text()).filter(|text| !text.is_empty());
            }
        }
    }
    let mut tools = Vec::new();
    for tool in request.tools.unwrap_or_default() {
        let Some(name) = tool.name.filter(|_| tool.kind == "function") else {
            return Err(Problem::bad(format!("tools of the type `{}` are not available here", tool.kind)));
        };
        let function =
            FunctionSpec { name, description: tool.description, parameters: tool.parameters, strict: tool.strict };
        tools.push(Tool { kind: "function".into(), function });
    }
    let tool_choice = match request.tool_choice {
        None => None,
        Some(Value::Object(choice)) => {
            let name = choice.get("name").and_then(Value::as_str);
            let name = name.ok_or_else(|| Problem::bad("`tool_choice` names no function"))?.to_owned();
            Some(ToolChoice::Named(NamedToolChoice { kind: "function".into(), function: FunctionName { name } }))
        }
        Some(mode) => Some(serde_json::from_value(mode).map_err(|_| Problem::bad("`tool_choice` is not valid"))?),
    };
    let format = request.text.and_then(|text| text.format);
    let response_format = match format.as_ref().and_then(|format| format.get("type")).and_then(Value::as_str) {
        None | Some("text") => None,
        Some("json_object") => Some(ResponseFormat::JsonObject),
        Some("json_schema") => {
            // The fields of the schema are not nested in this API.
            let schema = serde_json::from_value(format.unwrap_or_default());
            let json_schema = schema.map_err(|e| Problem::bad(format!("`text.format` is not valid: {e}")))?;
            Some(ResponseFormat::JsonSchema { json_schema })
        }
        Some(other) => return Err(Problem::bad(format!("the text format `{other}` is not supported"))),
    };
    Ok(ChatCompletionRequest {
        model: request.model,
        messages,
        stream: request.stream,
        max_tokens: request.max_output_tokens,
        temperature: request.temperature,
        top_p: request.top_p,
        tools: (!tools.is_empty()).then_some(tools),
        tool_choice,
        response_format,
        reasoning_effort: request.reasoning.and_then(|reasoning| reasoning.effort),
        ..Default::default()
    })
}

fn usage(outcome: &Outcome) -> ResponsesUsage {
    let usage = outcome.usage;
    ResponsesUsage {
        input_tokens: usage.prompt_tokens,
        output_tokens: usage.completion_tokens,
        total_tokens: usage.total_tokens,
        input_tokens_details: usage.prompt_tokens_details.unwrap_or_default(),
    }
}

fn message_item(id: String, text: String) -> ResponsesTypedItem {
    let part = ResponsesContentPart::OutputText { text, annotations: Vec::new() };
    ResponsesTypedItem::Message { id: Some(id), role: Role::Assistant, content: ResponsesContent::Parts(vec![part]) }
}

fn reasoning_item(id: String, text: String) -> ResponsesTypedItem {
    ResponsesTypedItem::Reasoning { id: Some(id), summary: vec![ResponsesContentPart::SummaryText { text }] }
}

fn call_item(id: String, call: &str, name: String, arguments: String) -> ResponsesTypedItem {
    ResponsesTypedItem::FunctionCall { id: Some(id), call_id: format!("call_{call}"), name, arguments, status: None }
}

fn close(response: &mut ResponseObject, outcome: &Outcome) {
    response.usage = Some(usage(outcome));
    response.status = ResponseStatus::Completed;
    if outcome.reason == FinishReason::Length {
        response.status = ResponseStatus::Incomplete;
        response.incomplete_details = Some(IncompleteDetails { reason: "max_output_tokens".into() });
    }
}

pub(crate) async fn responses(
    State(app): State<Arc<App>>,
    Body(request): Body<ResponsesRequest>,
) -> Result<Response, Problem> {
    let request = to_chat(request)?;
    let mut started =
        app.generate(&request.model, GenerateRequest::from_chat(&request)?, KeepLoaded::Unchanged).await?;
    let mut response = ResponseObject {
        id: id("resp_"),
        object: "response".into(),
        created_at: now_ms() / 1000,
        status: ResponseStatus::InProgress,
        model: started.model.clone(),
        output: Vec::new(),
        usage: None,
        error: None,
        incomplete_details: None,
    };
    if request.stream {
        return Ok(stream_events(&app, started, response));
    }
    let _busy = app.busy();
    let headers = describe(&started);
    let Full { text, reasoning, calls, outcome } = collect(&mut started).await?;
    if !reasoning.is_empty() {
        response.output.push(reasoning_item(id("rs_"), reasoning));
    }
    if !text.is_empty() || calls.is_empty() {
        response.output.push(message_item(id("msg_"), text));
    }
    response.output.extend(calls.into_iter().map(|call| {
        let arguments = arguments(&call);
        call_item(id("fc_"), &call.id, call.name, arguments)
    }));
    close(&mut response, &outcome);
    Ok((headers, Json(response)).into_response())
}

/// The item that is being written.
enum Open {
    Reasoning { id: String, text: String },
    Message { id: String, text: String },
    Call { id: String, call: String, name: String, arguments: String },
}

struct Writer {
    response: ResponseObject,
    open: Option<Open>,
    number: u64,
}

impl Writer {
    fn send(&mut self, out: &mut Vec<u8>, build: impl FnOnce(u64) -> ResponsesEvent) {
        let event = serde_json::to_value(build(self.number)).expect("events are plain data");
        self.number += 1;
        out.extend(sse(event["type"].as_str(), &event));
    }

    fn index(&self) -> u32 {
        self.response.output.len() as u32
    }

    fn write(&mut self, out: &mut Vec<u8>, is_reasoning: bool, delta: String) {
        let output_index = self.index();
        match &mut self.open {
            Some(Open::Reasoning { id, text }) if is_reasoning => {
                text.push_str(&delta);
                let item_id = id.clone();
                return self.send(out, |sequence_number| ResponsesEvent::ReasoningSummaryTextDelta {
                    sequence_number,
                    item_id,
                    output_index,
                    summary_index: 0,
                    delta,
                });
            }
            Some(Open::Message { id, text }) if !is_reasoning => {
                text.push_str(&delta);
                let item_id = id.clone();
                return self.send(out, |sequence_number| ResponsesEvent::OutputTextDelta {
                    sequence_number,
                    item_id,
                    output_index,
                    content_index: 0,
                    delta,
                });
            }
            _ => {}
        }
        self.finish_item(out);
        let output_index = self.index();
        if is_reasoning {
            let item_id = id("rs_");
            let item = ResponsesTypedItem::Reasoning { id: Some(item_id.clone()), summary: Vec::new() };
            self.send(out, |sequence_number| ResponsesEvent::OutputItemAdded { sequence_number, output_index, item });
            self.open = Some(Open::Reasoning { id: item_id, text: String::new() });
        } else {
            let item_id = id("msg_");
            let content = ResponsesContent::Parts(Vec::new());
            let item = ResponsesTypedItem::Message { id: Some(item_id.clone()), role: Role::Assistant, content };
            self.send(out, |sequence_number| ResponsesEvent::OutputItemAdded { sequence_number, output_index, item });
            let part = ResponsesContentPart::OutputText { text: String::new(), annotations: Vec::new() };
            let id = item_id.clone();
            self.send(out, |sequence_number| ResponsesEvent::ContentPartAdded {
                sequence_number,
                item_id,
                output_index,
                content_index: 0,
                part,
            });
            self.open = Some(Open::Message { id, text: String::new() });
        }
        self.write(out, is_reasoning, delta);
    }

    fn finish_item(&mut self, out: &mut Vec<u8>) {
        let output_index = self.index();
        let item = match self.open.take() {
            None => return,
            Some(Open::Reasoning { id, text }) => reasoning_item(id, text),
            Some(Open::Message { id, text }) => {
                let (item_id, done) = (id.clone(), text.clone());
                self.send(out, |sequence_number| ResponsesEvent::OutputTextDone {
                    sequence_number,
                    item_id,
                    output_index,
                    content_index: 0,
                    text: done,
                });
                let (item_id, part) =
                    (id.clone(), ResponsesContentPart::OutputText { text: text.clone(), annotations: Vec::new() });
                self.send(out, |sequence_number| ResponsesEvent::ContentPartDone {
                    sequence_number,
                    item_id,
                    output_index,
                    content_index: 0,
                    part,
                });
                message_item(id, text)
            }
            // Something else follows, or nothing, so it was not written to its end.
            Some(Open::Call { id, call, name, arguments }) => {
                let mut item = call_item(id, &call, name, arguments);
                if let ResponsesTypedItem::FunctionCall { status, .. } = &mut item {
                    *status = Some(ResponseStatus::Incomplete);
                }
                item
            }
        };
        self.add(out, item);
    }

    fn add(&mut self, out: &mut Vec<u8>, item: ResponsesTypedItem) {
        let output_index = self.index();
        self.response.output.push(item.clone());
        self.send(out, |sequence_number| ResponsesEvent::OutputItemDone { sequence_number, output_index, item });
    }

    fn begin_call(&mut self, out: &mut Vec<u8>, call: String, name: String) {
        self.finish_item(out);
        let (output_index, id) = (self.index(), id("fc_"));
        let item = call_item(id.clone(), &call, name.clone(), String::new());
        self.send(out, |sequence_number| ResponsesEvent::OutputItemAdded { sequence_number, output_index, item });
        self.open = Some(Open::Call { id, call, name, arguments: String::new() });
    }

    fn write_arguments(&mut self, out: &mut Vec<u8>, delta: String) {
        let output_index = self.index();
        let Some(Open::Call { id, arguments, .. }) = &mut self.open else { return };
        arguments.push_str(&delta);
        let item_id = id.clone();
        self.send(out, |sequence_number| ResponsesEvent::FunctionCallArgumentsDelta {
            sequence_number,
            item_id,
            output_index,
            delta,
        });
    }

    /// Ends a call, or sends all of it if it did not come in parts.
    fn call(&mut self, out: &mut Vec<u8>, made: ToolInvocation) {
        if !matches!(self.open, Some(Open::Call { .. })) {
            let arguments = arguments(&made);
            self.begin_call(out, made.id, made.name);
            self.write_arguments(out, arguments);
        }
        let output_index = self.index();
        let Some(Open::Call { id, call, name, arguments }) = self.open.take() else { return };
        let (item_id, done) = (id.clone(), arguments.clone());
        self.send(out, |sequence_number| ResponsesEvent::FunctionCallArgumentsDone {
            sequence_number,
            item_id,
            output_index,
            arguments: done,
        });
        self.add(out, call_item(id, &call, name, arguments));
    }
}

fn stream_events(app: &Arc<App>, started: Started, response: ResponseObject) -> Response {
    let mut writer = Writer { response, open: None, number: 0 };
    let mut first = Vec::new();
    let response = writer.response.clone();
    writer.send(&mut first, |sequence_number| ResponsesEvent::Created { sequence_number, response });
    let response = writer.response.clone();
    writer.send(&mut first, |sequence_number| ResponsesEvent::InProgress { sequence_number, response });
    stream(app, started, "text/event-stream", Some(": still working\n\n"), first, move |event| {
        let mut out = Vec::new();
        match event {
            Ok(EngineEvent::Started { .. } | EngineEvent::Progress(_)) => {}
            Ok(EngineEvent::Reasoning(text)) => writer.write(&mut out, true, text),
            Ok(EngineEvent::Content(text)) => writer.write(&mut out, false, text),
            Ok(EngineEvent::ToolCallStart { id, name, .. }) => writer.begin_call(&mut out, id, name),
            Ok(EngineEvent::ToolCallDelta { arguments, .. }) => writer.write_arguments(&mut out, arguments),
            Ok(EngineEvent::ToolCall(call)) => writer.call(&mut out, call),
            Ok(EngineEvent::Finished(outcome)) => {
                writer.finish_item(&mut out);
                close(&mut writer.response, &outcome);
                let response = writer.response.clone();
                writer.send(&mut out, |sequence_number| match response.status {
                    ResponseStatus::Incomplete => ResponsesEvent::Incomplete { sequence_number, response },
                    _ => ResponsesEvent::Completed { sequence_number, response },
                });
            }
            Err(problem) => {
                writer.finish_item(&mut out);
                writer.response.status = ResponseStatus::Failed;
                writer.response.error = Some(problem.openai_body().error);
                let response = writer.response.clone();
                writer.send(&mut out, |sequence_number| ResponsesEvent::Failed { sequence_number, response });
            }
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat(body: Value) -> Result<ChatCompletionRequest, Problem> {
        to_chat(serde_json::from_value(body).unwrap())
    }

    #[test]
    fn items_become_messages() {
        let request = chat(json!({
            "model": "m", "instructions": "be brief", "max_output_tokens": 9,
            "text": {"format": {"type": "json_schema", "name": "n", "schema": {"type": "object"}}},
            "tools": [{"type": "function", "name": "f", "parameters": {}}],
            "tool_choice": {"type": "function", "name": "f"},
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "hm"}]},
                {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "function_call", "call_id": "c2", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": {"x": 1}}
            ]
        }))
        .unwrap();
        let roles: Vec<_> = request.messages.iter().map(|message| message.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool"]);
        assert_eq!(request.messages[1].content, Some("hi".into()));
        assert_eq!(request.messages[2].tool_calls.as_ref().unwrap().len(), 2);
        assert_eq!(request.messages[2].reasoning_content.as_deref(), Some("hm"));
        assert_eq!(request.messages[3].content, Some("{\"x\":1}".into()));
        assert!(
            matches!(request.response_format, Some(ResponseFormat::JsonSchema { json_schema }) if json_schema.name == "n")
        );
        assert!(matches!(request.tool_choice, Some(ToolChoice::Named(_))));
    }

    #[test]
    fn what_cannot_be_done_is_refused() {
        for (body, word) in [
            (json!({"model": "m", "input": "x", "previous_response_id": "r"}), "previous_response_id"),
            (json!({"model": "m", "input": "x", "tools": [{"type": "web_search"}]}), "web_search"),
            (json!({"model": "m", "input": "x", "text": {"format": {"type": "xml"}}}), "xml"),
        ] {
            assert!(chat(body).unwrap_err().message.contains(word), "{word}");
        }
    }
}
