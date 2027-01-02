//! Turns a request into the text and the parser for its answer.

use crate::output::{OutputParser, ParserOptions, closing_tag, open_block};
use crate::request::{ChatPrompt, GenerateRequest, Prompt};
use crate::{EngineError, Result};
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use runner_mlx::MlxError;
use runner_mlx::chat::{ChatTemplate, Conversation, Family};
use runner_protocol::openai::{ChatMessage, ContentPart, MessageContent, Role, Tool, ToolChoice, ToolChoiceMode};
use serde_json::{Map, Value, json};

/// The largest image that is accepted.
const MAX_IMAGE: usize = 32 << 20;

pub(crate) enum Input {
    Text {
        text: String,
        /// Plain text gets the special tokens the tokenizer adds. A chat template has its own.
        add_special: bool,
    },
    /// Text with a marker in the place of each image.
    Multimodal {
        text: String,
        add_special: bool,
        /// The files, in the order of their markers.
        images: Vec<Vec<u8>>,
    },
    Tokens(Vec<u32>),
}

pub(crate) struct Prepared {
    pub input: Input,
    pub parser: OutputParser,
    /// The engine has to enforce the requested output format.
    pub constrain: bool,
    /// The call that the model has to make, if the prompt has begun one.
    pub forced: Option<ForcedCall>,
}

/// A call that the prompt has begun. An engine that can will hold the model to a correct one.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ForcedCall {
    pub syntax: CallSyntax,
    /// The tools to choose from.
    pub tools: Vec<Tool>,
    /// The start names the tool already. It is the only one then.
    pub named: bool,
    /// More calls may follow.
    pub parallel: bool,
}

/// Where a chat template looks for the tools of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolsIn {
    /// In the variable `tools`, as almost all do.
    Tools,
    /// In a variable of its own, which has the functions without the type around them.
    Variable(&'static str),
    /// In a field of the system message, which has the same list as text.
    SystemMessage,
}

/// How the template's model family writes a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallSyntax {
    /// `{"name": …, "arguments": {…}}` between two tags, which can be empty.
    Json { open: &'static str, arguments: &'static str, close: &'static str },
    /// Qwen3.5 / Qwen3.8 / Qwen3-Coder: `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`.
    XmlFunction,
    /// Gemma 4: `<|tool_call>call:name{...}<tool_call|>`.
    Gemma,
}

impl CallSyntax {
    fn json(template: &ChatTemplate) -> Self {
        match template.family() {
            Family::Llama3 if !template.is_built_in() => Self::Json { open: "", arguments: "parameters", close: "" },
            Family::Mistral if !template.is_built_in() => {
                Self::Json { open: "[TOOL_CALLS]", arguments: "arguments", close: "" }
            }
            _ => Self::Json { open: "<tool_call>\n", arguments: "arguments", close: "\n</tool_call>" },
        }
    }

    /// The start of a call, up to the arguments if it names the tool. It ends where a token of the
    /// model ends as well. Cut anywhere else, the model would continue with something it has
    /// never seen.
    pub fn start(self, name: Option<&str>) -> String {
        match (self, name) {
            (Self::XmlFunction, Some(name)) => format!("<tool_call>\n<function={name}>\n"),
            (Self::XmlFunction, None) => "<tool_call>\n".to_owned(),
            (Self::Gemma, Some(name)) => format!("<|tool_call>call:{name}{{"),
            (Self::Gemma, None) => "<|tool_call>call:".to_owned(),
            (Self::Json { open, arguments, .. }, Some(name)) => {
                format!("{open}{{\"name\": {}, \"{arguments}\": ", json!(name))
            }
            (Self::Json { open, .. }, None) => format!("{open}{{\"name\": \""),
        }
    }
}

pub(crate) struct PromptBuilder {
    template: ChatTemplate,
    tools_in: ToolsIn,
    call_syntax: CallSyntax,
    /// The template leaves out what an assistant called before, so its text has to tell.
    drops_calls: bool,
    /// The tags around such a call.
    call_tags: (&'static str, &'static str),
    /// The model labels its output with channels, as gpt-oss does.
    channels: bool,
    /// What stands for an image in the prompt. `None` if the model cannot see.
    media_marker: Option<String>,
}

impl PromptBuilder {
    pub fn new(template: ChatTemplate, has_token: impl Fn(&str) -> bool) -> Self {
        let channels = ["<|channel|>", "<|message|>", "<|start|>"].into_iter().all(&has_token);
        let call_tags = if has_token("<|tool_call|>") && has_token("<|/tool_call|>") {
            ("<|tool_call|>[", "]<|/tool_call|>")
        } else {
            ("<tool_call>\n", "\n</tool_call>")
        };
        let mut out = Self {
            call_syntax: CallSyntax::json(&template),
            template,
            tools_in: ToolsIn::Tools,
            drops_calls: false,
            call_tags,
            channels,
            media_marker: None,
        };
        out.study_template();
        out
    }

    /// Accepts images, and puts this text where they belong. Nobody else may know it, or a prompt
    /// could contain it without an image.
    pub fn with_media_marker(mut self, marker: Option<String>) -> Self {
        self.media_marker = marker;
        self
    }

    /// Renders a short conversation with a tool to see what the template does with it. Some take
    /// the tools from an unusual place, and would not say a word about it if nothing is there.
    fn study_template(&mut self) {
        const TOOL: &str = "a_tool_to_look_for";
        const CALL: &str = "a_call_to_look_for";
        let question = json!({"role": "user", "content": "?"});
        let tools = [json!({"type": "function", "function": {
            "name": TOOL, "description": "", "parameters": {"type": "object", "properties": {}}}})];
        let render = |builder: &Self, messages: &[Value]| builder.render_text(messages, &tools, &Map::new()).ok();
        let places = [ToolsIn::Tools, ToolsIn::Variable("xml_tools"), ToolsIn::SystemMessage];
        let mut found = None;
        for place in places {
            self.tools_in = place;
            if let Some(rendered) = render(self, std::slice::from_ref(&question))
                && rendered.contains(TOOL)
            {
                found = Some((place, rendered));
                break;
            }
        }
        let Some((place, rendered)) = found else {
            self.tools_in = ToolsIn::Tools;
            return;
        };
        self.tools_in = place;
        if rendered.contains("<function=") {
            self.call_syntax = CallSyntax::XmlFunction;
        } else if rendered.contains("<|tool_call>") {
            self.call_syntax = CallSyntax::Gemma;
        }
        // Mistral's templates accept only identifiers of nine characters.
        let messages = [
            question,
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "abcdefghi", "type": "function", "function": {"name": CALL, "arguments": {}}}]}),
            json!({"role": "tool", "tool_call_id": "abcdefghi", "name": CALL, "content": "!"}),
        ];
        self.drops_calls = !render(self, &messages).is_some_and(|text| text.contains(CALL));
        // If the text does not help either, something else is wrong with the conversation.
        self.drops_calls = self.drops_calls && render(self, &messages).is_some_and(|text| text.contains(CALL));
    }

    fn render_text(
        &self,
        messages: &[Value],
        tools: &[Value],
        variables: &Map<String, Value>,
    ) -> Result<String, MlxError> {
        let mut messages = messages.to_vec();
        let mut variables = variables.clone();
        if self.drops_calls {
            messages.iter_mut().for_each(|message| self.write_calls(message));
        }
        // Llama's templates put the tools next to the first question unless they are told not to.
        // The model then calls one for every request, also where none helps.
        variables.entry("tools_in_user_message").or_insert(json!(false));
        let functions = || -> Value { tools.iter().map(|tool| tool["function"].clone()).collect() };
        match self.tools_in {
            _ if tools.is_empty() => {}
            ToolsIn::Tools => {}
            ToolsIn::Variable(name) => {
                variables.insert(name.to_owned(), functions());
            }
            ToolsIn::SystemMessage => {
                if messages.first().is_none_or(|first| first["role"] != "system") {
                    messages.insert(0, json!({"role": "system", "content": "You can call tools to help the user."}));
                }
                messages[0]["tools"] = json!(functions().to_string());
            }
        }
        let conversation =
            Conversation { messages: &messages, tools, add_generation_prompt: true, variables: &variables };
        self.template.render(&conversation)
    }

    /// Moves the calls of a message into its text, in the way the model writes them.
    fn write_calls(&self, message: &mut Value) {
        let Some(Value::Array(calls)) = message.as_object_mut().and_then(|fields| fields.remove("tool_calls")) else {
            return;
        };
        let (open, close) = self.call_tags;
        let mut text = message["content"].as_str().unwrap_or_default().to_owned();
        for call in calls {
            let call = json!({"name": call["function"]["name"], "arguments": call["function"]["arguments"]});
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&format!("{open}{call}{close}"));
        }
        message["content"] = json!(text);
    }

    pub fn prepare(&self, request: &GenerateRequest) -> Result<Prepared> {
        let mut options = ParserOptions { stop: request.stop.clone(), ..Default::default() };
        // The format is about the answer. A required call takes the place of an answer.
        let constrain =
            request.format.is_some() && !matches!(&request.prompt, Prompt::Chat(chat) if requires_call(chat));
        let (input, given, forced) = match &request.prompt {
            Prompt::Tokens(tokens) => (Input::Tokens(tokens.clone()), String::new(), None),
            Prompt::Text(text) => (Input::Text { text: text.clone(), add_special: true }, String::new(), None),
            Prompt::Chat(chat) => {
                let mut images = Vec::new();
                let (text, given, forced) = self.render(chat, constrain, &mut options, &mut images)?;
                let input = if images.is_empty() {
                    Input::Text { text, add_special: false }
                } else {
                    Input::Multimodal { text, add_special: false, images }
                };
                (input, given, forced)
            }
        };
        let mut parser = OutputParser::new(options);
        // Output that was written for the model still belongs to its answer.
        parser.begin_with(&given);
        Ok(Prepared { input, parser, constrain, forced })
    }

    /// Returns the prompt, the part of it that already belongs to the answer, and the call that
    /// this part begins.
    fn render(
        &self,
        chat: &ChatPrompt,
        json_only: bool,
        options: &mut ParserOptions,
        images: &mut Vec<Vec<u8>>,
    ) -> Result<(String, String, Option<ForcedCall>)> {
        let wanted = match &chat.tool_choice {
            Some(ToolChoice::Named(named)) => Some(named.function.name.as_str()),
            _ => None,
        };
        let mode = match &chat.tool_choice {
            Some(ToolChoice::Mode(mode)) => *mode,
            Some(ToolChoice::Named(_)) => ToolChoiceMode::Required,
            None => ToolChoiceMode::Auto,
        };
        let mut tools: Vec<_> = if mode == ToolChoiceMode::None { Vec::new() } else { chat.tools.iter().collect() };
        if let Some(name) = wanted {
            tools.retain(|tool| tool.function.name == name);
        }
        if tools.is_empty() && mode == ToolChoiceMode::Required {
            return Err(EngineError::InvalidRequest("`tool_choice` asks for a tool that was not given".into()));
        }

        let messages = chat.messages.iter().map(|m| self.message(m, images)).collect::<Result<Vec<Value>>>()?;
        let described: Vec<Value> = tools.iter().map(|tool| json!(tool)).collect();
        let mut text = self.render_text(&messages, &described, &chat.variables);
        // For some models the most that one can ask for has another name.
        if chat.effort.as_deref() == Some("high")
            && matches!(&text, Err(MlxError::Template(reason)) if reason.contains("Unexpected reasoning effort"))
        {
            let mut variables = chat.variables.clone();
            variables.insert("reasoning_effort".into(), json!("xhigh"));
            // If that is no help either, the caller wants to read about their own word.
            text = self.render_text(&messages, &described, &variables).or(text);
        }
        let mut text = text.map_err(|error| match error {
            MlxError::Template(reason) => EngineError::InvalidRequest(format!("the chat template refused: {reason}")),
            other => EngineError::Runtime(other.to_string()),
        })?;
        options.channels = self.channels;
        options.expect_calls(tools.iter().copied(), chat.parallel_tool_calls);

        let mut given = String::new();
        let forced = (requires_call(chat) && !self.channels).then(|| ForcedCall {
            syntax: self.call_syntax,
            tools: tools.iter().map(|tool| (*tool).clone()).collect(),
            // There is no choice if there is only one.
            named: wanted.is_some() || tools.len() == 1,
            parallel: chat.parallel_tool_calls,
        });
        // Some templates open the block no matter what they are told.
        let unwanted = chat.variables.get("enable_thinking") == Some(&Value::Bool(false));
        if let Some(open) = open_block(&text) {
            if forced.is_some() || json_only || unwanted {
                // None of these leaves room for reasoning, so end the block before it begins.
                text.truncate(text.trim_end().len());
                text.push_str(&format!("\n\n{}\n\n", closing_tag(open)));
            } else {
                options.open_block = Some(open);
            }
        }
        if let Some(forced) = &forced {
            // Write the start of a call. The model can then only complete it.
            let name = forced.tools.first().filter(|_| forced.named).map(|tool| tool.function.name.as_str());
            given = forced.syntax.start(name);
        } else if json_only && self.channels {
            given = "<|channel|>final<|message|>".to_owned();
        }
        text.push_str(&given);
        Ok((text, given, forced))
    }

    /// The text of a message, with a marker for each image. Templates only get this text: they would
    /// write tokens of their own for an image, and those already come with what the marker stands for.
    fn content(&self, content: &MessageContent, images: &mut Vec<Vec<u8>>) -> Result<String> {
        let MessageContent::Parts(parts) = content else { return Ok(content.plain_text()) };
        let refused = |reason: &str| Err(EngineError::InvalidRequest(reason.into()));
        let mut out = String::new();
        for part in parts {
            match (part, &self.media_marker) {
                (ContentPart::Text { text }, _) => out.push_str(text),
                (ContentPart::InputAudio { .. }, _) => return refused("audio input is not supported by this engine"),
                (ContentPart::ImageUrl { .. }, None) => return refused("image input is not supported by this model"),
                (ContentPart::ImageUrl { image_url }, Some(marker)) => {
                    images.push(image(&image_url.url)?);
                    out.push_str(marker);
                }
            }
        }
        Ok(out)
    }

    /// The form of a message that chat templates expect.
    fn message(&self, message: &ChatMessage, images: &mut Vec<Vec<u8>>) -> Result<Value> {
        let content = message.content.as_ref().map(|content| self.content(content, images)).transpose()?;
        let role = if message.role == Role::Developer && !self.channels { Role::System } else { message.role };
        let mut out = json!({"role": role.as_str(), "content": content});
        if let Some(reasoning) = &message.reasoning_content {
            out["reasoning_content"] = json!(reasoning);
            if self.channels {
                out["thinking"] = json!(reasoning);
            }
        }
        if let Some(calls) = message.tool_calls.as_ref().filter(|calls| !calls.is_empty()) {
            let calls = calls.iter().map(|call| {
                let arguments = &call.function.arguments;
                // Templates want the object. Text that is no JSON can only be passed on.
                let parsed = if arguments.trim().is_empty() { Ok(json!({})) } else { serde_json::from_str(arguments) };
                let arguments = parsed.unwrap_or_else(|_| json!(arguments));
                json!({"id": call.id, "type": "function",
                       "function": {"name": call.function.name, "arguments": arguments}})
            });
            out["tool_calls"] = calls.collect();
        }
        for (name, value) in [("tool_call_id", &message.tool_call_id), ("name", &message.name)] {
            if let Some(value) = value {
                out[name] = json!(value);
            }
        }
        Ok(out)
    }
}

/// The file in a data URL. Other addresses are never fetched: that would let callers reach
/// whatever this computer can reach.
fn image(url: &str) -> Result<Vec<u8>> {
    let refused = |reason: &str| EngineError::InvalidRequest(reason.into());
    let data = url.split_once(',').and_then(|(kind, data)| {
        let kind = kind.to_ascii_lowercase();
        (kind.starts_with("data:image/") && kind.ends_with(";base64")).then_some(data)
    });
    let data = data.ok_or_else(|| refused("images must be sent as base64 data URLs"))?;
    let data: Vec<u8> = data.bytes().filter(|byte| !byte.is_ascii_whitespace()).collect();
    let file = BASE64_STANDARD.decode(data).map_err(|_| refused("an image is not valid base64"))?;
    match file.len() {
        0 => Err(refused("an image has no data")),
        size if size > MAX_IMAGE => Err(refused("an image has more than 32 MiB")),
        _ => Ok(file),
    }
}

fn requires_call(chat: &ChatPrompt) -> bool {
    matches!(chat.tool_choice, Some(ToolChoice::Named(_) | ToolChoice::Mode(ToolChoiceMode::Required)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::{Piece, ToolInvocation};
    use runner_mlx::chat::SpecialTokens;

    fn builder(source: Option<&str>, family: Family, channels: bool) -> PromptBuilder {
        PromptBuilder::new(ChatTemplate::new(source, family, SpecialTokens::default()), |_| channels)
    }

    fn request(body: Value) -> GenerateRequest {
        let mut full = json!({"model": "m", "messages": [{"role": "user", "content": "U"}]});
        full.as_object_mut().unwrap().extend(body.as_object().unwrap().clone());
        GenerateRequest::from_chat(&serde_json::from_value(full).unwrap()).unwrap()
    }

    fn text(prepared: &Prepared) -> &str {
        match &prepared.input {
            Input::Text { text, .. } | Input::Multimodal { text, .. } => text,
            Input::Tokens(_) => panic!("expected text"),
        }
    }

    const PRINT: &str = "{{ messages | tojson }}{{ (tools or []) | length }}";
    const THINKS: &str = "{{ messages[0].content }}<think>\n";

    fn tools() -> Value {
        json!([{"type": "function", "function": {"name": "f"}}, {"type": "function", "function": {"name": "g"}}])
    }

    #[test]
    fn messages_reach_the_template_in_its_form() {
        let body = json!({"messages": [
            {"role": "developer", "content": [{"type": "text", "text": "S"}]},
            {"role": "assistant", "content": null, "reasoning_content": "R", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}},
                {"id": "2", "type": "function", "function": {"name": "f", "arguments": ""}},
                {"id": "3", "type": "function", "function": {"name": "f", "arguments": "{broken"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "T"}
        ]});
        let prepared = builder(Some(PRINT), Family::ChatMl, false).prepare(&request(body)).unwrap();
        let shown: Value = serde_json::from_str(text(&prepared).strip_suffix('0').unwrap()).unwrap();
        assert_eq!(shown[0], json!({"role": "system", "content": "S"}));
        assert_eq!(shown[1]["reasoning_content"], "R");
        let arguments: Vec<_> = (0..3).map(|i| shown[1]["tool_calls"][i]["function"]["arguments"].clone()).collect();
        assert_eq!(arguments, [json!({"a": 1}), json!({}), json!("{broken")]);
        assert_eq!(shown[2]["tool_call_id"], "1");
    }

    #[test]
    fn tool_choice_decides_which_tools_the_model_sees() {
        let build = |choice: Value| {
            let body = json!({"tools": tools(), "tool_choice": choice});
            builder(Some(PRINT), Family::ChatMl, false).prepare(&request(body))
        };
        assert!(text(&build(json!("none")).unwrap()).ends_with("]0"));
        assert!(text(&build(json!("auto")).unwrap()).ends_with("]2"));
        let named = build(json!({"type": "function", "function": {"name": "g"}})).unwrap();
        assert!(text(&named).ends_with("]1<tool_call>\n{\"name\": \"g\", \"arguments\": "));
        assert!(build(json!({"type": "function", "function": {"name": "x"}})).is_err());
    }

    const TALK: &str = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}";

    fn talk_with_a_call() -> Value {
        json!({"tools": tools(), "messages": [
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "T"}]})
    }

    #[test]
    fn tools_go_where_the_template_looks_for_them() {
        let own = format!("{{% for tool in xml_tools or [] %}}[{{{{ tool.name }}}}]{{% endfor %}}{TALK}");
        let own = builder(Some(&own), Family::ChatMl, false);
        assert_eq!(own.tools_in, ToolsIn::Variable("xml_tools"));
        let prepared = own.prepare(&request(talk_with_a_call())).unwrap();
        let call = "<tool_call>\n{\"name\":\"f\",\"arguments\":{\"a\":1}}\n</tool_call>";
        assert_eq!(text(&prepared), format!("[f][g]<user>U<assistant>{call}<tool>T"));
        assert_eq!(text(&own.prepare(&request(json!({}))).unwrap()), "<user>U");

        let source = "{% for m in messages %}<{{ m.role }}>{{ m.content + (m.tools or '') }}{% endfor %}";
        let known = |token: &str| token.contains("tool_call");
        let template = ChatTemplate::new(Some(source), Family::ChatMl, SpecialTokens::default());
        let system = PromptBuilder::new(template, known);
        assert_eq!(system.tools_in, ToolsIn::SystemMessage);
        let prepared = system.prepare(&request(talk_with_a_call())).unwrap();
        let call = "<|tool_call|>[{\"name\":\"f\",\"arguments\":{\"a\":1}}]<|/tool_call|>";
        assert!(text(&prepared).starts_with("<system>You can call"), "{}", text(&prepared));
        assert!(text(&prepared).ends_with(&format!("<user>U<assistant>{call}<tool>T")), "{}", text(&prepared));
        let mut body = talk_with_a_call();
        body["messages"][0] = json!({"role": "system", "content": "S"});
        assert!(text(&system.prepare(&request(body)).unwrap()).starts_with("<system>S[{"));
        assert_eq!(text(&system.prepare(&request(json!({}))).unwrap()), "<user>U");
    }

    #[test]
    fn llama_gets_its_tools_in_the_system_message_unless_the_caller_decides() {
        let source = "{% if tools_in_user_message is not defined %}{% set tools_in_user_message = true %}{% endif %}\
                      {{ tools_in_user_message }} {{ tools | tojson }}";
        let llama = builder(Some(source), Family::Llama3, false);
        let shown = |body: Value| text(&llama.prepare(&request(body)).unwrap()).split(' ').next().unwrap().to_owned();
        assert_eq!(shown(json!({"tools": tools()})), "False");
        let asked = json!({"tools": tools(), "chat_template_kwargs": {"tools_in_user_message": true}});
        assert_eq!(shown(asked), "True");
    }

    #[test]
    fn templates_that_show_tools_and_calls_are_left_alone() {
        let whole = "{{ tools | tojson }}{{ messages | tojson }}";
        let whole = builder(Some(whole), Family::ChatMl, false);
        assert_eq!((whole.tools_in, whole.drops_calls), (ToolsIn::Tools, false));
        for family in [Family::ChatMl, Family::Llama3, Family::Mistral] {
            let own = builder(None, family, false);
            assert_eq!((own.tools_in, own.drops_calls), (ToolsIn::Tools, false), "{family:?}");
        }
        // One that knows no tools is asked as before.
        let plain = builder(Some(TALK), Family::ChatMl, false);
        assert_eq!((plain.tools_in, plain.drops_calls), (ToolsIn::Tools, false));
    }

    /// The calls in the output of a model.
    fn calls(prepared: &mut Prepared, output: &str) -> Vec<ToolInvocation> {
        let mut out = prepared.parser.push(output);
        out.extend(prepared.parser.finish());
        let call = |piece| match piece {
            Piece::ToolCall(call) => Some(call),
            _ => None,
        };
        out.into_iter().filter_map(call).collect()
    }

    #[test]
    fn a_required_call_of_the_only_tool_names_it() {
        let template = "<function=name><parameter=k>{{ tools | tojson }}";
        let prepare = |template: &str, body: Value| {
            builder(Some(template), Family::ChatMl, false).prepare(&request(body)).unwrap()
        };
        let one = json!({"tools": [tools()[0]], "tool_choice": "required"});
        let mut prepared = prepare(template, one.clone());
        assert!(text(&prepared).ends_with("<tool_call>\n<function=f>\n"), "{}", text(&prepared));
        let forced = prepared.forced.as_ref().unwrap();
        assert!(forced.named && forced.parallel && forced.tools.len() == 1);
        assert_eq!(calls(&mut prepared, "</function>\n</tool_call>")[0].name, "f");
        assert!(text(&prepare(PRINT, one)).ends_with("<tool_call>\n{\"name\": \"f\", \"arguments\": "));
        // Nothing is written for a model that may choose.
        for choice in [json!("auto"), json!("none")] {
            let prepared = prepare(template, json!({"tools": [tools()[0]], "tool_choice": choice}));
            assert!(prepared.forced.is_none() && !text(&prepared).contains("<tool_call>"), "{}", text(&prepared));
        }
    }

    #[test]
    fn one_call_is_enough_if_the_request_says_so() {
        let call = "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>";
        for (parallel, count) in [(json!(null), 2), (json!(true), 2), (json!(false), 1)] {
            for choice in ["auto", "required"] {
                let body = json!({"tools": tools(), "tool_choice": choice, "parallel_tool_calls": parallel});
                let mut prepared = builder(Some(PRINT), Family::ChatMl, false).prepare(&request(body)).unwrap();
                assert!(prepared.forced.as_ref().is_none_or(|forced| forced.parallel == (count == 2)));
                let first = if choice == "auto" { call } else { call.split_once("\"name\": \"").unwrap().1 };
                assert_eq!(calls(&mut prepared, &format!("{first}\n{call}")).len(), count, "{choice} {parallel}");
            }
        }
    }

    #[test]
    fn a_required_call_is_started_for_the_model_and_still_parsed() {
        for (family, start) in [
            (Family::ChatMl, "<tool_call>\n{\"name\": \""),
            (Family::Llama3, "{\"name\": \""),
            (Family::Mistral, "[TOOL_CALLS]{\"name\": \""),
        ] {
            let body = json!({"tools": tools(), "tool_choice": "required"});
            let mut prepared = builder(Some(PRINT), family, false).prepare(&request(body)).unwrap();
            assert!(text(&prepared).ends_with(start), "{}", text(&prepared));
            let out = calls(&mut prepared, "f\", \"parameters\": {\"a\": 1}}");
            assert!(matches!(&out[..], [call] if call.name == "f"), "{out:?}");
        }
        // XML-function templates (Qwen3.5/3.8/Coder) start `<function=...>` instead of JSON.
        let xml_tpl = "Call tools as <tool_call><function=name><parameter=k>v</parameter></function></tool_call>{{ tools | tojson }}";
        let body = json!({"tools": tools(), "tool_choice": "required"});
        let mut prepared = builder(Some(xml_tpl), Family::ChatMl, false).prepare(&request(body)).unwrap();
        // No token may be cut in two, so the name starts with its tag.
        assert!(text(&prepared).ends_with("<tool_call>\n"), "{}", text(&prepared));
        let out =
            calls(&mut prepared, "<function=f>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>");
        assert!(
            matches!(&out[..], [call] if call.name == "f" && call.arguments.get("city") == Some(&json!("Tokyo"))),
            "{out:?}"
        );
        // Gemma 4 templates start `<|tool_call>call:`.
        let gemma_tpl = "Emit <|tool_call>call:name{}<tool_call|> {{ tools | tojson }}";
        let body = json!({"tools": tools(), "tool_choice": {"type": "function", "function": {"name": "g"}}});
        let mut prepared = builder(Some(gemma_tpl), Family::ChatMl, false).prepare(&request(body)).unwrap();
        assert!(text(&prepared).ends_with("<|tool_call>call:g{"), "{}", text(&prepared));
        let out = calls(&mut prepared, "city:<|\"|>Paris<|\"|>}<tool_call|>");
        assert!(
            matches!(&out[..], [call] if call.name == "g" && call.arguments.get("city") == Some(&json!("Paris"))),
            "{out:?}"
        );
    }

    #[test]
    fn open_reasoning_is_continued_or_closed() {
        let build = |body| builder(Some(THINKS), Family::ChatMl, false).prepare(&request(body)).unwrap();
        let mut prepared = build(json!({}));
        assert_eq!(prepared.parser.push("a</think>b"), [Piece::Reasoning("a".into()), Piece::Content("b".into())]);
        let mut prepared = build(json!({"chat_template_kwargs": {"enable_thinking": false}}));
        assert_eq!(text(&prepared), "U<think>\n\n</think>\n\n");
        assert_eq!(prepared.parser.push("b"), [Piece::Content("b".into())]);
        let prepared = build(json!({"chat_template_kwargs": {"enable_thinking": true}}));
        assert_eq!(text(&prepared), "U<think>");
        let prepared = build(json!({"response_format": {"type": "json_object"}}));
        assert_eq!(text(&prepared), "U<think>\n\n</think>\n\n");
        assert!(prepared.constrain);
        let format = json!({"type": "json_object"});
        let prepared = build(json!({"tools": tools(), "tool_choice": "required", "response_format": format}));
        assert!(text(&prepared).contains("</think>\n\n<tool_call>") && !prepared.constrain);
        let mut prepared =
            builder(Some(PRINT), Family::ChatMl, true).prepare(&request(json!({"response_format": format}))).unwrap();
        assert!(text(&prepared).ends_with("0<|channel|>final<|message|>"));
        assert_eq!(prepared.parser.push("{}"), [Piece::Content("{}".into())]);
    }

    #[test]
    fn channel_models_get_their_own_message_fields() {
        let body = json!({"messages": [{"role": "developer", "content": "S"}, {"role": "assistant", "content": "A", "reasoning_content": "R"}]});
        let prepared = builder(Some(PRINT), Family::ChatMl, true).prepare(&request(body)).unwrap();
        assert!(text(&prepared).contains("\"developer\"") && text(&prepared).contains("\"thinking\": \"R\""));
    }

    const MARKER: &str = "<__media_1__>";

    fn seeing(source: &str) -> PromptBuilder {
        builder(Some(source), Family::ChatMl, false).with_media_marker(Some(MARKER.into()))
    }

    fn part(text: &str) -> Value {
        json!({"type": "text", "text": text})
    }

    fn picture(url: &str) -> Value {
        json!({"type": "image_url", "image_url": {"url": url}})
    }

    fn asks(parts: Value) -> GenerateRequest {
        request(json!({"messages": [{"role": "user", "content": parts}]}))
    }

    fn refusal(builder: &PromptBuilder, request: &GenerateRequest) -> String {
        match builder.prepare(request) {
            Err(EngineError::InvalidRequest(reason)) => reason,
            other => panic!("not refused: {}", other.is_ok()),
        }
    }

    #[test]
    fn images_leave_a_marker_where_they_were() {
        let body = json!({"messages": [
            {"role": "user", "content": [part("a "), picture("data:image/png;base64,AAEC"), part(" b "), picture("DATA:image/jpeg;BASE64,Aw\n ==")]},
            {"role": "assistant", "content": "c"},
            {"role": "tool", "tool_call_id": "1", "content": [picture("data:image/webp;base64,BAU="), part("d")]}]});
        // The template sees nothing but text.
        let source = "{% for m in messages %}{% if m.content is not string %}{{ raise_exception('no') }}{% endif %}\
                      [{{ m.content }}]{% endfor %}";
        let prepared = seeing(source).prepare(&request(body)).unwrap();
        let Input::Multimodal { text, add_special: false, images } = prepared.input else { panic!("no images") };
        assert_eq!(text, format!("[a {MARKER} b {MARKER}][c][{MARKER}d]"));
        assert_eq!(images, [vec![0, 1, 2], vec![3], vec![4, 5]]);
        // Without an image it is a request like any other.
        let prepared = seeing(source).prepare(&asks(json!([part("a"), part("b")]))).unwrap();
        assert!(matches!(prepared.input, Input::Text { text, add_special: false } if text == "[ab]"));
    }

    #[test]
    fn only_images_inside_the_request_are_accepted() {
        let seeing = seeing(TALK);
        for url in [
            "https://example.com/cat.png",
            "http://127.0.0.1/a,b",
            "file:///etc/hosts",
            "data:image/png,AAEC",
            "data:text/plain;base64,AAEC",
            "AAEC",
            "",
        ] {
            let reason = refusal(&seeing, &asks(json!([picture(url)])));
            assert_eq!(reason, "images must be sent as base64 data URLs", "{url}");
        }
        for data in ["AAE", "A*EC", "AAEC,AAEC"] {
            let sent = asks(json!([picture(&format!("data:image/png;base64,{data}"))]));
            assert_eq!(refusal(&seeing, &sent), "an image is not valid base64", "{data}");
        }
        assert_eq!(refusal(&seeing, &asks(json!([picture("data:image/png;base64, \n")]))), "an image has no data");
        let file = |size: usize| format!("data:image/png;base64,{}", BASE64_STANDARD.encode(vec![0; size]));
        assert_eq!(image(&file(MAX_IMAGE)).unwrap().len(), MAX_IMAGE);
        assert_eq!(image(&file(MAX_IMAGE + 1)).unwrap_err().to_string(), "an image has more than 32 MiB");
    }

    const QWEN: &str = include_str!("../../runner-mlx/src/testdata/qwen3.8.jinja");

    fn qwen() -> PromptBuilder {
        let template = ChatTemplate::new(Some(QWEN), Family::ChatMl, SpecialTokens::default());
        assert!(!template.is_built_in());
        PromptBuilder::new(template, |_| false).with_media_marker(Some(MARKER.into()))
    }

    fn weather() -> Value {
        let function = |name: &str| {
            json!({"type": "function", "function": {"name": name, "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}})
        };
        json!([function("weather"), function("clock")])
    }

    #[test]
    fn qwen_gets_tools_calls_and_results_in_its_own_form() {
        let qwen = qwen();
        assert_eq!(
            (qwen.tools_in, qwen.call_syntax, qwen.drops_calls),
            (ToolsIn::Tools, CallSyntax::XmlFunction, false)
        );
        let body = json!({"tools": weather(), "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Paris?"},
            {"role": "assistant", "content": null, "reasoning_content": "Look it up.", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Paris\", \"days\": 2}"}},
                {"id": "2", "type": "function", "function": {"name": "clock", "arguments": ""}}]},
            {"role": "tool", "tool_call_id": "1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "2", "content": "12:00"}]});
        let mut prepared = qwen.prepare(&request(body)).unwrap();
        let shown = text(&prepared);
        assert!(shown.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."), "{shown}");
        assert!(shown.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"weather\""), "{shown}");
        assert!(shown.contains("</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nParis?<|im_end|>\n"), "{shown}");
        let rest = "<|im_start|>assistant\n<think>\nLook it up.\n</think>\n\n<tool_call>\n<function=weather>\n\
                    <parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>\n\
                    <tool_call>\n<function=clock>\n</function>\n</tool_call><|im_end|>\n\
                    <|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<tool_response>\n12:00\n</tool_response><|im_end|>\n\
                    <|im_start|>assistant\n<think>\n";
        assert!(shown.ends_with(rest), "{shown}");

        // The answer starts inside the block that the template has opened.
        let mut out = prepared
            .parser
            .push("Again.\n</think>\n\n<tool_call>\n<function=weather>\n<parameter=city>\nRome\n</parameter>\n");
        out.extend(prepared.parser.push("<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"));
        out.extend(prepared.parser.finish());
        assert!(matches!(&out[0], Piece::Reasoning(text) if text.starts_with("Again.")), "{out:?}");
        let Some(Piece::ToolCall(call)) = out.last() else { panic!("no call: {out:?}") };
        assert_eq!((call.name.as_str(), &call.arguments["city"]), ("weather", &json!("Rome")));
    }

    #[test]
    fn qwen_starts_the_call_that_a_request_demands() {
        let shown = |choice: Value| {
            let prepared = qwen().prepare(&request(json!({"tools": weather(), "tool_choice": choice}))).unwrap();
            text(&prepared).to_owned()
        };
        let auto = shown(json!("auto"));
        assert!(auto.ends_with("<|im_start|>assistant\n<think>\n") || auto.ends_with("<think>"), "{auto}");
        let required = shown(json!("required"));
        assert!(required.ends_with("<think>\n\n</think>\n\n<tool_call>\n"), "{required}");
        let named = shown(json!({"type": "function", "function": {"name": "clock"}}));
        assert!(named.ends_with("<think>\n\n</think>\n\n<tool_call>\n<function=clock>\n"), "{named}");
        assert!(named.contains("\"clock\"") && !named.contains("\"weather\""), "{named}");
        assert!(!shown(json!("none")).contains("<tools>"));
    }

    #[test]
    fn qwen_reasons_only_if_it_is_asked_to() {
        let shown = |body: Value| {
            let prepared = qwen().prepare(&request(body)).unwrap();
            text(&prepared).to_owned()
        };
        let quiet = shown(json!({"chat_template_kwargs": {"enable_thinking": false}}));
        assert_eq!(quiet, "<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        assert_eq!(shown(json!({"reasoning_effort": "none"})), quiet);
        let eager = shown(json!({"chat_template_kwargs": {"enable_thinking": true}}));
        assert!(eager.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."), "{eager}");
        assert!(shown(json!({"reasoning_effort": "low"})).contains("Reasoning effort is set to low."));
        assert!(!shown(json!({"reasoning_effort": "medium"})).contains("Reasoning effort"));
    }

    #[test]
    fn a_high_effort_gets_the_name_that_the_template_knows() {
        let shown = |body: Value| qwen().prepare(&request(body)).map(|prepared| text(&prepared).to_owned());
        assert_eq!(shown(json!({"reasoning_effort": "high"})).unwrap(), shown(json!({})).unwrap());
        // Other words are not guessed, and neither is what somebody has set for this very template.
        for body in [
            json!({"reasoning_effort": "minimal"}),
            json!({"chat_template_kwargs": {"reasoning_effort": "high"}}),
            json!({"reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "high"}}),
        ] {
            let error = shown(body).unwrap_err().to_string();
            assert!(error.contains("Unexpected reasoning effort"), "{error}");
        }
        // A template that knows the word gets it.
        let print = builder(Some("{{ reasoning_effort }}"), Family::ChatMl, false);
        assert_eq!(text(&print.prepare(&request(json!({"reasoning_effort": "high"}))).unwrap()), "high");
        // The reason names what the caller has sent.
        let source = "{{ raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}";
        let never = builder(Some(source), Family::ChatMl, false);
        let reason = refusal(&never, &request(json!({"reasoning_effort": "high"})));
        assert_eq!(reason, "the chat template refused: Unexpected reasoning effort high");
    }

    #[test]
    fn qwen_sees_the_marker_and_writes_no_tokens_for_an_image() {
        let parts = json!([part("What is "), picture("data:image/png;base64,AAEC"), part("?")]);
        let prepared = qwen().prepare(&asks(parts)).unwrap();
        assert!(matches!(&prepared.input, Input::Multimodal { images, .. } if images[..] == [vec![0, 1, 2]]));
        let shown = text(&prepared);
        assert!(shown.contains(&format!("<|im_start|>user\nWhat is {MARKER}?<|im_end|>\n")), "{shown}");
        assert!(!shown.contains("<|vision_start|>") && !shown.contains("<|image_pad|>"), "{shown}");
    }

    #[test]
    fn media_and_template_errors_are_the_callers_fault() {
        let plain = builder(Some(PRINT), Family::ChatMl, false);
        let image = json!([picture("data:image/png;base64,AAEC")]);
        assert_eq!(refusal(&plain, &asks(image)), "image input is not supported by this model");
        let audio = json!([{"type": "input_audio", "input_audio": {"data": "AAEC", "format": "wav"}}]);
        for builder in [&plain, &seeing(PRINT)] {
            assert_eq!(refusal(builder, &asks(audio.clone())), "audio input is not supported by this engine");
        }
        let picky = builder(Some("{{ raise_exception('no') }}"), Family::ChatMl, false);
        let error = picky.prepare(&request(json!({}))).err().unwrap();
        assert_eq!(error.to_string(), "the chat template refused: no");
    }
}
