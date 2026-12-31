//! Turns a request into the text and the parser for its answer.

use crate::output::{OutputParser, ParserOptions, closing_tag, open_block};
use crate::request::{ChatPrompt, GenerateRequest, Prompt};
use crate::{EngineError, Result};
use runner_mlx::MlxError;
use runner_mlx::chat::{ChatTemplate, Conversation, Family};
use runner_protocol::openai::{ChatMessage, Role, ToolChoice, ToolChoiceMode};
use serde_json::{Map, Value, json};

pub(crate) enum Input {
    Text {
        text: String,
        /// Plain text gets the special tokens the tokenizer adds. A chat template has its own.
        add_special: bool,
    },
    Tokens(Vec<u32>),
}

pub(crate) struct Prepared {
    pub input: Input,
    pub parser: OutputParser,
    /// The engine has to enforce the requested output format.
    pub constrain: bool,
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

/// How a forced call begins for the template's model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallSyntax {
    Json,
    /// Qwen3.5 / Qwen3.8 / Qwen3-Coder: `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`.
    XmlFunction,
    /// Gemma 4: `<|tool_call>call:name{...}<tool_call|>`.
    Gemma,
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
            template,
            tools_in: ToolsIn::Tools,
            call_syntax: CallSyntax::Json,
            drops_calls: false,
            call_tags,
            channels,
        };
        out.study_template();
        out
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
        let (input, given) = match &request.prompt {
            Prompt::Tokens(tokens) => (Input::Tokens(tokens.clone()), String::new()),
            Prompt::Text(text) => (Input::Text { text: text.clone(), add_special: true }, String::new()),
            Prompt::Chat(chat) => {
                let (text, given) = self.render(chat, constrain, &mut options)?;
                (Input::Text { text, add_special: false }, given)
            }
        };
        let mut parser = OutputParser::new(options);
        // Output that was written for the model still belongs to its answer.
        let early = parser.push(&given);
        debug_assert!(early.is_empty(), "it is only the start of something");
        Ok(Prepared { input, parser, constrain })
    }

    /// Returns the prompt, and the part of it that already belongs to the answer.
    fn render(&self, chat: &ChatPrompt, json_only: bool, options: &mut ParserOptions) -> Result<(String, String)> {
        if chat.messages.iter().any(|m| m.content.as_ref().is_some_and(|c| c.has_media())) {
            return Err(EngineError::InvalidRequest("images and audio are not supported by this engine".into()));
        }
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

        let messages: Vec<Value> = chat.messages.iter().map(|m| self.message(m)).collect();
        let described: Vec<Value> = tools.iter().map(|tool| json!(tool)).collect();
        let mut text = self.render_text(&messages, &described, &chat.variables).map_err(|error| match error {
            MlxError::Template(reason) => EngineError::InvalidRequest(format!("the chat template refused: {reason}")),
            other => EngineError::Runtime(other.to_string()),
        })?;
        options.channels = self.channels;
        options.tools = tools.iter().map(|tool| tool.function.name.clone()).collect();

        let mut given = String::new();
        let forced = requires_call(chat) && !self.channels;
        // Some templates open the block no matter what they are told.
        let unwanted = chat.variables.get("enable_thinking") == Some(&Value::Bool(false));
        if let Some(open) = open_block(&text) {
            if forced || json_only || unwanted {
                // None of these leaves room for reasoning, so end the block before it begins.
                text.truncate(text.trim_end().len());
                text.push_str(&format!("\n\n{}\n\n", closing_tag(open)));
            } else {
                options.open_block = Some(open);
            }
        }
        if forced {
            // Write the start of a call. The model can then only complete it.
            given = self.call_start(wanted);
        } else if json_only && self.channels {
            given = "<|channel|>final<|message|>".to_owned();
        }
        text.push_str(&given);
        Ok((text, given))
    }

    fn call_start(&self, name: Option<&str>) -> String {
        match self.call_syntax {
            CallSyntax::XmlFunction => match name {
                Some(name) => format!("<tool_call>\n<function={name}>\n"),
                None => "<tool_call>\n<function=".to_owned(),
            },
            CallSyntax::Gemma => match name {
                Some(name) => format!("<|tool_call>call:{name}{{"),
                None => "<|tool_call>call:".to_owned(),
            },
            CallSyntax::Json => {
                let (open, arguments) = match self.template.family() {
                    Family::Llama3 if !self.template.is_built_in() => ("", "parameters"),
                    Family::Mistral if !self.template.is_built_in() => ("[TOOL_CALLS]", "arguments"),
                    _ => ("<tool_call>\n", "arguments"),
                };
                match name {
                    Some(name) => format!("{open}{{\"name\": {}, \"{arguments}\": ", json!(name)),
                    None => format!("{open}{{\"name\": \""),
                }
            }
        }
    }

    /// The form of a message that chat templates expect.
    fn message(&self, message: &ChatMessage) -> Value {
        let content = message.content.as_ref().map(|c| c.plain_text());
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
        out
    }
}

fn requires_call(chat: &ChatPrompt) -> bool {
    matches!(chat.tool_choice, Some(ToolChoice::Named(_) | ToolChoice::Mode(ToolChoiceMode::Required)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::Piece;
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
            Input::Text { text, .. } => text,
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
            let mut out = prepared.parser.push("f\", \"parameters\": {\"a\": 1}}");
            out.extend(prepared.parser.finish());
            assert!(matches!(&out[..], [Piece::ToolCall(call)] if call.name == "f"), "{out:?}");
        }
        // XML-function templates (Qwen3.5/3.8/Coder) start `<function=...>` instead of JSON.
        let xml_tpl = "Call tools as <tool_call><function=name><parameter=k>v</parameter></function></tool_call>{{ tools | tojson }}";
        let body = json!({"tools": tools(), "tool_choice": "required"});
        let mut prepared = builder(Some(xml_tpl), Family::ChatMl, false).prepare(&request(body)).unwrap();
        assert!(text(&prepared).ends_with("<tool_call>\n<function="), "{}", text(&prepared));
        let mut out = prepared.parser.push("f>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>");
        out.extend(prepared.parser.finish());
        assert!(
            matches!(&out[..], [Piece::ToolCall(call)] if call.name == "f" && call.arguments.get("city") == Some(&json!("Tokyo"))),
            "{out:?}"
        );
        // Gemma 4 templates start `<|tool_call>call:`.
        let gemma_tpl = "Emit <|tool_call>call:name{}<tool_call|> {{ tools | tojson }}";
        let body = json!({"tools": tools(), "tool_choice": {"type": "function", "function": {"name": "g"}}});
        let mut prepared = builder(Some(gemma_tpl), Family::ChatMl, false).prepare(&request(body)).unwrap();
        assert!(text(&prepared).ends_with("<|tool_call>call:g{"), "{}", text(&prepared));
        let mut out = prepared.parser.push("city:<|\"|>Paris<|\"|>}<tool_call|>");
        out.extend(prepared.parser.finish());
        assert!(
            matches!(&out[..], [Piece::ToolCall(call)] if call.name == "g" && call.arguments.get("city") == Some(&json!("Paris"))),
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

    #[test]
    fn media_and_template_errors_are_the_callers_fault() {
        let image =
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]});
        let plain = builder(Some(PRINT), Family::ChatMl, false);
        assert!(matches!(plain.prepare(&request(image)), Err(EngineError::InvalidRequest(_))));
        let picky = builder(Some("{{ raise_exception('no') }}"), Family::ChatMl, false);
        let error = picky.prepare(&request(json!({}))).err().unwrap();
        assert_eq!(error.to_string(), "the chat template refused: no");
    }
}
