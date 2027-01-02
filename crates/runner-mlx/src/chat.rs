//! Renders a conversation into the text a model was trained on.
//!
//! Models ship this as a Jinja template. Templates are written for Python, so this module
//! supplies the Python behavior they count on. Models without a usable template get a
//! built-in one for their family.

use crate::text::{read_json, token_name};
use crate::{MlxError, Result};
use minijinja::value::{Kwargs, Serde, ValueKind};
use minijinja::{Environment, Error, ErrorKind, escape_formatter};
use serde_json::{Map, Value, json};
use std::fmt::Write as _;
use std::path::Path;

/// Bounds the work of one rendering, so that a broken template cannot hang a request.
const MAX_STEPS: u64 = 5_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    ChatMl,
    Llama3,
    Mistral,
}

impl Family {
    /// Tells the family from the tokens a model knows. `None` if none of them is known.
    pub fn detect(has_token: impl Fn(&str) -> bool) -> Option<Self> {
        [("<|im_start|>", Self::ChatMl), ("<|start_header_id|>", Self::Llama3), ("[INST]", Self::Mistral)]
            .into_iter()
            .find_map(|(token, family)| has_token(token).then_some(family))
    }

    fn template(self) -> &'static str {
        match self {
            Self::ChatMl => CHATML,
            Self::Llama3 => LLAMA3,
            Self::Mistral => MISTRAL,
        }
    }
}

const CHATML: &str = r#"
{%- for m in turns %}{{ '<|im_start|>' ~ m.role ~ '\n' ~ m.text ~ '<|im_end|>\n' }}{% endfor %}
{%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"#;

const LLAMA3: &str = r#"{{ bos_token }}
{%- for m in turns %}{{ '<|start_header_id|>' ~ m.role ~ '<|end_header_id|>\n\n' ~ m.text ~ '<|eot_id|>' }}{% endfor %}
{%- if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"#;

// This format has no system turn, so that text goes in front of the user turn after it.
const MISTRAL: &str = r#"{{ bos_token }}{% set ns = namespace(lead='') %}
{%- for m in turns %}
{%- if m.role == 'system' %}{% set ns.lead = ns.lead ~ m.text ~ '\n\n' %}
{%- elif m.role == 'assistant' %}{{ ' ' ~ m.text ~ eos_token }}
{%- else %}{{ '[INST] ' ~ ns.lead ~ m.text ~ ' [/INST]' }}{% set ns.lead = '' %}
{%- endif %}{% endfor %}"#;

/// Text of the special tokens a template may print.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecialTokens {
    pub bos: String,
    pub eos: String,
}

/// A conversation in the shape templates expect: OpenAI messages with plain text content.
#[derive(Debug, Clone, Copy)]
pub struct Conversation<'a> {
    pub messages: &'a [Value],
    pub tools: &'a [Value],
    /// Ends the text where the model's reply begins.
    pub add_generation_prompt: bool,
    /// Extra template variables, such as `enable_thinking`.
    pub variables: &'a Map<String, Value>,
}

#[derive(Debug, Clone)]
pub struct ChatTemplate {
    source: String,
    /// Some models have a second template for requests with tools.
    tool_source: Option<String>,
    family: Family,
    built_in: bool,
    tokens: SpecialTokens,
}

impl ChatTemplate {
    /// Uses `source` if it is valid, and the family's built-in template otherwise.
    pub fn new(source: Option<&str>, family: Family, tokens: SpecialTokens) -> Self {
        let usable = source.map(portable).filter(|s| match environment().template_from_str(s) {
            Ok(_) => true,
            Err(error) => {
                tracing::warn!(%error, ?family, "the model's chat template is not usable, a built-in one replaces it");
                false
            }
        });
        let built_in = usable.is_none();
        let source = usable.unwrap_or_else(|| family.template().to_owned());
        Self { source, tool_source: None, family, built_in, tokens }
    }

    /// Reads the template from the files of a model folder.
    pub fn from_model_dir(dir: &Path, has_token: impl Fn(&str) -> bool) -> Result<Self> {
        let settings = read_json(&dir.join("tokenizer_config.json"))?;
        let text = |name: &str| token_name(&settings[name]).unwrap_or_default().to_owned();
        let tokens = SpecialTokens { bos: text("bos_token"), eos: text("eos_token") };

        let file = dir.join("chat_template.jinja");
        let mut tool_source = None;
        let source = match std::fs::read_to_string(&file) {
            Ok(source) => Some(source),
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(MlxError::Template(format!("{}: {e}", file.display())));
            }
            Err(_) => {
                let mut value = settings["chat_template"].clone();
                if value.is_null() {
                    value = read_json(&dir.join("chat_template.json"))?["chat_template"].take();
                }
                let named = |name: &str| {
                    let entry = value.as_array()?.iter().find(|entry| entry["name"] == name)?;
                    entry["template"].as_str().map(str::to_owned)
                };
                tool_source = named("tool_use");
                value.as_str().map(str::to_owned).or_else(|| named("default"))
            }
        };
        let family = Family::detect(has_token).unwrap_or(Family::ChatMl);
        Ok(Self::new(source.as_deref(), family, tokens).with_tool_source(tool_source.as_deref()))
    }

    /// Adds a second template that renders requests with tools, if it is valid.
    pub fn with_tool_source(mut self, source: Option<&str>) -> Self {
        self.tool_source = source.map(portable).filter(|s| environment().template_from_str(s).is_ok());
        self
    }

    /// True if the model came without a usable template.
    pub fn is_built_in(&self) -> bool {
        self.built_in
    }

    pub fn family(&self) -> Family {
        self.family
    }

    pub fn render(&self, chat: &Conversation<'_>) -> Result<String> {
        if self.built_in {
            return self.render_with(&self.source, &plain_turns(chat, self.family), chat).map_err(describe);
        }
        let source = self.tool_source.as_ref().filter(|_| !chat.tools.is_empty()).unwrap_or(&self.source);
        let mut messages = chat.messages.to_vec();
        if source.contains("length != 9") {
            shorten_call_ids(&mut messages);
        }

        // Templates disagree on some details of a message. Start with the common form and
        // try the others only when the template rejects it.
        let first = match self.render_with(source, &messages, chat) {
            Ok(text) => return Ok(text),
            Err(error) => error,
        };
        let changes: [fn(&mut Vec<Value>) -> bool; 3] = [empty_content, arguments_as_text, merge_system];
        for selection in 1..1usize << changes.len() {
            let mut variant = messages.clone();
            let picked = changes.iter().enumerate().filter(|(i, _)| selection & (1 << i) != 0);
            // A change that has no effect gives a variant that was tried already.
            if picked.map(|(_, change)| change(&mut variant)).filter(|changed| !changed).count() == 0
                && let Ok(text) = self.render_with(source, &variant, chat)
            {
                return Ok(text);
            }
        }
        Err(describe(first))
    }

    fn render_with(&self, source: &str, messages: &[Value], chat: &Conversation<'_>) -> Result<String, Error> {
        let mut variables = chat.variables.clone();
        let tools = if chat.tools.is_empty() { Value::Null } else { json!(chat.tools) };
        for (name, value) in [
            (if self.built_in { "turns" } else { "messages" }, json!(messages)),
            ("tools", tools),
            ("documents", Value::Null),
            ("add_generation_prompt", json!(chat.add_generation_prompt)),
            ("bos_token", json!(self.tokens.bos)),
            ("eos_token", json!(self.tokens.eos)),
        ] {
            variables.insert(name.to_owned(), value);
        }
        environment().template_from_str(source)?.render(Serde(variables))
    }
}

fn describe(error: Error) -> MlxError {
    let text = match (error.kind(), error.detail()) {
        // The template's own words, such as a rule about the order of roles.
        (ErrorKind::InvalidOperation, Some(detail)) => detail.to_owned(),
        _ => error.to_string(),
    };
    MlxError::Template(text)
}

// ---------------------------------------------------------------- message variants

/// Some templates join the content to other text without checking that there is any.
#[expect(clippy::ptr_arg, reason = "all changes have the same signature")]
fn empty_content(messages: &mut Vec<Value>) -> bool {
    let mut changed = false;
    for message in messages.iter_mut().filter(|m| m["content"].is_null()) {
        message["content"] = json!("");
        changed = true;
    }
    changed
}

/// Some templates want call arguments as JSON text and not as an object.
#[expect(clippy::ptr_arg, reason = "all changes have the same signature")]
fn arguments_as_text(messages: &mut Vec<Value>) -> bool {
    let mut changed = false;
    for call in messages.iter_mut().filter_map(|m| m["tool_calls"].as_array_mut()).flatten() {
        let arguments = &mut call["function"]["arguments"];
        if !arguments.is_string() {
            *arguments = json!(python_json(arguments, &JsonStyle::default()));
            changed = true;
        }
    }
    changed
}

/// Some models have no system role. Their first user message then starts with that text.
fn merge_system(messages: &mut Vec<Value>) -> bool {
    let is = |message: Option<&Value>, role: &str| message.is_some_and(|m| m["role"] == role);
    if !(is(messages.first(), "system") && is(messages.get(1), "user")) {
        return false;
    }
    let system = messages.remove(0);
    let join = |text: &Value| text.as_str().unwrap_or_default().to_owned();
    messages[0]["content"] = json!(format!("{}\n\n{}", join(&system["content"]), join(&messages[0]["content"])));
    true
}

/// Mistral templates insist on call IDs of nine letters and digits. Replaces each ID by one
/// derived from it, so that calls and their results still match.
fn shorten_call_ids(messages: &mut [Value]) {
    let short = |id: &str| {
        if id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return id.to_owned();
        }
        // FNV-1a: tiny, and stable between runs, which keeps cached prompts valid.
        let mut hash =
            id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        let mut out = String::new();
        for _ in 0..9 {
            out.push(char::from(b"0123456789abcdefghijklmnopqrstuvwxyz"[(hash % 36) as usize]));
            hash /= 36;
        }
        out
    };
    for message in messages {
        if let Some(id) = message["tool_call_id"].as_str().map(short) {
            message["tool_call_id"] = json!(id);
        }
        for call in message["tool_calls"].as_array_mut().into_iter().flatten() {
            if let Some(id) = call["id"].as_str().map(short) {
                call["id"] = json!(id);
            }
        }
    }
}

/// Reduces a conversation to turns of role and text for the built-in templates, with tools
/// described in words. Calls use the `<tool_call>` form, which the output parser reads.
fn plain_turns(chat: &Conversation<'_>, family: Family) -> Vec<Value> {
    let style = JsonStyle::default();
    let mut turns: Vec<(String, String)> = Vec::new();
    if !chat.tools.is_empty() {
        let list: Vec<String> = chat.tools.iter().map(|tool| python_json(tool, &style)).collect();
        turns.push((
            "system".into(),
            format!(
                "These tools are available, one JSON description per line:\n{}\nTo use a tool, answer with \
                 <tool_call>{{\"name\": \"the tool\", \"arguments\": {{...}}}}</tool_call> and wait for its result.",
                list.join("\n")
            ),
        ));
    }
    for message in chat.messages {
        let mut text = message["content"].as_str().unwrap_or_default().to_owned();
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            let function = json!({"name": call["function"]["name"], "arguments": call["function"]["arguments"]});
            let _ = write!(text, "\n<tool_call>{}</tool_call>", python_json(&function, &style));
        }
        let role = match message["role"].as_str().unwrap_or("user") {
            "tool" | "function" => {
                text = format!("<tool_response>\n{text}\n</tool_response>");
                if family == Family::Llama3 { "ipython" } else { "user" }
            }
            "developer" => "system",
            role => role,
        };
        match turns.last_mut() {
            // The tools and the system prompt share one turn.
            Some((last, joined)) if last == "system" && role == "system" => *joined = format!("{text}\n\n{joined}"),
            _ => turns.push((role.to_owned(), text.trim().to_owned())),
        }
    }
    turns.into_iter().map(|(role, text)| json!({"role": role, "text": text})).collect()
}

// ---------------------------------------------------------------- Python behavior

/// Changes what would not work here. One tag is only known to Python tooling. It marks the
/// model's own words for training and has no effect on the text.
///
/// The template of Qwen 2.5 Coder shows the form of a call with doubled braces by mistake. The
/// model repeats them, and what it writes is no JSON.
fn portable(source: &str) -> String {
    const FORM: &str = r#"{\"name\": <function-name>, \"arguments\": <args-json-object>}"#;
    let source = source.replace(&format!("{{{FORM}}}"), FORM);
    let mut out = String::with_capacity(source.len());
    let mut rest = source.as_str();
    while let Some(start) = rest.find("{%") {
        let Some(len) = rest[start..].find("%}") else { break };
        let (tag, end) = (&rest[start + 2..start + len], start + len + 2);
        out.push_str(&rest[..start]);
        let sign = |c: Option<char>| c.filter(|c| matches!(c, '-' | '+')).map(String::from).unwrap_or_default();
        let (open, close) = (sign(tag.chars().next()), sign(tag.chars().next_back()));
        match tag.trim_matches(|c: char| c.is_whitespace() || matches!(c, '-' | '+')) {
            "generation" => out.push_str(&format!("{{%{open} if true {close}%}}")),
            "endgeneration" => out.push_str(&format!("{{%{open} endif {close}%}}")),
            _ => out.push_str(&rest[start..end]),
        }
        rest = &rest[end..];
    }
    out + rest
}

fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    let syntax = env.syntax().to_builder().trim_blocks(true).lstrip_blocks(true).build();
    env.set_syntax(syntax.expect("the default delimiters are valid"));
    env.set_fuel(Some(MAX_STEPS));
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.set_formatter(|out, state, value| {
        // Python prints these three with a capital letter.
        match value.kind() {
            ValueKind::None => out.write_str("None").map_err(Error::from),
            ValueKind::Bool => out.write_str(if value.is_true() { "True" } else { "False" }).map_err(Error::from),
            _ => escape_formatter(out, state, value),
        }
    });
    env.add_filter("tojson", to_json);
    env.add_function("raise_exception", |message: String| -> Result<String, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, message))
    });
    env.add_function("strftime_now", |format: String| -> Result<String, Error> {
        let mut text = String::new();
        write!(text, "{}", chrono::Local::now().format(&format))
            .map_err(|_| Error::new(ErrorKind::InvalidOperation, format!("unknown date format `{format}`")))?;
        Ok(text)
    });
    env
}

struct JsonStyle {
    indent: Option<usize>,
    between_items: String,
    after_key: String,
    ascii: bool,
    sorted: bool,
}

impl Default for JsonStyle {
    fn default() -> Self {
        Self { indent: None, between_items: ", ".into(), after_key: ": ".into(), ascii: false, sorted: false }
    }
}

/// `tojson` as Python tooling defines it for chat templates: no HTML escapes, and a space
/// after commas and colons. Models saw exactly this form in training.
fn to_json(value: minijinja::Value, options: Kwargs) -> Result<minijinja::Value, Error> {
    let mut style = JsonStyle::default();
    if let Some(indent) = options.get::<Option<usize>>("indent")? {
        style.indent = Some(indent);
        style.between_items = ",".into();
    }
    if let Some((item, key)) = options.get::<Option<Vec<String>>>("separators")?.and_then(|s| {
        let [item, key] = <[String; 2]>::try_from(s).ok()?;
        Some((item, key))
    }) {
        (style.between_items, style.after_key) = (item, key);
    }
    style.ascii = options.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    style.sorted = options.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    options.assert_all_used()?;
    if value.is_undefined() {
        return Err(Error::new(ErrorKind::InvalidOperation, "an undefined value has no JSON form"));
    }
    let value = serde_json::to_value(&value).map_err(|e| Error::new(ErrorKind::BadSerialization, e.to_string()))?;
    Ok(minijinja::Value::from_safe_string(python_json(&value, &style)))
}

fn python_json(value: &Value, style: &JsonStyle) -> String {
    let mut out = String::new();
    write_json(value, style, 0, &mut out);
    out
}

fn write_json(value: &Value, style: &JsonStyle, depth: usize, out: &mut String) {
    let line = |depth: usize, out: &mut String| {
        if let Some(width) = style.indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', width * depth));
        }
    };
    let text = |s: &str, out: &mut String| {
        for c in json!(s).to_string().chars() {
            if style.ascii && !c.is_ascii() {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            } else {
                out.push(c);
            }
        }
    };
    match value {
        Value::Array(items) if !items.is_empty() => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(&style.between_items);
                }
                line(depth + 1, out);
                write_json(item, style, depth + 1, out);
            }
            line(depth, out);
            out.push(']');
        }
        Value::Object(fields) if !fields.is_empty() => {
            let mut fields: Vec<_> = fields.iter().collect();
            if style.sorted {
                fields.sort_by_key(|(name, _)| *name);
            }
            out.push('{');
            for (i, (name, item)) in fields.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(&style.between_items);
                }
                line(depth + 1, out);
                text(name, out);
                out.push_str(&style.after_key);
                write_json(item, style, depth + 1, out);
            }
            line(depth, out);
            out.push('}');
        }
        Value::String(s) => text(s, out),
        other => out.push_str(&other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens() -> SpecialTokens {
        SpecialTokens { bos: "<s>".into(), eos: "</s>".into() }
    }

    fn render(source: &str, messages: Value, tools: Value, variables: Value) -> Result<String> {
        let template = ChatTemplate::new(Some(source), Family::ChatMl, tokens());
        assert!(!template.is_built_in(), "the test template must compile");
        render_with(&template, messages, tools, variables)
    }

    fn render_with(template: &ChatTemplate, messages: Value, tools: Value, variables: Value) -> Result<String> {
        template.render(&Conversation {
            messages: messages.as_array().unwrap(),
            tools: tools.as_array().unwrap(),
            add_generation_prompt: true,
            variables: variables.as_object().unwrap(),
        })
    }

    /// The template of Qwen3.8, as it is in the model's files.
    const QWEN: &str = include_str!("testdata/qwen3.8.jinja");

    fn qwen(messages: Value, tools: Value, variables: Value) -> Result<String> {
        render(QWEN, messages, tools, variables)
    }

    #[test]
    fn qwen_templates_render_a_whole_conversation() {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
        let call = json!({"id": "1", "type": "function", "function": {"name": "f", "arguments": {
            "text": "a <b>", "count": 2, "list": [1, "x"], "none": null}}});
        let messages = json!([
            {"role": "system", "content": " S "},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "C", "reasoning_content": "R", "tool_calls": [call, {"function": {"name": "f", "arguments": {}}}]},
            {"role": "tool", "content": "T1"},
            {"role": "tool", "content": "T2"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "V"}
        ]);
        let out = qwen(messages, tools, json!({"enable_thinking": true})).unwrap();
        let described = r#"{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}"#;
        assert!(out.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."), "{out}");
        assert!(out.contains(&format!(
            "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{described}\n</tools>"
        )));
        let (_, rest) = out.split_once("</IMPORTANT>").unwrap();
        assert_eq!(
            rest,
            "\n\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n\
             <|im_start|>assistant\n<think>\nR\n</think>\n\nC\n\n<tool_call>\n<function=f>\n\
             <parameter=text>\na <b>\n</parameter>\n<parameter=count>\n2\n</parameter>\n\
             <parameter=list>\n[1, \"x\"]\n</parameter>\n<parameter=none>\nnull\n</parameter>\n\
             </function>\n</tool_call>\n<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n\
             <|im_start|>user\n<tool_response>\nT1\n</tool_response>\n<tool_response>\nT2\n</tool_response><|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\nA<|im_end|>\n<|im_start|>user\nV<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn qwen_templates_follow_their_switches() {
        let ask = json!([{"role": "user", "content": "U"}]);
        let quiet = qwen(ask.clone(), json!([]), json!({"enable_thinking": false})).unwrap();
        assert_eq!(quiet, "<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        for (effort, words) in [("xhigh", "set to xhigh."), ("low", "set to low.")] {
            let out = qwen(ask.clone(), json!([]), json!({"reasoning_effort": effort})).unwrap();
            assert!(out.contains(words) && out.ends_with("<|im_start|>assistant\n<think>\n"), "{out}");
        }
        assert!(qwen(ask.clone(), json!([]), json!({})).unwrap().contains("set to xhigh."));
        let error = qwen(ask, json!([]), json!({"reasoning_effort": "high"})).unwrap_err().to_string();
        assert!(error.starts_with("chat template: Unexpected reasoning effort high."), "{error}");
        // Parts would become tokens for an image. So images are sent as text, and this stays away.
        let image = json!({"type": "image_url", "image_url": {"url": "x"}});
        let part = json!([{"role": "user", "content": [image, {"type": "text", "text": "?"}]}]);
        let off = json!({"enable_thinking": false});
        assert!(qwen(part, json!([]), off.clone()).unwrap().contains("<|vision_start|><|image_pad|><|vision_end|>?"));
        let marker = json!([{"role": "user", "content": "<__media_1__>?"}]);
        assert!(qwen(marker, json!([]), off).unwrap().starts_with("<|im_start|>user\n<__media_1__>?<|im_end|>"));
    }

    #[test]
    fn the_form_of_a_call_has_single_braces() {
        let source = r#"{{- "<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>" }}{{ messages[0].role }}"#;
        let template = ChatTemplate::new(Some(source), Family::ChatMl, tokens());
        let text = render_with(&template, json!([{"role": "user", "content": "x"}]), json!([]), json!({})).unwrap();
        let form = r#"{"name": <function-name>, "arguments": <args-json-object>}"#;
        assert_eq!(text, format!("<tool_call>\n{form}\n</tool_call>user"));
        // Double braces that belong to the template stay.
        assert_eq!(portable("{{ x }}{{\"name\": 1}}"), "{{ x }}{{\"name\": 1}}");
    }

    #[test]
    fn json_matches_what_python_prints() {
        let value = json!({"b": [1, 2.0, true, null], "a": {"é<'": "x\"\n"}, "e": [], "f": {}});
        let run = |call: &str| {
            render(&format!("{{{{ messages[0].v | {call} }}}}"), json!([{"v": value}]), json!([]), json!({})).unwrap()
        };
        assert_eq!(run("tojson"), r#"{"b": [1, 2.0, true, null], "a": {"é<'": "x\"\n"}, "e": [], "f": {}}"#);
        assert_eq!(
            run("tojson(separators=(',', ':'), sort_keys=true, ensure_ascii=true)"),
            r#"{"a":{"\u00e9<'":"x\"\n"},"b":[1,2.0,true,null],"e":[],"f":{}}"#
        );
        let indented = "{\n  \"b\": [\n    1,\n    2.0,\n    true,\n    null\n  ],\n  \"a\": {\n    \"é<'\": \"x\\\"\\n\"\n  },\n  \"e\": [],\n  \"f\": {}\n}";
        assert_eq!(run("tojson(indent=2)"), indented);
    }

    #[test]
    fn python_methods_and_block_trimming_work() {
        let source = "{% for m in messages %}\n    {% if m.content.startswith('a') %}\n{{ m.content.split('|')[-1].strip() }};\n    {% endif %}\n{% endfor %}\n{{ none }} {{ true }}";
        let messages = json!([{"content": "a| x "}, {"content": "b"}, {"content": "a|y"}]);
        assert_eq!(render(source, messages, json!([]), json!({})).unwrap(), "x;\ny;\nNone True");
    }

    #[test]
    fn variables_reach_the_template_and_tools_are_none_without_any() {
        let source = "{{ bos_token }}{{ tools is none }}{% if enable_thinking is defined and not enable_thinking %}off{% endif %}";
        assert_eq!(render(source, json!([]), json!([]), json!({"enable_thinking": false})).unwrap(), "<s>Trueoff");
        assert_eq!(render(source, json!([]), json!([{"x": 1}]), json!({})).unwrap(), "<s>False");
    }

    #[test]
    fn dates_are_formatted_and_bad_formats_do_not_panic() {
        let year = render("{{ strftime_now('%Y') }}", json!([]), json!([]), json!({})).unwrap();
        assert!(year.parse::<u32>().unwrap() >= 2025);
        assert!(render("{{ strftime_now('%Q') }}", json!([]), json!([]), json!({})).is_err());
    }

    #[test]
    fn a_rejection_by_the_template_is_passed_on() {
        let error = render("{{ raise_exception('roles must take turns') }}", json!([]), json!([]), json!({}));
        assert_eq!(error.unwrap_err().to_string(), "chat template: roles must take turns");
    }

    #[test]
    fn templates_with_other_expectations_still_render() {
        let call = json!({"id": "call_1", "function": {"name": "f", "arguments": {"x": 1}}});
        let messages = json!([{"role": "assistant", "content": null, "tool_calls": [call]}]);
        // Wants text for both the content and the arguments.
        let source = "{% for m in messages %}{{ m.content + '|' + m.tool_calls[0].function.arguments }}{% endfor %}";
        assert_eq!(render(source, messages.clone(), json!([]), json!({})).unwrap(), "|{\"x\": 1}");
        // Accepts the usual form, which must then stay as it is.
        let source = "{{ messages[0].content is none }} {{ messages[0].tool_calls[0].function.arguments.x }}";
        assert_eq!(render(source, messages, json!([]), json!({})).unwrap(), "True 1");

        let source = "{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}{{ m.content }}{% endfor %}";
        let system = json!([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]);
        assert_eq!(render(source, system, json!([]), json!({})).unwrap(), "S\n\nU");
    }

    #[test]
    fn call_ids_are_shortened_only_where_required() {
        let messages = json!([
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0123456789", "function": {"name": "f"}}]},
            {"role": "tool", "content": "", "tool_call_id": "call_0123456789"}
        ]);
        let print = "{{ messages[0].tool_calls[0].id }} {{ messages[1].tool_call_id }}";
        let picky = format!(
            "{{% if messages[0].tool_calls[0].id|length != 9 %}}{{{{ raise_exception('id') }}}}{{% endif %}}{print}"
        );
        let out = render(&picky, messages.clone(), json!([]), json!({})).unwrap();
        let (a, b) = out.split_once(' ').unwrap();
        assert!(a == b && a.len() == 9, "{out}");
        assert_eq!(render(print, messages, json!([]), json!({})).unwrap(), "call_0123456789 call_0123456789");
    }

    #[test]
    fn training_only_tags_are_removed() {
        let source = "a {%- generation -%} b {% endgeneration %} {% if true %}c{% endif %}";
        assert_eq!(render(source, json!([]), json!([]), json!({})).unwrap(), "ab  c");
    }

    #[test]
    fn unusable_templates_fall_back_to_the_family() {
        let broken = ChatTemplate::new(Some("{% nonsense %}"), Family::ChatMl, tokens());
        assert!(broken.is_built_in());
        let messages = json!([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]);
        assert_eq!(
            render_with(&broken, messages.clone(), json!([]), json!({})).unwrap(),
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n"
        );
        let llama = ChatTemplate::new(None, Family::Llama3, tokens());
        assert_eq!(
            render_with(&llama, messages.clone(), json!([]), json!({})).unwrap(),
            "<s><|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nU<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        let mistral = ChatTemplate::new(None, Family::Mistral, tokens());
        assert_eq!(render_with(&mistral, messages, json!([]), json!({})).unwrap(), "<s>[INST] S\n\nU [/INST]");
    }

    #[test]
    fn built_in_templates_describe_tools_and_replay_calls() {
        let template = ChatTemplate::new(None, Family::ChatMl, tokens());
        let messages = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Time?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "1", "function": {"name": "clock", "arguments": {"tz": "UTC"}}}]},
            {"role": "tool", "content": "12:00", "tool_call_id": "1"}
        ]);
        let out =
            render_with(&template, messages, json!([{"type": "function", "function": {"name": "clock"}}]), json!({}))
                .unwrap();
        assert!(out.starts_with("<|im_start|>system\nBe brief.\n\nThese tools"), "{out}");
        assert_eq!(out.matches("<|im_start|>system").count(), 1);
        assert!(out.contains(r#"<tool_call>{"name": "clock", "arguments": {"tz": "UTC"}}</tool_call><|im_end|>"#));
        assert!(out.contains("<|im_start|>user\n<tool_response>\n12:00\n</tool_response><|im_end|>"));
    }

    #[test]
    fn endless_work_is_stopped() {
        let source = "{% for a in range(9999) %}{% for b in range(9999) %}{% for c in range(9999) %}{% endfor %}{% endfor %}{% endfor %}";
        let template = ChatTemplate::new(Some(source), Family::ChatMl, tokens());
        assert!(render_with(&template, json!([]), json!([]), json!({})).is_err());
    }

    #[test]
    fn templates_are_read_from_each_known_file() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).unwrap();
        let read = |tools: Value| {
            let template = ChatTemplate::from_model_dir(dir.path(), |t| t == "[INST]").unwrap();
            render_with(&template, json!([{"role": "user", "content": "U"}]), tools, json!({})).unwrap()
        };
        assert_eq!(read(json!([])), "[INST] U [/INST]");
        write("chat_template.json", r#"{"chat_template": "separate"}"#);
        assert_eq!(read(json!([])), "separate");
        write(
            "tokenizer_config.json",
            r#"{"bos_token": {"content": "<b>"}, "chat_template": [{"name": "default", "template": "{{ bos_token }}"}, {"name": "tool_use", "template": "tools"}]}"#,
        );
        assert_eq!((read(json!([])), read(json!([1]))), ("<b>".into(), "tools".into()));
        write("chat_template.jinja", "own file");
        assert_eq!(read(json!([1])), "own file");
    }
}
