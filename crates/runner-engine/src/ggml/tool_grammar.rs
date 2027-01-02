//! The grammar of a call that the model has to make.
//!
//! It starts where the prompt ends, so it has to fit to what [`CallSyntax::start`] writes, and it
//! allows nothing that the output parser would read in another way.

use crate::output::VALUE_ENDS;
use crate::parameters::{Text, choices, resolve, text};
use crate::prompt::{CallSyntax, ForcedCall};
use llama_cpp_2::json_schema_to_grammar;
use runner_protocol::openai::Tool;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const INTEGER: &str = r#""-"? ("0" | [1-9] [0-9]{0,15})"#;
const NUMBER: &str = r#""-"? ("0" | [1-9] [0-9]{0,15}) ("." [0-9]{1,16})? ([eE] [+-]? [0-9]{1,2})?"#;
const BOOLEAN: &str = r#""true" | "false""#;
/// A name that the schema does not know.
const KEY: &str = "[a-zA-Z_] [a-zA-Z0-9_.-]{0,63}";

const GEMMA_QUOTE: &str = "<|\"|>";
const GEMMA_END: &str = "<tool_call|>";

/// The grammar in the notation of llama.cpp, with the rule `root`. `None` if there is none for
/// these tools.
pub(super) fn tool_grammar(forced: &ForcedCall) -> Option<String> {
    let mut grammar = Grammar::default();
    let open = forced.syntax.start(None);
    let mut calls = Vec::new();
    for (n, tool) in forced.tools.iter().enumerate() {
        let name = format!("t{n}");
        let rest = grammar.rest(&name, forced.syntax, tool)?;
        grammar.add(&name, rest);
        let start = forced.syntax.start(Some(&tool.function.name));
        calls.push(format!("{} {name}", literal(start.strip_prefix(&open)?)));
    }
    grammar.add("call", calls.join(" | "));
    let first = if forced.named { "t0" } else { "call" };
    let between = match forced.syntax {
        CallSyntax::XmlFunction => Some("\n"),
        CallSyntax::Gemma => Some(""),
        // Without a tag at the end, there is no usual way to go on.
        CallSyntax::Json { close, .. } => Some("\n").filter(|_| !close.is_empty()),
    };
    let more = between.filter(|_| forced.parallel).map(|between| literal(&format!("{between}{open}")));
    grammar.add("root", more.map_or(first.to_owned(), |more| format!("{first} ({more} call)*")));
    Some(grammar.rules.iter().map(|(name, rule)| format!("{name} ::= {rule}\n")).collect())
}

#[derive(Default)]
struct Grammar {
    rules: BTreeMap<String, String>,
}

impl Grammar {
    fn add(&mut self, name: &str, rule: impl Into<String>) -> String {
        self.rules.insert(name.to_owned(), rule.into());
        name.to_owned()
    }

    /// What follows the start of a call that names the tool.
    fn rest(&mut self, name: &str, syntax: CallSyntax, tool: &Tool) -> Option<String> {
        let schema = tool.function.parameters.as_ref();
        Some(match syntax {
            CallSyntax::XmlFunction => {
                let parameters = self.parameters(name, schema)?;
                format!("{parameters} {}", literal("</function>\n</tool_call>"))
            }
            CallSyntax::Json { close, .. } => {
                let arguments = self.arguments(name, schema)?;
                format!("{arguments} {}", literal(&format!("}}{close}")))
            }
            CallSyntax::Gemma => {
                let fields = self.fields(name, schema);
                format!("{fields} {}", literal(&format!("}}{GEMMA_END}")))
            }
        })
    }

    /// The parameters of a tool as tags, in the order of its schema.
    fn parameters(&mut self, name: &str, schema: Option<&Value>) -> Option<String> {
        let Some(tool) = schema else { return Some(String::new()) };
        let tag = |key: &str, value: &str| {
            format!("{} {value} {}", literal(&format!("<parameter={key}>\n")), literal("\n</parameter>\n"))
        };
        let Shape { known, required, open } = Shape::of(tool);
        let mut parts = Vec::new();
        for (n, (key, schema)) in known.iter().enumerate() {
            let part = tag(key, &self.value(&format!("{name}-{n}"), tool, schema)?);
            parts.push(if required.contains(key) { part } else { format!("({part})?") });
        }
        for key in required.iter().filter(|key| !known.iter().any(|(known, _)| known == *key)) {
            parts.push(tag(key, &self.text()));
        }
        if open {
            let (key, value) = (self.add("key", KEY), self.text());
            parts.push(format!("(\"<parameter=\" {key} \">\\n\" {value} \"\\n</parameter>\\n\")*"));
        }
        Some(parts.join(" "))
    }

    /// The value of a parameter between its tags.
    fn value(&mut self, name: &str, tool: &Value, schema: &Value) -> Option<String> {
        let schema = resolve(tool, schema);
        if let Some(values) = choices(schema) {
            let written = values.iter().map(|value| match value {
                Value::String(text) => literal(text),
                other => literal(&other.to_string()),
            });
            return Some(self.add(name, written.collect::<Vec<_>>().join(" | ")));
        }
        Some(match (text(tool, schema), schema["type"].as_str()) {
            (Text::Never, Some("integer")) => self.add("integer", INTEGER),
            (Text::Never, Some("number")) => self.add("number", NUMBER),
            (Text::Never, Some("boolean")) => self.add("boolean", BOOLEAN),
            (Text::Never, _) => self.json(name, tool, schema)?,
            _ if schema["minLength"].as_u64().is_some_and(|length| length > 0) => format!("{}-some", self.text()),
            _ => self.text(),
        })
    }

    /// Text that does not end the parameter.
    fn text(&mut self) -> String {
        self.text_without("text", &VALUE_ENDS)
    }

    /// The object with the arguments of a tool.
    fn arguments(&mut self, name: &str, schema: Option<&Value>) -> Option<String> {
        let mut tool = schema.cloned().unwrap_or_else(|| json!({"properties": {}, "additionalProperties": false}));
        let typed = ["type", "$ref", "anyOf", "oneOf", "allOf"].iter().any(|key| tool.get(key).is_some());
        if let (false, Some(fields)) = (typed, tool.as_object_mut()) {
            fields.insert("type".into(), json!("object"));
        }
        self.json(name, &tool, &tool)
    }

    /// A value in JSON that follows `schema`, which is a part of the schema of a tool.
    fn json(&mut self, name: &str, tool: &Value, schema: &Value) -> Option<String> {
        let mut whole = schema.clone();
        for key in ["$defs", "definitions"] {
            // References start at the schema of the tool.
            if let (Some(fields), Some(definitions)) = (whole.as_object_mut(), tool.get(key)) {
                fields.entry(key).or_insert_with(|| definitions.clone());
            }
        }
        let converted = json_schema_to_grammar(&whole.to_string()).or_else(|error| {
            tracing::warn!(%error, "a part of a tool's schema is not enforced");
            let kind = schema["type"].as_str().unwrap_or("object");
            json_schema_to_grammar(&json!({"type": kind}).to_string())
        });
        // The rules of another schema may have the same names.
        for line in converted.ok()?.lines() {
            let (rule, definition) = line.split_once("::=")?;
            self.add(&format!("{name}-{}", rule.trim()), rename(definition.trim(), name));
        }
        Some(format!("{name}-root"))
    }

    /// The arguments as Gemma writes them, after the first brace. It sorts them by name, so their
    /// order is left to the model.
    fn fields(&mut self, name: &str, schema: Option<&Value>) -> String {
        let Some(tool) = schema else { return String::new() };
        let text = self.text_without("quoted", &[GEMMA_QUOTE, GEMMA_END]);
        let text = self.add("gemma-text", format!("{0} {text} {0}", literal(GEMMA_QUOTE)));
        let (number, boolean, key) = (self.add("number", NUMBER), self.add("boolean", BOOLEAN), self.add("key", KEY));
        let list = |item: &str| format!("({item} (\",\" {item})*)?");
        let field = self.add("gemma-field", format!("({key} | {text}) \":\" gemma-value"));
        let (fields, values) = (list(&field), list("gemma-value"));
        let value = format!("{text} | {number} | {boolean} | \"null\" | \"{{\" {fields} \"}}\" | \"[\" {values} \"]\"");
        let value = self.add("gemma-value", value);

        let Shape { known, required, open } = Shape::of(tool);
        if open {
            return fields;
        }
        let known = known.iter().map(|(key, schema)| {
            let value = if self::text(tool, schema) == Text::Always { &text } else { &value };
            format!("{} {value}", literal(&format!("{key}:")))
        });
        let known: Vec<String> = known.collect();
        if known.is_empty() {
            return String::new();
        }
        let field = self.add(&format!("{name}-field"), known.join(" | "));
        if required.is_empty() { list(&field) } else { format!("{field} (\",\" {field})*") }
    }

    /// Any text in which none of `ends` occurs. There is one rule for each thing that the text so
    /// far can end with, if that is the start of one of them. The rule `…-some` is for text that
    /// is not empty.
    fn text_without(&mut self, name: &str, ends: &[&str]) -> String {
        let starts: BTreeSet<&str> = ends.iter().flat_map(|end| end.char_indices().map(|(at, _)| &end[..at])).collect();
        let rule = |start: &str| match starts.iter().position(|known| *known == start) {
            Some(n) if n > 0 => format!("{name}-{n}"),
            _ => name.to_owned(),
        };
        for start in &starts {
            let goes_on = |end: &&str| end.char_indices().filter(|(at, _)| start.ends_with(&end[..*at])).collect();
            let next: BTreeSet<char> = ends.iter().flat_map(|end| -> Vec<_> { goes_on(end) }).map(|(_, c)| c).collect();
            let mut arms = vec![format!("[^{}] {name}", next.iter().map(|c| escaped(*c)).collect::<String>())];
            for c in next {
                let text = format!("{start}{c}");
                if ends.iter().any(|end| text.ends_with(end)) {
                    continue;
                }
                let longest = starts.iter().filter(|start| text.ends_with(**start)).max_by_key(|start| start.len());
                arms.push(format!("{} {}", literal(&c.to_string()), rule(longest.copied().unwrap_or_default())));
            }
            let arms = arms.join(" | ");
            self.add(&rule(start), format!("\"\" | {arms}"));
            if start.is_empty() {
                self.add(&format!("{name}-some"), arms);
            }
        }
        name.to_owned()
    }
}

/// What the schema of a tool says about all of its parameters.
struct Shape<'s> {
    known: Vec<(&'s str, &'s Value)>,
    required: Vec<&'s str>,
    /// It does not say which there are.
    open: bool,
}

impl<'s> Shape<'s> {
    fn of(tool: &'s Value) -> Self {
        let object = resolve(tool, tool);
        let known = object["properties"].as_object();
        let required = object["required"].as_array().into_iter().flatten().filter_map(Value::as_str);
        Self {
            known: known.into_iter().flatten().map(|(key, schema)| (key.as_str(), schema)).collect(),
            required: required.collect(),
            open: known.is_none() && object["additionalProperties"] != json!(false),
        }
    }
}

/// A character in a set.
fn escaped(c: char) -> String {
    if c.is_ascii_alphanumeric() { c.to_string() } else { format!("\\U{:08X}", c as u32) }
}

fn literal(text: &str) -> String {
    let escaped = text.chars().map(|c| match c {
        '"' | '\\' => format!("\\{c}"),
        '\n' => "\\n".to_owned(),
        c if c.is_control() => format!("\\U{:08X}", c as u32),
        c => c.to_string(),
    });
    format!("\"{}\"", escaped.collect::<String>())
}

/// Puts `prefix` before the name of every rule that a definition refers to.
fn rename(definition: &str, prefix: &str) -> String {
    let mut out = String::new();
    let mut rest = definition.chars().peekable();
    let is_name = |c: &char| c.is_ascii_alphanumeric() || *c == '-';
    while let Some(c) = rest.next() {
        let end = match c {
            '"' => '"',
            '[' => ']',
            '{' => '}',
            c if is_name(&c) => {
                out.push_str(&format!("{prefix}-{c}"));
                while let Some(c) = rest.next_if(is_name) {
                    out.push(c);
                }
                continue;
            }
            c => {
                out.push(c);
                continue;
            }
        };
        // Text, a set of characters or a number of repetitions.
        out.push(c);
        while let Some(c) = rest.next() {
            out.push(c);
            match c {
                '\\' => out.extend(rest.next()),
                c if c == end => break,
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{common, device};
    use super::*;
    use crate::output::{OutputParser, ParserOptions, Piece};
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::sampling::LlamaSampler;
    use llama_cpp_2::token::data::LlamaTokenData;
    use llama_cpp_2::token::data_array::LlamaTokenDataArray;

    const XML: CallSyntax = CallSyntax::XmlFunction;
    const HERMES: CallSyntax =
        CallSyntax::Json { open: "<tool_call>\n", arguments: "arguments", close: "\n</tool_call>" };
    const LLAMA: CallSyntax = CallSyntax::Json { open: "", arguments: "parameters", close: "" };

    fn tool(name: &str, parameters: Value) -> Tool {
        serde_json::from_value(json!({"type": "function", "function": {"name": name, "parameters": parameters}}))
            .unwrap()
    }

    fn weather() -> Tool {
        let unit = json!({"type": "string", "enum": ["celsius", "fahrenheit"]});
        let properties = json!({"city": {"type": "string"}, "unit": unit, "days": {"type": "integer"}});
        tool("get_weather", json!({"type": "object", "properties": properties, "required": ["city"]}))
    }

    fn time() -> Tool {
        tool("get_time", json!({"type": "object", "properties": {}}))
    }

    /// A vocabulary with one token for each byte.
    struct Judge {
        _dir: tempfile::TempDir,
        model: LlamaModel,
    }

    /// A grammar, and what the prompt and the parser have to do with it.
    struct Rules<'j> {
        judge: &'j Judge,
        forced: ForcedCall,
        grammar: String,
    }

    impl Judge {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("tiny.gguf");
            common::write_gguf(&path, 7);
            let params = LlamaModelParams::default().with_vocab_only(true);
            let model = LlamaModel::load_from_file(device::backend().unwrap(), &path, &params).unwrap();
            Self { _dir: dir, model }
        }

        fn rules(&self, syntax: CallSyntax, tools: &[Tool], named: bool, parallel: bool) -> Rules<'_> {
            let forced = ForcedCall { syntax, tools: tools.to_vec(), named, parallel };
            let grammar = tool_grammar(&forced).unwrap();
            Rules { judge: self, forced, grammar }
        }
    }

    impl Rules<'_> {
        fn sampler(&self) -> LlamaSampler {
            LlamaSampler::grammar(&self.judge.model, &self.grammar, "root")
                .unwrap_or_else(|error| panic!("{error}: {}", self.grammar))
        }

        /// Whether the model could write exactly this and then end.
        fn allow(&self, text: &str) -> bool {
            let vocab = self.judge.model.vocab();
            let mut sampler = self.sampler();
            for token in vocab.tokenize(text.as_bytes(), false, true).into_iter().chain([vocab.eos()]) {
                let mut one = LlamaTokenDataArray::from_iter([LlamaTokenData::new(token, 0.0, 0.0)], false);
                one.apply_sampler(&mut sampler);
                if one.data[0].logit() == f32::NEG_INFINITY {
                    return false;
                }
                sampler.try_accept(token).unwrap();
            }
            true
        }

        /// Checks that the grammar allows this, and that the parser finds these calls in it.
        #[track_caller]
        fn read(&self, text: &str, expected: &[(&str, Value)]) {
            assert!(self.allow(text), "{text} is not allowed by\n{}", self.grammar);
            let mut options = ParserOptions::default();
            options.expect_calls(&self.forced.tools, self.forced.parallel);
            let mut parser = OutputParser::new(options);
            let name = self.forced.tools[0].function.name.as_str();
            parser.begin_with(&self.forced.syntax.start(Some(name).filter(|_| self.forced.named)));
            let mut pieces = parser.push(text);
            pieces.extend(parser.finish());
            let calls = pieces.into_iter().filter_map(|piece| match piece {
                Piece::ToolCall(call) => Some((call.name, Value::Object(call.arguments))),
                Piece::Content(text) => panic!("left over: {text}"),
                _ => None,
            });
            let expected: Vec<_> = expected.iter().map(|(name, value)| (name.to_string(), value.clone())).collect();
            assert_eq!(calls.collect::<Vec<_>>(), expected, "{text}");
        }

        #[track_caller]
        fn refuse(&self, text: &str) {
            assert!(!self.allow(text), "{text} is allowed by\n{}", self.grammar);
        }
    }

    fn parameter(key: &str, value: &str) -> String {
        format!("<parameter={key}>\n{value}\n</parameter>\n")
    }

    const END: &str = "</function>\n</tool_call>";

    #[test]
    fn a_named_tool_takes_what_its_schema_says() {
        let judge = Judge::new();
        let rules = judge.rules(XML, &[weather()], true, false);
        let city = parameter("city", "New York");
        rules.read(&format!("{city}{END}"), &[("get_weather", json!({"city": "New York"}))]);
        let all = format!("{city}{}{}{END}", parameter("unit", "celsius"), parameter("days", "-12"));
        rules.read(&all, &[("get_weather", json!({"city": "New York", "unit": "celsius", "days": -12}))]);
        for wrong in [
            END.to_owned(),
            format!("{}{END}", parameter("action", "get_weather")),
            format!("{}{END}", parameter("days", "1")),
            format!("{city}{}{END}", parameter("unit", "kelvin")),
            format!("{city}{}{END}", parameter("days", "1.5")),
            format!("{city}{}{END}", parameter("days", "01")),
            format!("{city}{city}{END}"),
            format!("{city}{END} and more"),
            format!("{city}{END}\n<tool_call>\n<function=get_weather>\n{city}{END}"),
            city.clone(),
        ] {
            rules.refuse(&wrong);
        }
    }

    #[test]
    fn a_choice_of_tools_is_one_of_those_offered() {
        let judge = Judge::new();
        let rules = judge.rules(XML, &[weather(), time()], false, true);
        let tokyo = format!("<function=get_weather>\n{}{END}", parameter("city", "Tokyo"));
        let time = format!("<function=get_time>\n{END}");
        let made = || ("get_weather", json!({"city": "Tokyo"}));
        rules.read(&tokyo, &[made()]);
        rules.read(&time, &[("get_time", json!({}))]);
        let next = |call: &str| format!("\n<tool_call>\n{call}");
        rules.read(&format!("{tokyo}{}{}", next(&time), next(&tokyo)), &[made(), ("get_time", json!({})), made()]);
        for wrong in [
            format!("<function=tool>\n{}{END}", parameter("action", "get_weather")),
            format!("<function=get_weather2>\n{}{END}", parameter("city", "Tokyo")),
            format!("<function=get_time>\n{}{END}", parameter("city", "Tokyo")),
            format!("{tokyo}\n"),
            String::new(),
        ] {
            rules.refuse(&wrong);
        }
        let one = judge.rules(XML, &[weather(), self::time()], false, false);
        one.read(&tokyo, &[made()]);
        one.refuse(&format!("{tokyo}{}", next(&time)));
        // The first call has its name from the prompt, and the others need it.
        let named = judge.rules(XML, &[weather()], true, true);
        let (first, second) = (tokyo.split_once('\n').unwrap().1, next(&tokyo));
        named.read(&format!("{first}{second}"), &[made(), made()]);
    }

    #[test]
    fn text_is_free_but_cannot_leave_its_parameter() {
        let judge = Judge::new();
        let schema = json!({"properties": {"text": {"type": "string"}}, "required": ["text"]});
        let rules = judge.rules(XML, &[tool("write", schema)], true, false);
        for text in [
            "Tokyo",
            "123 Main St",
            "a\nb",
            "\n\na\n",
            "x < y",
            "",
            "<p class=\"x\">Hi</p>\n<form></form><title></title>",
            "</param> </paramete <<<parameter </functio </tool_cal",
            "</</para",
            "Größe \\ \"日本\" \t🙂",
            "42",
            "null",
            "{\"a\": [1]}",
        ] {
            rules.read(&format!("{}{END}", parameter("text", text)), &[("write", json!({"text": text}))]);
        }
        for end in VALUE_ENDS {
            for before in ["a", "", "<", "</", "</</", "</param", "</functio"] {
                rules.refuse(&format!("{}{END}", parameter("text", &format!("{before}{end} b"))));
            }
        }
        let filled = json!({"properties": {"text": {"type": "string", "minLength": 1}}, "required": ["text"]});
        let filled = judge.rules(XML, &[tool("write", filled)], true, false);
        filled.refuse(&format!("{}{END}", parameter("text", "")));
        filled.read(&format!("{}{END}", parameter("text", "<")), &[("write", json!({"text": "<"}))]);
    }

    #[test]
    fn every_type_has_its_own_form() {
        let judge = Judge::new();
        let schema = json!({
            "$defs": {
                "Unit": {"enum": ["C", "F"], "type": "string"},
                "Point": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
            },
            "type": "object",
            "properties": {
                "flag": {"type": "boolean"},
                "ratio": {"type": "number"},
                "level": {"enum": [1, 2, null]},
                "unit": {"$ref": "#/$defs/Unit"},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "tags": {"type": "array", "items": {"type": "string"}},
                "point": {"$ref": "#/$defs/Point"},
                "points": {"type": "array", "items": {"$ref": "#/$defs/Point"}},
                "strange": {"type": "array", "items": {"$ref": "#/nowhere"}},
                "say \"hi\"": {"type": "string"}
            }
        });
        let rules = judge.rules(XML, &[tool("f", schema)], true, false);
        rules.read(END, &[("f", json!({}))]);
        for (key, written, value) in [
            ("flag", "true", json!(true)),
            ("ratio", "-0.25", json!(-0.25)),
            ("ratio", "1e-9", json!(1e-9)),
            ("level", "2", json!(2)),
            ("level", "null", json!(null)),
            ("unit", "F", json!("F")),
            ("note", "null", json!(null)),
            ("note", "call back", json!("call back")),
            ("tags", "[\"a\", \"<b>\"]", json!(["a", "<b>"])),
            ("tags", "[]", json!([])),
            ("point", "{\"x\": 3}", json!({"x": 3})),
            ("points", "[{\"x\": 3}, {\"x\": 4}]", json!([{"x": 3}, {"x": 4}])),
            ("strange", "[1, {\"a\": null}]", json!([1, {"a": null}])),
            ("say \"hi\"", "hi", json!("hi")),
        ] {
            rules.read(&format!("{}{END}", parameter(key, written)), &[("f", json!({key: value}))]);
        }
        for (key, written) in [
            ("flag", "yes"),
            ("flag", "True"),
            ("ratio", "fast"),
            ("ratio", "1."),
            ("level", "3"),
            ("unit", "K"),
            ("tags", "a, b"),
            ("tags", "[1]"),
            ("point", "{}"),
            ("points", "[{\"y\": 1}]"),
        ] {
            rules.refuse(&format!("{}{END}", parameter(key, written)));
        }
    }

    #[test]
    fn a_tool_without_a_full_schema_can_be_called() {
        let judge = Judge::new();
        let mut plain = time();
        plain.function.parameters = None;
        for none in [time(), plain] {
            let rules = judge.rules(XML, &[none], true, false);
            rules.read(END, &[("get_time", json!({}))]);
            rules.refuse(&format!("{}{END}", parameter("zone", "UTC")));
        }
        let open = judge.rules(XML, &[tool("f", json!({"type": "object"}))], true, false);
        open.read(END, &[("f", json!({}))]);
        let two = format!("{}{}{END}", parameter("zone", "UTC"), parameter("n", "2"));
        open.read(&two, &[("f", json!({"zone": "UTC", "n": 2}))]);
        let closed = json!({"type": "object", "additionalProperties": false});
        judge.rules(XML, &[tool("f", closed)], true, false).refuse(&two);
        // A parameter can be required without any more about it.
        let only = json!({"properties": {}, "required": ["a"]});
        let only = judge.rules(XML, &[tool("f", only)], true, false);
        only.read(&format!("{}{END}", parameter("a", "b c")), &[("f", json!({"a": "b c"}))]);
        only.refuse(END);
    }

    #[test]
    fn calls_in_json_continue_what_the_prompt_has_begun() {
        let judge = Judge::new();
        let made = || ("get_weather", json!({"city": "Rome", "days": 2}));
        let arguments = "{\"city\": \"Rome\", \"days\": 2}";
        let named = judge.rules(HERMES, &[weather()], true, false);
        named.read(&format!("{arguments}}}\n</tool_call>"), &[made()]);
        named.refuse("{\"days\": 2}}\n</tool_call>");
        named.refuse(&format!("{arguments}}}"));

        let any = judge.rules(HERMES, &[weather(), time()], false, true);
        let weather_call = format!("get_weather\", \"arguments\": {arguments}}}\n</tool_call>");
        let time_call = "get_time\", \"arguments\": {}}\n</tool_call>";
        any.read(&weather_call, &[made()]);
        let two = format!("{weather_call}\n<tool_call>\n{{\"name\": \"{time_call}");
        any.read(&two, &[made(), ("get_time", json!({}))]);
        any.refuse(&format!("get_date\", \"arguments\": {arguments}}}\n</tool_call>"));
        judge.rules(HERMES, &[weather(), time()], false, false).refuse(&two);

        let llama = judge.rules(LLAMA, &[weather(), time()], false, true);
        llama.read(&format!("get_weather\", \"parameters\": {arguments}}}"), &[made()]);
        llama.refuse(&format!("get_weather\", \"parameters\": {arguments}}}; {{\"name\": \"get_time"));
        // Neither a missing schema nor one that llama.cpp cannot read is in the way.
        let lost = tool("lost", json!({"properties": {"a": {"$ref": "#/nowhere"}}}));
        let mut plain = tool("plain", json!({}));
        plain.function.parameters = None;
        let odd = judge.rules(LLAMA, &[lost, plain, tool("open", json!({}))], false, false);
        odd.read("lost\", \"parameters\": {\"a\": [1]}}", &[("lost", json!({"a": [1]}))]);
        odd.read("plain\", \"parameters\": {}}", &[("plain", json!({}))]);
        odd.refuse("plain\", \"parameters\": {\"a\": 1}}");
        odd.read("open\", \"parameters\": {\"a\": 1}}", &[("open", json!({"a": 1}))]);
        odd.refuse("open\", \"parameters\": 1}");
    }

    #[test]
    fn gemma_writes_arguments_in_its_own_way() {
        let judge = Judge::new();
        let rules = judge.rules(CallSyntax::Gemma, &[weather(), time()], false, true);
        let rome = "get_weather{city:<|\"|>Rome, {x}<|\"|>,days:2}<tool_call|>";
        let made = || ("get_weather", json!({"city": "Rome, {x}", "days": 2}));
        rules.read(rome, &[made()]);
        rules.read(&format!("{rome}<|tool_call>call:get_time{{}}<tool_call|>"), &[made(), ("get_time", json!({}))]);
        for wrong in [
            "get_date{}<tool_call|>",
            "get_weather{}<tool_call|>",
            "get_weather{town:<|\"|>Rome<|\"|>}<tool_call|>",
            "get_weather{city:Rome}<tool_call|>",
            "get_weather{city:<|\"|>Ro<tool_call|>me<|\"|>}<tool_call|>",
        ] {
            rules.refuse(wrong);
        }
        let open = judge.rules(CallSyntax::Gemma, &[tool("f", json!({"type": "object"}))], true, false);
        let nested = "a:[1,true,null,<|\"|>x<|\"|>],b:{c:{}}}<tool_call|>";
        open.read(nested, &[("f", json!({"a": [1, true, null, "x"], "b": {"c": {}}}))]);
    }

    #[test]
    fn rules_of_a_schema_get_new_names_and_nothing_else_changes() {
        let rule = r#""a\" b" space ([^"\\\]x] | char){0,20} [\]] ("," b-1)* "\\" c"#;
        let renamed = r#""a\" b" t-space ([^"\\\]x] | t-char){0,20} [\]] ("," t-b-1)* "\\" t-c"#;
        assert_eq!(rename(rule, "t"), renamed);
        assert_eq!(literal("a\"\\\n\t"), "\"a\\\"\\\\\\n\\U00000009\"");
    }
}
