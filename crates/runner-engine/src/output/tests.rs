use super::*;
use serde_json::json;

/// Runs a parser over the text in pieces of `size` characters, and joins its output.
fn run_in_pieces(options: &ParserOptions, text: &str, size: usize) -> (Vec<Piece>, Option<String>) {
    let mut parser = OutputParser::new(options.clone());
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    for chunk in chars.chunks(size) {
        out.extend(parser.push(&chunk.iter().collect::<String>()));
    }
    out.extend(parser.finish());
    (merge(whole_calls(out)), parser.stopped_by().map(str::to_owned))
}

/// Checks that the parts of each call add up to it, and leaves them out. So are the IDs, which
/// are random.
fn whole_calls(pieces: Vec<Piece>) -> Vec<Piece> {
    let (mut out, mut calls, mut begun) = (Vec::new(), 0, None);
    for piece in pieces {
        match piece {
            Piece::ToolCallStart { index, id, name } => {
                assert_eq!(index, calls, "calls are counted");
                calls += 1;
                begun = Some((id, name, String::new()));
            }
            Piece::ToolCallDelta { index, arguments } => {
                assert_eq!(index, calls - 1, "only the last call goes on");
                begun.as_mut().expect("a call begins with its name").2.push_str(&arguments);
            }
            Piece::ToolCall(mut call) => {
                assert_eq!(call.id.len(), 24);
                match begun.take() {
                    Some((id, name, arguments)) => {
                        assert_eq!((&id, &name), (&call.id, &call.name));
                        assert_eq!(
                            serde_json::from_str::<Map<_, _>>(&arguments).unwrap(),
                            call.arguments,
                            "{arguments}"
                        );
                    }
                    None => calls += 1,
                }
                call.id.clear();
                out.push(Piece::ToolCall(call));
            }
            other => out.push(other),
        }
    }
    out
}

/// Checks that the result is the same however the text is cut.
fn parse(options: &ParserOptions, text: &str) -> (Vec<Piece>, Option<String>) {
    let whole = run_in_pieces(options, text, usize::MAX);
    for size in [1, 2, 3, 5, 7, 11] {
        assert_eq!(run_in_pieces(options, text, size), whole, "in pieces of {size}");
    }
    whole
}

fn pieces(options: &ParserOptions, text: &str) -> Vec<Piece> {
    parse(options, text).0
}

fn content(text: &str) -> Piece {
    Piece::Content(text.into())
}

fn reasoning(text: &str) -> Piece {
    Piece::Reasoning(text.into())
}

fn call(name: &str, arguments: Value) -> Piece {
    let Value::Object(arguments) = arguments else { panic!("arguments are an object") };
    Piece::ToolCall(ToolInvocation { id: String::new(), name: name.into(), arguments })
}

use serde_json::Value;

fn plain() -> ParserOptions {
    ParserOptions::default()
}

fn with_tools() -> ParserOptions {
    ParserOptions { tools: vec!["weather".into(), "f".into()], ..Default::default() }
}

#[test]
fn reasoning_is_separated_from_the_answer() {
    assert_eq!(
        pieces(&plain(), "<think>\nLet me see.\n\nYes → ok\n</think>\n\nHello <b>you</b>\n"),
        [reasoning("Let me see.\n\nYes → ok"), content("Hello <b>you</b>\n")]
    );
    assert_eq!(pieces(&plain(), "[THINK]a[/THINK]b"), [reasoning("a"), content("b")]);
    assert_eq!(pieces(&plain(), "<|channel>thought\na<channel|>b"), [reasoning("a"), content("b")]);
}

#[test]
fn a_block_opened_by_the_prompt_needs_no_opening_tag() {
    let inside = ParserOptions { open_block: Some("<think>"), ..Default::default() };
    assert_eq!(pieces(&inside, "\nhm\n</think>\n\nyes"), [reasoning("hm"), content("yes")]);
    assert_eq!(pieces(&inside, "<think>\nhm</think>yes"), [reasoning("hm"), content("yes")]);
    assert_eq!(pieces(&inside, "<thinner"), [reasoning("<thinner")]);
    assert_eq!(pieces(&inside, "never closed \n"), [reasoning("never closed")]);
}

#[test]
fn empty_blocks_and_plain_answers_leave_no_trace() {
    assert_eq!(pieces(&plain(), "<think>\n\n</think>\n\nhi"), [content("hi")]);
    assert_eq!(pieces(&plain(), "just text"), [content("just text")]);
    assert_eq!(pieces(&plain(), "  indented"), [content("  indented")]);
    assert_eq!(pieces(&plain(), ""), []);
}

#[test]
fn tags_that_an_answer_mentions_stay_in_it() {
    let text = "Use <think> and </think> tags, or <thi";
    assert_eq!(pieces(&plain(), text), [content(text)]);
    assert_eq!(
        pieces(&plain(), "<think>a</think>See <think>b</think>"),
        [reasoning("a"), content("See <think>b</think>")]
    );
}

#[test]
fn late_control_tokens_are_still_understood() {
    assert_eq!(pieces(&plain(), "Hi<|channel>thought\n<channel|> there<channel|>"), [content("Hi there")]);
}

#[test]
fn text_is_passed_on_without_waiting() {
    let mut parser = OutputParser::new(with_tools());
    assert_eq!(parser.push("<think>one two"), [reasoning("one two")]);
    assert_eq!(parser.push(" three <"), [reasoning(" three")]);
    assert_eq!(parser.push("b> four"), [reasoning(" <b> four")]);
    assert_eq!(parser.push("</think>\nAnswer 1 < 2"), [content("Answer 1 < 2")]);
}

#[test]
fn stop_sequences_end_the_answer_but_not_the_reasoning() {
    let options = ParserOptions { stop: vec!["END".into(), "\n\n".into(), String::new()], ..Default::default() };
    assert_eq!(
        parse(&options, "<think>a\n\nb END</think>one EN two END three"),
        (vec![reasoning("a\n\nb END"), content("one EN two ")], Some("END".into()))
    );
    assert_eq!(parse(&options, "a\n\nb"), (vec![content("a")], Some("\n\n".into())));
    assert_eq!(parse(&options, "almost EN"), (vec![content("almost EN")], None));
}

#[test]
fn the_earliest_stop_sequence_wins() {
    let options = ParserOptions { stop: vec!["c".into(), "abcd".into()], ..Default::default() };
    assert_eq!(parse(&options, "xabcd"), (vec![content("x")], Some("abcd".into())));
}

#[test]
fn hermes_calls_are_read_with_the_text_around_them() {
    let text = "Let me look.\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Köln\", \"n\": 1}}\n</tool_call>\n<tool_call>\n{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": [1]}\"}\n</tool_call>\nDone.";
    assert_eq!(
        pieces(&with_tools(), text),
        [
            content("Let me look."),
            call("weather", json!({"city": "Köln", "n": 1})),
            call("f", json!({"a": [1]})),
            content("\nDone."),
        ]
    );
}

#[test]
fn a_call_that_ends_with_the_output_needs_no_closing_tag() {
    assert_eq!(pieces(&with_tools(), "<tool_call>{\"name\": \"f\"}"), [call("f", json!({}))]);
    let cut = "<tool_call>{\"name\": \"f\", \"arg";
    assert_eq!(pieces(&with_tools(), cut), [content(cut)]);
}

#[test]
fn calls_after_reasoning_are_found() {
    let text =
        "<think>\nI should call <tool_call>?\n</think>\n\n<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>";
    assert_eq!(pieces(&with_tools(), text), [reasoning("I should call <tool_call>?"), call("f", json!({}))]);
}

#[test]
fn coder_models_write_parameters_as_tags() {
    let text = "<tool_call>\n<function=f>\n<parameter=path>\na b.txt\n</parameter>\n<parameter=text>\nline 1\n\nline 3\n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=o>{\"a\": true}</parameter>\n<parameter=quoted>\"x\"</parameter>\n</function>\n</tool_call>";
    let expected = json!({"path": "a b.txt", "text": "line 1\n\nline 3", "n": 3, "o": {"a": true}, "quoted": "\"x\""});
    assert_eq!(pieces(&with_tools(), text), [call("f", expected)]);
}

/// A tool whose parameters have types.
fn with_schemas() -> ParserOptions {
    let properties = json!({
        "text": {"type": "string"}, "unit": {"enum": ["1", "2"]}, "n": {"type": "integer"},
        "tags": {"type": "array"}, "maybe": {"type": ["string", "null"]}
    });
    let schemas = HashMap::from([("f".to_owned(), json!({"type": "object", "properties": properties}))]);
    ParserOptions { schemas, ..with_tools() }
}

fn tagged(name: &str, parameters: &[(&str, &str)]) -> String {
    let parameters = parameters.iter().map(|(key, value)| format!("<parameter={key}>\n{value}\n</parameter>\n"));
    format!("<tool_call>\n<function={name}>\n{}</function>\n</tool_call>", parameters.collect::<String>())
}

/// What the parser has after each character, as the JSON of the last call so far.
fn arguments_after(options: &ParserOptions, text: &str) -> Vec<(char, String)> {
    let (mut parser, mut arguments) = (OutputParser::new(options.clone()), String::new());
    let mut out = Vec::new();
    for c in text.chars() {
        for piece in parser.push(&c.to_string()) {
            match piece {
                Piece::ToolCallStart { .. } => arguments.clear(),
                Piece::ToolCallDelta { arguments: part, .. } => arguments.push_str(&part),
                _ => {}
            }
        }
        out.push((c, arguments.clone()));
    }
    out
}

#[test]
fn the_type_of_a_parameter_decides_how_its_value_is_read() {
    let text = tagged("f", &[("text", "42"), ("unit", "1"), ("n", "-7"), ("tags", "[\"a\", 1]"), ("maybe", "null")]);
    let expected = json!({"text": "42", "unit": "1", "n": -7, "tags": ["a", 1], "maybe": null});
    assert_eq!(pieces(&with_schemas(), &text), [call("f", expected)]);
    // Nothing is known about the parameters of this one.
    let text = tagged("weather", &[("text", "42"), ("city", "Rome"), ("on", "true")]);
    assert_eq!(pieces(&with_schemas(), &text), [call("weather", json!({"text": 42, "city": "Rome", "on": true}))]);
}

#[test]
fn parts_of_a_call_add_up_whatever_it_contains() {
    for text in [
        "a \"quoted\" \\ back\\slash\ttab",
        "line 1\n\n  line 3\n",
        "\n",
        "",
        "Größe 日本 🙂 \u{1}",
        "if a < b { </div> } </param <parameter <",
        "{\"name\": \"f\"}",
    ] {
        let calls = format!("{}\n{}", tagged("f", &[("text", text), ("n", "1")]), tagged("f", &[]));
        let expected = [call("f", json!({"text": text, "n": 1})), call("f", json!({}))];
        assert_eq!(pieces(&with_schemas(), &calls), expected, "{text:?}");
        // The same as JSON, which is passed on as it was written.
        let written = json!({"name": "f", "arguments": {"text": text, "a": [{"b": {}}, "]}"]}});
        let expected = [call("f", json!({"text": text, "a": [{"b": {}}, "]}"]}))];
        for open in [("<tool_call>", "</tool_call>"), ("<|tool_call|>", "<|/tool_call|>")] {
            let text = format!("{}\n{written:#}\n{}", open.0, open.1);
            assert_eq!(pieces(&with_schemas(), &text), expected, "{text}");
        }
    }
}

#[test]
fn a_call_is_passed_on_while_it_is_written() {
    let text = tagged("f", &[("n", "12"), ("text", "Hi < you\nall")]);
    let seen = arguments_after(&with_schemas(), &text);
    let after = |end: &str| seen[text.find(end).unwrap() + end.len() - 1].1.as_str();
    assert_eq!(after("<function=f>"), "");
    // A number is only known at its end, but text is shown at once.
    assert_eq!(after("<parameter=n>\n12"), "{\"n\":");
    assert_eq!(after("<parameter=n>\n12\n</parameter>"), "{\"n\":12");
    assert_eq!(after("<parameter=text>\nH"), "{\"n\":12,\"text\":\"H");
    // This could still become the end of the value.
    assert_eq!(after("Hi <"), "{\"n\":12,\"text\":\"Hi ");
    assert_eq!(after("Hi < "), "{\"n\":12,\"text\":\"Hi < ");
    assert_eq!(after("you\nall"), "{\"n\":12,\"text\":\"Hi < you\\nall");
    assert_eq!(after("</function>"), "{\"n\":12,\"text\":\"Hi < you\\nall\"}");

    let text = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": \"xyz\"}}\n</tool_call>";
    let seen = arguments_after(&with_schemas(), text);
    assert_eq!(seen[text.find('y').unwrap()].1, "{\"a\": \"xy");
    // The name comes as soon as it is complete.
    let mut parser = OutputParser::new(with_schemas());
    let first = parser.push("<tool_call>\n<function=f>");
    assert!(matches!(&first[..], [Piece::ToolCallStart { index: 0, name, .. }] if name == "f"), "{first:?}");
}

#[test]
fn a_call_that_is_cut_off_has_no_end() {
    let call = tagged("f", &[("text", "Hi")]);
    let end = |text: &str| {
        let mut parser = OutputParser::new(with_schemas());
        let mut out = parser.push(text);
        out.extend(parser.finish());
        let sent = out.iter().filter_map(|piece| match piece {
            Piece::ToolCallDelta { arguments, .. } => Some(arguments.as_str()),
            _ => None,
        });
        let (sent, done) = (sent.collect::<String>(), out.iter().any(|piece| matches!(piece, Piece::ToolCall(_))));
        assert!(!out.iter().any(|piece| matches!(piece, Piece::Content(_))), "{out:?}");
        (sent, done)
    };
    assert_eq!(end(call.split("\n</tool_call>").next().unwrap()), ("{\"text\":\"Hi\"}".into(), true));
    assert_eq!(end(call.split("</function>").next().unwrap()), ("{\"text\":\"Hi\"".into(), false));
    assert_eq!(end(call.split("\n</parameter>").next().unwrap()), ("{\"text\":\"Hi".into(), false));
    assert_eq!(end("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": tr"), ("{\"a\": tr".into(), false));
    // Nothing was passed on yet, so this is shown.
    for start in ["<tool_call>\n<function=", "<tool_call>\n<function=f", "<tool_call>{\"name\": \"f\""] {
        assert_eq!(pieces(&with_schemas(), start), [content(start)]);
    }
}

#[test]
fn what_turns_out_to_be_no_call_is_still_shown() {
    for text in [
        "<tool_call>\n<function=f>\n<parameter=te\nxt>\na\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": nothing}}</tool_call>",
        "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"</tool_call> is how it ends.\n",
    ] {
        for size in [1, 4, usize::MAX] {
            let mut parser = OutputParser::new(with_schemas());
            let chars: Vec<char> = text.chars().collect();
            let mut out: Vec<_> = chars
                .chunks(size.min(chars.len()))
                .flat_map(|part| parser.push(&part.iter().collect::<String>()))
                .collect();
            out.extend(parser.finish());
            let shown = out.iter().filter_map(|piece| match piece {
                Piece::Content(text) => Some(text.as_str()),
                _ => None,
            });
            assert_eq!(shown.collect::<String>(), text, "in pieces of {size}");
            assert!(!out.iter().any(|piece| matches!(piece, Piece::ToolCall(_))), "{out:?}");
        }
    }
}

#[test]
fn an_answer_ends_with_its_first_call_if_only_one_is_wanted() {
    let one = ParserOptions { single_call: true, ..with_schemas() };
    let first = tagged("f", &[("n", "1")]);
    let made = || call("f", json!({"n": 1}));
    let twice = format!("I will look.\n{first}\n{first}\nDone.");
    assert_eq!(pieces(&one, &twice), [content("I will look."), made()]);
    assert_eq!(pieces(&with_schemas(), &twice), [content("I will look."), made(), made(), content("\nDone.")]);
    let listed = "<tool_call>[{\"name\": \"f\", \"arguments\": {\"n\": 1}}, {\"name\": \"weather\"}]</tool_call>";
    assert_eq!(pieces(&one, listed), [made()]);
    assert_eq!(pieces(&one, "no call"), [content("no call")]);
}

#[test]
fn bare_json_is_a_call_only_for_a_known_tool() {
    assert_eq!(
        pieces(&with_tools(), "{\"name\": \"weather\", \"parameters\": {\"city\": \"Rom\"}}"),
        [call("weather", json!({"city": "Rom"}))]
    );
    assert_eq!(
        pieces(&with_tools(), "{\"name\": \"f\", \"parameters\": {}}; {\"name\": \"weather\", \"parameters\": {}}"),
        [call("f", json!({})), call("weather", json!({}))]
    );
    for answer in ["{\"name\": \"Ada\", \"age\": 36}", "{not json}", "{\"name\": \"other\", \"parameters\": {}}"] {
        assert_eq!(pieces(&with_tools(), answer), [content(answer)]);
    }
    assert_eq!(pieces(&with_tools(), "<|python_tag|>{\"name\": \"f\", \"parameters\": {}}"), [call("f", json!({}))]);
    let code = "<|python_tag|>print(1)";
    assert_eq!(pieces(&with_tools(), code), [content(code)]);
}

#[test]
fn a_block_of_json_is_a_call_only_for_a_known_tool() {
    let options = with_tools();
    let known = "I will look.\n```json\n{\"name\": \"f\", \"arguments\": {\"text\": \"```\\n```\"}}\n```";
    assert_eq!(pieces(&options, known), [content("I will look."), call("f", json!({"text": "```\n```"}))]);
    let tagged = "<tools>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tools>";
    assert_eq!(pieces(&options, tagged), [call("weather", json!({"city": "Rome"}))]);
    for answer in [
        "Like this:\n```json\n{\"name\": \"Ada\", \"age\": 36}\n```\nIs that right?",
        "```json\n[1, 2]\n```",
        "```json\n{\"name\": \"f\"",
        "The <tools> in the shed</tools> are old.",
    ] {
        assert_eq!(pieces(&options, answer), [content(answer)]);
    }
}

#[test]
fn a_call_in_made_up_tags_counts_only_for_a_known_tool() {
    let options = with_tools();
    let made = "{\"name\": \"f\", \"arguments\": {\"a\": {}}}";
    for text in [
        format!("<response>\n  {made}\n</response>"),
        format!("<json>{made}</json>\n"),
        format!("<response>\n<function_call>\n{made}\n</function_call>\n</response>"),
        format!("<response>{made}"),
    ] {
        assert_eq!(pieces(&options, &text), [call("f", json!({"a": {}}))], "{text}");
    }
    for answer in [
        "<response>{\"name\": \"Ada\"}</response>",
        "<b>Bold</b> text",
        "<div class=\"x\">",
        "<",
        "<response>",
        "< 5 is true",
        "<json>{\"name\": \"f\", \"arguments\": {}}</json> is how I would call it.",
    ] {
        assert_eq!(pieces(&options, answer), [content(answer)]);
    }
}

#[test]
fn a_call_inside_open_reasoning_is_still_made() {
    let options = ParserOptions { open_block: Some("<think>"), ..with_tools() };
    let made = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call>";
    let made_call = || call("f", json!({"a": 1}));
    let text = format!("I use the <tool_call></tool_call> tags.\n{made}");
    assert_eq!(pieces(&options, &text), [reasoning("I use the <tool_call></tool_call> tags."), made_call()]);
    let unfinished = made.strip_suffix("</tool_call>").unwrap();
    assert_eq!(pieces(&options, &format!("Hm. {unfinished}")), [reasoning("Hm."), made_call()]);
    let twice = format!("One.{made}\n{made} Two.");
    assert_eq!(pieces(&options, &twice), [reasoning("One."), made_call(), made_call(), reasoning(" Two.")]);
    // A draft must not run the tool a second time.
    let draft = format!("I write {made} now.</think>\n\n{made}");
    assert_eq!(pieces(&options, &draft), [reasoning(&format!("I write {made} now.")), made_call()]);
    // Nothing changes without tools.
    let plain = ParserOptions { open_block: Some("<think>"), ..plain() };
    assert_eq!(pieces(&plain, &text), [reasoning(&text)]);
}

#[test]
fn a_bare_list_is_a_call_only_for_a_known_tool() {
    let options = with_tools();
    let told = "I will look that up.\n\n[{\"name\":\"f\",\"arguments\":{\"a\":[1]}}]";
    assert_eq!(pieces(&options, told), [content("I will look that up."), call("f", json!({"a": [1]}))]);
    let sample = "Like this:\n\n[{\"name\": \"Ada\"}]\n\nAnything else?";
    assert_eq!(pieces(&options, sample), [content(sample)]);
    let two = "[ {\"name\": \"f\", \"arguments\": {}}, {\"name\": \"weather\", \"arguments\": {\"city\": \"Rome\"}}]";
    assert_eq!(pieces(&options, two), [call("f", json!({})), call("weather", json!({"city": "Rome"}))]);
    for answer in ["[", "[1, 2, 3]", "[{\"name\": \"Ada\"}]", "[a link](https://example.org)", "[]"] {
        assert_eq!(pieces(&options, answer), [content(answer)]);
    }
}

#[test]
fn mistral_calls_are_read_in_both_layouts() {
    assert_eq!(
        pieces(
            &with_tools(),
            "[TOOL_CALLS] [{\"name\": \"f\", \"arguments\": {\"a\": 1}}, {\"name\": \"weather\", \"arguments\": {}}]"
        ),
        [call("f", json!({"a": 1})), call("weather", json!({}))]
    );
    assert_eq!(
        pieces(&with_tools(), "Ok. [TOOL_CALLS]f[ARGS]{\"a\": 1}[TOOL_CALLS]weather[CALL_ID]abc123def[ARGS]{}"),
        [content("Ok."), call("f", json!({"a": 1})), call("weather", json!({}))]
    );
}

#[test]
fn phi_and_gemma_calls_are_read() {
    assert_eq!(
        pieces(&with_tools(), "<|tool_call|>[{\"name\": \"f\", \"arguments\": {\"a\": 1}}]<|/tool_call|>"),
        [call("f", json!({"a": 1}))]
    );
    assert_eq!(
        pieces(
            &with_tools(),
            "<|channel>thought\nhm<channel|><|tool_call>call:f{a:<|\"|>x, {y}<|\"|>,b:[1,-2.5,true,null],c:{d:<|\"|><|\"|>}}<tool_call|>"
        ),
        [reasoning("hm"), call("f", json!({"a": "x, {y}", "b": [1, -2.5, true, null], "c": {"d": ""}}))]
    );
    let broken = "<|tool_call>call:f{a:<tool_call|>";
    assert_eq!(pieces(&with_tools(), broken), [content(broken)]);
}

#[test]
fn channels_map_to_reasoning_answer_and_calls() {
    let options = ParserOptions { channels: true, ..with_tools() };
    assert_eq!(
        pieces(
            &options,
            "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>final<|message|>Hello < you<|return|>"
        ),
        [reasoning("Think."), content("Hello < you")]
    );
    for header in [
        "<|channel|>commentary to=functions.f <|constrain|>json",
        " to=functions.f<|channel|>commentary <|constrain|>json",
        "<|channel|>commentary to=functions.f",
    ] {
        assert_eq!(pieces(&options, &format!("{header}<|message|>{{\"a\": 1}}<|call|>")), [call("f", json!({"a": 1}))]);
    }
    assert_eq!(
        pieces(
            &options,
            "<|channel|>commentary<|message|>I will check.<|end|><|start|>assistant<|channel|>commentary<|channel|>analysis<|message|>x"
        ),
        [content("I will check."), reasoning("x")]
    );
    assert_eq!(pieces(&options, "no channels"), [content("no channels")]);
}

#[test]
fn without_tools_calls_are_ordinary_text() {
    let text = "<tool_call>{\"name\": \"f\"}</tool_call>";
    assert_eq!(pieces(&plain(), text), [content(text)]);
}

#[test]
fn calls_convert_to_both_api_formats() {
    let call = ToolInvocation::new("f", json!({"b": 1, "a": "é"}).as_object().unwrap().clone());
    let openai = serde_json::to_value(call.to_openai()).unwrap();
    assert_eq!(openai["function"], json!({"name": "f", "arguments": "{\"b\":1,\"a\":\"é\"}"}));
    assert!(openai["id"].as_str().unwrap().starts_with("call_"));
    let delta = serde_json::to_value(call.to_openai_delta(2)).unwrap();
    assert_eq!((&delta["index"], &delta["id"], &delta["function"]), (&json!(2), &openai["id"], &openai["function"]));
    let anthropic = serde_json::to_value(call.to_anthropic()).unwrap();
    assert_eq!((&anthropic["type"], &anthropic["input"]), (&json!("tool_use"), &json!({"b": 1, "a": "é"})));
    assert!(anthropic["id"].as_str().unwrap().starts_with("toolu_"));
    assert_ne!(ToolInvocation::new("f", Map::new()).id, call.id);
}

use serde_json::Map;

#[test]
fn markers_are_found_or_awaited() {
    assert_eq!(find_marker("abc<x>", &["<x>", "<xy>"]), Marker::Found(3, "<x>"));
    assert_eq!(find_marker("abc<", &["<x>"]), Marker::Possible(3));
    assert_eq!(find_marker("é<é", &["<é>"]), Marker::Possible(2));
    assert_eq!(find_marker("abc", &["<x>"]), Marker::None);
    // A longer marker that starts earlier is still possible.
    assert_eq!(find_marker("ab", &["b", "abc"]), Marker::Possible(0));
}
