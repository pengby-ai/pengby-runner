//! What the JSON schema of a tool says about its parameters.

use serde_json::Value;

/// References can lead in a circle.
const MAX_DEPTH: usize = 16;

/// Whether the value of a parameter is text. Some models write text without quotes, so this
/// decides how such a value has to be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Text {
    Always,
    /// It can be something else too, or the schema does not say.
    Maybe,
    Never,
}

impl Text {
    fn of(values: impl IntoIterator<Item = Self>) -> Self {
        values.into_iter().reduce(|a, b| if a == b { a } else { Self::Maybe }).unwrap_or(Self::Maybe)
    }
}

/// The schema itself, or what it refers to in the schema of the tool.
pub(crate) fn resolve<'s>(tool: &'s Value, schema: &'s Value) -> &'s Value {
    let mut found = schema;
    for _ in 0..MAX_DEPTH {
        let target = found["$ref"].as_str().and_then(|target| target.strip_prefix('#'));
        let Some(target) = target.and_then(|target| tool.pointer(target)) else { break };
        found = target;
    }
    found
}

/// The schema of one parameter.
pub(crate) fn parameter<'s>(tool: &'s Value, name: &str) -> Option<&'s Value> {
    resolve(tool, tool).get("properties")?.get(name)
}

/// The only values that a schema allows, if it lists them.
pub(crate) fn choices(schema: &Value) -> Option<&[Value]> {
    match (schema.get("enum"), schema.get("const")) {
        (Some(Value::Array(values)), _) if !values.is_empty() => Some(values),
        (_, Some(value)) => Some(std::slice::from_ref(value)),
        _ => None,
    }
}

pub(crate) fn text(tool: &Value, schema: &Value) -> Text {
    within(tool, schema, 0)
}

fn within(tool: &Value, schema: &Value, depth: usize) -> Text {
    if depth > MAX_DEPTH {
        return Text::Maybe;
    }
    let schema = resolve(tool, schema);
    let named = |name: &str| if name == "string" { Text::Always } else { Text::Never };
    if let Some(values) = choices(schema) {
        return Text::of(values.iter().map(|value| if value.is_string() { Text::Always } else { Text::Never }));
    }
    match &schema["type"] {
        Value::String(name) => return named(name),
        Value::Array(names) => return Text::of(names.iter().filter_map(Value::as_str).map(named)),
        _ => {}
    }
    let parts = |name: &str| schema[name].as_array().filter(|parts| !parts.is_empty());
    if let Some(parts) = parts("anyOf").or_else(|| parts("oneOf")) {
        return Text::of(parts.iter().map(|part| within(tool, part, depth + 1)));
    }
    if let Some(parts) = parts("allOf") {
        // All of them apply, so one that is sure is enough.
        let mut known = parts.iter().map(|part| within(tool, part, depth + 1));
        return known.find(|text| *text != Text::Maybe).unwrap_or(Text::Maybe);
    }
    if schema.get("properties").or_else(|| schema.get("items")).is_some() { Text::Never } else { Text::Maybe }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_schema_tells_which_parameters_are_text() {
        let tool = json!({
            "type": "object",
            "$defs": {"Unit": {"type": "string", "enum": ["C", "F"]}, "Place": {"properties": {}}, "Loop": {"$ref": "#/$defs/Loop"}},
            "properties": {
                "plain": {"type": "string"},
                "listed": {"enum": ["a", "b"]},
                "fixed": {"const": "a"},
                "named": {"$ref": "#/$defs/Unit"},
                "wrapped": {"allOf": [{"description": "x"}, {"$ref": "#/$defs/Unit"}]},
                "optional": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "mixed": {"type": ["string", "integer"]},
                "mixed list": {"enum": ["a", 1]},
                "unknown": {},
                "lost": {"$ref": "#/$defs/Nothing"},
                "loop": {"$ref": "#/$defs/Loop"},
                "anything": true,
                "number": {"type": "integer"},
                "numbers": {"enum": [1, 2]},
                "either": {"oneOf": [{"type": "integer"}, {"type": "null"}]},
                "place": {"$ref": "#/$defs/Place"},
                "list": {"items": {"type": "string"}}
            }
        });
        let of = |name: &str| text(&tool, parameter(&tool, name).unwrap());
        for name in ["plain", "listed", "fixed", "named", "wrapped"] {
            assert_eq!(of(name), Text::Always, "{name}");
        }
        for name in ["optional", "mixed", "mixed list", "unknown", "lost", "loop", "anything"] {
            assert_eq!(of(name), Text::Maybe, "{name}");
        }
        for name in ["number", "numbers", "either", "place", "list"] {
            assert_eq!(of(name), Text::Never, "{name}");
        }
        assert_eq!(parameter(&tool, "other"), None);
        assert_eq!(parameter(&json!(null), "other"), None);
    }
}
