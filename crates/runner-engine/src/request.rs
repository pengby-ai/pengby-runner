//! What an engine is asked to do, independent of the API it came through.

use crate::{EngineError, Result};
use runner_mlx::sampler::SamplingParams;
use runner_protocol::openai::{
    ChatCompletionRequest, ChatMessage, CompletionPrompt, CompletionRequest, ResponseFormat, Tool, ToolChoice,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Prompt {
    Chat(ChatPrompt),
    /// Text that the model continues as it is.
    Text(String),
    Tokens(Vec<u32>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatPrompt {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Tool>,
    pub tool_choice: Option<ToolChoice>,
    /// The answer may have more than one call.
    pub parallel_tool_calls: bool,
    /// Extra variables for the model's chat template, such as `enable_thinking`.
    pub variables: Map<String, Value>,
    /// The `reasoning_effort` of these, unless the caller has set the variable itself. It is then
    /// one of OpenAI's words, and the template may have others.
    pub effort: Option<String>,
}

impl Default for ChatPrompt {
    fn default() -> Self {
        Self {
            messages: Vec::new(),
            tools: Vec::new(),
            tool_choice: None,
            parallel_tool_calls: true,
            variables: Map::new(),
            effort: None,
        }
    }
}

/// Limits the answer to valid JSON. The model then cannot call tools, unless the request
/// demands a call. In that case the format does not apply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    /// Any JSON object.
    Json,
    /// JSON that follows this schema.
    Schema(Value),
}

/// The settings that a caller has made for choosing tokens. The model's own ones fill the
/// gaps, see [`crate::ModelDefaults`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Sampling {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// 0 keeps all tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

impl Sampling {
    /// These settings, and `defaults` for the rest.
    pub fn or(&self, defaults: &SamplingParams) -> SamplingParams {
        SamplingParams {
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            top_k: self.top_k.map_or(defaults.top_k, |k| k as usize),
            min_p: self.min_p.unwrap_or(defaults.min_p),
            repeat_penalty: self.repeat_penalty.unwrap_or(defaults.repeat_penalty),
            repeat_last_n: defaults.repeat_last_n,
            presence_penalty: self.presence_penalty.unwrap_or(defaults.presence_penalty),
            frequency_penalty: self.frequency_penalty.unwrap_or(defaults.frequency_penalty),
            seed: self.seed.or(defaults.seed),
        }
    }

    fn checked(self) -> Result<Self> {
        for (name, value, low, high) in [
            ("temperature", self.temperature, 0.0, 5.0),
            ("top_p", self.top_p, 0.0, 1.0),
            ("min_p", self.min_p, 0.0, 1.0),
            ("repetition_penalty", self.repeat_penalty, 0.01, 10.0),
            ("presence_penalty", self.presence_penalty, -2.0, 2.0),
            ("frequency_penalty", self.frequency_penalty, -2.0, 2.0),
        ] {
            if value.is_some_and(|value| !(low..=high).contains(&value)) {
                return Err(EngineError::InvalidRequest(format!("`{name}` must be between {low} and {high}")));
            }
        }
        Ok(self)
    }
}

/// Runners send this to each other, so new fields need a default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt: Prompt,
    pub sampling: Sampling,
    /// `None` allows as much as the context has room for.
    pub max_tokens: Option<u32>,
    pub stop: Vec<String>,
    pub format: Option<OutputFormat>,
    /// Goes on when the model wants to end its answer. Measurements need a fixed length.
    #[serde(default)]
    pub ignore_end: bool,
    /// Reports the timings so far with each part of the answer.
    #[serde(default)]
    pub progress: bool,
}

impl GenerateRequest {
    pub fn new(prompt: Prompt) -> Self {
        let sampling = Sampling::default();
        Self { prompt, sampling, max_tokens: None, stop: Vec::new(), format: None, ignore_end: false, progress: false }
    }

    /// The caller does not want the model to reason before it answers.
    pub fn declines_reasoning(&self) -> bool {
        let Prompt::Chat(chat) = &self.prompt else { return false };
        match chat.variables.get("enable_thinking") {
            Some(Value::Bool(wanted)) => !wanted,
            _ => chat.variables.get("reasoning_effort").is_some_and(|effort| effort == "none"),
        }
    }

    pub fn from_chat(request: &ChatCompletionRequest) -> Result<Self> {
        if request.messages.is_empty() {
            return Err(EngineError::InvalidRequest("a chat needs at least one message".into()));
        }
        one_choice(request.n)?;
        let mut variables = request.chat_template_kwargs.clone().unwrap_or_default();
        // A template would take the text "false" for a yes.
        if variables.get("enable_thinking").is_some_and(|value| !value.is_boolean() && !value.is_null()) {
            return Err(EngineError::InvalidRequest("`enable_thinking` must be true or false".into()));
        }
        let effort = request.reasoning_effort.clone().filter(|_| !variables.contains_key("reasoning_effort"));
        if let Some(effort) = &request.reasoning_effort {
            // Models know this setting under one name or the other.
            variables.entry("reasoning_effort").or_insert_with(|| json!(effort));
            variables.entry("enable_thinking").or_insert_with(|| json!(effort != "none"));
        }
        let format = match &request.response_format {
            None | Some(ResponseFormat::Text) => None,
            Some(ResponseFormat::JsonObject) => Some(OutputFormat::Json),
            Some(ResponseFormat::JsonSchema { json_schema }) => {
                Some(json_schema.schema.clone().map_or(OutputFormat::Json, OutputFormat::Schema))
            }
        };
        let mut out = Self::new(Prompt::Chat(ChatPrompt {
            messages: request.messages.clone(),
            tools: request.tools.clone().unwrap_or_default(),
            tool_choice: request.tool_choice.clone(),
            parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
            variables,
            effort,
        }));
        out.max_tokens = request.output_limit();
        out.stop = request.stop.clone().map(|s| s.into_vec()).unwrap_or_default();
        out.format = format;
        out.progress = request.stream && request.timings_per_token == Some(true);
        out.sampling = Sampling {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            min_p: request.min_p,
            repeat_penalty: request.repetition_penalty,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            seed: request.seed,
        }
        .checked()?;
        Ok(out)
    }

    /// One request for each prompt of a completion request.
    pub fn from_completion(request: &CompletionRequest) -> Result<Vec<Self>> {
        if request.suffix.as_deref().is_some_and(|s| !s.is_empty()) {
            return Err(EngineError::InvalidRequest("`suffix` is not supported".into()));
        }
        let prompts: Vec<Prompt> = match request.prompt.clone() {
            CompletionPrompt::Text(text) => vec![Prompt::Text(text)],
            CompletionPrompt::Texts(texts) => texts.into_iter().map(Prompt::Text).collect(),
            CompletionPrompt::Tokens(tokens) => vec![Prompt::Tokens(tokens)],
            CompletionPrompt::TokenLists(lists) => lists.into_iter().map(Prompt::Tokens).collect(),
        };
        prompts
            .into_iter()
            .map(|prompt| {
                let mut out = Self::new(prompt);
                out.max_tokens = request.max_tokens;
                out.stop = request.stop.clone().map(|s| s.into_vec()).unwrap_or_default();
                out.sampling = Sampling {
                    temperature: request.temperature,
                    top_p: request.top_p,
                    top_k: request.top_k,
                    min_p: request.min_p,
                    repeat_penalty: request.repetition_penalty,
                    presence_penalty: request.presence_penalty,
                    frequency_penalty: request.frequency_penalty,
                    seed: request.seed,
                }
                .checked()?;
                Ok(out)
            })
            .collect()
    }
}

fn one_choice(n: Option<u32>) -> Result<()> {
    match n {
        None | Some(1) => Ok(()),
        Some(_) => Err(EngineError::InvalidRequest("only one choice per request is supported (`n` = 1)".into())),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbedInput {
    Text(String),
    Tokens(Vec<u32>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbedRequest {
    pub inputs: Vec<EmbedInput>,
    /// Shortens the vectors to this length. Only models trained for it keep their quality.
    pub dimensions: Option<usize>,
}

impl EmbedRequest {
    pub fn from_openai(request: &runner_protocol::openai::EmbeddingRequest) -> Self {
        let inputs = match request.input.clone() {
            CompletionPrompt::Text(text) => vec![EmbedInput::Text(text)],
            CompletionPrompt::Texts(texts) => texts.into_iter().map(EmbedInput::Text).collect(),
            CompletionPrompt::Tokens(tokens) => vec![EmbedInput::Tokens(tokens)],
            CompletionPrompt::TokenLists(lists) => lists.into_iter().map(EmbedInput::Tokens).collect(),
        };
        Self { inputs, dimensions: request.dimensions.map(|n| n as usize) }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Embeddings {
    /// One vector of length 1 for each input.
    pub vectors: Vec<Vec<f32>>,
    pub prompt_tokens: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(extra: Value) -> Result<GenerateRequest> {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        GenerateRequest::from_chat(&serde_json::from_value(body).unwrap())
    }

    #[test]
    fn only_given_settings_replace_the_defaults() {
        let request =
            chat(json!({"temperature": 0, "top_k": 0, "seed": 9, "stop": ["a", "b"], "max_tokens": 7})).unwrap();
        assert_eq!((request.stop.len(), request.max_tokens), (2, Some(7)));
        let defaults = SamplingParams { temperature: 0.6, top_p: 0.9, top_k: 20, min_p: 0.1, ..Default::default() };
        // Zero is a choice too.
        let expected = SamplingParams { temperature: 0.0, top_k: 0, seed: Some(9), ..defaults.clone() };
        assert_eq!(request.sampling.or(&defaults), expected);
        assert_eq!(chat(json!({})).unwrap().sampling, Sampling::default());
        assert_eq!(Sampling::default().or(&defaults), defaults);
        // Another runner gets to see the same choice.
        let sent = serde_json::to_string(&request).unwrap();
        assert_eq!(serde_json::from_str::<GenerateRequest>(&sent).unwrap(), request);
    }

    #[test]
    fn several_calls_are_allowed_unless_the_request_says_no() {
        let parallel = |request: &GenerateRequest| match &request.prompt {
            Prompt::Chat(chat) => chat.parallel_tool_calls,
            _ => unreachable!(),
        };
        assert!(parallel(&chat(json!({})).unwrap()) && parallel(&chat(json!({"parallel_tool_calls": true})).unwrap()));
        let one = chat(json!({"parallel_tool_calls": false})).unwrap();
        assert!(!parallel(&one));
        // Runners from before this setting do not send it.
        let mut sent = serde_json::to_value(&one).unwrap();
        assert_eq!(serde_json::from_value::<GenerateRequest>(sent.clone()).unwrap(), one);
        sent["prompt"]["chat"].as_object_mut().unwrap().remove("parallel_tool_calls").unwrap();
        assert!(parallel(&serde_json::from_value(sent).unwrap()));
    }

    #[test]
    fn a_request_can_decline_reasoning_in_two_ways() {
        let declines = |extra| chat(extra).unwrap().declines_reasoning();
        assert!(declines(json!({"reasoning_effort": "none"})));
        assert!(declines(json!({"chat_template_kwargs": {"enable_thinking": false}})));
        assert!(!declines(json!({})) && !declines(json!({"reasoning_effort": "low"})));
        // The more specific setting counts, as it does in the template.
        assert!(!declines(json!({"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": true}})));
        assert!(!GenerateRequest::new(Prompt::Text("a".into())).declines_reasoning());
    }

    #[test]
    fn impossible_settings_are_refused() {
        for (extra, word) in [
            (json!({"temperature": -1}), "temperature"),
            (json!({"top_p": 1.5}), "top_p"),
            (json!({"n": 2}), "one choice"),
            (json!({"messages": []}), "message"),
        ] {
            assert!(chat(extra).unwrap_err().to_string().contains(word), "{word}");
        }
    }

    #[test]
    fn reasoning_effort_reaches_the_template_but_does_not_override_it() {
        let variables = |extra| match chat(extra).unwrap().prompt {
            Prompt::Chat(chat) => Value::Object(chat.variables),
            _ => unreachable!(),
        };
        assert_eq!(
            variables(json!({"reasoning_effort": "none"})),
            json!({"reasoning_effort": "none", "enable_thinking": false})
        );
        let both = json!({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}});
        assert_eq!(variables(both), json!({"enable_thinking": false, "reasoning_effort": "high"}));
        let text = chat(json!({"chat_template_kwargs": {"enable_thinking": "false"}})).unwrap_err();
        assert!(matches!(&text, EngineError::InvalidRequest(reason) if reason.contains("enable_thinking")), "{text}");
        assert_eq!(variables(json!({"chat_template_kwargs": null})), json!({}));
    }

    #[test]
    fn each_completion_prompt_becomes_a_request() {
        let body = json!({"model": "m", "prompt": [[1, 2], [3]], "max_tokens": 4});
        let requests = GenerateRequest::from_completion(&serde_json::from_value(body).unwrap()).unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].prompt, Prompt::Tokens(vec![3]));
        let body = json!({"model": "m", "prompt": "a", "suffix": "b"});
        assert!(GenerateRequest::from_completion(&serde_json::from_value(body).unwrap()).is_err());
    }
}
