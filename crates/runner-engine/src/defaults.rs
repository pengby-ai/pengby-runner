//! How each model chooses its tokens if a request does not say.
//!
//! Models are tuned for quite different settings. The authors of a model often ship theirs in
//! `generation_config.json`. For all others, and for GGUF files, which come without it, there
//! is a list of families here. What a request asks for always wins, one setting at a time.

use crate::{GenerateRequest, ModelSpec};
use runner_mlx::sampler::SamplingParams;
use runner_protocol::manage::ModelFormat;
use serde_json::Value;
use std::path::Path;

/// Models of one maker that share their settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Qwen3,
    /// Qwen 3 without the ability to reason.
    Qwen3Direct,
    Qwen25Coder,
    Gemma,
    DeepSeekR1,
    Llama3,
    Mistral,
    Phi4Mini,
    SmolLm3,
    GptOss,
}

impl Family {
    /// The name is more exact than the architecture, which many models borrow from others.
    fn of(model: &ModelSpec) -> Option<Self> {
        // `hf:Qwen/Qwen2.5-Coder-7B` and `qwen2.5-coder:7b` are the same to this.
        let plain = |text: &str| -> String {
            text.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
        };
        let name = plain(&model.id);
        let has = |part: &str| name.contains(part);
        // Smaller versions of DeepSeek R1 also name the model that they were made from.
        if has("deepseekr1") {
            return Some(Self::DeepSeekR1);
        }
        if has("qwen25coder") {
            return Some(Self::Qwen25Coder);
        }
        let qwen3 = if has("coder") || has("instruct") { Self::Qwen3Direct } else { Self::Qwen3 };
        for (part, family) in [
            ("gptoss", Self::GptOss),
            ("qwen3", qwen3),
            ("gemma3", Self::Gemma),
            ("gemma4", Self::Gemma),
            ("llama3", Self::Llama3),
            ("ministral", Self::Mistral),
            ("mistral", Self::Mistral),
            ("phi4mini", Self::Phi4Mini),
            ("smollm3", Self::SmolLm3),
        ] {
            if has(part) {
                return Some(family);
            }
        }
        // An imported model can have any name. `llama`, `qwen2` and `phi3` say too little.
        match plain(&model.architecture).as_str() {
            "gptoss" => Some(Self::GptOss),
            "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" => Some(qwen3),
            "gemma3" | "gemma3text" | "gemma4" | "gemma4text" => Some(Self::Gemma),
            "mistral" | "mistral3" | "ministral" | "ministral3" => Some(Self::Mistral),
            "smollm3" => Some(Self::SmolLm3),
            _ => None,
        }
    }

    fn sampling(self) -> SamplingParams {
        let (temperature, top_p, top_k, repeat_penalty) = match self {
            Self::Qwen3 => (0.6, 0.95, 20, 1.0),
            Self::Qwen3Direct => (0.7, 0.8, 20, 1.0),
            Self::Qwen25Coder => (0.2, 0.9, 40, 1.05),
            Self::Gemma => (1.0, 0.95, 64, 1.0),
            Self::DeepSeekR1 => (0.6, 0.95, 40, 1.0),
            Self::Llama3 => (0.6, 0.9, 0, 1.0),
            Self::Mistral => (0.3, 0.95, 0, 1.0),
            Self::Phi4Mini => (0.4, 0.9, 0, 1.0),
            Self::SmolLm3 => (0.6, 0.95, 0, 1.0),
            Self::GptOss => (1.0, 1.0, 0, 1.0),
        };
        SamplingParams { temperature, top_p, top_k, repeat_penalty, ..Default::default() }
    }

    /// The settings for answers without reasoning, if they are different ones.
    fn direct(self) -> Option<SamplingParams> {
        (self == Self::Qwen3).then(|| Self::Qwen3Direct.sampling())
    }
}

/// The settings of one model for everything that a request leaves open.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDefaults {
    usual: SamplingParams,
    /// For requests that decline reasoning.
    direct: Option<SamplingParams>,
}

impl Default for ModelDefaults {
    /// Suits most models that nothing is known about.
    fn default() -> Self {
        let usual = SamplingParams { temperature: 0.7, top_p: 0.95, ..Default::default() };
        Self { usual, direct: None }
    }
}

impl ModelDefaults {
    /// Reads the files of an MLX model, so call it where that may take a moment.
    pub fn of(model: &ModelSpec) -> Self {
        let mut found = match Family::of(model) {
            Some(family) => Self { usual: family.sampling(), direct: family.direct() },
            None => Self::default(),
        };
        if model.format == Some(ModelFormat::Mlx) {
            // The file describes the usual way to use the model, which includes reasoning.
            shipped(&model.path, &mut found.usual);
        }
        found
    }

    /// The settings for a request.
    pub fn sampling(&self, request: &GenerateRequest) -> SamplingParams {
        let direct = self.direct.as_ref().filter(|_| request.declines_reasoning());
        request.sampling.or(direct.unwrap_or(&self.usual))
    }
}

/// Takes over what the model's authors have written into `generation_config.json`.
fn shipped(folder: &Path, params: &mut SamplingParams) {
    let path = folder.join("generation_config.json");
    let Ok(bytes) = std::fs::read(&path) else { return };
    let config: Value = match serde_json::from_slice(&bytes) {
        Ok(config) => config,
        Err(error) => return tracing::warn!(%error, path = %path.display(), "the model's settings are not readable"),
    };
    // Then the other numbers are leftovers without a meaning.
    if config["do_sample"] == Value::Bool(false) {
        return;
    }
    let number = |name: &str, low: f64, high: f64| {
        config[name].as_f64().filter(|value| (low..=high).contains(value)).map(|value| value as f32)
    };
    // A temperature of zero stands for "not set" in some files.
    params.temperature = number("temperature", 0.01, 5.0).unwrap_or(params.temperature);
    params.top_p = number("top_p", 0.01, 1.0).unwrap_or(params.top_p);
    params.min_p = number("min_p", 0.0, 1.0).unwrap_or(params.min_p);
    params.repeat_penalty = number("repetition_penalty", 0.1, 10.0).unwrap_or(params.repeat_penalty);
    params.top_k = config["top_k"].as_u64().and_then(|k| usize::try_from(k).ok()).unwrap_or(params.top_k);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Prompt, Sampling};
    use serde_json::json;

    fn model(id: &str, architecture: &str) -> ModelSpec {
        let format = Some(ModelFormat::Gguf);
        ModelSpec { format, architecture: architecture.into(), ..ModelSpec::external(id) }
    }

    fn ask(extra: Value) -> GenerateRequest {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        GenerateRequest::from_chat(&serde_json::from_value(body).unwrap()).unwrap()
    }

    fn params(temperature: f32, top_p: f32, top_k: usize, repeat_penalty: f32) -> SamplingParams {
        SamplingParams { temperature, top_p, top_k, repeat_penalty, ..Default::default() }
    }

    /// Every model of the catalog that answers, with its GGUF architecture.
    fn catalog() -> Vec<(&'static str, &'static str, SamplingParams)> {
        let (qwen3, llama) = (params(0.6, 0.95, 20, 1.0), params(0.6, 0.9, 0, 1.0));
        let gemma = params(1.0, 0.95, 64, 1.0);
        vec![
            ("qwen3:0.6b", "qwen3", qwen3.clone()),
            ("qwen3:4b", "qwen3", qwen3.clone()),
            ("qwen3:8b", "qwen3", qwen3.clone()),
            ("qwen3:14b", "qwen3", qwen3.clone()),
            ("qwen3:32b", "qwen3", qwen3.clone()),
            ("qwen3-moe:30b", "qwen3moe", qwen3),
            ("qwen2.5-coder:7b", "qwen2", params(0.2, 0.9, 40, 1.05)),
            ("gemma3:4b", "gemma3", gemma.clone()),
            ("gemma3:12b", "gemma3", gemma.clone()),
            ("gemma4:e4b", "gemma4", gemma),
            ("deepseek-r1:7b", "qwen2", params(0.6, 0.95, 40, 1.0)),
            ("llama3.1:8b", "llama", llama.clone()),
            ("llama3.2:3b", "llama", llama.clone()),
            ("llama3.3:70b", "llama", llama),
            ("ministral3:8b", "mistral3", params(0.3, 0.95, 0, 1.0)),
            ("phi4-mini:3.8b", "phi3", params(0.4, 0.9, 0, 1.0)),
            ("smollm3:3b", "smollm3", params(0.6, 0.95, 0, 1.0)),
            ("gpt-oss:20b", "gpt-oss", params(1.0, 1.0, 0, 1.0)),
        ]
    }

    #[test]
    fn every_family_has_its_own_settings_in_both_formats() {
        for (id, architecture, expected) in catalog() {
            let gguf = model(id, architecture);
            assert_eq!(ModelDefaults::of(&gguf).sampling(&ask(json!({}))), expected, "{id}");
            let mlx = ModelSpec { format: Some(ModelFormat::Mlx), path: "/no/such/folder".into(), ..gguf };
            assert_eq!(ModelDefaults::of(&mlx).sampling(&ask(json!({}))), expected, "{id}");
        }
        let answering = runner_store::catalog::built_in().iter().filter(|known| !known.capabilities.embeddings);
        assert!(answering.clone().all(|known| catalog().iter().any(|(id, ..)| *id == known.id)));
        assert_eq!(answering.count(), catalog().len());
    }

    #[test]
    fn what_a_request_says_always_wins() {
        for (id, architecture, expected) in catalog() {
            let defaults = ModelDefaults::of(&model(id, architecture));
            let all = json!({"temperature": 0.11, "top_p": 0.22, "top_k": 3, "min_p": 0.04, "repetition_penalty": 1.5,
                "presence_penalty": 0.6, "frequency_penalty": 0.7, "seed": 8});
            let given = SamplingParams {
                min_p: 0.04,
                presence_penalty: 0.6,
                frequency_penalty: 0.7,
                seed: Some(8),
                ..params(0.11, 0.22, 3, 1.5)
            };
            assert_eq!(defaults.sampling(&ask(all.clone())), given, "{id}");
            let mut quiet = all;
            quiet["reasoning_effort"] = json!("none");
            assert_eq!(defaults.sampling(&ask(quiet)), given, "{id}");
            // One setting changes nothing about the others, and zero counts as one.
            let greedy = defaults.sampling(&ask(json!({"temperature": 0})));
            assert_eq!(greedy, SamplingParams { temperature: 0.0, ..expected.clone() }, "{id}");
            let wide = defaults.sampling(&ask(json!({"top_k": 0, "repetition_penalty": 1.0})));
            assert_eq!(wide, SamplingParams { top_k: 0, repeat_penalty: 1.0, ..expected }, "{id}");
        }
    }

    #[test]
    fn qwen3_has_other_settings_without_reasoning() {
        let direct = params(0.7, 0.8, 20, 1.0);
        let qwen = ModelDefaults::of(&model("qwen3:8b", "qwen3"));
        for quiet in [json!({"reasoning_effort": "none"}), json!({"chat_template_kwargs": {"enable_thinking": false}})]
        {
            assert_eq!(qwen.sampling(&ask(quiet.clone())), direct);
            // This makes no difference to the others.
            let llama = ModelDefaults::of(&model("llama3.1:8b", "llama"));
            assert_eq!(llama.sampling(&ask(quiet)), params(0.6, 0.9, 0, 1.0));
        }
        let thinks = ask(json!({"chat_template_kwargs": {"enable_thinking": true}}));
        assert_eq!(qwen.sampling(&thinks), params(0.6, 0.95, 20, 1.0));
        // Some versions never reason.
        for id in ["hf:Qwen/Qwen3-Coder-30B-A3B-Instruct-GGUF", "hf:Qwen/Qwen3-4B-Instruct-2507"] {
            assert_eq!(ModelDefaults::of(&model(id, "qwen3moe")).sampling(&ask(json!({}))), direct, "{id}");
        }
    }

    #[test]
    fn families_are_recognized_by_other_names_too() {
        let of = |id: &str, architecture: &str| Family::of(&model(id, architecture));
        assert_eq!(of("hf:unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF:Q4_K_M", "qwen3"), Some(Family::DeepSeekR1));
        assert_eq!(of("hf:deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "llama"), Some(Family::DeepSeekR1));
        assert_eq!(of("hf:bartowski/Llama-3.2-1B-Instruct-GGUF", "llama"), Some(Family::Llama3));
        assert_eq!(of("hf:microsoft/Phi-4-mini-instruct", "phi3"), Some(Family::Phi4Mini));
        assert_eq!(of("hf:mistralai/Mistral-Small-3.2-24B", "mistral3"), Some(Family::Mistral));
        assert_eq!(of("hf:openai/gpt-oss-120b", "gpt_oss"), Some(Family::GptOss));
        // Only the file knows what these are.
        assert_eq!(of("my-model", "qwen3_moe"), Some(Family::Qwen3));
        assert_eq!(of("my-model", "qwen35"), Some(Family::Qwen3));
        assert_eq!(of("my-model", "qwen35moe"), Some(Family::Qwen3));
        assert_eq!(of("my-model", "gemma3_text"), Some(Family::Gemma));
        for architecture in ["llama", "qwen2", "phi3", ""] {
            assert_eq!(of("my-model", architecture), None, "{architecture}");
        }
        let unknown = ModelDefaults::of(&model("my-model", "llama"));
        assert_eq!(unknown.sampling(&GenerateRequest::new(Prompt::Text("a".into()))), params(0.7, 0.95, 0, 1.0));
    }

    #[test]
    fn the_file_of_an_mlx_model_comes_before_its_family() {
        let folder = tempfile::tempdir().unwrap();
        let mut spec = model("qwen3:8b", "qwen3");
        (spec.format, spec.path) = (Some(ModelFormat::Mlx), folder.path().into());
        let with = |content: &str, extra: Value| {
            std::fs::write(folder.path().join("generation_config.json"), content).unwrap();
            ModelDefaults::of(&spec).sampling(&ask(extra))
        };
        let family = params(0.6, 0.95, 20, 1.0);
        let full = r#"{"do_sample": true, "temperature": 0.5, "top_p": 0.85, "top_k": 30, "repetition_penalty": 1.1,
            "eos_token_id": [1, 2]}"#;
        assert_eq!(with(full, json!({})), params(0.5, 0.85, 30, 1.1));
        assert_eq!(with(full, json!({"temperature": 0.9, "top_k": 7})), params(0.9, 0.85, 7, 1.1));
        // The file is about answers with reasoning.
        assert_eq!(with(full, json!({"reasoning_effort": "none"})), params(0.7, 0.8, 20, 1.0));
        // What it leaves out, or gets wrong, comes from the family.
        assert_eq!(with(r#"{"top_p": 0.5}"#, json!({})), params(0.6, 0.5, 20, 1.0));
        for useless in ["{}", "[1]", "{broken", r#"{"temperature": -1, "top_p": "x", "top_k": -5}"#] {
            assert_eq!(with(useless, json!({})), family, "{useless}");
        }
        assert_eq!(with(r#"{"do_sample": false, "temperature": 0.1}"#, json!({})), family);
        // A GGUF file has no such neighbor, only what happens to be in the same folder.
        std::fs::write(folder.path().join("generation_config.json"), full).unwrap();
        spec.format = Some(ModelFormat::Gguf);
        assert_eq!(ModelDefaults::of(&spec).sampling(&ask(json!({}))), family);
        assert_eq!(Sampling::default().or(&family), family);
    }
}
