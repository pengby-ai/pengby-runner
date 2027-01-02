//! Runs small random models that can see, with images that are made here.

mod common;

use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use common::*;
use futures_util::future::join_all;
use runner_engine::*;
use runner_protocol::manage::ModelFormat;
use runner_protocol::openai::FinishReason;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

/// One model that can drop tokens from its state, and one that cannot.
fn models(dir: &Path) -> [ModelSpec; 2] {
    let projector = dir.join("mmproj.gguf");
    write_projector(&projector, 5);
    write_seeing(&dir.join("dense.gguf"), 7);
    write_hybrid(&dir.join("hybrid.gguf"), 7);
    ["dense.gguf", "hybrid.gguf"]
        .map(|name| ModelSpec { mmproj: Some(projector.clone()), ..spec(ModelFormat::Gguf, dir.join(name)) })
}

async fn load(spec: &ModelSpec, config: GgmlConfig) -> Arc<dyn ModelSession> {
    GgmlEngine::new(config).load(spec).await.unwrap()
}

fn slots(slots: u32) -> GgmlConfig {
    GgmlConfig { slots, ..Default::default() }
}

fn image(file: &[u8]) -> Value {
    json!({"type": "image_url", "image_url": {"url": format!("data:image/bmp;base64,{}", BASE64_STANDARD.encode(file))}})
}

fn words(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// A question that is made of these parts.
fn ask(parts: Value, max_tokens: u32) -> GenerateRequest {
    let body = json!({"model": "m", "messages": [{"role": "user", "content": parts}], "temperature": 0.0, "max_tokens": max_tokens});
    GenerateRequest::from_chat(&serde_json::from_value(body).unwrap()).unwrap()
}

#[tokio::test]
async fn a_model_sees_images_in_their_order() {
    let dir = tempfile::tempdir().unwrap();
    let (one, two) = (image(&picture(96, 96, 1)), image(&picture(160, 96, 2)));
    for spec in models(dir.path()) {
        let session = load(&spec, slots(2)).await;
        assert!(session.info().vision);
        let run = async |parts: Value| run(&*session, ask(parts, 30)).await.unwrap();
        let first = run(json!([words("Look: "), one, words(" What is it?")])).await;
        assert_eq!((first.cached, first.outcome.usage.completion_tokens), (0, 30));
        // 96 pixels are three parts of 32, and the rest is text.
        let text = run(json!([words("Look:  What is it?")])).await.outcome.usage.prompt_tokens;
        let marks = "<|vision_start|><|vision_end|>".len() as u64;
        assert_eq!(first.outcome.usage.prompt_tokens, text + marks + 9);
        assert_eq!(run(json!([words("Look: "), one, words(" What is it?")])).await.text, first.text);
        assert_ne!(run(json!([words("Look: "), two, words(" What is it?")])).await.text, first.text);
        let both = run(json!([one, words(" and "), two])).await;
        assert_eq!(
            both.outcome.usage.prompt_tokens,
            run(json!([two, words(" and "), one])).await.outcome.usage.prompt_tokens
        );
        assert_ne!(both.text, run(json!([two, words(" and "), one])).await.text);
    }
}

#[tokio::test]
async fn images_and_text_share_the_slots_without_a_trace() {
    let dir = tempfile::tempdir().unwrap();
    for spec in models(dir.path()) {
        let requests: Vec<GenerateRequest> = (0..9)
            .map(|i| match i % 3 {
                0 => ask(json!([image(&picture(96 + 32 * i, 96, i + 1)), words("And this?")]), 20 + i as u32),
                1 => ask(json!([words(&format!("{i} {}", "Only words this time. ".repeat(i)))]), 20 + i as u32),
                _ => ask(json!([words("Before. "), image(&picture(96, 128, i)), words(" After. ")]), 1 + i as u32),
            })
            .collect();
        let alone = load(&spec, slots(1)).await;
        let mut expected = Vec::new();
        for request in &requests {
            expected.push(run(&*alone, request.clone()).await.unwrap().text);
        }
        let shared = load(&spec, slots(3)).await;
        for round in 0..2 {
            let answers = join_all(requests.iter().map(|request| run(&*shared, request.clone()))).await;
            for (i, answer) in answers.into_iter().enumerate() {
                let answer = answer.unwrap();
                assert_eq!(answer.text, expected[i], "{round}: {i} of {}", spec.path.display());
                // Nothing is known about what follows an image.
                assert!(i % 3 == 1 || answer.cached == 0, "{round}: {i}");
            }
        }
    }
}

#[tokio::test]
async fn limits_and_formats_hold_from_the_first_token_on() {
    let dir = tempfile::tempdir().unwrap();
    let seen = image(&picture(96, 96, 1));
    for spec in models(dir.path()) {
        let session = load(&spec, GgmlConfig { slots: 1, context_length: Some(256), ..Default::default() }).await;
        let limit = session.info().context_length as u64;
        let question = json!([seen, words("?")]);
        let one = run(&*session, ask(question.clone(), 1)).await.unwrap();
        assert_eq!((one.text.len(), one.outcome.reason), (1, FinishReason::Length));

        // An image takes all its places, even if it has fewer positions. The last token that
        // fits is computed from a full context.
        let mut endless = ask(question.clone(), 1);
        endless.max_tokens = None;
        let full = run(&*session, endless).await.unwrap();
        assert_eq!((full.outcome.reason, full.outcome.usage.total_tokens), (FinishReason::Length, limit + 1));

        let long = ask(json!([seen, words(&"word ".repeat(60))]), 5);
        let Err(EngineError::ContextOverflow { prompt, limit: found }) = run(&*session, long).await else {
            panic!("a prompt that is too long was accepted")
        };
        assert!(prompt > 300 && found as u64 == limit, "{prompt} {found}");

        let mut stopping = ask(question.clone(), 30);
        stopping.stop = vec![one.text.clone()];
        let stopped = run(&*session, stopping).await.unwrap();
        assert_eq!((stopped.text.as_str(), stopped.outcome.reason), ("", FinishReason::Stop));

        let mut format = ask(question.clone(), 40);
        format.format = Some(OutputFormat::Schema(json!({"enum": ["yes"]})));
        let formatted = run(&*session, format).await.unwrap();
        assert_eq!((formatted.text.as_str(), formatted.outcome.reason), ("\"yes\"", FinishReason::Stop));
    }
}

#[tokio::test]
async fn files_that_are_no_image_are_refused_and_nothing_else_suffers() {
    let dir = tempfile::tempdir().unwrap();
    let [spec, _] = models(dir.path());
    let session = load(&spec, slots(1)).await;
    let question = ask(json!([words("Who are you?")]), 20);
    let expected = run(&*session, question.clone()).await.unwrap().text;
    // One has the beginning of an image only, and one is a sound.
    let mut sound =
        b"RIFF\x2c\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\x08\0\0\0".to_vec();
    sound.extend([0; 8]);
    for file in [b"not an image".to_vec(), b"\x89PNG\r\n\x1a\n".to_vec(), sound] {
        let refused = run(&*session, ask(json!([image(&file)]), 5)).await;
        assert_eq!(refused, Err(EngineError::InvalidRequest("could not decode image".into())));
        let good = ask(json!([image(&picture(96, 96, 1)), image(&file)]), 5);
        assert!(matches!(run(&*session, good).await, Err(EngineError::InvalidRequest(_))));
    }
    assert!(matches!(
        run(&*session, ask(json!([image(&picture(96, 96, 1)), words("\0")]), 5)).await,
        Err(EngineError::InvalidRequest(_))
    ));
    assert_eq!(run(&*session, question).await.unwrap().text, expected);

    // The same model without its projector.
    let blind = load(&ModelSpec { mmproj: None, ..spec.clone() }, slots(1)).await;
    assert!(!blind.info().vision);
    let refused = run(&*blind, ask(json!([image(&picture(96, 96, 1))]), 5)).await;
    assert_eq!(refused, Err(EngineError::InvalidRequest("image input is not supported by this model".into())));

    let broken = dir.path().join("mmproj-broken.gguf");
    std::fs::write(&broken, "GGUF").unwrap();
    let engine = GgmlEngine::new(slots(1));
    for path in [broken, dir.path().join("mmproj-missing.gguf")] {
        let failed = engine.load(&ModelSpec { mmproj: Some(path), ..spec.clone() }).await;
        let Err(EngineError::Load { reason, .. }) = failed else { panic!("loaded without a projector") };
        assert!(reason.contains("vision projector"), "{reason}");
    }
}
