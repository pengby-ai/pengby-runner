//! Runs small random models that have a fixed state next to their KV cache, and models that can
//! see. The state after a prompt must not depend on how it was computed.

mod common;

use common::*;
use futures_util::future::join_all;
use runner_engine::*;
use runner_protocol::manage::ModelFormat;
use runner_protocol::openai::{ChatMessage, FinishReason, Role};
use std::path::Path;
use std::sync::Arc;

async fn load(spec: &ModelSpec, slots: u32) -> Arc<dyn ModelSession> {
    GgmlEngine::new(GgmlConfig { slots, ..Default::default() }).load(spec).await.unwrap()
}

fn hybrid(dir: &Path) -> ModelSpec {
    let path = dir.join("hybrid.gguf");
    write_hybrid(&path, 7);
    spec(ModelFormat::Gguf, path)
}

/// A system message that is long enough to be worth keeping.
fn rules() -> String {
    "Answer in one short sentence, and never use a word twice. ".repeat(6)
}

/// A chat whose messages take turns after the system message.
fn chat(turns: &[&str], max_tokens: u32) -> GenerateRequest {
    let roles = [Role::User, Role::Assistant].into_iter().cycle();
    let mut messages = vec![ChatMessage::new(Role::System, rules())];
    messages.extend(roles.zip(turns).map(|(role, text)| ChatMessage::new(role, *text)));
    let mut request = GenerateRequest::new(Prompt::Chat(ChatPrompt { messages, ..Default::default() }));
    request.sampling.temperature = Some(0.0);
    request.max_tokens = Some(max_tokens);
    request
}

/// The tokens of the system message and of what follows it, up to the end of a turn.
fn until(turns: &[&str]) -> u64 {
    // Each character is a token, and so is each of the marks.
    let turn = |role: &str, text: &str| 1 + role.len() + 1 + text.trim().len() + 1;
    let roles = ["user", "assistant"].into_iter().cycle();
    let rest: usize = roles.zip(turns).map(|(role, text)| 1 + turn(role, text)).sum();
    (turn("system", &rules()) + rest) as u64
}

#[tokio::test]
async fn a_fixed_state_goes_back_to_where_prompts_part() {
    let dir = tempfile::tempdir().unwrap();
    let spec = hybrid(dir.path());
    let question = "What is the capital of France, and how many people live there? ".repeat(3);
    let other = "How far is the moon?";
    let session = load(&spec, 2).await;
    let expect = async |turns: &[&str]| run(&*load(&spec, 1).await, chat(turns, 30)).await.unwrap();

    let first = run(&*session, chat(&[&question], 30)).await.unwrap();
    assert_eq!((first.cached, &first), (0, &Answer { outcome: first.outcome.clone(), ..expect(&[&question]).await }));
    // The same prompt again only needs its last token. Here, the place after the question is so
    // close to the end that it has to do.
    let again = run(&*session, chat(&[&question], 30)).await.unwrap();
    assert_eq!((&again.text, again.cached), (&first.text, until(&[&question])));

    // The next turn has an answer that is not the one which the model gave.
    let turns = [question.as_str(), "Paris.", other];
    let next = run(&*session, chat(&turns, 30)).await.unwrap();
    assert_eq!((&next.text, next.cached), (&expect(&turns).await.text, until(&[&question])));

    // Another question after the same rules.
    for question in [other, "Why is the sky blue?", "Who are you?"] {
        let branch = run(&*session, chat(&[question], 30)).await.unwrap();
        assert_eq!((&branch.text, branch.cached), (&expect(&[question]).await.text, until(&[])), "{question}");
    }
}

#[tokio::test]
async fn slots_with_a_fixed_state_do_not_change_each_other() {
    let dir = tempfile::tempdir().unwrap();
    let spec = hybrid(dir.path());
    let questions: Vec<String> =
        (0..7).map(|i| format!("{i}{}", "And what about this one? ".repeat(1 + i * 5 % 9))).collect();
    let mut expected = Vec::new();
    for question in &questions {
        expected.push(run(&*load(&spec, 1).await, chat(&[question], 25)).await.unwrap().text);
    }
    let session = load(&spec, 3).await;
    for round in 0..3 {
        let all = questions.iter().map(|question| run(&*session, chat(&[question], 25)));
        let answers: Vec<_> = join_all(all).await.into_iter().map(Result::unwrap).collect();
        let found: Vec<_> = answers.iter().map(|answer| answer.text.clone()).collect();
        assert_eq!(found, expected, "{round}");
        let cold = answers.iter().filter(|answer| answer.cached == 0).count();
        assert_eq!(cold, if round == 0 { 3 } else { 0 }, "{round}");
    }
}

#[tokio::test]
async fn a_cancelled_prompt_leaves_a_slot_that_can_be_used() {
    let dir = tempfile::tempdir().unwrap();
    let spec = hybrid(dir.path());
    let session = load(&spec, 1).await;
    let long = "This goes on and on. ".repeat(60);
    for _ in 0..3 {
        drop(session.generate(chat(&[&long], 30), Default::default()).await.unwrap());
        let found = run(&*session, chat(&["Who are you?"], 30)).await.unwrap();
        let expected = run(&*load(&spec, 1).await, chat(&["Who are you?"], 30)).await.unwrap();
        assert_eq!(found.text, expected.text);
    }
    assert_eq!(run(&*session, chat(&[&long], 5)).await.unwrap().outcome.reason, FinishReason::Length);
}
