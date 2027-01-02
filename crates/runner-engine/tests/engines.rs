//! Runs a small random model on both native engines. Real weights, real computation, and
//! no download.

mod common;

use common::*;
use futures_util::StreamExt;
use runner_cache::{CacheConfig, PrefixCache};
use runner_engine::*;
use runner_protocol::manage::ModelFormat;
use runner_protocol::openai::FinishReason;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const PROMPT: &str = "The quick brown fox jumps over the lazy dog, and then it does so once more.";

fn cache(dir: &Path) -> Arc<PrefixCache> {
    let config = CacheConfig { dir: dir.join("kv"), ram_budget_bytes: 64 << 20, ssd_budget_bytes: 256 << 20 };
    Arc::new(PrefixCache::open(config).unwrap())
}

fn ggml(slots: u32, cache: Option<Arc<PrefixCache>>) -> Box<dyn InferenceEngine> {
    Box::new(GgmlEngine::new(GgmlConfig { slots, cache, ..Default::default() }))
}

fn mlx(slots: u32, cache: Option<Arc<PrefixCache>>) -> Box<dyn InferenceEngine> {
    Box::new(MlxEngine::new(MlxConfig { slots, cache, ..Default::default() }))
}

/// Builds an engine with this many slots.
type Build = fn(u32, Option<Arc<PrefixCache>>) -> Box<dyn InferenceEngine>;

/// The engines that work on this computer, each with a model.
fn engines(dir: &Path) -> Vec<(&'static str, Build, ModelSpec)> {
    write_gguf(&dir.join("tiny.gguf"), 7);
    let mut out: Vec<(&'static str, Build, ModelSpec)> =
        vec![("ggml", ggml, spec(ModelFormat::Gguf, dir.join("tiny.gguf")))];
    if mlx(1, None).status().available {
        let folder = dir.join("tiny-mlx");
        std::fs::create_dir_all(&folder).unwrap();
        write_mlx(&folder, 7);
        out.push(("mlx", mlx, spec(ModelFormat::Mlx, folder)));
    }
    out
}

#[tokio::test]
async fn both_engines_compute_the_same_answer() {
    let dir = tempfile::tempdir().unwrap();
    let mut answers = Vec::new();
    for (name, build, spec) in engines(dir.path()) {
        let session = build(1, None).load(&spec).await.unwrap();
        assert!(session.info().memory_bytes > 0 && session.info().context_length as usize == CONTEXT, "{name}");
        let answer = run(&*session, continue_text(PROMPT, 60)).await.unwrap();
        assert_eq!((answer.text.len(), answer.outcome.reason), (60, FinishReason::Length), "{name}: {answer:?}");
        assert_eq!(answer.outcome.usage.prompt_tokens, PROMPT.len() as u64);
        assert_eq!(answer.outcome.usage.completion_tokens, 60);
        answers.push(answer.text);
        session.unload().await;
        assert_eq!(run(&*session, continue_text("x", 1)).await, Err(EngineError::Unloaded));
    }
    assert!(answers.iter().all(|answer| *answer == answers[0]), "{answers:#?}");
}

#[tokio::test]
async fn requests_at_the_same_time_do_not_change_each_other() {
    let dir = tempfile::tempdir().unwrap();
    for (name, build, spec) in engines(dir.path()) {
        let prompts: Vec<String> = (0..7).map(|i| format!("{i}{}", PROMPT.repeat(1 + i * 3 % 5))).collect();
        let alone = build(1, None).load(&spec).await.unwrap();
        let mut expected = Vec::new();
        for (i, prompt) in prompts.iter().enumerate() {
            expected.push(run(&*alone, continue_text(prompt, 20 + i as u32)).await.unwrap().text);
        }
        let shared = build(3, None).load(&spec).await.unwrap();
        let all = prompts.iter().enumerate().map(|(i, prompt)| run(&*shared, continue_text(prompt, 20 + i as u32)));
        let found = futures_util::future::join_all(all).await;
        for (found, expected) in found.into_iter().zip(expected) {
            assert_eq!(found.unwrap().text, expected, "{name}");
        }
    }
}

#[tokio::test]
async fn a_conversation_continues_from_its_state() {
    let dir = tempfile::tempdir().unwrap();
    for (name, build, spec) in engines(dir.path()) {
        let store = cache(&dir.path().join(name));
        let fresh = build(1, None).load(&spec).await.unwrap();
        let session = build(2, Some(store.clone())).load(&spec).await.unwrap();
        let first = run(&*session, continue_text(PROMPT, 30)).await.unwrap();
        assert_eq!(first.cached, 0, "{name}");

        // The next turn: the same text, the answer, and something new.
        let next = format!("{PROMPT}{} And now?", first.text);
        let expected = run(&*fresh, continue_text(&next, 30)).await.unwrap().text;
        let second = run(&*session, continue_text(&next, 30)).await.unwrap();
        assert_eq!(second.text, expected, "{name}");
        // The last token of the answer may not be part of the state.
        assert!(second.cached as usize >= PROMPT.len() + 29, "{name}: {}", second.cached);

        // Another conversation that begins the same way. It copies the start and leaves the
        // first one alone.
        let other = format!("{PROMPT} But this is different.");
        let expected = run(&*fresh, continue_text(&other, 30)).await.unwrap().text;
        let found = run(&*session, continue_text(&other, 30)).await.unwrap();
        assert_eq!((found.text, found.cached as usize), (expected, PROMPT.len()), "{name}");
        let again = run(&*session, continue_text(&next, 30)).await.unwrap();
        assert_eq!((again.text, again.cached as usize), (second.text.clone(), next.len() - 1), "{name}");

        // The same question after the model was unloaded, from the RAM tier.
        session.unload().await;
        let session = build(2, Some(store.clone())).load(&spec).await.unwrap();
        let restored = run(&*session, continue_text(&next, 30)).await.unwrap();
        assert_eq!((restored.text, restored.cached as usize), (second.text.clone(), next.len() - 1), "{name}");
        session.unload().await;

        // And after the runner was restarted, from the SSD.
        store.flush();
        drop(store);
        let store = cache(&dir.path().join(name));
        assert!(store.stats().ssd_used_bytes > 0, "{name}");
        let session = build(1, Some(store.clone())).load(&spec).await.unwrap();
        let restored = run(&*session, continue_text(&next, 30)).await.unwrap();
        assert_eq!((restored.text, restored.cached as usize), (second.text, next.len() - 1), "{name}");
        assert_eq!(store.stats().hits, 1, "{name}");

        // Other weights with the same name must never get this state.
        let changed = ModelSpec { fingerprint: "2".into(), ..spec.clone() };
        let session = build(1, Some(store)).load(&changed).await.unwrap();
        assert_eq!(run(&*session, continue_text(&next, 3)).await.unwrap().cached, 0, "{name}");
    }
}

#[tokio::test]
async fn nothing_from_before_the_cache_was_emptied_is_used_or_saved() {
    let dir = tempfile::tempdir().unwrap();
    for (name, build, spec) in engines(dir.path()) {
        let store = cache(&dir.path().join(name));
        let session = build(2, Some(store.clone())).load(&spec).await.unwrap();
        let first = run(&*session, continue_text(PROMPT, 30)).await.unwrap();
        store.clear();
        let again = run(&*session, continue_text(PROMPT, 30)).await.unwrap();
        assert_eq!((again.text, again.cached), (first.text, 0), "{name}");

        // One request has ended, and another one is being answered.
        let mut running = session.generate(continue_text(PROMPT, 300), CancellationToken::new()).await.unwrap();
        while !matches!(running.next().await, Some(Ok(EngineEvent::Content(_)))) {}
        store.clear();
        let beside = run(&*session, continue_text(&format!("{PROMPT} And now?"), 3)).await.unwrap();
        assert_eq!(beside.cached, 0, "{name}");
        while running.next().await.is_some() {}

        // The last request began before, and ends after.
        let mut running = session.generate(continue_text(PROMPT, 300), CancellationToken::new()).await.unwrap();
        while !matches!(running.next().await, Some(Ok(EngineEvent::Content(_)))) {}
        store.clear();
        while running.next().await.is_some() {}
        session.unload().await;
        assert_eq!(store.stats().entry_count, 0, "{name}");

        // What comes later is saved as always.
        let session = build(2, Some(store.clone())).load(&spec).await.unwrap();
        run(&*session, continue_text(PROMPT, 30)).await.unwrap();
        session.unload().await;
        assert_eq!(store.stats().entry_count, 1, "{name}");
    }
}

#[tokio::test]
async fn a_branch_takes_an_idle_slot_and_never_the_sequence_it_comes_from() {
    let dir = tempfile::tempdir().unwrap();
    for (name, build, spec) in engines(dir.path()) {
        let session = build(2, None).load(&spec).await.unwrap();
        let long = format!("{PROMPT} {PROMPT} {PROMPT}");
        let ask = |text: String| run(&*session, continue_text(&text, 8));
        // Both slots hold something: the long prompt, and then an unrelated one.
        let first = ask(long.clone()).await.unwrap();
        ask("1234567890 is a number that has nothing to do with it.".into()).await.unwrap();
        let branch = ask(format!("{PROMPT} {PROMPT} And something else.")).await.unwrap();
        assert_eq!(branch.cached as usize, 2 * PROMPT.len() + 2, "{name}");
        let again = ask(long.clone()).await.unwrap();
        assert_eq!((again.text, again.cached as usize), (first.text.clone(), long.len() - 1), "{name}");
        session.unload().await;

        // With a single slot the branch has to cut the sequence, but it keeps the start.
        let session = build(1, None).load(&spec).await.unwrap();
        run(&*session, continue_text(&long, 8)).await.unwrap();
        let branch = run(&*session, continue_text(&format!("{PROMPT} And something else."), 8)).await.unwrap();
        assert_eq!(branch.cached as usize, PROMPT.len() + 1, "{name}");
    }
}

#[tokio::test]
async fn answers_in_scattered_slots_leave_the_conversations_between_them_alone() {
    let dir = tempfile::tempdir().unwrap();
    write_gguf(&dir.path().join("tiny.gguf"), 7);
    let spec = spec(ModelFormat::Gguf, dir.path().join("tiny.gguf"));
    let session = ggml(8, None).load(&spec).await.unwrap();
    // One conversation in each slot, except for the last two, which stay empty. Each is also held
    // in a session of its own, without neighbours. Only a session that has computed the same steps
    // can be compared to the letter: in other portions, rounding may tip a close choice between
    // two tokens on some processors.
    let mut talks = Vec::new();
    for n in 0..6 {
        let text = format!("{n}{n}{n} {}", PROMPT.repeat(1 + n % 3));
        let own = ggml(1, None).load(&spec).await.unwrap();
        let first = run(&*session, continue_text(&text, 12)).await.unwrap();
        assert_eq!(run(&*own, continue_text(&text, 12)).await.unwrap().text, first.text, "{n}");
        talks.push((own, format!("{text}{} And now?", first.text)));
    }
    // Nothing but the end of the last turn has to be computed again.
    let kept = |talk: &str| talk.len() - " And now?".len() - 1;
    for round in 0..3 {
        // These go on at the same time, and the slots between them are idle.
        let together = [0, 2, 5];
        let all = together.iter().map(|n| run(&*session, continue_text(&talks[*n].1, 40)));
        for (n, found) in together.iter().zip(futures_util::future::join_all(all).await) {
            let (found, talk) = (found.unwrap(), &mut talks[*n].1);
            assert!(found.cached as usize >= kept(talk), "{n} in round {round}");
            talk.push_str(&format!("{} And now?", found.text));
        }
        for n in [1, 3, 4] {
            let (own, talk) = &mut talks[n];
            let found = run(&*session, continue_text(talk, 40)).await.unwrap();
            let expected = run(&**own, continue_text(talk, 40)).await.unwrap();
            assert_eq!((&found.text, found.cached), (&expected.text, expected.cached), "{n} in round {round}");
            assert!(found.cached as usize >= kept(talk), "{n} in round {round}");
            talk.push_str(&format!("{} And now?", found.text));
        }
    }
}

/// A GGUF file with a real model, for measurements.
const MEASURED: &str = "PENGBY_RUNNER_TEST_GGUF";

/// Tokens per second of all these conversations together, each in the slot with its number.
async fn speed_of(session: &dyn ModelSession, talks: &[String], together: &[usize]) -> f64 {
    const LENGTH: u32 = 64;
    let all = together.iter().map(|n| {
        let request = GenerateRequest { ignore_end: true, ..continue_text(&talks[*n], LENGTH) };
        run(session, request)
    });
    let answers = futures_util::future::join_all(all).await;
    answers.into_iter().map(|answer| answer.unwrap().outcome.timings.decode_tps).sum()
}

#[tokio::test]
#[ignore = "measures a real model, whose path is in PENGBY_RUNNER_TEST_GGUF"]
async fn scattered_slots_are_as_fast_as_neighbors() {
    let Some(path) = std::env::var_os(MEASURED) else { return };
    let spec = ModelSpec { architecture: String::new(), ..spec(ModelFormat::Gguf, path.into()) };
    let config = GgmlConfig { slots: 8, context_length: Some(4096), ..Default::default() };
    let session = GgmlEngine::new(config).load(&spec).await.unwrap();
    let words = "The old harbor was quiet in winter, and only a few boats left before noon. ";
    let talks: Vec<String> = (0..8).map(|n| format!("Story {n}. {}", words.repeat(24))).collect();
    for talk in &talks {
        run(&*session, continue_text(talk, 1)).await.unwrap();
    }
    let median = |mut speeds: Vec<f64>| {
        speeds.sort_by(f64::total_cmp);
        speeds[speeds.len() / 2]
    };
    // In turns, so that other work on this computer affects both.
    let (mut near, mut far) = (Vec::new(), Vec::new());
    for _ in 0..3 {
        near.push(speed_of(&*session, &talks, &[0, 1, 2, 3]).await);
        for together in [[0, 5, 6, 7], [0, 2, 4, 6], [0, 1, 6, 7]] {
            far.push(speed_of(&*session, &talks, &together).await);
        }
    }
    println!("neighbors {near:.0?}\nscattered {far:.0?}");
    let (near, far) = (median(near), median(far));
    println!("neighbors {near:.1} tok/s, scattered {far:.1} tok/s");
    assert!(far > near * 0.8, "gaps between slots cost too much: {far:.1} instead of {near:.1} tok/s");
}

#[tokio::test]
async fn cancelled_requests_stop_and_free_their_slot() {
    let dir = tempfile::tempdir().unwrap();
    for (name, build, spec) in engines(dir.path()) {
        let session = build(1, None).load(&spec).await.unwrap();
        let expected = run(&*session, continue_text("abc", 10)).await.unwrap().text;

        let mut dropped = session.generate(continue_text(PROMPT, 1900), CancellationToken::new()).await.unwrap();
        assert!(matches!(dropped.next().await, Some(Ok(EngineEvent::Started { .. }))));
        drop(dropped);

        let cancel = CancellationToken::new();
        let mut stopped = session.generate(continue_text(PROMPT, 1900), cancel.clone()).await.unwrap();
        while !matches!(stopped.next().await, Some(Ok(EngineEvent::Content(_)))) {}
        cancel.cancel();
        let last = stopped.collect::<Vec<_>>().await.pop();
        assert_eq!(last, Some(Err(EngineError::Cancelled)), "{name}");

        // Cancelled before it began.
        let waiting = session.generate(continue_text(PROMPT, 5), cancel).await.unwrap();
        assert_eq!(collect(waiting).await, Err(EngineError::Cancelled), "{name}");
        assert_eq!(run(&*session, continue_text("abc", 10)).await.unwrap().text, expected, "{name}");

        // Unloading ends what still runs.
        let running = session.generate(continue_text(PROMPT, 1900), CancellationToken::new()).await.unwrap();
        session.unload().await;
        assert_eq!(collect(running).await, Err(EngineError::Unloaded), "{name}");
    }
}

#[tokio::test]
async fn limits_and_stop_sequences_end_an_answer() {
    let dir = tempfile::tempdir().unwrap();
    for (name, build, spec) in engines(dir.path()) {
        let session = build(1, None).load(&spec).await.unwrap();
        let whole = run(&*session, continue_text(PROMPT, 40)).await.unwrap().text;
        let stop = whole[20..24].to_owned();
        let request = GenerateRequest { stop: vec![stop.clone()], ..continue_text(PROMPT, 40) };
        let stopped = run(&*session, request).await.unwrap();
        assert_eq!(stopped.text, whole[..whole.find(&stop).unwrap()], "{name}");
        assert_eq!(stopped.outcome.reason, FinishReason::Stop);
        assert_eq!(stopped.outcome.stop_sequence, Some(stop));

        // The context ends the answer if nothing else does.
        let long = "z".repeat(CONTEXT - 10);
        let request = GenerateRequest { max_tokens: None, ..continue_text(&long, 0) };
        let full = run(&*session, request).await.unwrap();
        assert_eq!(full.outcome.reason, FinishReason::Length, "{name}");
        assert!((10..=11).contains(&full.outcome.usage.completion_tokens), "{name}: {:?}", full.outcome.usage);
        let error = run(&*session, continue_text(&"z".repeat(CONTEXT), 1)).await;
        assert_eq!(error, Err(EngineError::ContextOverflow { prompt: CONTEXT, limit: CONTEXT }), "{name}");
        assert!(matches!(run(&*session, continue_text("", 1)).await, Err(EngineError::InvalidRequest(_))), "{name}");
        let tokens = GenerateRequest::new(Prompt::Tokens(vec![1, 99_999]));
        assert!(run(&*session, tokens).await.is_err(), "{name}");
        assert!(matches!(
            session.embed(EmbedRequest { inputs: vec![EmbedInput::Text("a".into())], dimensions: None }).await,
            Err(EngineError::InvalidRequest(_))
        ));
    }
}

#[tokio::test]
async fn a_seed_makes_random_answers_repeatable() {
    let dir = tempfile::tempdir().unwrap();
    for (name, build, spec) in engines(dir.path()) {
        let session = build(1, None).load(&spec).await.unwrap();
        let ask = |seed| {
            let mut request = continue_text(PROMPT, 30);
            request.sampling.temperature = Some(1.0);
            request.sampling.seed = Some(seed);
            run(&*session, request)
        };
        let first = ask(1).await.unwrap().text;
        assert_eq!(ask(1).await.unwrap().text, first, "{name}");
        assert_ne!(ask(2).await.unwrap().text, first, "{name}");
    }
}

#[tokio::test]
async fn json_output_follows_the_schema_or_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    for (name, build, spec) in engines(dir.path()) {
        let session = build(2, None).load(&spec).await.unwrap();
        let schema = json!({"type": "object", "additionalProperties": false, "required": ["yes", "size"],
            "properties": {"yes": {"type": "boolean"}, "size": {"enum": ["small", "large"]}}});
        let request = GenerateRequest { format: Some(OutputFormat::Schema(schema)), ..continue_text(PROMPT, 200) };
        if name == "mlx" {
            assert!(matches!(run(&*session, request).await, Err(EngineError::InvalidRequest(_))));
            continue;
        }
        // The model has no idea of JSON, so only the engine can be the reason for this.
        for seed in 0..5 {
            let mut request = request.clone();
            request.sampling.temperature = Some(1.0);
            request.sampling.seed = Some(seed);
            let answer = run(&*session, request).await.unwrap();
            let value: Value = serde_json::from_str(&answer.text).expect(&answer.text);
            assert!(value["yes"].is_boolean() && ["small", "large"].contains(&value["size"].as_str().unwrap()));
            assert_eq!(answer.outcome.reason, FinishReason::Stop);
        }
        let broken = OutputFormat::Schema(json!({"$ref": "#/missing"}));
        let request = GenerateRequest { format: Some(broken), ..continue_text(PROMPT, 5) };
        assert!(matches!(run(&*session, request).await, Err(EngineError::InvalidRequest(_))));
    }
}

#[tokio::test]
async fn a_required_call_is_correct_whatever_the_model_knows() {
    let dir = tempfile::tempdir().unwrap();
    write_gguf(&dir.path().join("tiny.gguf"), 7);
    let spec = common::spec(ModelFormat::Gguf, dir.path().join("tiny.gguf"));
    let session = ggml(2, None).load(&spec).await.unwrap();
    let tool = |name: &str, properties: Value| {
        let required: Vec<_> = properties.as_object().unwrap().keys().cloned().collect();
        let parameters =
            json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false});
        json!({"type": "function", "function": {"name": name, "parameters": parameters}})
    };
    let weather = tool("get_weather", json!({"city": {"enum": ["Rome", "Oslo"]}, "days": {"type": "integer"}}));
    let ask = |tools: Value, seed: u64, parallel: bool| {
        let body = json!({
            "model": "m", "messages": [{"role": "user", "content": "How is the weather?"}], "tools": tools,
            "tool_choice": "required", "parallel_tool_calls": parallel, "temperature": 1, "seed": seed, "max_tokens": 400
        });
        run(&*session, GenerateRequest::from_chat(&serde_json::from_value(body).unwrap()).unwrap())
    };
    let check = |call: &runner_engine::output::ToolInvocation| match call.name.as_str() {
        "get_weather" => {
            assert!(["Rome", "Oslo"].contains(&call.arguments["city"].as_str().unwrap()), "{call:?}");
            assert!(call.arguments["days"].is_i64() && call.arguments.len() == 2, "{call:?}");
        }
        "get_time" => assert!(call.arguments.is_empty(), "{call:?}"),
        other => panic!("there is no {other}"),
    };
    let both = json!([weather, tool("get_time", json!({}))]);
    let mut names = std::collections::BTreeSet::new();
    for seed in 0..8 {
        let answer = ask(both.clone(), seed, false).await.unwrap();
        assert_eq!((answer.calls.len(), answer.text.as_str()), (1, ""), "{answer:?}");
        assert_eq!(answer.outcome.reason, FinishReason::ToolCalls);
        check(&answer.calls[0]);
        names.insert(answer.calls[0].name.clone());
    }
    assert_eq!(names.len(), 2, "the model may choose");
    let answer = ask(json!([weather]), 1, true).await.unwrap();
    assert!(!answer.calls.is_empty() && answer.text.is_empty(), "{answer:?}");
    answer.calls.iter().for_each(check);
    // A schema that nobody can follow is no reason to refuse the request.
    let strange = json!([{"type": "function", "function": {"name": "f", "parameters": {"$ref": "#/missing"}}}]);
    assert_eq!(ask(strange, 1, false).await.unwrap().text, "");
}

#[tokio::test]
async fn ggml_settings_do_not_change_the_answer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    write_gguf(&path, 7);
    let spec = spec(ModelFormat::Gguf, path);
    let base = GgmlConfig { slots: 1, context_length: Some(512), ..Default::default() };
    let configs = [
        base.clone(),
        GgmlConfig { gpu_layers: Some(0), ..base.clone() },
        GgmlConfig { gpu_layers: Some(1), threads: Some(2), ..base.clone() },
        GgmlConfig { flash_attention: Some(false), ..base.clone() },
        GgmlConfig { flash_attention: Some(true), ..base.clone() },
    ];
    let mut answers = Vec::new();
    for config in configs {
        let session = GgmlEngine::new(config).load(&spec).await.unwrap();
        assert_eq!(session.info().context_length, 512);
        answers.push(run(&*session, continue_text(PROMPT, 40)).await.unwrap().text);
    }
    assert!(answers.iter().all(|answer| *answer == answers[0]), "{answers:#?}");

    // Less precise state may lead to another answer, but it has to work.
    for kv_precision in [ggml::KvPrecision::Q8, ggml::KvPrecision::Q4] {
        let config = GgmlConfig { kv_precision: Some(kv_precision), cache: Some(cache(dir.path())), ..base.clone() };
        let session = GgmlEngine::new(config).load(&spec).await.unwrap();
        assert_eq!(run(&*session, continue_text(PROMPT, 40)).await.unwrap().text.len(), 40);
        let config = GgmlConfig { kv_precision: Some(kv_precision), flash_attention: Some(false), ..base.clone() };
        assert!(matches!(GgmlEngine::new(config).load(&spec).await, Err(EngineError::Load { .. })));
    }
    let config = GgmlConfig { tensor_split: vec![1.0; 9], ..base };
    assert!(matches!(GgmlEngine::new(config).load(&spec).await, Err(EngineError::Load { .. })));
}

/// Set for a second process of this test program, which then shares its devices there.
const SHARE: &str = "PENGBY_RUNNER_TEST_SHARE";

#[test]
#[ignore = "started by the test below, in a process of its own"]
fn share_devices_until_killed() {
    if let Ok(endpoint) = std::env::var(SHARE) {
        panic!("{}", ggml::share_devices(&endpoint).unwrap_err());
    }
}

/// Shares the devices of this computer from another process.
struct Sharing {
    process: std::process::Child,
    endpoint: String,
}

impl Sharing {
    fn start() -> Self {
        let endpoint = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let process = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "share_devices_until_killed"])
            .env(SHARE, &endpoint)
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        Self { process, endpoint }
    }

    /// Loads a model once the other process is ready. It compiles its GPU programs first, which
    /// takes a while on a busy computer.
    async fn load(&self, engine: &dyn InferenceEngine, spec: &ModelSpec) -> Arc<dyn ModelSession> {
        for _ in 0..240 {
            match engine.load(spec).await {
                Err(EngineError::Unavailable { .. }) => tokio::time::sleep(Duration::from_millis(500)).await,
                loaded => return loaded.unwrap(),
            }
        }
        panic!("{} never answered", self.endpoint);
    }

    fn stop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

impl Drop for Sharing {
    fn drop(&mut self) {
        self.stop();
    }
}

async fn tiny_answer(dir: &Path) -> (ModelSpec, String) {
    let path = dir.join("tiny.gguf");
    write_gguf(&path, 7);
    let spec = spec(ModelFormat::Gguf, path);
    let local = ggml(1, None).load(&spec).await.unwrap();
    let expected = run(&*local, continue_text(PROMPT, 40)).await.unwrap().text;
    local.unload().await;
    (spec, expected)
}

#[tokio::test]
async fn a_model_can_span_a_remote_worker() {
    let dir = tempfile::tempdir().unwrap();
    let (spec, expected) = tiny_answer(dir.path()).await;
    let sharing = Sharing::start();
    let config = GgmlConfig { slots: 1, rpc_servers: vec![sharing.endpoint.clone()], ..Default::default() };
    // Twice, because a worker serves one model after the other.
    for _ in 0..2 {
        let session = sharing.load(&GgmlEngine::new(config.clone()), &spec).await;
        assert_eq!(run(&*session, continue_text(PROMPT, 40)).await.unwrap().text, expected);
        session.unload().await;
    }
}

/// The last argument of a second process of this test program, which then runs a model for the
/// first one. The test harness takes it for the name of one more test, and finds none.
const ISOLATED: &str = "run-a-model-for-another-process";

#[tokio::test]
#[ignore = "started by the tests below, in a process of its own"]
async fn isolated_model() {
    if std::env::args().any(|arg| arg == ISOLATED) {
        isolated::serve(tokio::io::stdin(), tokio::io::stdout()).await;
    }
}

fn isolated_engine(config: GgmlConfig, explain: Option<isolated::Explain>) -> IsolatedEngine {
    let args = ["--ignored", "--exact", "isolated_model", ISOLATED].map(str::to_owned);
    IsolatedEngine { config, program: std::env::current_exe().unwrap(), args: args.into(), explain }
}

#[tokio::test]
async fn a_model_in_its_own_process_behaves_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let (spec, expected) = tiny_answer(dir.path()).await;
    let engine = isolated_engine(GgmlConfig { slots: 2, ..Default::default() }, None);
    let session = engine.load(&spec).await.unwrap();
    assert_eq!((session.info().slots, session.info().context_length as usize), (2, CONTEXT));
    let all = (0..3).map(|_| run(&*session, continue_text(PROMPT, 40)));
    assert!(futures_util::future::join_all(all).await.into_iter().all(|answer| answer.unwrap().text == expected));
    assert!(matches!(run(&*session, continue_text("", 1)).await, Err(EngineError::InvalidRequest(_))));

    let cancel = CancellationToken::new();
    let mut events = session.generate(continue_text(PROMPT, 1900), cancel.clone()).await.unwrap();
    while !matches!(events.next().await, Some(Ok(EngineEvent::Content(_)))) {}
    cancel.cancel();
    assert_eq!(collect(events).await, Err(EngineError::Cancelled));
    let running = session.generate(continue_text(PROMPT, 1900), CancellationToken::new()).await.unwrap();
    session.unload().await;
    assert_eq!(collect(running).await, Err(EngineError::Unloaded));
    assert_eq!(run(&*session, continue_text("x", 1)).await, Err(EngineError::Unloaded));
    let broken = ModelSpec { path: "/none.gguf".into(), ..spec };
    assert!(matches!(engine.load(&broken).await, Err(EngineError::Load { .. })));
}

/// Set for a second process of this test program, which then ends with a model in its memory.
const LEAVE: &str = "PENGBY_RUNNER_TEST_LEAVE";

#[tokio::test]
#[ignore = "started by the test below, in a process of its own"]
async fn leave_models_loaded() {
    if std::env::var_os(LEAVE).is_none() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    write_gguf(&path, 7);
    let engine = ggml(1, None);
    let session = engine.load(&spec(ModelFormat::Gguf, path)).await.unwrap();
    let mut events = session.generate(continue_text(PROMPT, 1900), CancellationToken::new()).await.unwrap();
    while !matches!(events.next().await, Some(Ok(EngineEvent::Content(_)))) {}
    std::mem::forget((session, events));
}

#[test]
fn a_program_can_end_while_a_model_answers() {
    let began = std::time::Instant::now();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "leave_models_loaded"])
        .env(LEAVE, "1")
        .output()
        .unwrap();
    assert!(output.status.success(), "{}: {}", output.status, String::from_utf8_lossy(&output.stderr));
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    assert!(began.elapsed() < Duration::from_secs(60));
}

#[tokio::test]
async fn a_lost_worker_ends_the_request_with_a_reason_and_nothing_else() {
    let dir = tempfile::tempdir().unwrap();
    let (spec, expected) = tiny_answer(dir.path()).await;
    for split_mode in [SplitMode::Layers, SplitMode::Tensors] {
        let mut sharing = Sharing::start();
        let config =
            GgmlConfig { slots: 1, split_mode, rpc_servers: vec![sharing.endpoint.clone()], ..Default::default() };
        let lost = || Some(EngineError::PeerLost { peer: "studio".into(), reason: "its connection broke".into() });
        let engine = isolated_engine(config, Some(Arc::new(lost)));
        let session = sharing.load(&engine, &spec).await;
        assert_eq!(run(&*session, continue_text(PROMPT, 40)).await.unwrap().text, expected, "{split_mode:?}");
        let mut events = session.generate(continue_text(PROMPT, 1900), CancellationToken::new()).await.unwrap();
        while !matches!(events.next().await, Some(Ok(EngineEvent::Content(_)))) {}
        sharing.stop();
        let error = tokio::time::timeout(Duration::from_secs(20), collect(events)).await.unwrap().unwrap_err();
        assert_eq!(error, lost().unwrap(), "{split_mode:?}");
        assert!(!session.is_usable());
    }
}

#[tokio::test]
async fn files_that_are_no_model_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("broken.gguf");
    std::fs::write(&path, b"GGUF but not really").unwrap();
    let broken = ggml(1, None).load(&spec(ModelFormat::Gguf, path)).await;
    assert!(matches!(broken, Err(EngineError::Load { .. })));
    let missing = ggml(1, None).load(&spec(ModelFormat::Gguf, dir.path().join("none.gguf"))).await;
    assert!(matches!(missing, Err(EngineError::Load { .. })));
    let wrong = ggml(1, None).load(&spec(ModelFormat::Mlx, dir.path().into())).await;
    assert!(matches!(wrong, Err(EngineError::UnsupportedModel { .. })));
}
