//! The part of a running request that is the same for every engine: it parses output,
//! sends events, watches limits and measures time.

use crate::output::{OutputParser, Piece};
use crate::{EngineError, EngineEvent, EventStream, Outcome, Result};
use futures_util::StreamExt;
use runner_protocol::openai::{FinishReason, Timings, Usage};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_util::sync::{CancellationToken, DropGuard};

pub(crate) struct Turn {
    events: mpsc::UnboundedSender<Result<EngineEvent>>,
    cancel: CancellationToken,
    parser: Option<OutputParser>,
    max_tokens: usize,
    submitted: Instant,
    /// When work on the prompt began, and when it was done.
    prompt_time: Option<(Instant, Instant)>,
    prompt_tokens: u64,
    cached_tokens: u64,
    generated: usize,
    called_tools: bool,
    /// A call has begun and is not complete.
    open_call: bool,
    /// The stop sequence that a backend has found itself.
    stopped_by: Option<String>,
    progress: bool,
}

/// Why a request ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum End {
    /// The model said so, a stop sequence came up, or the only call that was allowed is made.
    Stop,
    Length,
}

impl Turn {
    /// Creates a request and the stream its caller reads. Dropping the stream cancels it.
    pub fn new(cancel: CancellationToken) -> (Self, EventStream) {
        let (events, receiver) = mpsc::unbounded_channel();
        let turn = Self {
            events,
            cancel: cancel.clone(),
            parser: None,
            max_tokens: usize::MAX,
            submitted: Instant::now(),
            prompt_time: None,
            prompt_tokens: 0,
            cached_tokens: 0,
            generated: 0,
            called_tools: false,
            open_call: false,
            stopped_by: None,
            progress: false,
        };
        (turn, stream(receiver, cancel.drop_guard()))
    }

    /// Reports the timings so far ahead of each part of the answer.
    pub fn report_progress(&mut self, wanted: bool) {
        self.progress = wanted;
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled() || self.events.is_closed()
    }

    /// Call when a backend gets the request, if its answer is what tells about the prompt.
    pub fn start_clock(&mut self) {
        let now = Instant::now();
        self.prompt_time = Some((now, now));
    }

    /// Call when work on the prompt begins.
    pub fn begin(&mut self, parser: OutputParser, prompt_tokens: usize, cached_tokens: usize, max_tokens: usize) {
        self.parser = Some(parser);
        self.max_tokens = max_tokens;
        (self.prompt_tokens, self.cached_tokens) = (prompt_tokens as u64, cached_tokens as u64);
        if self.prompt_time.is_none() {
            self.start_clock();
        }
        self.send(EngineEvent::Started { prompt_tokens: self.prompt_tokens, cached_tokens: self.cached_tokens });
    }

    /// Adds one token and the text it completed. Returns the reason if the request is over.
    pub fn token(&mut self, text: &str) -> Option<End> {
        self.count_token();
        self.text(text);
        if self.parser.as_ref().is_some_and(OutputParser::is_complete) {
            Some(End::Stop)
        } else if self.generated >= self.max_tokens {
            Some(End::Length)
        } else {
            None
        }
    }

    /// Counts a token that has no text, such as the one that ends a turn.
    pub fn count_token(&mut self) {
        if self.generated == 0
            && let Some((_, done)) = &mut self.prompt_time
        {
            *done = Instant::now();
        }
        self.generated += 1;
    }

    pub fn text(&mut self, text: &str) {
        let pieces = self.parser.as_mut().map(|parser| parser.push(text)).unwrap_or_default();
        self.pieces(pieces);
    }

    fn pieces(&mut self, pieces: Vec<Piece>) {
        for piece in pieces {
            self.event(match piece {
                Piece::Reasoning(text) => EngineEvent::Reasoning(text),
                Piece::Content(text) => EngineEvent::Content(text),
                Piece::ToolCallStart { index, id, name } => EngineEvent::ToolCallStart { index, id, name },
                Piece::ToolCallDelta { index, arguments } => EngineEvent::ToolCallDelta { index, arguments },
                Piece::ToolCall(call) => EngineEvent::ToolCall(call),
            });
        }
    }

    /// Reports the stop sequence that ended the answer, if the backend looks for them itself.
    pub fn stopped_by(&mut self, sequence: String) {
        self.stopped_by = Some(sequence);
    }

    /// Reports something that the backend has parsed itself.
    pub fn event(&mut self, event: EngineEvent) {
        match &event {
            EngineEvent::ToolCallStart { .. } => self.open_call = true,
            EngineEvent::ToolCall(_) => (self.called_tools, self.open_call) = (true, false),
            _ => {}
        }
        if self.progress {
            self.send(EngineEvent::Progress(self.timings(&self.usage())));
        }
        self.send(event);
    }

    /// Ends the request.
    pub fn finish(self, end: End) {
        let usage = self.usage();
        self.finish_with(end, usage);
    }

    fn usage(&self) -> Usage {
        Usage::new(self.prompt_tokens, self.generated as u64, self.cached_tokens)
    }

    /// Like [`Turn::finish`], with token counts from a backend that does its own counting.
    /// Sends the text that was held back first.
    pub fn finish_with(mut self, end: End, usage: Usage) {
        let pieces = self.parser.as_mut().map(OutputParser::finish).unwrap_or_default();
        self.pieces(pieces);
        let reason = match end {
            // Whoever runs the calls must know that the last one is not complete.
            End::Length if self.open_call => FinishReason::Length,
            _ if self.called_tools => FinishReason::ToolCalls,
            End::Stop => FinishReason::Stop,
            End::Length => FinishReason::Length,
        };
        let outcome = Outcome {
            reason,
            stop_sequence: self
                .parser
                .as_ref()
                .and_then(|p| p.stopped_by())
                .map(str::to_owned)
                .or(self.stopped_by.take()),
            usage,
            timings: self.timings(&usage),
        };
        self.send(EngineEvent::Finished(outcome));
    }

    pub fn fail(self, error: EngineError) {
        let _ = self.events.send(Err(error));
    }

    fn send(&self, event: EngineEvent) {
        // A closed channel means that the caller left. The engine notices by `is_cancelled`.
        let _ = self.events.send(Ok(event));
    }

    fn timings(&self, usage: &Usage) -> Timings {
        let total = self.submitted.elapsed();
        let Some((began, first)) = self.prompt_time else { return Timings::default() };
        let cached = usage.prompt_tokens_details.map_or(0, |d| d.cached_tokens);
        let rate = |tokens: u64, seconds: f64| if seconds > 0.0 { tokens as f64 / seconds } else { 0.0 };
        Timings {
            ttft_ms: (first - self.submitted).as_secs_f64() * 1e3,
            total_ms: total.as_secs_f64() * 1e3,
            prefill_tps: rate(usage.prompt_tokens.saturating_sub(cached), (first - began).as_secs_f64()),
            // The first token comes out of the prompt, so it does not count here.
            decode_tps: rate(usage.completion_tokens.saturating_sub(1), first.elapsed().as_secs_f64()),
            // A backend that does its own counting tells the number only at the end.
            predicted_n: Some(usage.completion_tokens).filter(|count| self.progress && *count > 0),
        }
    }
}

fn stream(events: mpsc::UnboundedReceiver<Result<EngineEvent>>, guard: DropGuard) -> EventStream {
    let state = Some((events, guard));
    futures_util::stream::unfold(state, |state| async move {
        let (mut events, guard) = state?;
        let item = events.recv().await.unwrap_or_else(|| {
            // Every request ends with a result. If none came, the engine's thread died.
            Err(EngineError::Runtime("the engine stopped unexpectedly".into()))
        });
        let last = matches!(item, Err(_) | Ok(EngineEvent::Finished(_)));
        Some((item, (!last).then_some((events, guard))))
    })
    .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ParserOptions;

    fn begin(options: ParserOptions, max_tokens: usize) -> (Turn, EventStream) {
        let (mut turn, stream) = Turn::new(CancellationToken::new());
        turn.begin(OutputParser::new(options), 10, 4, max_tokens);
        (turn, stream)
    }

    #[tokio::test]
    async fn reports_output_usage_and_the_reason() {
        let (mut turn, stream) = begin(ParserOptions { stop: vec!["!".into()], ..Default::default() }, 100);
        assert_eq!(turn.token("<think>a</think>b"), None);
        assert_eq!(turn.token("c!d"), Some(End::Stop));
        turn.finish(End::Stop);
        let events: Vec<_> = stream.map(Result::unwrap).collect().await;
        assert_eq!(events[0], EngineEvent::Started { prompt_tokens: 10, cached_tokens: 4 });
        assert_eq!(
            events[1..4],
            [EngineEvent::Reasoning("a".into()), EngineEvent::Content("b".into()), EngineEvent::Content("c".into())]
        );
        let EngineEvent::Finished(outcome) = &events[4] else { panic!("the last event ends the request") };
        assert_eq!((outcome.reason, outcome.stop_sequence.as_deref()), (FinishReason::Stop, Some("!")));
        assert_eq!(outcome.usage, Usage::new(10, 2, 4));
        assert!(outcome.timings.total_ms >= outcome.timings.ttft_ms);
    }

    #[tokio::test]
    async fn progress_counts_tokens_and_not_the_parts_of_the_answer() {
        let (mut turn, stream) = begin(ParserOptions { stop: vec!["ab!".into()], ..Default::default() }, 100);
        turn.report_progress(true);
        // The first two could still become the stop sequence, so they come with the third.
        for text in ["a", "b", "c", "d"] {
            turn.token(text);
        }
        turn.finish(End::Stop);
        let events: Vec<_> = stream.map(Result::unwrap).collect().await;
        let mut shown = Vec::new();
        for event in &events {
            match event {
                EngineEvent::Progress(timings) => shown.push(timings.predicted_n.unwrap().to_string()),
                EngineEvent::Content(text) => shown.push(text.clone()),
                EngineEvent::Finished(outcome) => assert_eq!(outcome.timings.predicted_n, Some(4)),
                _ => {}
            }
        }
        assert_eq!(shown, ["3", "abc", "4", "d"]);
    }

    #[tokio::test]
    async fn the_token_limit_and_tool_calls_set_the_reason() {
        let (mut turn, stream) = begin(ParserOptions::default(), 2);
        assert_eq!((turn.token("a"), turn.token("b")), (None, Some(End::Length)));
        turn.finish(End::Length);
        assert!(
            matches!(stream.collect::<Vec<_>>().await.pop(), Some(Ok(EngineEvent::Finished(o))) if o.reason == FinishReason::Length)
        );

        let (mut turn, stream) = begin(ParserOptions { tools: vec!["f".into()], ..Default::default() }, 9);
        turn.token("<tool_call>{\"name\": \"f\"}");
        turn.finish(End::Stop);
        assert!(
            matches!(stream.collect::<Vec<_>>().await.pop(), Some(Ok(EngineEvent::Finished(o))) if o.reason == FinishReason::ToolCalls)
        );
    }

    const CALL: &str = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>";

    /// The events after the first one, without the IDs, and the reason.
    async fn events(stream: EventStream) -> (Vec<EngineEvent>, FinishReason) {
        let mut events: Vec<_> = stream.map(Result::unwrap).skip(1).collect().await;
        let Some(EngineEvent::Finished(outcome)) = events.pop() else { panic!("the last event ends the request") };
        for event in &mut events {
            match event {
                EngineEvent::ToolCallStart { id, .. } => id.clear(),
                EngineEvent::ToolCall(call) => call.id.clear(),
                _ => {}
            }
        }
        (events, outcome.reason)
    }

    fn tools(single_call: bool) -> ParserOptions {
        ParserOptions { tools: vec!["f".into()], single_call, ..Default::default() }
    }

    #[tokio::test]
    async fn a_call_that_is_cut_off_is_no_reason_to_run_tools() {
        let second = CALL.split("1\n").next().unwrap();
        for (text, end, calls, expected) in [
            (CALL.to_owned(), End::Stop, 1, FinishReason::ToolCalls),
            // The limit may come right after the last word.
            (CALL.to_owned(), End::Length, 1, FinishReason::ToolCalls),
            (CALL.replace("\n</tool_call>", ""), End::Length, 1, FinishReason::ToolCalls),
            (second.to_owned(), End::Length, 0, FinishReason::Length),
            (second.to_owned(), End::Stop, 0, FinishReason::Stop),
            (format!("{CALL}\n{second}"), End::Length, 1, FinishReason::Length),
            ("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": ".to_owned(), End::Length, 0, FinishReason::Length),
        ] {
            let (mut turn, stream) = begin(tools(false), 100);
            for part in text.split_inclusive('\n') {
                assert_eq!(turn.token(part), None, "{text}");
            }
            turn.finish(end);
            let (events, reason) = events(stream).await;
            let complete = events.iter().filter(|event| matches!(event, EngineEvent::ToolCall(_))).count();
            assert_eq!((complete, reason), (calls, expected), "{text}");
            assert!(!events.iter().any(|event| matches!(event, EngineEvent::Content(_))), "{events:?}");
        }
    }

    #[tokio::test]
    async fn an_answer_with_one_call_ends_with_it() {
        let (mut turn, stream) = begin(tools(true), 100);
        let (start, rest) = CALL.split_at(CALL.find("</function>").unwrap());
        assert_eq!(turn.token(start), None);
        assert_eq!(turn.token(rest), Some(End::Stop));
        turn.text(CALL);
        turn.finish(End::Stop);
        let (events, reason) = events(stream).await;
        let count = |wanted: fn(&EngineEvent) -> bool| events.iter().filter(|event| wanted(event)).count();
        assert_eq!(count(|event| matches!(event, EngineEvent::ToolCallStart { .. })), 1);
        assert_eq!(count(|event| matches!(event, EngineEvent::ToolCall(_))), 1);
        assert_eq!(reason, FinishReason::ToolCalls);
    }

    #[tokio::test]
    async fn progress_comes_before_each_part_of_a_call() {
        let (mut turn, stream) = begin(tools(false), 100);
        turn.report_progress(true);
        for part in CALL.split_inclusive('\n') {
            turn.token(part);
        }
        turn.finish(End::Stop);
        let (events, _) = events(stream).await;
        assert!(events.iter().any(|event| matches!(event, EngineEvent::ToolCallDelta { .. })));
        for pair in events.chunks(2) {
            assert!(matches!(pair, [EngineEvent::Progress(_), event] if !matches!(event, EngineEvent::Progress(_))));
        }
    }

    #[tokio::test]
    async fn dropping_the_stream_cancels_and_a_lost_engine_is_an_error() {
        let cancel = CancellationToken::new();
        let (turn, stream) = Turn::new(cancel.clone());
        assert!(!turn.is_cancelled());
        drop(stream);
        assert!(turn.is_cancelled() && cancel.is_cancelled());

        let (turn, mut stream) = Turn::new(CancellationToken::new());
        drop(turn);
        assert!(matches!(stream.next().await, Some(Err(EngineError::Runtime(_)))));
        assert!(stream.next().await.is_none());
    }
}
