//! Chooses the next token from a model's scores.

use crate::{MlxError, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cmp::Ordering;
use std::collections::HashMap;

/// How tokens are chosen. The default always takes the most likely one.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SamplingParams {
    /// 0 always picks the most likely token.
    pub temperature: f32,
    /// Keeps this many of the most likely tokens. 0 keeps all.
    pub top_k: usize,
    /// Keeps the most likely tokens that together reach this probability. 1 keeps all.
    pub top_p: f32,
    /// Drops tokens less likely than this share of the most likely one. 0 keeps all.
    pub min_p: f32,
    /// Above 1, makes tokens that appeared recently less likely.
    pub repeat_penalty: f32,
    /// How many recent tokens the penalties look at.
    pub repeat_last_n: usize,
    /// Subtracted once from the score of each token that appeared recently.
    pub presence_penalty: f32,
    /// Subtracted from a recent token's score for each time it appeared.
    pub frequency_penalty: f32,
    /// The same seed and input give the same output. `None` picks a random seed.
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
        }
    }
}

impl SamplingParams {
    fn has_penalties(&self) -> bool {
        self.repeat_last_n > 0
            && (self.repeat_penalty != 1.0 || self.presence_penalty != 0.0 || self.frequency_penalty != 0.0)
    }

    /// True if the choice is always the highest unchanged score, which the GPU can find.
    pub fn is_plain_argmax(&self) -> bool {
        self.temperature <= 0.0 && !self.has_penalties()
    }
}

/// Applies [`SamplingParams`] to one sequence and remembers its recent tokens.
pub struct Sampler {
    params: SamplingParams,
    rng: ChaCha8Rng,
    recent: Vec<u32>,
}

impl Sampler {
    /// `history` is the prompt. The penalties count its last tokens too.
    pub fn new(params: SamplingParams, history: &[u32]) -> Self {
        let rng = ChaCha8Rng::seed_from_u64(params.seed.unwrap_or_else(random_seed));
        let recent = history[history.len().saturating_sub(params.repeat_last_n)..].to_vec();
        Self { params, rng, recent }
    }

    /// Picks a token and adds it to the history. `scores` is changed in the process.
    pub fn sample(&mut self, scores: &mut [f32]) -> Result<u32> {
        let token = self.pick(scores)?;
        self.record(token);
        Ok(token)
    }

    /// Picks a token without adding it to the history, so that the caller can reject it.
    /// `scores` is changed in the process.
    ///
    /// The steps run in this order: penalties, `top_k`, `top_p`, `min_p`, temperature. The
    /// cuts therefore see the model's own distribution, whatever the temperature is.
    pub fn pick(&mut self, scores: &mut [f32]) -> Result<u32> {
        self.penalize(scores);
        if self.params.temperature <= 0.0 { best(scores) } else { self.draw(scores) }
    }

    /// Adds a token to the history that the penalties look at.
    pub fn record(&mut self, token: u32) {
        if self.params.repeat_last_n > 0 {
            if self.recent.len() >= self.params.repeat_last_n {
                self.recent.remove(0);
            }
            self.recent.push(token);
        }
    }

    fn penalize(&self, scores: &mut [f32]) {
        if !self.params.has_penalties() {
            return;
        }
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for token in &self.recent {
            *counts.entry(*token).or_default() += 1;
        }
        for (token, count) in counts {
            let Some(score) = scores.get_mut(token as usize) else { continue };
            // Dividing a negative score would raise it, so the sign decides the direction.
            *score =
                if *score > 0.0 { *score / self.params.repeat_penalty } else { *score * self.params.repeat_penalty };
            *score -= count as f32 * self.params.frequency_penalty + self.params.presence_penalty;
        }
    }

    fn draw(&mut self, scores: &[f32]) -> Result<u32> {
        let peak_token = best(scores)?;
        let peak = scores[peak_token as usize];
        let temperature = f64::from(self.params.temperature);
        // Any logit more than 40*T below the peak contributes < e^-40 (~4e-18 < f64::EPSILON)
        // relative to the peak token, so skipping it is exact to f64 precision and avoids
        // sorting or exponentiating hundreds of thousands of dead vocabulary entries per token.
        let floor = peak - (40.0 * temperature.max(1.0)) as f32;

        // Fast path when no truncation filter is active (e.g. temperature > 0, top_k = 0,
        // top_p = 1.0, min_p = 0.0): a single linear pass in deterministic token order with
        // zero vocabulary sort.
        if self.params.top_k == 0 && self.params.min_p <= 0.0 && self.params.top_p >= 1.0 {
            let mut candidates: Vec<(u32, f64)> = Vec::new();
            let mut total = 0.0;
            for (index, &score) in scores.iter().enumerate() {
                if score.is_finite() && score >= floor {
                    let weight = (f64::from(score - peak) / temperature).exp();
                    total += weight;
                    candidates.push((index as u32, weight));
                }
            }
            let mut point = (self.rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * total;
            for &(token, weight) in &candidates {
                if point < weight {
                    return Ok(token);
                }
                point -= weight;
            }
            return Ok(candidates.first().map_or(peak_token, |&(token, _)| token));
        }

        // Shares are relative to the best token. Dividing by their sum gives probabilities.
        let share = |score: f32| f64::from(score - peak).exp();
        let prob_floor = peak - 40.0;
        let mut tokens: Vec<u32> = if self.params.top_k == 0 {
            (0..scores.len() as u32)
                .filter(|t| scores[*t as usize].is_finite() && scores[*t as usize] >= prob_floor)
                .collect()
        } else {
            (0..scores.len() as u32).filter(|t| scores[*t as usize].is_finite()).collect()
        };
        let by_score = |a: &u32, b: &u32| descending(scores[*a as usize], scores[*b as usize]).then(a.cmp(b));

        if self.params.top_k > 0 && self.params.top_k < tokens.len() {
            tokens.select_nth_unstable_by(self.params.top_k - 1, by_score);
            tokens.truncate(self.params.top_k);
        }
        let mut sorted = false;
        if self.params.min_p > 0.0 {
            // Applied before `top_p` only to have less to sort. Its limit depends on the best
            // token alone, so it cuts the same tail either way; `top_p` still measures its
            // share against the whole that was left by `top_k`.
            let whole: f64 = tokens.iter().map(|t| share(scores[*t as usize])).sum();
            tokens.retain(|t| share(scores[*t as usize]) >= f64::from(self.params.min_p));
            if self.params.top_p < 1.0 {
                self.keep_top_p(&mut tokens, whole, scores, share);
                sorted = true;
            }
        } else if self.params.top_p < 1.0 {
            let whole: f64 = tokens.iter().map(|t| share(scores[*t as usize])).sum();
            self.keep_top_p(&mut tokens, whole, scores, share);
            sorted = true;
        }

        // Draw in a fixed order, so that a seed gives the same token on every run.
        if !sorted {
            tokens.sort_unstable_by(by_score);
        }
        let weights: Vec<f64> =
            tokens.iter().map(|t| (f64::from(scores[*t as usize] - peak) / temperature).exp()).collect();
        let total: f64 = weights.iter().sum();
        // 53 random bits make a fraction from 0 up to, but not including, 1.
        let mut point = (self.rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * total;
        for (token, weight) in tokens.iter().zip(&weights) {
            if point < *weight {
                return Ok(*token);
            }
            point -= weight;
        }
        // Rounding can leave a tiny rest. The first token is always a valid choice.
        tokens.first().copied().ok_or(MlxError::BadLogits)
    }

    /// Keeps the smallest group of best tokens whose shares add up to `top_p` of `whole`.
    fn keep_top_p(&self, tokens: &mut Vec<u32>, whole: f64, scores: &[f32], share: impl Fn(f32) -> f64) {
        let by_score = |a: &u32, b: &u32| descending(scores[*a as usize], scores[*b as usize]).then(a.cmp(b));
        let goal = f64::from(self.params.top_p.max(0.0)) * whole;
        // The group is usually small. Order a few of the best tokens first and only look at
        // more of them when those are not enough.
        let mut ordered = 128;
        loop {
            let partial = ordered < tokens.len();
            if partial {
                tokens.select_nth_unstable_by(ordered - 1, by_score);
            }
            let end = ordered.min(tokens.len());
            tokens[..end].sort_unstable_by(by_score);
            let mut sum = 0.0;
            let reached = tokens[..end].iter().position(|t| {
                sum += share(scores[*t as usize]);
                sum >= goal
            });
            match reached {
                Some(last) => return tokens.truncate(last + 1),
                None if partial => ordered *= 8,
                None => return,
            }
        }
    }
}

fn random_seed() -> u64 {
    // The standard library seeds its hash maps from the system's random source.
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(std::time::SystemTime::now())
}

fn descending(a: f32, b: f32) -> Ordering {
    b.total_cmp(&a)
}

/// The highest score that is a number; the first one if several are equal.
fn best(scores: &[f32]) -> Result<u32> {
    let mut found: Option<(usize, f32)> = None;
    for (token, score) in scores.iter().enumerate() {
        if score.is_finite() && found.is_none_or(|(_, top)| *score > top) {
            found = Some((token, *score));
        }
    }
    found.map(|(token, _)| token as u32).ok_or(MlxError::BadLogits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(params: SamplingParams) -> Sampler {
        Sampler::new(SamplingParams { seed: Some(7), ..params }, &[])
    }

    /// How often each token is drawn.
    fn frequencies(params: SamplingParams, scores: &[f32], draws: usize) -> Vec<f64> {
        let mut sampler = sampler(SamplingParams { repeat_last_n: 0, ..params });
        let mut counts = vec![0.0; scores.len()];
        for _ in 0..draws {
            counts[sampler.sample(&mut scores.to_vec()).unwrap() as usize] += 1.0 / draws as f64;
        }
        counts
    }

    fn close(found: &[f64], expected: &[f64]) -> bool {
        found.iter().zip(expected).all(|(a, b)| (a - b).abs() < 0.015)
    }

    /// Scores whose softmax is the given distribution, shifted to show that only
    /// differences matter.
    fn scores(probabilities: &[f64]) -> Vec<f32> {
        probabilities.iter().map(|p| p.ln() as f32 + 3.0).collect()
    }

    #[test]
    fn zero_temperature_takes_the_highest_score() {
        let mut sampler = sampler(SamplingParams::default());
        assert_eq!(sampler.sample(&mut [0.1, 2.0, f32::NAN, 2.0]).unwrap(), 1);
        assert!(matches!(sampler.sample(&mut [f32::NAN, f32::NEG_INFINITY]), Err(MlxError::BadLogits)));
        assert!(matches!(sampler.sample(&mut []), Err(MlxError::BadLogits)));
    }

    #[test]
    fn draws_follow_the_softmax_at_each_temperature() {
        let p = [0.5, 0.3, 0.2];
        let at = |temperature| SamplingParams { temperature, ..Default::default() };
        assert!(close(&frequencies(at(1.0), &scores(&p), 40_000), &p));
        // At half the temperature the probabilities are squared, then rescaled.
        let squares: f64 = p.iter().map(|x| x * x).sum();
        let sharper: Vec<f64> = p.iter().map(|x| x * x / squares).collect();
        assert!(close(&frequencies(at(0.5), &scores(&p), 40_000), &sharper));
    }

    #[test]
    fn cuts_keep_the_right_tokens() {
        let p = [0.1, 0.4, 0.05, 0.25, 0.2];
        let base = SamplingParams { temperature: 1.0, ..Default::default() };
        let run = |params| frequencies(params, &scores(&p), 40_000);
        let of = |kept: &[usize]| {
            let sum: f64 = kept.iter().map(|i| p[*i]).sum();
            (0..5).map(|i| if kept.contains(&i) { p[i] / sum } else { 0.0 }).collect::<Vec<_>>()
        };
        assert!(close(&run(SamplingParams { top_k: 2, ..base.clone() }), &of(&[1, 3])));
        // 0.4 + 0.25 is not enough for 0.7, so the token that crosses the line stays.
        assert!(close(&run(SamplingParams { top_p: 0.7, ..base.clone() }), &of(&[1, 3, 4])));
        assert!(close(&run(SamplingParams { top_p: 0.0, ..base.clone() }), &of(&[1])));
        // The limit is 0.45 of the best token: 0.18.
        assert!(close(&run(SamplingParams { min_p: 0.45, ..base.clone() }), &of(&[1, 3, 4])));
        assert!(close(&run(SamplingParams { min_p: 0.45, top_p: 0.5, ..base }), &of(&[1, 3])));
    }

    #[test]
    fn top_p_over_a_large_flat_vocabulary_matches_a_full_sort() {
        let scores: Vec<f32> = (0..5000).map(|i| ((i * 7919) % 5000) as f32 * 1e-3).collect();
        let sampler = sampler(SamplingParams { top_p: 0.9, ..Default::default() });
        let share = |s: f32| f64::from(s - 4.999).exp();
        let whole: f64 = scores.iter().map(|s| share(*s)).sum();
        let mut kept: Vec<u32> = (0..5000).collect();
        sampler.keep_top_p(&mut kept, whole, &scores, share);

        let mut all: Vec<u32> = (0..5000).collect();
        all.sort_by(|a, b| scores[*b as usize].total_cmp(&scores[*a as usize]));
        let mut sum = 0.0;
        let count = all
            .iter()
            .take_while(|t| {
                let go = sum < 0.9 * whole;
                sum += share(scores[**t as usize]);
                go
            })
            .count();
        assert_eq!(kept, all[..count]);
        assert!(count > 1024, "the search had to widen more than once");
    }

    #[test]
    fn equal_seeds_repeat_and_different_seeds_differ() {
        let flat = vec![0.0; 1000];
        let run = |seed| {
            let params = SamplingParams { temperature: 1.0, seed: Some(seed), ..Default::default() };
            let mut sampler = Sampler::new(params, &[]);
            (0..8).map(|_| sampler.sample(&mut flat.clone()).unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }

    #[test]
    fn penalties_lower_recent_tokens_whatever_their_sign() {
        let params = SamplingParams {
            repeat_penalty: 2.0,
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            repeat_last_n: 3,
            ..Default::default()
        };
        assert!(!params.is_plain_argmax());
        // Token 3 has left the window of three. Token 900 does not exist in these scores.
        let sampler = Sampler::new(params, &[3, 0, 0, 1]);
        let mut scores = [4.0, -1.0, 1.0, 1.0];
        sampler.penalize(&mut scores);
        assert_eq!(scores, [4.0 / 2.0 - 1.0, -2.0 - 0.75, 1.0, 1.0]);
        Sampler::new(SamplingParams { repeat_penalty: 2.0, ..Default::default() }, &[900]).penalize(&mut scores);
    }

    #[test]
    fn penalties_see_the_tokens_drawn_so_far() {
        let params = SamplingParams { presence_penalty: 10.0, repeat_last_n: 2, ..Default::default() };
        let mut sampler = Sampler::new(params, &[]);
        let picks: Vec<u32> = (0..4).map(|_| sampler.sample(&mut [3.0, 2.0, 1.0]).unwrap()).collect();
        assert_eq!(picks, [0, 1, 2, 0]);
    }

    #[test]
    fn full_vocab_untruncated_sampling_is_fast_and_exact() {
        // 201,088-token vocabulary (gpt-oss scale) with realistic tail logits and top_k=0, top_p=1.0.
        let mut logits = vec![-60.0f32; 201_088];
        logits[42] = 0.0;
        logits[1000] = (0.3f64 / 0.5f64).ln() as f32;
        logits[99_999] = (0.2f64 / 0.5f64).ln() as f32;
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repeat_last_n: 0,
            seed: Some(11),
            ..Default::default()
        };
        let mut sampler = Sampler::new(params, &[]);
        let mut counts = [0usize; 3];
        let began = std::time::Instant::now();
        for _ in 0..400 {
            match sampler.sample(&mut logits).unwrap() {
                42 => counts[0] += 1,
                1000 => counts[1] += 1,
                99_999 => counts[2] += 1,
                other => panic!("unexpected dead-tail token {other}"),
            }
        }
        assert!(counts[0] > counts[1] && counts[1] > counts[2], "counts={counts:?}");
        // In debug mode 400 draws over 201k logits should still finish well under 3s (and ~50ms in release).
        assert!(began.elapsed().as_secs() < 5, "sampling 400×201k took {:?}", began.elapsed());
    }
}
