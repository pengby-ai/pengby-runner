//! Ways back to an earlier point of a sequence, for models that cannot simply drop tokens.
//!
//! Some layers of a hybrid model keep a state of a fixed size, which every token changes. Nobody
//! can tell what it was some tokens ago. So it is copied at the places where the next prompt is
//! likely to depart from this one. The other layers still have all their tokens, and only have to
//! forget those that came later.

use crate::prefix::MIN_TOKENS;

/// How many copies a slot keeps. One takes as much memory as the fixed state of a slot, which is
/// 150 MB for a model of 27B.
const MOST: usize = 4;
/// Copies that are closer together save less work than they cost.
const APART: usize = 128;

/// The fixed state after the first `len` tokens of a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Checkpoint<S> {
    pub len: usize,
    pub bytes: u64,
    pub state: S,
}

/// Where to copy the state while a prompt is computed of which the slot has the first `cached`
/// tokens. `kept` is the last of its checkpoints, or zero.
///
/// The system message with the tools ends at the first turn. What the user has said last ends
/// before the answer is opened, and the next prompt of the conversation shares all of that. The
/// same prompt again needs nothing but its last token.
pub(super) fn targets(prompt: &[u32], cached: usize, kept: usize, ends_turn: impl Fn(u32) -> bool) -> Vec<usize> {
    let last = prompt.len().saturating_sub(1);
    let ends = || prompt[..last].iter().enumerate().filter(|(_, token)| ends_turn(**token)).map(|(i, _)| i + 1);
    let mut out = Vec::new();
    let mut before = kept;
    for len in [ends().next(), ends().next_back(), Some(last)].into_iter().flatten() {
        if len > cached && len >= MIN_TOKENS && (before == 0 || len >= before + APART) {
            out.push(len);
            before = len;
        }
    }
    out
}

/// The last checkpoint within the first `common` tokens.
pub(super) fn deepest<S>(checkpoints: &[Checkpoint<S>], common: usize) -> Option<&Checkpoint<S>> {
    checkpoints.iter().rfind(|checkpoint| checkpoint.len <= common)
}

/// Drops checkpoints until the slots have no more than `room` bytes of them. `slots` has the
/// slots in the order of their last use, and the newest checkpoint is the last one of the last
/// slot.
pub(super) fn trim<S>(slots: &mut [&mut Vec<Checkpoint<S>>], room: u64) {
    for slot in slots.iter_mut() {
        while slot.len() > MOST {
            drop_one(slot);
        }
    }
    let held =
        |slots: &[&mut Vec<Checkpoint<S>>]| -> u64 { slots.iter().flat_map(|slot| slot.iter()).map(|c| c.bytes).sum() };
    while held(slots) > room {
        match slots.iter_mut().find(|slot| !slot.is_empty()) {
            Some(slot) => drop_one(slot),
            None => return,
        }
    }
}

/// The first checkpoint is where all conversations with the same system message meet, so it goes
/// last. Of the others, the next turn of the conversation needs the newest.
fn drop_one<S>(checkpoints: &mut Vec<Checkpoint<S>>) {
    let oldest = usize::from(checkpoints.len() > 2);
    checkpoints.remove(oldest);
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 9;

    /// A prompt with this many tokens whose turns end after those in `ends`.
    fn prompt(tokens: usize, ends: &[usize]) -> Vec<u32> {
        let mut out = vec![1; tokens];
        ends.iter().for_each(|end| out[end - 1] = END);
        out
    }

    fn places(tokens: usize, ends: &[usize], cached: usize, kept: usize) -> Vec<usize> {
        targets(&prompt(tokens, ends), cached, kept, |token| token == END)
    }

    #[test]
    fn a_prompt_is_kept_where_the_next_one_may_depart() {
        // System message, question, and a long way to open the answer.
        assert_eq!(places(1000, &[400, 800], 0, 0), [400, 800, 999]);
        assert_eq!(places(1000, &[400, 600, 700, 800], 0, 0), [400, 800, 999]);
        // The answer is opened right after the question.
        assert_eq!(places(805, &[400, 800], 0, 0), [400, 800]);
        assert_eq!(places(500, &[], 0, 0), [499]);
        assert_eq!(places(500, &[200], 0, 0), [200, 499]);
    }

    #[test]
    fn places_that_save_too_little_are_left_out() {
        assert!(places(MIN_TOKENS, &[10], 0, 0).is_empty());
        assert_eq!(places(MIN_TOKENS + 1, &[10], 0, 0), [MIN_TOKENS]);
        assert_eq!(places(1000, &[10, 800], 0, 0), [800, 999]);
        assert_eq!(places(1000, &[400, 400 + APART - 1], 0, 0), [400, 999]);
        assert_eq!(places(1000, &[400, 400 + APART], 0, 0), [400, 400 + APART, 999]);
        // The last token has to be computed anyway.
        assert_eq!(places(400, &[400], 0, 0), [399]);
        assert!(places(1, &[1], 0, 0).is_empty());
        assert!(places(0, &[], 0, 0).is_empty());
    }

    #[test]
    fn what_a_slot_has_is_not_copied_again() {
        assert_eq!(places(1000, &[400, 800], 400, 400), [800, 999]);
        assert!(places(1000, &[400, 800], 999, 999).is_empty());
        // The next turn starts from the state after the answer, which is not a checkpoint.
        assert_eq!(places(1400, &[400, 800, 1100, 1390], 1100, 800), [1390]);
        assert!(places(1140, &[400, 800, 1130], 1120, 1050).is_empty());
        // Nothing was kept of the start. It is too late for that, but not for the rest.
        assert_eq!(places(1000, &[400, 800], 700, 0), [800, 999]);
    }

    fn at(lens: &[usize]) -> Vec<Checkpoint<()>> {
        lens.iter().map(|len| Checkpoint { len: *len, bytes: 100, state: () }).collect()
    }

    fn lens(checkpoints: &[Checkpoint<()>]) -> Vec<usize> {
        checkpoints.iter().map(|checkpoint| checkpoint.len).collect()
    }

    #[test]
    fn the_last_checkpoint_before_a_difference_counts() {
        let slot = at(&[40, 200, 900]);
        let found = |common| deepest(&slot, common).map(|checkpoint| checkpoint.len);
        assert_eq!((found(39), found(40), found(899), found(5000)), (None, Some(40), Some(200), Some(900)));
    }

    #[test]
    fn a_slot_keeps_the_start_and_the_newest() {
        let mut slot = at(&[40, 200, 400, 600, 800]);
        trim(&mut [&mut slot], u64::MAX);
        assert_eq!(lens(&slot), [40, 400, 600, 800]);
    }

    #[test]
    fn slots_that_were_idle_for_longest_lose_theirs_first() {
        let (mut old, mut new) = (at(&[40, 200, 400]), at(&[50, 300, 500]));
        trim(&mut [&mut old, &mut new], 500);
        assert_eq!((lens(&old), lens(&new)), (vec![40, 400], vec![50, 300, 500]));
        trim(&mut [&mut old, &mut new], 250);
        assert_eq!((lens(&old), lens(&new)), (vec![], vec![50, 500]));
        // With room for one only, the newest stays.
        trim(&mut [&mut old, &mut new], 100);
        assert_eq!(lens(&new), [500]);
        trim(&mut [&mut old, &mut new], 99);
        assert!(new.is_empty());
    }
}
