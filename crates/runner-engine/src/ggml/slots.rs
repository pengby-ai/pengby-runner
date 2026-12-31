//! Decides which slots are used together.
//!
//! Every slot has its part of the KV cache for itself. llama.cpp computes slots in one pass over
//! the model only if their numbers follow each other: it reads their parts as one piece of
//! memory. After each gap it starts another pass, and four answers in the slots 0, 1, 6 and 7
//! take twice as long as in 0 to 3. A cache that all slots share would have no gaps, but then
//! every token would have to look at the prompts of all other slots too.
//!
//! So new requests go next to the busy slots if nothing speaks against it. An answer that has to
//! continue where its conversation is can still leave a gap. Idle slots in a small gap then take
//! part with a token that is forgotten at once. On a GPU this costs far less than another pass.

/// Idle slots that take part in one batch. More of them would cost as much as another pass.
const MOST_BRIDGES: usize = 8;
/// An idle slot may hold this many tokens more than the longest busy one. All slots of a pass
/// look at as many tokens as the longest one has.
const LONGER: usize = 1024;

/// A slot that a new request could get.
#[derive(Debug, Clone, Copy)]
pub(super) struct Candidate {
    pub index: usize,
    /// It has the state of an earlier conversation.
    pub occupied: bool,
    /// That state takes long to compute again.
    pub valuable: bool,
    /// Nobody else has that state, so it would have to be saved while the request waits.
    pub unsaved: bool,
    /// Grows with each use.
    pub used: u64,
}

/// Picks the slot whose loss hurts least: an empty one, or else the one that has been idle for
/// longest. While others are `busy`, a slot next to them goes first if its state is cheap.
pub(super) fn choose(candidates: impl Iterator<Item = Candidate>, busy: &[usize]) -> Option<usize> {
    let span = busy.iter().min().zip(busy.iter().max());
    let gap = |candidate: &Candidate| match span {
        None => 0,
        // Comes after all others that need no copy.
        Some(_) if candidate.occupied && candidate.valuable => usize::MAX,
        Some((first, _)) if candidate.index < *first => first - candidate.index,
        // Inside is better than at the edge.
        Some((_, last)) => candidate.index.saturating_sub(*last),
    };
    let best = candidates.min_by_key(|candidate| {
        let delays = candidate.occupied && candidate.valuable && candidate.unsaved;
        (candidate.occupied, delays, gap(candidate), candidate.used, candidate.index)
    });
    best.map(|candidate| candidate.index)
}

/// The idle slots that close the gaps between slots that `answer`, which are in order.
///
/// `lengths` has the tokens of every slot, and `None` for those that cannot help: they have no
/// room for a token, or cannot forget it.
pub(super) fn bridges(answering: &[usize], busy: &[usize], lengths: &[Option<usize>]) -> Vec<usize> {
    let longest = busy.iter().filter_map(|index| lengths[*index]).max().unwrap_or(0);
    let mut out = Vec::new();
    for pair in answering.windows(2) {
        // Slots that work on a prompt are part of the batch already.
        let gap: Vec<usize> = (pair[0] + 1..pair[1]).filter(|index| !busy.contains(index)).collect();
        let fits = gap.iter().all(|index| lengths[*index].is_some_and(|length| length <= longest + LONGER));
        if fits && out.len() + gap.len() <= MOST_BRIDGES {
            out.extend(gap);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cheap(index: usize, used: u64) -> Candidate {
        Candidate { index, occupied: used > 0, valuable: false, unsaved: used > 0, used }
    }

    fn valuable(index: usize, used: u64, unsaved: bool) -> Candidate {
        Candidate { index, occupied: true, valuable: true, unsaved, used }
    }

    /// Fills slots one after the other while earlier requests are still busy.
    fn fill(mut slots: Vec<Candidate>, requests: usize) -> Vec<usize> {
        let mut busy = Vec::new();
        for _ in 0..requests {
            let index = choose(slots.iter().copied(), &busy).unwrap();
            slots.retain(|slot| slot.index != index);
            busy.push(index);
        }
        busy.sort_unstable();
        busy
    }

    #[test]
    fn empty_slots_fill_up_from_the_lowest_one() {
        let slots: Vec<_> = (0..8).map(|index| cheap(index, 0)).collect();
        assert_eq!(fill(slots.clone(), 4), [0, 1, 2, 3]);
        assert_eq!(choose(slots[5..].iter().copied(), &[3, 4]), Some(5));
        assert_eq!(choose(slots[..3].iter().copied(), &[4, 5]), Some(2));
        // One in between is better than one at the edge.
        assert_eq!(choose([slots[0], slots[3], slots[6]].into_iter(), &[2, 4, 5]), Some(3));
        assert_eq!(choose(std::iter::empty(), &[0]), None);
    }

    #[test]
    fn requests_at_the_same_time_get_neighbors_whatever_was_used_last() {
        // The order in which eight earlier requests have used the slots.
        for order in [[1, 2, 3, 4, 5, 6, 7, 8], [5, 1, 6, 2, 7, 3, 8, 4], [1, 7, 6, 5, 2, 3, 4, 8]] {
            let slots = order.iter().enumerate().map(|(index, used)| cheap(index, *used)).collect();
            let busy = fill(slots, 4);
            assert!(busy.windows(2).all(|pair| pair[1] == pair[0] + 1), "{order:?}: {busy:?}");
        }
    }

    #[test]
    fn a_request_that_is_alone_takes_what_was_idle_for_longest() {
        let slots = [cheap(0, 9), valuable(1, 3, false), cheap(2, 5)];
        assert_eq!(choose(slots.into_iter(), &[]), Some(1));
        // Saving the state would delay the request, so something else goes first.
        let slots = [cheap(0, 9), valuable(1, 3, true), cheap(2, 5)];
        assert_eq!(choose(slots.into_iter(), &[]), Some(2));
        assert_eq!(choose([valuable(4, 8, true), valuable(5, 3, true)].into_iter(), &[]), Some(5));
        // Being a neighbor is no reason to lose an expensive state.
        assert_eq!(choose([valuable(1, 2, false), cheap(7, 9)].into_iter(), &[0]), Some(7));
        assert_eq!(choose([valuable(1, 2, false), cheap(7, 0)].into_iter(), &[0]), Some(7));
    }

    #[test]
    fn small_gaps_are_bridged() {
        let lengths = [Some(500); 8];
        assert_eq!(bridges(&[0, 1, 2, 3], &[0, 1, 2, 3], &lengths), Vec::<usize>::new());
        assert_eq!(bridges(&[0, 5, 6, 7], &[0, 5, 6, 7], &lengths), [1, 2, 3, 4]);
        assert_eq!(bridges(&[0, 2, 5], &[0, 2, 5], &lengths), [1, 3, 4]);
        assert_eq!(bridges(&[3], &[3, 6], &lengths), Vec::<usize>::new());
        // A slot with a prompt is in the batch anyway.
        assert_eq!(bridges(&[0, 3], &[0, 1, 3], &lengths), [2]);
    }

    #[test]
    fn gaps_stay_if_closing_them_costs_more() {
        let mut lengths = [Some(500); 8];
        lengths[1] = Some(500 + LONGER);
        assert_eq!(bridges(&[0, 2], &[0, 2], &lengths), [1]);
        lengths[1] = Some(501 + LONGER);
        assert_eq!(bridges(&[0, 2, 4], &[0, 2, 4], &lengths), [3]);
        lengths[3] = None;
        assert_eq!(bridges(&[0, 2, 4], &[0, 2, 4], &lengths), Vec::<usize>::new());
        let many = [Some(1); 32];
        assert_eq!(bridges(&[0, 9], &[0, 9], &many).len(), 8);
        assert_eq!(bridges(&[0, 10], &[0, 10], &many).len(), 0);
        assert_eq!(bridges(&[0, 7, 14], &[0, 7, 14], &many).len(), 6);
    }
}
