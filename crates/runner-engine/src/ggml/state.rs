//! Copies the state of one sequence out of a context and back.
//!
//! llama.cpp writes how many sequences the context has room for in front of the state, and
//! refuses to read it with any other number. Snapshots outlive a context, and the next one
//! may have more or fewer slots. So they are stored as if the context had a single slot.
#![allow(unsafe_code)]

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::session::LlamaStateSeqFlags;

/// Size of each number in front of the state.
const WORD: usize = size_of::<u32>();
/// A constant and the slot the state came from, which is not looked at again.
const INTRO: usize = 2 * WORD;

/// The state of a sequence as bytes. `None` if llama.cpp could not write it.
///
/// With `slots`, the bytes can be restored into a context with another number of slots. This
/// is possible for models that keep their state in one plain list of cells.
pub(super) fn save(context: &LlamaContext<'_>, sequence: i32, slots: Option<usize>) -> Option<Vec<u8>> {
    let flags = LlamaStateSeqFlags::empty();
    let size = context.state_seq_get_size_ext(sequence, flags);
    let mut bytes = vec![0; size];
    // SAFETY: The buffer has the size that llama.cpp asked for, and nothing changes the
    // context between the two calls.
    let written = unsafe { context.state_seq_get_data_ext(bytes.as_mut_ptr(), sequence, flags) };
    if size == 0 || written != size {
        return None;
    }
    match slots {
        Some(slots) => to_single(bytes, usize::try_from(sequence).ok()?, slots),
        None => Some(bytes),
    }
}

/// Replaces the state of a sequence. After a failure, the sequence has no defined state and
/// must be cleared. `slots` must be given if it was for [`save`].
pub(super) fn restore(context: &mut LlamaContext<'_>, sequence: i32, bytes: &[u8], slots: Option<usize>) -> bool {
    let widened = match slots {
        Some(slots) if slots > 1 => match from_single(bytes, slots) {
            Some(bytes) => Some(bytes),
            None => return false,
        },
        _ => None,
    };
    let bytes = widened.as_deref().unwrap_or(bytes);
    // SAFETY: The bytes were written by `save` for the same model and settings: the prefix
    // cache keeps them apart by scope and compares their checksum. Only the count of slots in
    // front was changed, as described above. llama.cpp also checks every size against the
    // length of the buffer and its own tensors while it reads.
    unsafe { context.state_seq_set_data_ext(bytes, sequence, LlamaStateSeqFlags::empty()) }
}

/// Turns the state of one of several slots into that of a single one.
///
/// After the introduction come the number of slots, and then the cells of each. Slots without
/// cells of this sequence are a zero. All but one are.
fn to_single(mut bytes: Vec<u8>, sequence: usize, slots: usize) -> Option<Vec<u8>> {
    const FIRST: usize = INTRO + WORD;
    let after = slots.checked_sub(sequence + 1)?;
    let front = FIRST + WORD * sequence;
    let end = bytes.len().checked_sub(WORD * after)?;
    let as_expected = front + WORD <= end
        && bytes[INTRO..FIRST] == u32::try_from(slots).ok()?.to_le_bytes()
        && bytes[FIRST..front].iter().chain(&bytes[end..]).all(|b| *b == 0)
        && bytes[front..front + WORD] != [0; WORD];
    if !as_expected {
        return None;
    }
    bytes.truncate(end);
    bytes.drain(FIRST..front);
    bytes[INTRO..FIRST].copy_from_slice(&1u32.to_le_bytes());
    Some(bytes)
}

/// The reverse. llama.cpp puts the cells into the wanted slot wherever they are in the list.
fn from_single(bytes: &[u8], slots: usize) -> Option<Vec<u8>> {
    let (intro, rest) = bytes.split_at_checked(INTRO)?;
    let cells = rest.strip_prefix(&1u32.to_le_bytes())?;
    let mut out = Vec::with_capacity(bytes.len() + WORD * (slots - 1));
    out.extend(intro);
    out.extend(u32::try_from(slots).ok()?.to_le_bytes());
    out.resize(INTRO + WORD * slots, 0);
    out.extend(cells);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(words: &[u32]) -> Vec<u8> {
        [77, 1].iter().chain(words).flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn the_number_of_slots_can_change_between_save_and_restore() {
        let single = words(&[1, 9, 5, 0]);
        // Three slots, and the state is in the second one. Its last word happens to be zero.
        assert_eq!(to_single(words(&[3, 0, 9, 5, 0, 0]), 1, 3), Some(single.clone()));
        assert_eq!(to_single(single.clone(), 0, 1), Some(single.clone()));
        assert_eq!(from_single(&single, 2), Some(words(&[2, 0, 9, 5, 0])));
        assert_eq!(to_single(words(&[2, 0, 9, 5, 0]), 1, 2), Some(single));
    }

    #[test]
    fn bytes_in_another_form_are_refused() {
        for (bytes, sequence, slots) in [
            (words(&[2, 9, 5, 0]), 0, 3),
            (words(&[2, 7, 9]), 1, 2),
            (words(&[2, 9, 5, 7]), 0, 2),
            (words(&[2, 0, 0]), 0, 2),
            (words(&[1]), 0, 1),
            (Vec::new(), 0, 1),
        ] {
            assert_eq!(to_single(bytes.clone(), sequence, slots), None, "{bytes:?}");
        }
        assert_eq!(from_single(&words(&[2, 0, 9]), 2), None);
    }
}
