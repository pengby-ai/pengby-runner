//! What the parts of a model say to each other when it is spread over several computers.
//!
//! The leading computer has the embedding, the first layers and the output layer. The other
//! layers run elsewhere, in one or several stages, each on a computer of its own:
//!
//! ```text
//! embedding, layers 0..a  ->  layers a..b  ->  layers b..n  ->  norm, output layer
//!       leading computer      peer 1           peer 2           leading computer
//! ```
//!
//! What goes from one to the next are the hidden states of the new positions, in the
//! precision in which they were computed. So the result is the same, bit for bit, as if one
//! computer had done it all. Every stage keeps the keys and values of its own layers.

use crate::{MlxError, Result};
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// How hidden states are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FloatType {
    F16,
    Bf16,
    F32,
}

impl FloatType {
    pub fn size(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

/// The hidden states of some positions, as the bytes that are in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hidden {
    pub dtype: FloatType,
    /// One sequence, its new positions, and the values of each.
    pub shape: [i32; 3],
    pub bytes: Vec<u8>,
}

impl Hidden {
    /// Fails unless there are as many bytes as the shape says.
    pub fn check(&self) -> Result<()> {
        let sizes = self.shape.iter().map(|n| usize::try_from(*n).ok().filter(|n| *n > 0));
        let expected = sizes.into_iter().try_fold(self.dtype.size(), |all, n| all.checked_mul(n?));
        if expected == Some(self.bytes.len()) {
            return Ok(());
        }
        let Self { dtype, shape, bytes } = self;
        Err(MlxError::Remote(format!("{} bytes do not hold {dtype:?} values of shape {shape:?}", bytes.len())))
    }
}

/// The layers of a model that do not run on this computer.
///
/// All calls for one sequence arrive in order. Only [`PipelineTail::step`] waits for an
/// answer. If another call fails, a later step finds that its sequence is not as expected.
pub trait PipelineTail {
    /// Runs the layers on new positions of a sequence that has `cached` positions already. A
    /// sequence begins with its first step.
    fn step(&self, sequence: u64, cached: usize, hidden: Hidden) -> Result<Hidden>;

    /// Forgets everything after the first `keep` positions.
    fn trim(&self, sequence: u64, keep: usize);

    /// Begins the sequence `to` with the first `keep` positions of `from`.
    fn fork(&self, from: u64, to: u64, keep: usize);

    /// Frees the memory of a sequence.
    fn forget(&self, sequence: u64);

    /// The model is idle, so unused memory can go back to the system.
    fn release_buffers(&self);
}

/// The leading part of a model: everything but the layers from `layers` on, which `tail`
/// computes. `MlxPipelineHead::load` turns it into a model that is used like any other.
pub struct MlxPipelineHead {
    pub layers: usize,
    pub tail: Box<dyn PipelineTail>,
}

/// The layer that a tensor belongs to. `None` for the embedding, the last norm and the output
/// layer.
pub fn layer_of(tensor: &str) -> Option<usize> {
    tensor.strip_prefix("model.layers.")?.split_once('.')?.0.parse().ok()
}

/// Whether a stage with these layers needs a tensor.
pub fn is_in_stage(tensor: &str, layers: &Range<usize>) -> bool {
    layer_of(tensor).is_some_and(|layer| layers.contains(&layer))
}

/// Whether the leading computer needs a tensor, if the others have `elsewhere`. Layers that the
/// model should not have count as well, so that they are noticed.
pub fn is_in_head(tensor: &str, elsewhere: &Range<usize>) -> bool {
    !is_in_stage(tensor, elsewhere)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tensor_belongs_to_exactly_one_part() {
        assert_eq!(layer_of("model.layers.12.mlp.up_proj.weight"), Some(12));
        for other in ["model.embed_tokens.weight", "lm_head.weight", "model.layers.x.weight", "model.layers.3"] {
            assert_eq!(layer_of(other), None, "{other}");
        }
        for layer in 0..6 {
            let name = format!("model.layers.{layer}.input_layernorm.weight");
            let owners = [is_in_head(&name, &(2..5)), is_in_stage(&name, &(2..4)), is_in_stage(&name, &(4..5))];
            assert_eq!(owners, [!(2..5).contains(&layer), (2..4).contains(&layer), layer == 4], "{layer}");
        }
        assert!(is_in_head("model.norm.weight", &(2..5)) && !is_in_stage("model.norm.weight", &(0..9)));
    }

    #[test]
    fn hidden_states_must_have_the_size_they_claim() {
        let hidden = |shape, bytes| Hidden { dtype: FloatType::Bf16, shape, bytes: vec![0; bytes] };
        hidden([1, 3, 8], 48).check().unwrap();
        for (shape, bytes) in [([1, 3, 8], 47), ([1, 0, 8], 0), ([1, -3, -8], 48), ([i32::MAX; 3], 48)] {
            assert!(matches!(hidden(shape, bytes).check(), Err(MlxError::Remote(_))), "{shape:?}");
        }
    }
}
