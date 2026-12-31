//! Loads safetensors weights and hands them out by name.

use super::ffi::{self, MlxArray, MlxStream};
use crate::safetensors::{check_file, weight_files};
use crate::{MlxError, Result};
use std::collections::HashMap;
use std::path::Path;

/// The tensors of a model, or of a part of it. Each can be taken once, and
/// [`Weights::finish`] reports those nobody took: an unknown tensor means that the model
/// works differently than assumed.
pub struct Weights {
    arrays: HashMap<String, MlxArray>,
}

impl Weights {
    /// Opens the tensors to `keep` in a model folder, stored in one file or in several. The
    /// others are never read, and files that have none of them are not opened.
    pub fn open_matching(dir: &Path, io: &MlxStream, keep: impl Fn(&str) -> bool) -> Result<Self> {
        let mut arrays = HashMap::new();
        for path in weight_files(dir, &keep)? {
            check_file(&path)?;
            for (name, array) in ffi::load_safetensors(&path, None, io)?.arrays {
                if keep(&name) && arrays.insert(name.clone(), array).is_some() {
                    return Err(MlxError::Weights(format!("`{name}` is stored more than once")));
                }
            }
        }
        Ok(Self { arrays })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.arrays.contains_key(name)
    }

    pub fn take(&mut self, name: &str) -> Result<MlxArray> {
        self.arrays.remove(name).ok_or_else(|| MlxError::Weights(format!("`{name}` is missing")))
    }

    pub fn take_shaped(&mut self, name: &str, shape: &[i32]) -> Result<MlxArray> {
        let array = self.take(name)?;
        if array.shape() != shape {
            return Err(MlxError::Weights(format!("`{name}` has shape {:?}, expected {shape:?}", array.shape())));
        }
        Ok(array)
    }

    pub fn take_optional(&mut self, name: &str, shape: &[i32]) -> Result<Option<MlxArray>> {
        if self.contains(name) { self.take_shaped(name, shape).map(Some) } else { Ok(None) }
    }

    /// Discards tensors that some conversions store although they can be derived.
    pub fn discard(&mut self, unneeded: impl Fn(&str) -> bool) {
        self.arrays.retain(|name, _| !unneeded(name));
    }

    pub fn finish(self) -> Result<()> {
        let mut names: Vec<_> = self.arrays.into_keys().collect();
        if names.is_empty() {
            return Ok(());
        }
        names.sort();
        let more = if names.len() > 5 { format!(" and {} more", names.len() - 5) } else { String::new() };
        names.truncate(5);
        Err(MlxError::Weights(format!("unexpected tensors {}{more}", names.join(", "))))
    }
}
