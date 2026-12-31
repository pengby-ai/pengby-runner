//! Ends the answer at a stop sequence.

use super::{Marker, find_marker};

pub struct StopMatcher {
    sequences: Vec<String>,
    held: String,
}

impl StopMatcher {
    pub fn new(mut sequences: Vec<String>) -> Self {
        sequences.retain(|s| !s.is_empty());
        Self { sequences, held: String::new() }
    }

    /// Returns text that is certainly before any stop sequence, and the sequence if one is
    /// now complete.
    pub fn push(&mut self, text: &str) -> (String, Option<String>) {
        if self.sequences.is_empty() {
            return (text.to_owned(), None);
        }
        self.held.push_str(text);
        let markers: Vec<&str> = self.sequences.iter().map(String::as_str).collect();
        match find_marker(&self.held, &markers) {
            Marker::Found(at, sequence) => {
                let sequence = sequence.to_owned();
                self.held.truncate(at);
                (std::mem::take(&mut self.held), Some(sequence))
            }
            Marker::Possible(at) => {
                let rest = self.held.split_off(at);
                (std::mem::replace(&mut self.held, rest), None)
            }
            Marker::None => (std::mem::take(&mut self.held), None),
        }
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}
