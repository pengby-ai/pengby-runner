//! Reads server-sent events from a byte stream that is cut at random places.

/// More than this in one event is no answer of a model.
const MAX_EVENT: usize = 32 << 20;

#[derive(Default)]
pub struct SseDecoder {
    line: Vec<u8>,
    data: String,
}

#[derive(Debug, PartialEq, thiserror::Error)]
#[error("an event has more than {MAX_EVENT} bytes")]
pub struct EventTooLarge;

impl SseDecoder {
    /// Adds bytes and returns the data of every event that is now complete.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, EventTooLarge> {
        let mut out = Vec::new();
        for part in bytes.split_inclusive(|b| *b == b'\n') {
            self.line.extend(part);
            if self.line.len() + self.data.len() > MAX_EVENT {
                return Err(EventTooLarge);
            }
            if part.ends_with(b"\n") {
                let line = std::mem::take(&mut self.line);
                out.extend(self.read_line(String::from_utf8_lossy(&line).trim_end_matches(['\n', '\r'])));
            }
        }
        Ok(out)
    }

    /// An empty line ends an event. Names, ids and comments are of no interest here.
    fn read_line(&mut self, line: &str) -> Option<String> {
        if line.is_empty() {
            return Some(std::mem::take(&mut self.data)).filter(|data| !data.is_empty());
        }
        if let Some(data) = line.strip_prefix("data:") {
            if !self.data.is_empty() {
                self.data.push('\n');
            }
            self.data.push_str(data.strip_prefix(' ').unwrap_or(data));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_whole_however_the_bytes_are_cut() {
        let text = ": hello\r\n\r\nevent: x\r\ndata: {\"a\": \"ü\"}\r\n\r\ndata:one\ndata: two\n\nid: 3\n\ndata: [DONE]\n\nrest";
        for size in 1..text.len() {
            let mut decoder = SseDecoder::default();
            let events: Vec<_> = text.as_bytes().chunks(size).flat_map(|c| decoder.push(c).unwrap()).collect();
            assert_eq!(events, ["{\"a\": \"ü\"}", "one\ntwo", "[DONE]"], "in pieces of {size}");
        }
    }

    #[test]
    fn an_endless_line_is_an_error() {
        let mut decoder = SseDecoder::default();
        let piece = vec![b'x'; 1 << 20];
        assert!((0..40).any(|_| decoder.push(&piece).is_err()));
    }
}
