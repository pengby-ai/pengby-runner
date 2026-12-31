//! Joins bytes to text without splitting characters.

/// Tokens of some models end in the middle of a character. This holds such bytes back
/// until the rest arrives.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    held: Vec<u8>,
}

impl Utf8Stream {
    /// Adds bytes and returns all complete text. Bytes that cannot be part of any character
    /// become `U+FFFD`.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.held.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest = self.held.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    out.push_str(text);
                    self.held.clear();
                    return out;
                }
                Err(error) => {
                    let (valid, tail) = rest.split_at(error.valid_up_to());
                    out.push_str(&String::from_utf8_lossy(valid));
                    let Some(broken) = error.error_len() else {
                        // The last character is incomplete, but fine so far.
                        self.held = tail.to_vec();
                        return out;
                    };
                    out.push(char::REPLACEMENT_CHARACTER);
                    rest = &tail[broken..];
                }
            }
        }
    }

    /// Ends the stream. An incomplete character becomes `U+FFFD`.
    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.held)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn characters_arrive_whole_however_the_bytes_are_cut() {
        let text = "aé→🦀ñ";
        for size in 1..6 {
            let mut stream = Utf8Stream::default();
            let mut out = String::new();
            for chunk in text.as_bytes().chunks(size) {
                out.push_str(&stream.push(chunk));
                assert!(text.starts_with(&out), "{out}");
            }
            assert_eq!((out.as_str(), stream.finish().as_str()), (text, ""));
        }
    }

    #[test]
    fn broken_bytes_are_replaced_once_that_is_certain() {
        let mut stream = Utf8Stream::default();
        assert_eq!(stream.push(b"a\xFFb\xF0\x9F"), "a\u{FFFD}b");
        assert_eq!(stream.push(b"x"), "\u{FFFD}x");
        assert_eq!(stream.push(b"\xE2\x86"), "");
        assert_eq!(stream.finish(), "\u{FFFD}");
        assert_eq!(stream.finish(), "");
    }
}
