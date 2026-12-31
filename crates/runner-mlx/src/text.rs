//! Converts between text and tokens with the model's own `tokenizer.json`.

use crate::config::token_ids;
use crate::{MlxError, Result};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// Tokens that end a turn in the supported model families. They count only if the
/// tokenizer marks them as special.
const END_TOKENS: [&str; 6] = ["<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|endoftext|>", "<|end_of_text|>", "</s>"];

/// Special tokens that stay visible, because they mark reasoning, tool calls or channels in
/// a model's output. Everything else that a tokenizer marks as special is hidden.
pub const MARKERS: [&str; 24] = [
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[CALL_ID]",
    "<|python_tag|>",
    "<|channel>",
    "<channel|>",
    "<|start|>",
    "<|channel|>",
    "<|constrain|>",
    "<|message|>",
    "<|end|>",
    "<|call|>",
    "<|return|>",
];

#[derive(Clone)]
pub struct TextCodec {
    tokenizer: Tokenizer,
    end_tokens: BTreeSet<u32>,
    hidden_tokens: Arc<BTreeSet<u32>>,
}

fn failed(error: impl std::fmt::Display) -> MlxError {
    MlxError::Tokenizer(error.to_string())
}

impl TextCodec {
    /// Reads the tokenizer in a model folder. `end_tokens` are the ones `config.json` names;
    /// those from the other files are added.
    pub fn open(dir: &Path, end_tokens: &[u32]) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let tokenizer = tokenizers::from_file(&path).map_err(|e| failed(format!("{}: {e}", path.display())))?;

        let mut hidden_tokens = BTreeSet::new();
        for (id, token) in tokenizer.get_added_vocabulary().get_added_tokens_decoder() {
            if token.special && !MARKERS.contains(&token.content.as_str()) {
                hidden_tokens.insert(id);
            }
        }
        let mut end_tokens: BTreeSet<u32> = end_tokens.iter().copied().collect();
        end_tokens.extend(token_ids(&read_json(&dir.join("generation_config.json"))?["eos_token_id"]));
        let settings = read_json(&dir.join("tokenizer_config.json"))?;
        end_tokens.extend(token_name(&settings["eos_token"]).and_then(|name| tokenizer.token_to_id(name)));
        end_tokens
            .extend(END_TOKENS.iter().filter_map(|t| tokenizer.token_to_id(t)).filter(|id| hidden_tokens.contains(id)));
        Ok(Self { tokenizer, end_tokens, hidden_tokens: Arc::new(hidden_tokens) })
    }

    /// Tokens for `text`. `add_special` adds what the tokenizer puts around plain text, such
    /// as a start token. Leave it off for a rendered chat template, which has its own.
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        // A length limit saved in the file must never cut a prompt without notice.
        let options =
            EncodeOptions::default().with_add_special_tokens(add_special).without_padding().without_truncation();
        let encoded = self.tokenizer.encode(text, &options).wait().map_err(failed)?;
        Ok(encoded.first().map(|e| e.ids().to_vec()).unwrap_or_default())
    }

    /// Text for `tokens`, with control tokens left out.
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let visible: Vec<u32> = tokens.iter().copied().filter(|t| !self.hidden_tokens.contains(t)).collect();
        self.tokenizer.decode(&visible, &DecodeOptions::keep_specials()).map_err(failed)
    }

    /// Starts decoding a sequence token by token.
    pub fn decoder(&self) -> TextDecoder {
        TextDecoder { codec: self.clone(), context: Vec::new(), context_text: String::new(), pending: Vec::new() }
    }

    /// True if the model uses this token to say that it is done.
    pub fn is_end(&self, token: u32) -> bool {
        self.end_tokens.contains(&token)
    }

    pub fn end_tokens(&self) -> impl Iterator<Item = u32> + '_ {
        self.end_tokens.iter().copied()
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }
}

/// Reads an optional JSON file. A missing one is the same as an empty one.
pub(crate) fn read_json(path: &Path) -> Result<Value> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| failed(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Value::Null),
        Err(e) => Err(failed(format!("{}: {e}", path.display()))),
    }
}

/// Special tokens are saved as plain text or as an object with a `content` field.
pub(crate) fn token_name(value: &Value) -> Option<&str> {
    value.as_str().or_else(|| value["content"].as_str())
}

/// Turns tokens into text as they arrive. Text is held back while a character is
/// incomplete, because one character can span several tokens.
pub struct TextDecoder {
    codec: TextCodec,
    /// The tokens before `pending`. Some tokenizers write a token differently at the start.
    context: Vec<u32>,
    context_text: String,
    pending: Vec<u32>,
}

/// A character has at most four bytes, so more tokens than this cannot be one that is
/// still incomplete.
const MAX_PENDING: usize = 4;

impl TextDecoder {
    /// Adds a token and returns the text that is now complete, which may be empty.
    pub fn push(&mut self, token: u32) -> Result<String> {
        if self.codec.hidden_tokens.contains(&token) {
            return Ok(String::new());
        }
        self.pending.push(token);
        self.take(self.pending.len() > MAX_PENDING)
    }

    /// Returns the text that was held back. An incomplete character becomes `U+FFFD`.
    pub fn finish(&mut self) -> Result<String> {
        self.take(true)
    }

    fn take(&mut self, even_if_incomplete: bool) -> Result<String> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        let all: Vec<u32> = self.context.iter().chain(&self.pending).copied().collect();
        let text = self.codec.decode(&all)?;
        if text.ends_with(char::REPLACEMENT_CHARACTER) && !even_if_incomplete {
            return Ok(String::new());
        }
        let new = text.strip_prefix(self.context_text.as_str()).map(str::to_owned);
        self.context = std::mem::take(&mut self.pending);
        self.context_text = self.codec.decode(&self.context)?;
        // A decoder that rewrites earlier text cannot be streamed exactly. The text of the
        // new tokens alone is then the closest answer.
        Ok(new.unwrap_or_else(|| self.context_text.clone()))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    /// A byte-level tokenizer without merges: every byte is one token, and its ID is its
    /// position in the byte alphabet.
    pub(crate) fn write_byte_tokenizer(dir: &Path, special: &[&str]) {
        // Bytes that are not printable are written as characters from U+0100 on.
        let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let mut next = 0x100;
        let mut vocab = serde_json::Map::new();
        for byte in 0..=255u8 {
            let c = if printable(byte) {
                char::from(byte)
            } else {
                next += 1;
                char::from_u32(next - 1).unwrap()
            };
            vocab.insert(c.to_string(), json!(byte));
        }
        let added: Vec<Value> = special
            .iter()
            .enumerate()
            .map(|(i, content)| {
                json!({"id": 256 + i, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                       "normalized": false, "special": true})
            })
            .collect();
        let byte_level =
            json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        let file = json!({
            "version": "1.0", "truncation": {"direction": "Right", "max_length": 4, "strategy": "LongestFirst", "stride": 0},
            "padding": null, "added_tokens": added, "normalizer": null, "pre_tokenizer": byte_level,
            "post_processor": null, "decoder": byte_level,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": vocab, "merges": []}
        });
        std::fs::write(dir.join("tokenizer.json"), file.to_string()).unwrap();
    }

    fn codec(special: &[&str]) -> TextCodec {
        let dir = tempfile::tempdir().unwrap();
        write_byte_tokenizer(dir.path(), special);
        TextCodec::open(dir.path(), &[]).unwrap()
    }

    #[test]
    fn long_text_is_not_cut_by_a_limit_in_the_file() {
        let codec = codec(&[]);
        let tokens = codec.encode("eight ch", false).unwrap();
        assert_eq!(tokens, "eight ch".bytes().map(u32::from).collect::<Vec<_>>());
        assert_eq!(codec.decode(&tokens).unwrap(), "eight ch");
    }

    #[test]
    fn streaming_never_splits_a_character() {
        let codec = codec(&[]);
        let mut decoder = codec.decoder();
        let text = "é→🦀 ok";
        let mut out = String::new();
        for token in codec.encode(text, false).unwrap() {
            let piece = decoder.push(token).unwrap();
            assert!(!piece.contains(char::REPLACEMENT_CHARACTER));
            out.push_str(&piece);
        }
        assert_eq!(out + &decoder.finish().unwrap(), text);
    }

    #[test]
    fn broken_bytes_come_out_instead_of_blocking_the_stream() {
        let codec = codec(&[]);
        let mut decoder = codec.decoder();
        assert_eq!(decoder.push(0xF0).unwrap(), "");
        assert_eq!(decoder.finish().unwrap(), "\u{FFFD}");
        let mut out = String::new();
        for _ in 0..12 {
            out.push_str(&decoder.push(0xF0).unwrap());
        }
        out.push_str(&decoder.push(u32::from(b'x')).unwrap());
        assert!(out.starts_with('\u{FFFD}') && out.ends_with('x'), "{out:?}");
    }

    #[test]
    fn control_tokens_are_hidden_but_markers_are_not() {
        let codec = codec(&["<|im_end|>", "[TOOL_CALLS]"]);
        let mut decoder = codec.decoder();
        let out: String = [97, 256, 257, 98].iter().map(|t| decoder.push(*t).unwrap()).collect();
        assert_eq!(out, "a[TOOL_CALLS]b");
        assert_eq!(codec.decode(&[97, 256, 257, 98]).unwrap(), "a[TOOL_CALLS]b");
    }

    #[test]
    fn end_tokens_are_collected_from_all_files() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_tokenizer(dir.path(), &["<|im_end|>", "<stop>", "<|other|>"]);
        std::fs::write(dir.path().join("generation_config.json"), r#"{"eos_token_id": [5, 6]}"#).unwrap();
        std::fs::write(dir.path().join("tokenizer_config.json"), r#"{"eos_token": {"content": "<stop>"}}"#).unwrap();
        let codec = TextCodec::open(dir.path(), &[4]).unwrap();
        assert_eq!(codec.end_tokens().collect::<Vec<_>>(), [4, 5, 6, 256, 257]);
        assert!(codec.is_end(256) && !codec.is_end(258));
    }

    #[test]
    fn a_missing_or_broken_file_is_reported_with_its_path() {
        let dir = tempfile::tempdir().unwrap();
        assert!(TextCodec::open(dir.path(), &[]).err().unwrap().to_string().contains("tokenizer.json"));
        write_byte_tokenizer(dir.path(), &[]);
        std::fs::write(dir.path().join("generation_config.json"), "{").unwrap();
        assert!(TextCodec::open(dir.path(), &[]).err().unwrap().to_string().contains("generation_config.json"));
    }
}
