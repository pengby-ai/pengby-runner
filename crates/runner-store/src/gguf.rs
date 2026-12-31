//! Reads the header of a GGUF file: enough to name a model without loading it.

use crate::{Result, StoreError};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// The scalar metadata of one GGUF file. Arrays, such as the vocabulary, are skipped.
#[derive(Debug, Clone, Default)]
pub struct GgufHeader {
    pub tensor_count: u64,
    numbers: HashMap<String, u64>,
    texts: HashMap<String, String>,
}

/// Longest string worth keeping. Chat templates are the largest values that matter.
const MAX_TEXT: u64 = 4 << 20;
const MAX_ENTRIES: u64 = 100_000;

impl GgufHeader {
    pub fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(StoreError::io(path))?;
        let mut reader = Reader { inner: BufReader::with_capacity(1 << 16, file) };
        reader.header().map_err(|reason| StoreError::InvalidModel { path: path.to_path_buf(), reason })
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        self.texts.get(key).map(String::as_str)
    }

    pub fn number(&self, key: &str) -> Option<u64> {
        self.numbers.get(key).copied()
    }

    pub fn architecture(&self) -> Option<&str> {
        self.text("general.architecture")
    }

    pub fn context_length(&self) -> Option<u32> {
        let key = format!("{}.context_length", self.architecture()?);
        self.number(&key).and_then(|n| u32::try_from(n).ok())
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.text("tokenizer.chat_template")
    }

    /// The quantization name for `general.file_type`.
    pub fn quantization(&self) -> Option<&'static str> {
        Some(match self.number("general.file_type")? {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            7 => "Q8_0",
            8 => "Q5_0",
            9 => "Q5_1",
            10 => "Q2_K",
            11 => "Q3_K_S",
            12 => "Q3_K_M",
            13 => "Q3_K_L",
            14 => "Q4_K_S",
            15 => "Q4_K_M",
            16 => "Q5_K_S",
            17 => "Q5_K_M",
            18 => "Q6_K",
            32 => "BF16",
            _ => return None,
        })
    }
}

struct Reader {
    inner: BufReader<File>,
}

type Parsed<T> = std::result::Result<T, String>;

impl Reader {
    fn bytes<const N: usize>(&mut self) -> Parsed<[u8; N]> {
        let mut buffer = [0; N];
        self.inner.read_exact(&mut buffer).map_err(|_| "the header is cut short".to_owned())?;
        Ok(buffer)
    }

    fn u32(&mut self) -> Parsed<u32> {
        self.bytes().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Parsed<u64> {
        self.bytes().map(u64::from_le_bytes)
    }

    fn string(&mut self) -> Parsed<String> {
        let len = self.u64()?;
        if len > MAX_TEXT {
            return Err(format!("a string claims {len} bytes"));
        }
        let mut buffer = vec![0; len as usize];
        self.inner.read_exact(&mut buffer).map_err(|_| "the header is cut short".to_owned())?;
        Ok(String::from_utf8_lossy(&buffer).into_owned())
    }

    fn skip(&mut self, bytes: u64) -> Parsed<()> {
        let offset = i64::try_from(bytes).map_err(|_| "a length is out of range".to_owned())?;
        self.inner.seek(SeekFrom::Current(offset)).map(|_| ()).map_err(|e| e.to_string())
    }

    fn header(&mut self) -> Parsed<GgufHeader> {
        if &self.bytes::<4>()? != b"GGUF" {
            return Err("this is not a GGUF file".into());
        }
        let version = self.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("GGUF version {version} is not supported"));
        }
        let mut header = GgufHeader { tensor_count: self.u64()?, ..GgufHeader::default() };
        let entries = self.u64()?;
        if entries > MAX_ENTRIES {
            return Err(format!("the header claims {entries} entries"));
        }
        for _ in 0..entries {
            let key = self.string()?;
            let kind = self.u32()?;
            match kind {
                8 => {
                    let text = self.string()?;
                    header.texts.insert(key, text);
                }
                9 => self.skip_array(0)?,
                _ => {
                    if let Some(number) = self.scalar(kind)? {
                        header.numbers.insert(key, number);
                    }
                }
            }
        }
        Ok(header)
    }

    /// Reads a scalar. Negative numbers and floats are consumed but not returned.
    fn scalar(&mut self, kind: u32) -> Parsed<Option<u64>> {
        Ok(match kind {
            0 | 7 => Some(self.bytes::<1>()?[0].into()),
            1 => u64::try_from(i8::from_le_bytes(self.bytes()?)).ok(),
            2 => Some(u16::from_le_bytes(self.bytes()?).into()),
            3 => u64::try_from(i16::from_le_bytes(self.bytes()?)).ok(),
            4 => Some(self.u32()?.into()),
            5 => u64::try_from(i32::from_le_bytes(self.bytes()?)).ok(),
            6 => self.bytes::<4>().map(|_| None)?,
            10 => Some(self.u64()?),
            11 => u64::try_from(i64::from_le_bytes(self.bytes()?)).ok(),
            12 => self.bytes::<8>().map(|_| None)?,
            _ => return Err(format!("unknown value type {kind}")),
        })
    }

    fn skip_array(&mut self, depth: u32) -> Parsed<()> {
        let kind = self.u32()?;
        let len = self.u64()?;
        let width = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..len {
                    let bytes = self.u64()?;
                    self.skip(bytes)?;
                }
                return Ok(());
            }
            9 if depth < 4 => {
                for _ in 0..len {
                    self.skip_array(depth + 1)?;
                }
                return Ok(());
            }
            _ => return Err(format!("unknown array type {kind}")),
        };
        self.skip(len.checked_mul(width).ok_or("an array length is out of range")?)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn put(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    }

    /// Builds a small but valid GGUF header.
    pub(crate) fn sample(architecture: &str) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend(6u64.to_le_bytes());
        for (key, value) in
            [("general.architecture", architecture), ("tokenizer.chat_template", "{% if tools %}<think>{% endif %}")]
        {
            put(&mut out, key);
            out.extend(8u32.to_le_bytes());
            put(&mut out, value);
        }
        put(&mut out, "tokenizer.ggml.tokens");
        out.extend(9u32.to_le_bytes());
        out.extend(8u32.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        put(&mut out, "hello");
        put(&mut out, "world");
        put(&mut out, "tokenizer.ggml.scores");
        out.extend(9u32.to_le_bytes());
        out.extend(6u32.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        out.extend([0u8; 8]);
        for (key, value) in [(format!("{architecture}.context_length"), 40960u32), ("general.file_type".into(), 15)] {
            put(&mut out, &key);
            out.extend(4u32.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
        out
    }

    #[test]
    fn reads_values_that_follow_skipped_arrays() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        std::fs::write(&path, sample("qwen3")).unwrap();
        let header = GgufHeader::read(&path).unwrap();
        assert_eq!(header.architecture(), Some("qwen3"));
        assert_eq!((header.context_length(), header.quantization()), (Some(40960), Some("Q4_K_M")));
        assert!(header.chat_template().unwrap().contains("tools"));
    }

    #[test]
    fn damaged_files_fail_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        let full = sample("qwen3");
        let mut huge = full.clone();
        huge[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        for bytes in [b"PK\x03\x04zip".to_vec(), full[..40].to_vec(), Vec::new(), huge] {
            std::fs::write(&path, bytes).unwrap();
            assert!(matches!(GgufHeader::read(&path), Err(StoreError::InvalidModel { .. })));
        }
    }
}
