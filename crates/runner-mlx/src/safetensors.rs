//! Finds the tensors in a model's safetensors files, and writes files with only some of them.
//!
//! A file is a table of contents in JSON, followed by the bytes of all tensors. The bytes are
//! never interpreted here, so this works on every system and needs little memory, however
//! large a model is.

use crate::{MlxError, Result};
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// No table of contents is larger than this. The largest ones have a few hundred kilobytes.
pub const MAX_TABLE: u64 = 100 << 20;
/// How much is copied at once.
const CHUNK: usize = 1 << 20;

/// One tensor in a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub file: PathBuf,
    /// Where its bytes begin in the file.
    pub offset: u64,
    pub bytes: u64,
}

fn failed(path: &Path) -> impl Fn(String) -> MlxError + '_ {
    move |reason| MlxError::Model { path: path.to_owned(), reason }
}

/// The files of a model that hold at least one of the tensors to `keep`. A model without an
/// index has a single file.
pub(crate) fn weight_files(dir: &Path, keep: impl Fn(&str) -> bool) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    let failed = failed(&index);
    let single = dir.join("model.safetensors");
    let text = match std::fs::read(&index) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && single.is_file() => return Ok(vec![single]),
        Err(e) => return Err(failed(e.to_string())),
    };
    let value: Value = serde_json::from_slice(&text).map_err(|e| failed(e.to_string()))?;
    let map = value["weight_map"].as_object().ok_or_else(|| failed("has no weight_map".into()))?;
    // A set, because each file is named once for every tensor in it.
    let names: BTreeSet<&str> = map.values().filter_map(Value::as_str).collect();
    if names.is_empty() {
        return Err(failed("names no files".into()));
    }
    for name in &names {
        // The index comes with the download. Never let it point outside its folder.
        let plain = Path::new(name).file_name().is_some_and(|file| file == *name);
        if !plain || name.contains('\\') || !name.ends_with(".safetensors") {
            return Err(failed(format!("names an invalid file `{name}`")));
        }
    }
    let needed: BTreeSet<&str> =
        map.iter().filter(|(tensor, _)| keep(tensor)).filter_map(|(_, file)| file.as_str()).collect();
    Ok(needed.into_iter().map(|name| dir.join(name)).collect())
}

/// Lists the tensors to `keep`, in the order in which they are stored. Fails if a file is
/// damaged, or does not have all the data its table describes.
pub fn stored_tensors(dir: &Path, keep: impl Fn(&str) -> bool) -> Result<Vec<StoredTensor>> {
    let mut found = Vec::new();
    let mut names = HashSet::new();
    for path in weight_files(dir, &keep)? {
        let first = found.len();
        for tensor in read_table(&path)?.into_iter().filter(|tensor| keep(&tensor.name)) {
            if !names.insert(tensor.name.clone()) {
                return Err(MlxError::Weights(format!("`{}` is stored more than once", tensor.name)));
            }
            found.push(tensor);
        }
        found[first..].sort_by_key(|tensor| tensor.offset);
    }
    Ok(found)
}

fn read_table(path: &Path) -> Result<Vec<StoredTensor>> {
    let failed = failed(path);
    let mut file = File::open(path).map_err(|e| failed(e.to_string()))?;
    let len = file.metadata().map_err(|e| failed(e.to_string()))?.len();
    let (header, data) = read_header(&mut file, len).map_err(&failed)?;
    let tensors = header.into_iter().filter(|(name, _)| name != "__metadata__");
    let tensor = |(name, entry): (String, Value)| {
        let number = |value: &Value| value.as_u64().unwrap_or_default();
        let (start, end) = (number(&entry["data_offsets"][0]), number(&entry["data_offsets"][1]));
        StoredTensor {
            name,
            dtype: entry["dtype"].as_str().unwrap_or_default().to_owned(),
            shape: entry["shape"].as_array().into_iter().flatten().map(number).collect(),
            file: path.to_owned(),
            offset: data + start,
            bytes: end - start,
        }
    };
    Ok(tensors.map(tensor).collect())
}

/// Checks that a safetensors file holds all the data its header describes. MLX reads the
/// data later, from another thread, where a file that is too short goes unnoticed.
pub fn check_file(path: &Path) -> Result<()> {
    read_table(path).map(drop)
}

/// Like [`check_file`], for a file in memory.
pub fn check_bytes(bytes: &[u8]) -> Result<()> {
    let checked = read_header(&mut std::io::Cursor::new(bytes), bytes.len() as u64);
    checked.map(drop).map_err(MlxError::Snapshot)
}

/// Reads and checks the table of contents of a file with `len` bytes. Also returns where the
/// data begins, from which the offsets in the table count.
fn read_header(source: &mut (impl Read + Seek), len: u64) -> Result<(Map<String, Value>, u64), String> {
    let damaged = |e: std::io::Error| format!("the file is damaged: {e}");
    let mut size = [0; 8];
    source.read_exact(&mut size).map_err(damaged)?;
    let size = u64::from_le_bytes(size);
    let data = len.checked_sub(8).and_then(|rest| rest.checked_sub(size)).ok_or("the file is cut off in its header")?;
    if size > MAX_TABLE {
        return Err("the header is far too long".into());
    }
    let mut header = vec![0; usize::try_from(size).map_err(|e| e.to_string())?];
    source.read_exact(&mut header).map_err(damaged)?;
    source.seek(SeekFrom::Start(0)).map_err(damaged)?;
    let header: Value = serde_json::from_slice(&header).map_err(|e| format!("the header is damaged: {e}"))?;
    let Value::Object(header) = header else { return Err("the header is not a table".into()) };
    for (name, entry) in &header {
        if name == "__metadata__" {
            continue;
        }
        let bytes = match entry["dtype"].as_str() {
            Some("BOOL" | "U8" | "I8") => 1,
            Some("U16" | "I16" | "F16" | "BF16") => 2,
            Some("U32" | "I32" | "F32") => 4,
            Some("U64" | "I64" | "F64" | "C64") => 8,
            other => return Err(format!("`{name}` has the unknown type {other:?}")),
        };
        let expected = entry["shape"]
            .as_array()
            .and_then(|shape| shape.iter().try_fold(bytes, |n: u64, d| n.checked_mul(d.as_u64()?)));
        let offsets = (entry["data_offsets"][0].as_u64(), entry["data_offsets"][1].as_u64());
        let (Some(expected), (Some(start), Some(end))) = (expected, offsets) else {
            return Err(format!("`{name}` is described incorrectly"));
        };
        if end.checked_sub(start) != Some(expected) {
            return Err(format!("`{name}` does not have the size its shape needs"));
        }
        if end > data {
            return Err(format!("the file is cut off: `{name}` ends {} bytes after it", end - data));
        }
    }
    Ok((header, 8 + size))
}

/// A safetensors file with some of a model's tensors, that is yet to be written.
pub struct Slice {
    header: Vec<u8>,
    tensors: Vec<StoredTensor>,
}

impl Slice {
    /// Reads the tables of a model's files, and none of the weights.
    pub fn plan(dir: &Path, keep: impl Fn(&str) -> bool) -> Result<Self> {
        let tensors = stored_tensors(dir, keep)?;
        let mut table = Map::new();
        let mut end = 0;
        for tensor in &tensors {
            let start = end;
            end += tensor.bytes;
            let entry = json!({"dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": [start, end]});
            table.insert(tensor.name.clone(), entry);
        }
        let mut table = Value::Object(table).to_string().into_bytes();
        // The data begins at a multiple of eight, as in files that others write.
        table.resize(table.len().next_multiple_of(8), b' ');
        let mut header = (table.len() as u64).to_le_bytes().to_vec();
        header.append(&mut table);
        Ok(Self { header, tensors })
    }

    /// The size of the file.
    pub fn total_bytes(&self) -> u64 {
        self.header.len() as u64 + self.tensors.iter().map(|tensor| tensor.bytes).sum::<u64>()
    }

    /// Writes the file. Only a small piece of it is in memory at any time.
    pub fn write(&self, writer: &mut impl Write) -> Result<()> {
        let unwritten = |e: std::io::Error| MlxError::Remote(format!("the weights could not be passed on: {e}"));
        writer.write_all(&self.header).map_err(unwritten)?;
        let mut open: Option<(&Path, File)> = None;
        let mut buffer = vec![0; CHUNK];
        for tensor in &self.tensors {
            let unread = |e: std::io::Error| failed(&tensor.file)(e.to_string());
            let file = match open.take().filter(|(path, _)| *path == tensor.file) {
                Some((_, file)) => file,
                None => File::open(&tensor.file).map_err(unread)?,
            };
            let (_, file) = open.insert((&tensor.file, file));
            file.seek(SeekFrom::Start(tensor.offset)).map_err(unread)?;
            let mut left = tensor.bytes;
            while left > 0 {
                let piece = &mut buffer[..usize::try_from(left).unwrap_or(CHUNK).min(CHUNK)];
                file.read_exact(piece).map_err(unread)?;
                writer.write_all(piece).map_err(unwritten)?;
                left -= piece.len() as u64;
            }
        }
        writer.flush().map_err(unwritten)
    }
}

/// Writes a safetensors file with the tensors of a model that are to `keep`, and returns its
/// size.
pub fn write_sliced_safetensors(dir: &Path, keep: impl Fn(&str) -> bool, writer: &mut impl Write) -> Result<u64> {
    let slice = Slice::plan(dir, keep)?;
    slice.write(writer)?;
    Ok(slice.total_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::is_in_stage;

    fn container(header: &str, data: usize) -> Vec<u8> {
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header.as_bytes());
        out.resize(out.len() + data, 0);
        out
    }

    #[test]
    fn incomplete_files_are_noticed() {
        let good = r#"{"__metadata__": {"a": "b"}, "x": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]}}"#;
        check_bytes(&container(good, 12)).unwrap();
        for (header, data, reason) in [
            (good, 11, "cut off"),
            (r#"{"x": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 12]}}"#, 12, "size"),
            (r#"{"x": {"dtype": "Q4", "shape": [2], "data_offsets": [0, 1]}}"#, 1, "unknown type"),
            (
                r#"{"x": {"dtype": "U8", "shape": [4294967296, 4294967296, 2], "data_offsets": [0, 0]}}"#,
                0,
                "incorrectly",
            ),
            (r#"{"x": {"dtype": "U8", "shape": [1], "data_offsets": [2, 1]}}"#, 9, "size"),
            ("{", 0, "header is damaged"),
        ] {
            let error = check_bytes(&container(header, data)).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
        assert!(check_bytes(&u64::MAX.to_le_bytes()).is_err());
        assert!(check_bytes(b"abc").is_err());
    }

    #[test]
    fn the_index_cannot_name_files_elsewhere() {
        let dir = tempfile::tempdir().unwrap();
        let files = |map: &str| {
            std::fs::write(dir.path().join("model.safetensors.index.json"), format!(r#"{{"weight_map": {map}}}"#))
                .unwrap();
            weight_files(dir.path(), |_| true)
        };
        let found = files(r#"{"a": "2.safetensors", "b": "1.safetensors", "c": "2.safetensors"}"#).unwrap();
        assert_eq!(found, [dir.path().join("1.safetensors"), dir.path().join("2.safetensors")]);
        assert_eq!(weight_files(dir.path(), |name| name == "b").unwrap(), [dir.path().join("1.safetensors")]);
        for name in ["../x.safetensors", "/x.safetensors", "a/x.safetensors", "a\\\\x.safetensors", "x.bin", ""] {
            assert!(files(&format!(r#"{{"a": "{name}"}}"#)).is_err(), "{name}");
            // Also if nobody needs what is in there.
            assert!(weight_files(dir.path(), |_| false).is_err(), "{name}");
        }
        assert!(files("{}").is_err());
    }

    /// Four layers with two tensors each and an embedding, in as many files as there are names.
    /// Every tensor is filled with a number of its own.
    fn write_model(dir: &Path, files: &[&str]) -> Vec<(String, Vec<u8>)> {
        let mut tensors = vec![("model.embed_tokens.weight".to_owned(), vec![99; 64])];
        for layer in 0..4u8 {
            tensors.push((format!("model.layers.{layer}.input_layernorm.weight"), vec![layer * 2 + 1; 8]));
            tensors.push((format!("model.layers.{layer}.mlp.up_proj.weight"), vec![layer * 2 + 2; CHUNK + 12]));
        }
        let mut map = Map::new();
        for (n, file) in files.iter().enumerate() {
            let (mut header, mut data) = (Map::new(), Vec::<u8>::new());
            for (name, bytes) in tensors.iter().skip(n).step_by(files.len()) {
                let start = data.len();
                data.extend(bytes);
                let shape = [2, bytes.len() / 4];
                let entry = json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]});
                header.insert(name.clone(), entry);
                map.insert(name.clone(), json!(file));
            }
            // The order in the table says nothing about the order of the data.
            let header: Map<String, Value> = header.into_iter().rev().collect();
            let mut out = container(&Value::Object(header).to_string(), 0);
            out.extend(data);
            std::fs::write(dir.join(file), out).unwrap();
        }
        if files.len() > 1 {
            let index = json!({"weight_map": map}).to_string();
            std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        }
        tensors
    }

    #[test]
    fn a_slice_is_a_complete_file_with_the_same_bytes() {
        for files in [&["model.safetensors"][..], &["a.safetensors", "b.safetensors", "c.safetensors"]] {
            let (from, to) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            let tensors = write_model(from.path(), files);
            let keep = |name: &str| is_in_stage(name, &(1..3));
            let mut out = Vec::new();
            let size = write_sliced_safetensors(from.path(), keep, &mut out).unwrap();
            assert_eq!((size, size), (out.len() as u64, Slice::plan(from.path(), keep).unwrap().total_bytes()));
            let table = u64::from_le_bytes(out[..8].try_into().unwrap());
            assert_eq!(table % 8, 0, "the data is aligned");

            std::fs::write(to.path().join("model.safetensors"), &out).unwrap();
            check_file(&to.path().join("model.safetensors")).unwrap();
            let mut found = stored_tensors(to.path(), |_| true).unwrap();
            found.sort_by(|a, b| a.name.cmp(&b.name));
            let expected: Vec<_> = tensors.iter().filter(|(name, _)| keep(name)).collect();
            assert_eq!((found.len(), expected.len()), (4, 4));
            for (tensor, (name, bytes)) in found.iter().zip(expected) {
                assert_eq!((&tensor.name, tensor.dtype.as_str()), (name, "BF16"));
                assert_eq!(tensor.shape, [2, bytes.len() as u64 / 4]);
                assert_eq!(&out[tensor.offset as usize..][..tensor.bytes as usize], bytes, "{name}");
            }
        }
    }

    #[test]
    fn files_without_a_needed_tensor_are_not_even_opened() {
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path(), &["a.safetensors", "b.safetensors", "c.safetensors"]);
        let keep = |name: &str| name == "model.layers.0.input_layernorm.weight";
        std::fs::remove_file(dir.path().join("a.safetensors")).unwrap();
        std::fs::write(dir.path().join("c.safetensors"), "damaged").unwrap();
        assert_eq!(stored_tensors(dir.path(), keep).unwrap().len(), 1);
        assert!(stored_tensors(dir.path(), |_| true).is_err());
    }

    #[test]
    fn a_reader_that_goes_away_ends_the_writing() {
        struct Closed(usize);
        impl Write for Closed {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0 = self.0.checked_sub(bytes.len()).ok_or(std::io::ErrorKind::BrokenPipe)?;
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        write_model(dir.path(), &["model.safetensors"]);
        let error = write_sliced_safetensors(dir.path(), |_| true, &mut Closed(CHUNK * 2)).unwrap_err();
        assert!(matches!(error, MlxError::Remote(_)), "{error}");
    }
}
