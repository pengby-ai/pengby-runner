//! Rules for file names that come from a server or an imported folder.

use crate::{Result, StoreError};
use std::path::{Component, Path, PathBuf};

/// File types a model may consist of. Everything else is left behind.
const DATA_EXTENSIONS: &[&str] = &["gguf", "safetensors", "json", "jinja", "txt", "model", "tiktoken", "md"];

/// True for Python sources and byte code in any spelling.
pub fn is_python(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [".py", ".pyc", ".pyo", ".pyd", ".pyw", ".pyi", ".ipynb"].iter().any(|ext| lower.ends_with(ext))
}

/// True if the runner has a use for this file. Scripts, pickles and programs never pass.
pub fn is_model_data(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name);
    if base.starts_with('.') {
        return false;
    }
    match base.rsplit_once('.') {
        Some((_, extension)) => DATA_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()),
        None => base.starts_with("LICENSE") || base.starts_with("NOTICE"),
    }
}

/// Accepts a relative name only if it leads down from where it starts, and if every system can
/// have a file with that name. Libraries are moved and sent between computers.
pub(crate) fn plain_name(name: &str) -> Result<&Path> {
    let relative = Path::new(name);
    let refused = name.is_empty()
        || name.contains(['\\', ':', '<', '>', '"', '|', '?', '*'])
        || name.chars().any(char::is_control)
        || name.split('/').any(|part| part.is_empty() || part.ends_with(['.', ' ']) || is_device(part))
        || !relative.components().all(|c| matches!(c, Component::Normal(_)));
    if refused { Err(StoreError::UnsafePath(name.to_owned())) } else { Ok(relative) }
}

/// Windows gives these names to devices in every folder, with any extension. Writing to `aux.json`
/// would not create a file.
fn is_device(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end().to_ascii_uppercase();
    let is_port = |port: &str| {
        let mut number = port.chars();
        matches!((number.next(), number.next()), (Some('1'..='9' | '¹' | '²' | '³'), None))
    };
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
        || ["COM", "LPT"].iter().any(|kind| stem.strip_prefix(kind).is_some_and(is_port))
}

/// A path as people write it. Windows puts `\\?\` in front of a path once links in it are resolved.
pub fn readable(path: &Path) -> String {
    let path = path.display().to_string();
    match path.strip_prefix(r"\\?\") {
        Some(share) if share.starts_with(r"UNC\") => format!(r"\\{}", &share[4..]),
        // Other names behind the prefix, such as volume numbers, mean nothing without it.
        Some(plain) if plain.as_bytes().get(1) == Some(&b':') => plain.to_owned(),
        _ => path,
    }
}

/// Joins an untrusted relative name onto `base`, or fails if the result could be outside it.
///
/// Links are checked too: every directory on the way that already exists must really be
/// inside `base`, and the target itself must not be a link.
pub fn safe_join(base: &Path, name: &str) -> Result<PathBuf> {
    let refuse = || StoreError::UnsafePath(name.to_owned());
    let target = base.join(plain_name(name)?);
    if let Ok(real_base) = base.canonicalize() {
        let parent = target.parent().and_then(|p| p.ancestors().find(|p| p.exists()));
        let real_parent = parent.and_then(|p| p.canonicalize().ok()).ok_or_else(refuse)?;
        if !real_parent.starts_with(&real_base) {
            return Err(refuse());
        }
    }
    if target.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(refuse());
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traversal_in_any_form_is_refused() {
        let base = tempfile::tempdir().unwrap();
        for name in [
            "",
            ".",
            "..",
            "../x",
            "a/../x",
            "a/../../x",
            "/etc/passwd",
            "a//b",
            "a/./b",
            "..\\x",
            "C:\\x",
            "C:x",
            "a\0b",
            "a\nb",
            "a/",
            "./a",
            "a<b",
            "a>b",
            "say \"hi\".json",
            "a|b",
            "what?.gguf",
            "*.gguf",
            "model.gguf.",
            "model.gguf ",
            "folder /config.json",
            "folder./config.json",
            "aux.json",
            "NUL",
            "sub/Com1.tar.json",
            "lpt³.txt",
            "con .txt",
        ] {
            assert!(matches!(safe_join(base.path(), name), Err(StoreError::UnsafePath(_))), "{name:?}");
        }
        for name in ["model.gguf", "sub/dir/config.json", "..hidden", "a..b", "com10.json", "console.txt", "aux-1.gguf"]
        {
            assert_eq!(safe_join(base.path(), name).unwrap(), base.path().join(name));
        }
    }

    #[test]
    fn resolved_windows_paths_are_shown_the_usual_way() {
        for (path, shown) in [
            (r"\\?\C:\Models\a.gguf", r"C:\Models\a.gguf"),
            (r"\\?\UNC\nas\models\a.gguf", r"\\nas\models\a.gguf"),
            (r"\\?\Volume{b75e2c83}\a.gguf", r"\\?\Volume{b75e2c83}\a.gguf"),
            (r"C:\Models", r"C:\Models"),
            ("/models/größe.gguf", "/models/größe.gguf"),
        ] {
            assert_eq!(readable(Path::new(path)), shown);
        }
    }

    #[cfg(unix)]
    #[test]
    fn links_out_of_the_directory_are_refused() {
        let base = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), base.path().join("escape")).unwrap();
        std::os::unix::fs::symlink(outside.path().join("f"), base.path().join("file.json")).unwrap();
        assert!(safe_join(base.path(), "escape/config.json").is_err());
        assert!(safe_join(base.path(), "escape/new/config.json").is_err());
        assert!(safe_join(base.path(), "file.json").is_err());
    }

    #[test]
    fn only_model_data_is_accepted() {
        for name in ["a.gguf", "x/model.safetensors", "chat_template.jinja", "README.md", "LICENSE", "merges.txt"] {
            assert!(is_model_data(name), "{name}");
        }
        for name in
            ["modeling.py", "A.PY", "x.pyc", "run.sh", "pytorch_model.bin", "x.pkl", ".gitattributes", "tool.so"]
        {
            assert!(!is_model_data(name), "{name}");
        }
        assert!(is_python("Modeling_X.PY") && is_python("x.pyc") && !is_python("copy.json"));
    }
}
