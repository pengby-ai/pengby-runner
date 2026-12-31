//! The curated models built into the binary, so the runner works without any registry.

use runner_protocol::manage::{CatalogModel, ModelFormat, ModelVariant};
use std::sync::LazyLock;

static BUILT_IN: LazyLock<Vec<CatalogModel>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../catalog/builtin.json")).expect("the bundled catalog is checked by tests")
});

pub fn built_in() -> &'static [CatalogModel] {
    &BUILT_IN
}

pub fn find(id: &str) -> Option<&'static CatalogModel> {
    built_in().iter().find(|model| model.id.eq_ignore_ascii_case(id))
}

/// Model architectures the native Apple silicon engine implements.
pub const MLX_ARCHITECTURES: &[&str] = &["qwen3", "qwen2", "llama", "mistral"];

/// Picks the files to install: `format` if one is given, otherwise what runs best here.
///
/// Many MLX uploads use an architecture the native engine does not implement. Those models
/// get their GGUF files instead, unless the caller asks for MLX explicitly.
pub fn choose_variant(model: &CatalogModel, format: Option<ModelFormat>, prefer_mlx: bool) -> Option<&ModelVariant> {
    let of = |format| model.variants.iter().find(move |v| v.format == format);
    if let Some(format) = format {
        return of(format);
    }
    of(ModelFormat::Mlx)
        .filter(|v| prefer_mlx && is_native_mlx(v))
        .or_else(|| of(ModelFormat::Gguf))
        .or_else(|| of(ModelFormat::Mlx).filter(|v| is_native_mlx(v)))
}

fn is_native_mlx(variant: &ModelVariant) -> bool {
    MLX_ARCHITECTURES.contains(&variant.architecture.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths;
    use runner_protocol::manage::ModelTier;

    #[test]
    fn holds_the_nineteen_curated_models() {
        let count = |tier| built_in().iter().filter(|m| m.tier == tier).count();
        assert_eq!(built_in().len(), 19);
        assert_eq!(
            [ModelTier::Fast, ModelTier::Balanced, ModelTier::Strong, ModelTier::Embedding].map(count),
            [6, 8, 4, 1]
        );
        let mut ids: Vec<_> = built_in().iter().map(|m| &m.id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 19);
    }

    #[test]
    fn every_entry_is_complete_and_consistent() {
        for model in built_in() {
            assert!(model.parameters > 0 && model.context_length >= 2048 && !model.license.is_empty(), "{}", model.id);
            for variant in &model.variants {
                let context = format!("{} {}", model.id, variant.repo);
                assert_eq!(variant.total_bytes, variant.files.iter().map(|f| f.size).sum::<u64>(), "{context}");
                assert!(variant.revision.len() == 40, "{context}");
                for file in &variant.files {
                    assert!(paths::is_model_data(&file.name), "{context} {}", file.name);
                    let is_weights = [".gguf", ".safetensors"].iter().any(|e| file.name.ends_with(e));
                    let hash = file.sha256.as_deref();
                    assert!(!is_weights || hash.is_some(), "{context} {} has no checksum", file.name);
                    assert!(hash.is_none_or(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())));
                }
            }
        }
    }

    #[test]
    fn known_pins_are_exact() {
        let file = &find("qwen3:0.6b").unwrap().variants[0].files[0];
        assert_eq!((file.name.as_str(), file.size), ("Qwen3-0.6B-Q8_0.gguf", 639_446_688));
        assert_eq!(file.sha256.as_deref(), Some("9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"));
        let coder = choose_variant(find("qwen2.5-coder:7b").unwrap(), Some(ModelFormat::Gguf), false).unwrap();
        assert_eq!(coder.files.len(), 2, "the split upload comes first");
        assert!(coder.files[0].name.ends_with("-00001-of-00002.gguf"));
    }

    #[test]
    fn unsupported_mlx_uploads_fall_back_to_gguf() {
        let pick = |id: &str, mlx| choose_variant(find(id).unwrap(), None, mlx).unwrap().format;
        assert_eq!(pick("qwen3:8b", true), ModelFormat::Mlx);
        assert_eq!(pick("qwen3:8b", false), ModelFormat::Gguf);
        for id in
            ["gemma3:4b", "gemma4:e4b", "ministral3:8b", "phi4-mini:3.8b", "smollm3:3b", "gpt-oss:20b", "qwen3-moe:30b"]
        {
            assert_eq!(pick(id, true), ModelFormat::Gguf, "{id}");
        }
        assert_eq!(pick("nomic-embed:v1.5", true), ModelFormat::Gguf);
        assert!(choose_variant(find("nomic-embed:v1.5").unwrap(), Some(ModelFormat::Mlx), true).is_none());
    }
}
