//! Lets a model see. A second file, the projector, turns an image into numbers that the model
//! takes in place of tokens.

use crate::{EngineError, Result};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::mtmd::{
    MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputChunkType, MtmdInputChunks, MtmdInputText, MtmdTokenizeError,
};
use std::ffi::CString;
use std::path::Path;

pub(super) struct Vision {
    projector: MtmdContext,
    marker: String,
    /// The size of the file, and about what it takes in memory.
    pub bytes: u64,
}

impl Vision {
    pub fn load(path: &Path, model: &LlamaModel, on_gpu: bool, threads: i32) -> Result<Self, String> {
        let failed = |reason: String| format!("its vision projector {} could not be loaded: {reason}", path.display());
        let bytes = std::fs::metadata(path).map_err(|e| failed(e.to_string()))?.len();
        // Nobody can guess this, so the text of a request never has a marker of its own.
        let marker = format!("<__media_{}__>", uuid::Uuid::new_v4().simple());
        let params = MtmdContextParams {
            use_gpu: on_gpu,
            print_timings: false,
            n_threads: threads,
            media_marker: CString::new(marker.as_str()).map_err(|e| failed(e.to_string()))?,
            image_min_tokens: -1,
            image_max_tokens: -1,
        };
        let name = path.to_str().ok_or_else(|| failed("llama.cpp cannot read this path".into()))?;
        let projector = MtmdContext::init_from_file(name, model, &params)
            .map_err(|_| failed("it may be damaged or belong to another model, or there is no memory left".into()))?;
        let vision = projector.support_vision();
        tracing::info!(projector = %path.display(), on_gpu, vision, "the vision projector is loaded");
        Ok(Self { projector, marker, bytes })
    }

    /// What stands for an image in a prompt. `None` if the projector is for something else.
    pub fn marker(&self) -> Option<&str> {
        self.projector.support_vision().then_some(self.marker.as_str())
    }

    /// Splits a prompt into text and images. `micro_batch` is how many tokens the model computes
    /// in one go.
    pub fn read(&self, input: MtmdInputText, images: &[Vec<u8>], micro_batch: usize) -> Result<MtmdInputChunks> {
        let refused = |reason: &str| EngineError::InvalidRequest(reason.into());
        let image = |file: &Vec<u8>| match MtmdBitmap::from_buffer(&self.projector, file, false) {
            // llama.cpp looks at the content, and a sound is not what the caller has announced.
            Ok(image) if !image.is_audio() => Ok(image),
            _ => Err(refused("could not decode image")),
        };
        let images = images.iter().map(image).collect::<Result<Vec<_>>>()?;
        let chunks =
            self.projector.tokenize(input, &images.iter().collect::<Vec<_>>()).map_err(|error| match error {
                MtmdTokenizeError::BitmapCountMismatch => refused("the chat template leaves out an image"),
                MtmdTokenizeError::ImagePreprocessingError => refused("could not decode image"),
                other => refused(&format!("the prompt could not be read: {other}")),
            })?;
        // llama.cpp ends the whole process if it gets one of these.
        let whole = self.projector.decode_use_non_causal();
        let parts = || (0..chunks.len()).filter_map(|index| chunks.get(index));
        if whole && parts().any(|part| part.chunk_type() != MtmdInputChunkType::Text && part.n_tokens() > micro_batch) {
            return Err(refused("an image has too many details for this engine"));
        }
        // The answer follows the last token of a text. An image has none.
        if parts().next_back().is_none_or(|part| part.text_tokens().is_none_or(<[_]>::is_empty)) {
            return Err(refused("the prompt must not end with an image"));
        }
        Ok(chunks)
    }

    /// Computes a prompt in an empty slot. The scores for the first token of the answer are then
    /// the last ones of the context. Returns the position of that token.
    pub fn compute(
        &mut self,
        chunks: &MtmdInputChunks,
        context: &mut LlamaContext<'_>,
        slot: i32,
        batch: i32,
    ) -> Result<i32> {
        let done = chunks.eval_chunks(&mut self.projector, context, 0, slot, batch, true);
        done.map_err(|error| EngineError::Runtime(format!("a prompt with an image could not be computed: {error}")))
    }
}

/// The tokens of a prompt without its images.
pub(super) fn text_tokens(chunks: &MtmdInputChunks) -> Vec<u32> {
    let parts = (0..chunks.len()).filter_map(|index| chunks.get(index));
    parts
        .flat_map(|part| part.text_tokens().unwrap_or_default().iter().map(|t| t.0 as u32).collect::<Vec<_>>())
        .collect()
}
