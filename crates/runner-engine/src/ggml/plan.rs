//! Decides how much context a model gets and how many of its layers go to the GPU.

use super::KvPrecision;
use runner_store::gguf::GgufHeader;

/// More context than this has to be asked for, since it takes memory even if it is not used.
const DEFAULT_CONTEXT: u32 = 32_768;
/// The context is not reduced further than this to make a model fit.
const SMALL_CONTEXT: u32 = 4096;
/// From this context length or model size on, the KV cache takes half the space unless someone
/// has chosen its precision. The difference in quality is hard to measure.
const LONG_CONTEXT: u32 = 32_768;
const LARGE_MODEL: u64 = 16_000_000_000;
/// Set aside for the buffers of the computation.
const RESERVE: u64 = 512 << 20;

/// What a model needs, as far as its file header tells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Needs {
    pub model_bytes: u64,
    pub layers: u32,
    /// Memory for one token of context.
    pub token_bytes: u64,
    pub trained_context: u32,
    pub precision: KvPrecision,
}

impl Needs {
    pub fn new(header: &GgufHeader, model_bytes: u64, precision: KvPrecision) -> Self {
        let architecture = header.architecture().unwrap_or_default();
        let number = |key: &str| header.number(&format!("{architecture}.{key}"));
        let layers = number("block_count").unwrap_or(1).max(1);
        let heads = number("attention.head_count").unwrap_or(1).max(1);
        // Models whose layers differ have a list here, which the header leaves out. The
        // total number of heads is then an upper limit.
        let kv_heads = number("attention.head_count_kv").unwrap_or(heads);
        let head_size = number("embedding_length").unwrap_or(0) / heads;
        let key = number("attention.key_length").unwrap_or(head_size);
        let value = number("attention.value_length").unwrap_or(head_size);
        // In a hybrid model only every n-th layer looks back at all tokens. The others have a
        // state of a fixed size, however long the context is.
        let interval = number("full_attention_interval").filter(|interval| *interval > 1);
        let attention_layers = interval.map_or(layers, |interval| (layers / interval).max(1));
        let bits = match precision {
            KvPrecision::F16 => 16.0,
            // Blocks of 32 values have a scale of 16 bits.
            KvPrecision::Q8 => 8.5,
            KvPrecision::Q4 => 4.5,
        };
        Self {
            model_bytes,
            layers: u32::try_from(layers).unwrap_or(u32::MAX),
            token_bytes: ((attention_layers * kv_heads * (key + value)) as f64 * bits / 8.0) as u64,
            trained_context: header.context_length().unwrap_or(SMALL_CONTEXT).max(1),
            precision,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Plan {
    /// Tokens for each slot.
    pub context: u32,
    /// The last one is the output layer, so all layers are one more than the model has.
    pub gpu_layers: u32,
    pub kv_bytes: u64,
    pub precision: KvPrecision,
}

/// Makes the plan, with the KV cache as `wanted` or as it suits the model. In the second case it
/// also returns the plan without quantization, which some models need.
pub(super) fn plan_with(
    wanted: Option<KvPrecision>,
    can_quantize: bool,
    plan: impl Fn(KvPrecision) -> Plan,
    model_bytes: u64,
) -> (Plan, Option<Plan>) {
    if let Some(precision) = wanted {
        return (plan(precision), None);
    }
    let (exact, small) = (plan(KvPrecision::F16), plan(KvPrecision::Q8));
    // This also counts if there is only room for a long context because it takes less.
    if can_quantize && (small.context >= LONG_CONTEXT || model_bytes >= LARGE_MODEL) {
        (small, Some(exact))
    } else {
        (exact, None)
    }
}

/// `gpu_free` is the free memory of all chosen GPUs. `None` stands for no GPU, and zero for
/// one that does not tell. `wanted` settings are never changed to save memory.
pub(super) fn plan(
    needs: &Needs,
    gpu_free: Option<u64>,
    cpu_free: u64,
    slots: u32,
    wanted_context: Option<u32>,
    wanted_layers: Option<u32>,
) -> Plan {
    let free = gpu_free.unwrap_or(cpu_free);
    let budget = if free == 0 { u64::MAX } else { (free - free / 10).saturating_sub(RESERVE) };
    let kv_bytes = |context: u32| needs.token_bytes.saturating_mul(u64::from(context)).saturating_mul(u64::from(slots));
    let mut context = wanted_context.unwrap_or(DEFAULT_CONTEXT).clamp(1, needs.trained_context);
    if wanted_context.is_none() {
        while context / 2 >= SMALL_CONTEXT && needs.model_bytes.saturating_add(kv_bytes(context)) > budget {
            context /= 2;
        }
    }
    // llama.cpp allocates whole blocks of 256 tokens for each slot.
    let kv_bytes = kv_bytes(context.next_multiple_of(256));
    let all = needs.layers.saturating_add(1);
    let fitting = if gpu_free.is_none() {
        0
    } else if needs.model_bytes.saturating_add(kv_bytes) <= budget {
        all
    } else {
        let layer = needs.model_bytes / u64::from(all) + kv_bytes / u64::from(needs.layers);
        u32::try_from(budget / layer.max(1)).unwrap_or(all).min(all)
    };
    Plan { context, gpu_layers: wanted_layers.map_or(fitting, |n| n.min(all)), kv_bytes, precision: needs.precision }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    /// About the size of an 8B model: 100 kB per token are 3 GB for 32k tokens.
    const NEEDS: Needs = Needs {
        model_bytes: 5 * GB,
        layers: 32,
        token_bytes: 100_000,
        trained_context: 131_072,
        precision: KvPrecision::F16,
    };

    /// The plan for a computer with this much GPU memory.
    fn automatic(needs: Needs, wanted: Option<KvPrecision>, gpu: u64, context: Option<u32>) -> (Plan, Option<Plan>) {
        let with = |precision| {
            let token_bytes =
                if precision == KvPrecision::F16 { needs.token_bytes } else { needs.token_bytes * 17 / 32 };
            plan(&Needs { token_bytes, precision, ..needs }, Some(gpu), 64 * GB, 2, context, None)
        };
        plan_with(wanted, true, with, needs.model_bytes)
    }

    /// The header of a model with 64 layers, as a file has it.
    fn header(architecture: &str, more: &[(&str, u32)]) -> GgufHeader {
        let text = |out: &mut Vec<u8>, text: &str| {
            out.extend((text.len() as u64).to_le_bytes());
            out.extend(text.bytes());
        };
        let numbers = [
            ("block_count", 64),
            ("context_length", 262_144),
            ("embedding_length", 5120),
            ("attention.head_count", 40),
            ("attention.head_count_kv", 8),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
        ];
        let numbers: Vec<_> = numbers.iter().chain(more).collect();
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend((1 + numbers.len() as u64).to_le_bytes());
        text(&mut out, "general.architecture");
        out.extend(8u32.to_le_bytes());
        text(&mut out, architecture);
        for (key, value) in numbers {
            text(&mut out, &format!("{architecture}.{key}"));
            out.extend(4u32.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        std::fs::write(&path, out).unwrap();
        GgufHeader::read(&path).unwrap()
    }

    #[test]
    fn only_some_layers_of_a_hybrid_model_have_a_cache_that_grows() {
        let needs = |architecture: &str, more: &[(&str, u32)]| {
            Needs::new(&header(architecture, more), 17 * GB, KvPrecision::F16)
        };
        let dense = needs("qwen3", &[]);
        assert_eq!((dense.layers, dense.token_bytes), (64, 64 * 8 * 256 * 2));
        let hybrid = needs("qwen35", &[("full_attention_interval", 4)]);
        assert_eq!(hybrid, Needs { token_bytes: dense.token_bytes / 4, ..dense });
        // An interval of one means every layer, and there is always one that looks back.
        assert_eq!(needs("qwen35", &[("full_attention_interval", 1)]), dense);
        assert_eq!(needs("qwen35", &[("full_attention_interval", 0)]), dense);
        assert_eq!(needs("qwen35", &[("full_attention_interval", 100)]).token_bytes, dense.token_bytes / 64);

        // All layers still go to the GPU, and now a long context fits as well.
        let plan = |needs: &Needs| plan(needs, Some(24 * GB), 64 * GB, 1, None, None);
        assert_eq!((plan(&dense).context, plan(&dense).gpu_layers), (16_384, 65));
        assert_eq!((plan(&hybrid).context, plan(&hybrid).gpu_layers), (32_768, 65));
        assert_eq!(plan(&hybrid).kv_bytes, hybrid.token_bytes * 32_768);
    }

    #[test]
    fn long_contexts_and_large_models_get_a_smaller_cache() {
        let (roomy, exact) = automatic(NEEDS, None, 96 * GB, None);
        assert_eq!((roomy.precision, roomy.context), (KvPrecision::Q8, 32_768));
        assert_eq!(exact.map(|plan| (plan.precision, plan.context)), Some((KvPrecision::F16, 32_768)));
        assert!(roomy.kv_bytes < exact.unwrap().kv_bytes * 6 / 10);
        // The long context only fits because the cache is smaller.
        let (tight, exact) = automatic(NEEDS, None, 11 * GB, None);
        assert_eq!((tight.precision, tight.context, tight.gpu_layers), (KvPrecision::Q8, 32_768, 33));
        assert_eq!(exact.unwrap().context, 16_384);
        // A short context has no need for it.
        assert_eq!(
            automatic(NEEDS, None, 96 * GB, Some(8192)),
            (automatic(NEEDS, Some(KvPrecision::F16), 96 * GB, Some(8192)).0, None)
        );
        assert_eq!(automatic(NEEDS, None, 96 * GB, Some(32_768)).0.precision, KvPrecision::Q8);
        // A large model has, whatever its context is.
        let large = Needs { model_bytes: 18_556_685_824, ..NEEDS };
        assert_eq!(automatic(large, None, 96 * GB, Some(8192)).0.precision, KvPrecision::Q8);
    }

    #[test]
    fn a_chosen_precision_is_kept() {
        let large = Needs { model_bytes: 40 * GB, ..NEEDS };
        for precision in [KvPrecision::F16, KvPrecision::Q8, KvPrecision::Q4] {
            let (plan, other) = automatic(large, Some(precision), 96 * GB, Some(65_536));
            assert_eq!((plan.precision, plan.context, other), (precision, 65_536, None));
        }
        let exact = |precision| plan(&Needs { precision, ..NEEDS }, Some(96 * GB), 64 * GB, 1, None, None);
        assert_eq!(plan_with(None, false, exact, 40 * GB).0.precision, KvPrecision::F16);
    }

    #[test]
    fn a_model_that_fits_goes_to_the_gpu_whole() {
        let plan = plan(&NEEDS, Some(24 * GB), 64 * GB, 2, None, None);
        assert_eq!((plan.context, plan.gpu_layers), (32_768, 33));
        assert_eq!(plan.kv_bytes, 100_000 * 32_768 * 2);
    }

    #[test]
    fn the_context_shrinks_before_layers_move_to_the_cpu() {
        let small = plan(&NEEDS, Some(8 * GB), 64 * GB, 2, None, None);
        assert_eq!((small.context, small.gpu_layers), (8192, 33));
        let tiny = plan(&NEEDS, Some(4 * GB), 64 * GB, 2, None, None);
        assert_eq!(tiny.context, 4096);
        assert!((10..25).contains(&tiny.gpu_layers), "{tiny:?}");
        assert_eq!(plan(&NEEDS, Some(GB / 2), 64 * GB, 2, None, None).gpu_layers, 0);
    }

    #[test]
    fn settings_are_kept_within_what_the_model_supports() {
        let fixed = plan(&NEEDS, Some(4 * GB), 64 * GB, 1, Some(65_536), Some(7));
        assert_eq!((fixed.context, fixed.gpu_layers), (65_536, 7));
        let limited = plan(&NEEDS, Some(4 * GB), 64 * GB, 1, Some(1_000_000), Some(1000));
        assert_eq!((limited.context, limited.gpu_layers), (131_072, 33));
        let short = Needs { trained_context: 2048, ..NEEDS };
        assert_eq!(plan(&short, Some(24 * GB), 64 * GB, 1, None, None).context, 2048);
    }

    #[test]
    fn without_a_gpu_the_main_memory_counts() {
        let cpu = plan(&NEEDS, None, 8 * GB, 2, None, None);
        assert_eq!((cpu.context, cpu.gpu_layers), (8192, 0));
        assert_eq!(plan(&NEEDS, Some(0), 8 * GB, 1, None, None).gpu_layers, 33);
    }
}
