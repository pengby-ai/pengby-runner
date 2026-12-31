//! Predicts how a model would run on a machine before anything is downloaded.

use runner_protocol::manage::{EngineKind, FitAssessment, FitVerdict, GpuBackend, HardwareProfile, ModelFormat};

const GIB: u64 = 1 << 30;

/// Estimates the 16-bit KV cache for `context_len` tokens from the size of the weights.
///
/// The catalog's models need about 100 KiB per token plus 6 KiB for each GiB of 4-bit
/// weights. That is within a third of the real figure from 0.6B to 70B. Mixture-of-experts
/// models carry far more weights per attention layer, so they need about half.
pub fn estimate_kv_bytes(model_bytes: u64, context_len: u32, is_moe: bool) -> u64 {
    let per_token = 100 * 1024 + 6 * 1024 * model_bytes / GIB;
    let per_token = if is_moe { per_token / 2 } else { per_token };
    per_token * u64::from(context_len)
}

/// Decides how a model with files in `format` would run here. The engine is always one that
/// reads them. `cluster_free_bytes` is the memory that paired machines offer for this format, or
/// zero without a cluster.
pub fn assess_fit(
    hardware: &HardwareProfile,
    format: ModelFormat,
    model_bytes: u64,
    context_len: u32,
    is_moe: bool,
    cluster_free_bytes: u64,
) -> FitAssessment {
    let kv = estimate_kv_bytes(model_bytes, context_len, is_moe);
    let working = GIB / 2 + model_bytes / 50;
    let required = model_bytes + kv + working;
    let memory = hardware.memory;
    let unified = memory.unified;

    let gpu_total: u64 = hardware.gpus.iter().map(|g| g.memory_total_bytes).sum();
    let gpu_free: u64 = hardware.gpus.iter().map(|g| g.memory_free_bytes).sum();
    let has_gpu = gpu_total > 0;
    // Leave a tenth of RAM to the system when the CPU has to hold weights.
    let ram_total = memory.total_bytes / 10 * 9;
    let ram_free = memory.available_bytes.min(ram_total);

    let is_mlx = format == ModelFormat::Mlx;
    let local_engine = if is_mlx && unified && hardware.os == "macos" && hardware.arch == "aarch64" {
        EngineKind::Mlx
    } else if is_mlx {
        // On other computers only a worker can read these files.
        EngineKind::Rack
    } else if hardware.os == "linux" && hardware.gpus.iter().filter(|g| g.backend == GpuBackend::Cuda).count() > 1 {
        EngineKind::Rack
    } else {
        EngineKind::Ggml
    };
    let everything_local = if unified { ram_total } else { gpu_total + ram_total };
    let need = size(required);

    let (verdict, engine, explanation) = if has_gpu && required <= gpu_free / 10 * 9 {
        let place = if unified { "GPU-accessible memory" } else { "free GPU memory" };
        (
            FitVerdict::FitsFast,
            local_engine,
            format!(
                "Needs about {need} of the {} of {place} open right now, so it runs entirely on the GPU.",
                size(gpu_free)
            ),
        )
    } else if has_gpu && required <= gpu_total {
        (
            FitVerdict::FitsTight,
            local_engine,
            format!(
                "Needs about {need} of the GPU's {}, but only {} is free. Close other apps or use a shorter context.",
                size(gpu_total),
                size(gpu_free)
            ),
        )
    } else if local_engine == EngineKind::Mlx && cluster_free_bytes > 0 && required <= gpu_total + cluster_free_bytes {
        (
            FitVerdict::ClusterSplit,
            EngineKind::Mlx,
            format!(
                "Needs about {need}, too much for this Mac alone. Paired Macs offer {}, enough to share its layers.",
                size(cluster_free_bytes)
            ),
        )
    } else if is_mlx {
        (
            FitVerdict::TooLarge,
            local_engine,
            format!(
                "Needs about {need}, more than the {} the GPU may use, and MLX files run only there. Paired Macs could \
                 share it, and the GGUF files of a model can also use the CPU.",
                size(gpu_total)
            ),
        )
    } else if !has_gpu && required <= ram_total {
        let room = if required <= ram_free { "It fits in free RAM" } else { "It needs RAM that other apps are using" };
        (
            FitVerdict::FitsTight,
            EngineKind::Ggml,
            format!("No GPU memory was found, so all {need} would run on the CPU. {room}."),
        )
    } else if required <= everything_local {
        let split = if unified {
            format!("more than the {} the GPU may use, so the CPU runs the remaining layers", size(gpu_total))
        } else {
            format!("more than the {} of GPU memory, so the remaining layers run from RAM", size(gpu_total))
        };
        (FitVerdict::HybridOffload, EngineKind::Ggml, format!("Needs about {need}, {split}. Expect slower replies."))
    } else if cluster_free_bytes > 0 && required <= gpu_total.max(ram_free) + cluster_free_bytes {
        (
            FitVerdict::ClusterSplit,
            EngineKind::Ggml,
            format!(
                "Needs about {need}, too much for this machine alone. Paired machines offer {}, enough to split it.",
                size(cluster_free_bytes)
            ),
        )
    } else if is_moe && kv + working <= everything_local / 2 && model_bytes <= everything_local.saturating_mul(2) {
        (
            FitVerdict::SsdStream,
            EngineKind::Ggml,
            format!(
                "Needs about {need}, more than all local memory. Each token uses only a few experts, so the rest can be \
                 read from the SSD as needed. Expect very slow replies."
            ),
        )
    } else {
        (
            FitVerdict::TooLarge,
            if everything_local == 0 { EngineKind::Ggml } else { local_engine },
            format!(
                "Needs about {need}, but this machine can offer at most {}. Pick a smaller model or pair more machines.",
                size(everything_local)
            ),
        )
    };

    FitAssessment {
        verdict,
        explanation,
        recommended_engine: engine,
        required_bytes: required,
        kv_cache_bytes: kv,
        fast_budget_bytes: if has_gpu { gpu_total } else { ram_total },
    }
}

fn size(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use runner_protocol::manage::{CpuInfo, GpuInfo, MemoryInfo};

    fn machine(os: &str, ram: u64, free: u64, unified: bool, gpus: &[(GpuBackend, u64, u64)]) -> HardwareProfile {
        HardwareProfile {
            os: os.into(),
            arch: if unified { "aarch64" } else { "x86_64" }.into(),
            cpu: CpuInfo::default(),
            memory: MemoryInfo { total_bytes: ram * GIB, available_bytes: free * GIB, unified },
            gpus: gpus
                .iter()
                .enumerate()
                .map(|(index, (backend, total, free))| GpuInfo {
                    index: index as u32,
                    name: "gpu".into(),
                    backend: *backend,
                    memory_total_bytes: total * GIB,
                    memory_free_bytes: free * GIB,
                    cores: None,
                    compute_capability: None,
                    driver_version: None,
                })
                .collect(),
            gpu_links: vec![],
            thunderbolt: vec![],
            storage: None,
        }
    }

    fn mac(ram: u64, free: u64) -> HardwareProfile {
        let limit = crate::parse::default_wired_limit(ram * GIB) / GIB;
        machine("macos", ram, free, true, &[(GpuBackend::Metal, limit, limit.min(free))])
    }

    fn verdict(hw: &HardwareProfile, gib: u64, moe: bool, cluster: u64) -> (FitVerdict, EngineKind) {
        verdict_for(ModelFormat::Gguf, hw, gib, moe, cluster)
    }

    fn verdict_for(
        format: ModelFormat,
        hw: &HardwareProfile,
        gib: u64,
        moe: bool,
        cluster: u64,
    ) -> (FitVerdict, EngineKind) {
        let fit = assess_fit(hw, format, gib * GIB, 8192, moe, cluster * GIB);
        (fit.verdict, fit.recommended_engine)
    }

    #[test]
    fn mlx_files_run_on_the_gpu_or_not_at_all() {
        let of = |hw: &HardwareProfile, gib| verdict_for(ModelFormat::Mlx, hw, gib, true, 0);
        let mac = mac(32, 20);
        assert_eq!(of(&mac, 5), (FitVerdict::FitsFast, EngineKind::Mlx));
        assert_eq!(of(&mac, 18), (FitVerdict::FitsTight, EngineKind::Mlx));
        assert_eq!(of(&mac, 24), (FitVerdict::TooLarge, EngineKind::Mlx));
        let advice = assess_fit(&mac, ModelFormat::Mlx, 24 * GIB, 8192, false, 0).explanation;
        assert!(advice.contains("GGUF"), "{advice}");
        let desktop = machine("linux", 64, 60, false, &[(GpuBackend::Cuda, 24, 23)]);
        assert_eq!(of(&desktop, 10), (FitVerdict::FitsFast, EngineKind::Rack));
        assert_eq!(of(&machine("linux", 64, 60, false, &[]), 10), (FitVerdict::TooLarge, EngineKind::Rack));
    }

    #[test]
    fn paired_macs_share_an_mlx_model_that_is_too_large_for_one() {
        let of = |hw: &HardwareProfile, gib, cluster| verdict_for(ModelFormat::Mlx, hw, gib, false, cluster);
        let mac = mac(32, 20);
        assert_eq!(of(&mac, 5, 64), (FitVerdict::FitsFast, EngineKind::Mlx));
        assert_eq!(of(&mac, 40, 64), (FitVerdict::ClusterSplit, EngineKind::Mlx));
        assert_eq!(of(&mac, 40, 8), (FitVerdict::TooLarge, EngineKind::Mlx));
        assert_eq!(of(&machine("linux", 64, 60, false, &[]), 40, 64), (FitVerdict::TooLarge, EngineKind::Rack));
    }

    #[test]
    fn unified_macs_step_from_fast_to_too_large() {
        let mac = mac(32, 20);
        assert_eq!(verdict(&mac, 5, false, 0), (FitVerdict::FitsFast, EngineKind::Ggml));
        assert_eq!(verdict(&mac, 18, false, 0), (FitVerdict::FitsTight, EngineKind::Ggml));
        assert_eq!(verdict(&mac, 24, false, 0), (FitVerdict::HybridOffload, EngineKind::Ggml));
        assert_eq!(verdict(&mac, 40, false, 0).0, FitVerdict::TooLarge);
        assert_eq!(verdict(&mac, 40, false, 64), (FitVerdict::ClusterSplit, EngineKind::Ggml));
        assert_eq!(verdict(&mac, 40, true, 0), (FitVerdict::SsdStream, EngineKind::Ggml));
        assert_eq!(verdict(&mac, 400, true, 0).0, FitVerdict::TooLarge);
    }

    #[test]
    fn several_cuda_cards_pool_their_memory_for_the_rack_engine() {
        let rack = machine("linux", 256, 240, false, &[(GpuBackend::Cuda, 24, 23), (GpuBackend::Cuda, 24, 23)]);
        assert_eq!(verdict(&rack, 36, false, 0), (FitVerdict::FitsFast, EngineKind::Rack));
        assert_eq!(verdict(&rack, 60, false, 0), (FitVerdict::HybridOffload, EngineKind::Ggml));
        let desktop = machine("linux", 64, 60, false, &[(GpuBackend::Cuda, 24, 23)]);
        assert_eq!(verdict(&desktop, 10, false, 0), (FitVerdict::FitsFast, EngineKind::Ggml));
    }

    #[test]
    fn machines_without_a_gpu_run_on_the_cpu_or_not_at_all() {
        let server = machine("linux", 32, 30, false, &[]);
        assert_eq!(verdict(&server, 8, false, 0), (FitVerdict::FitsTight, EngineKind::Ggml));
        assert_eq!(verdict(&server, 64, false, 0).0, FitVerdict::TooLarge);
    }

    #[test]
    fn a_longer_context_can_change_the_verdict() {
        let mac = mac(24, 14);
        assert_eq!(assess_fit(&mac, ModelFormat::Gguf, 9 * GIB, 4096, false, 0).verdict, FitVerdict::FitsFast);
        assert_eq!(assess_fit(&mac, ModelFormat::Gguf, 9 * GIB, 65_536, false, 0).verdict, FitVerdict::HybridOffload);
    }

    #[test]
    fn kv_estimate_tracks_real_models() {
        // Real cost per token: layers * 2 * kv_heads * head_dim * 2 bytes.
        let cases = [
            (639_446_688u64, 28 * 2 * 8 * 128 * 2u64),
            (5_027_783_488, 36 * 2 * 8 * 128 * 2),
            (9_001_752_960, 40 * 2 * 8 * 128 * 2),
            (19_762_149_024, 64 * 2 * 8 * 128 * 2),
            (42_520_398_816, 80 * 2 * 8 * 128 * 2),
        ];
        for (weights, real) in cases {
            let ratio = estimate_kv_bytes(weights, 1, false) as f64 / real as f64;
            assert!((0.66..1.34).contains(&ratio), "{weights} bytes: ratio {ratio}");
        }
    }

    #[test]
    fn explanations_state_the_numbers_behind_the_verdict() {
        let fit = assess_fit(&mac(32, 20), ModelFormat::Gguf, 5 * GIB, 8192, false, 0);
        assert!(fit.explanation.contains("GiB"), "{}", fit.explanation);
        assert_eq!(fit.required_bytes, 5 * GIB + fit.kv_cache_bytes + GIB / 2 + 5 * GIB / 50);
    }
}
