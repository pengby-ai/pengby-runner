use crate::{Platform, parse, probe::output_of, sysctl};
use runner_protocol::manage::{CpuInfo, GpuBackend, GpuInfo, MemoryInfo};

pub(crate) fn detect() -> Platform {
    let (vm_stat, accelerators, ports) = std::thread::scope(|scope| {
        let vm = scope.spawn(|| output_of("/usr/bin/vm_stat", &[]));
        let gpu = scope.spawn(|| output_of("/usr/sbin/ioreg", &["-rc", "IOAccelerator", "-d", "1"]));
        let net = scope.spawn(|| output_of("/usr/sbin/networksetup", &["-listallhardwareports"]));
        (vm.join().ok().flatten(), gpu.join().ok().flatten(), net.join().ok().flatten())
    });

    let total = sysctl::number("hw.memsize").unwrap_or(0);
    let available = vm_stat.as_deref().and_then(parse::vm_stat_available).unwrap_or(0).min(total);
    let unified = cfg!(target_arch = "aarch64");
    let memory = MemoryInfo { total_bytes: total, available_bytes: available, unified };
    let gpus = accelerators.as_deref().map(parse::metal_accelerators).unwrap_or_default();

    Platform {
        cpu: cpu(),
        memory,
        gpus: gpus.into_iter().enumerate().map(|(index, gpu)| describe(index, gpu, memory)).collect(),
        gpu_links: Vec::new(),
        thunderbolt: ports.as_deref().map(parse::thunderbolt_ports).unwrap_or_default(),
    }
}

fn cpu() -> CpuInfo {
    let count = |name: &str| sysctl::number(name).map(|n| n as u32);
    let logical = count("hw.logicalcpu").unwrap_or(1);
    // Level 0 is the fastest kind of core. Chips with a single kind report one level.
    let levels = count("hw.nperflevels").unwrap_or(1);
    let (performance, efficiency) = if levels >= 2 {
        let slower = (1..levels).filter_map(|n| count(&format!("hw.perflevel{n}.physicalcpu"))).sum();
        (count("hw.perflevel0.physicalcpu"), Some(slower))
    } else {
        (None, None)
    };
    let features = [
        ("neon", "hw.optional.neon"),
        ("dotprod", "hw.optional.arm.FEAT_DotProd"),
        ("i8mm", "hw.optional.arm.FEAT_I8MM"),
        ("bf16", "hw.optional.arm.FEAT_BF16"),
        ("sme", "hw.optional.arm.FEAT_SME"),
        ("avx2", "hw.optional.avx2_0"),
        ("avx512f", "hw.optional.avx512f"),
    ];
    CpuInfo {
        brand: sysctl::text("machdep.cpu.brand_string").unwrap_or_default(),
        physical_cores: count("hw.physicalcpu").unwrap_or(logical),
        logical_cores: logical,
        performance_cores: performance,
        efficiency_cores: efficiency,
        simd: features
            .iter()
            .filter(|(_, key)| sysctl::number(key) == Some(1))
            .map(|(name, _)| (*name).to_owned())
            .collect(),
    }
}

fn describe(index: usize, gpu: parse::MetalAccelerator, memory: MemoryInfo) -> GpuInfo {
    // A user can raise the wired limit; zero means the system default is in force.
    let limit = match sysctl::number("iogpu.wired_limit_mb") {
        Some(megabytes) if megabytes > 0 => megabytes << 20,
        _ => parse::default_wired_limit(memory.total_bytes),
    };
    let total = if memory.unified { limit } else { gpu.vram_bytes.unwrap_or(0) };
    GpuInfo {
        index: index as u32,
        name: gpu.name,
        backend: GpuBackend::Metal,
        memory_total_bytes: total,
        memory_free_bytes: if memory.unified { total.min(memory.available_bytes) } else { total },
        cores: gpu.cores,
        compute_capability: None,
        driver_version: sysctl::text("kern.osproductversion"),
    }
}
