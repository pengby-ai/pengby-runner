//! Linux detection. The module builds everywhere, so its helpers can be tested anywhere.

use crate::parse;
use runner_protocol::manage::{GpuBackend, GpuInfo};

/// Drops Vulkan entries for hardware that a faster backend already listed. NVIDIA and
/// AMD cards normally show up under both.
pub fn merge_gpus(native: Vec<GpuInfo>, vulkan: Vec<GpuInfo>) -> Vec<GpuInfo> {
    let covered = |name: &str| {
        let name = name.to_ascii_lowercase();
        native.iter().any(|gpu| match gpu.backend {
            GpuBackend::Cuda => name.contains("nvidia"),
            GpuBackend::Rocm => name.contains("amd") || name.contains("radeon"),
            _ => false,
        })
    };
    let extra: Vec<GpuInfo> = vulkan.into_iter().filter(|gpu| !covered(&gpu.name)).collect();
    native.into_iter().chain(extra).collect()
}

/// VRAM as the kernel's amdgpu driver reports it, for machines without ROCm tools.
/// Each item holds one card's `mem_info_vram_total` and `mem_info_vram_used`.
pub fn fill_vulkan_memory(gpus: &mut [GpuInfo], cards: &[(u64, u64)]) {
    let amd = gpus.iter_mut().filter(|g| {
        let name = g.name.to_ascii_lowercase();
        g.backend == GpuBackend::Vulkan && (name.contains("amd") || name.contains("radeon"))
    });
    for (gpu, (total, used)) in amd.zip(cards) {
        gpu.memory_total_bytes = *total;
        gpu.memory_free_bytes = total.saturating_sub(*used);
    }
}

/// The memory limit of the container this runs in and what is left of it. `read` returns the
/// text of a file, or nothing if there is no such file.
///
/// A container sees its own control group at the root. Its `/proc/meminfo` still describes the
/// whole computer, and a process that believes it gets killed.
pub fn container_memory(read: impl Fn(&str) -> String) -> Option<(u64, u64)> {
    let group = |folder: &str, limit: &str, usage: &str| {
        let file = |name: &str| read(&format!("{folder}/{name}"));
        parse::cgroup_memory(&file(limit), &file(usage), &file("memory.stat"))
    };
    group("/sys/fs/cgroup", "memory.max", "memory.current")
        .or_else(|| group("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes"))
}

/// Total and available RAM. A container has no more than the computer has.
pub fn memory(read: impl Fn(&str) -> String) -> (u64, u64) {
    let (total, available) = parse::meminfo(&read("/proc/meminfo")).unwrap_or((0, 0));
    let (total, available) = match container_memory(read) {
        Some((limit, left)) => (total.min(limit), available.min(left)),
        None => (total, available),
    };
    (total, available.min(total))
}

#[cfg(target_os = "linux")]
pub(crate) fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

#[cfg(target_os = "linux")]
pub(crate) fn detect() -> crate::Platform {
    use crate::probe::output_of;
    use runner_protocol::manage::{CpuInfo, MemoryInfo};

    let cpu = parse::cpuinfo(&read("/proc/cpuinfo"));
    let (total_bytes, available_bytes) = memory(read);

    let (nvidia, links, rocm, vulkan) = std::thread::scope(|scope| {
        let query = format!("--query-gpu={}", parse::NVIDIA_FIELDS);
        let nvidia = scope.spawn(move || output_of("nvidia-smi", &[&query, "--format=csv,noheader,nounits"]));
        let links = scope.spawn(|| output_of("nvidia-smi", &["topo", "-m"]));
        let rocm = scope.spawn(|| {
            output_of("rocm-smi", &["--showproductname", "--showmeminfo", "vram", "--showdriverversion", "--json"])
        });
        let vulkan = scope.spawn(|| output_of("vulkaninfo", &["--summary"]));
        [nvidia, links, rocm, vulkan].map(|task| task.join().ok().flatten().unwrap_or_default()).into()
    });
    let mut native = parse::nvidia_gpus(&nvidia);
    native.extend(parse::rocm_gpus(&rocm));
    let mut gpus = merge_gpus(native, parse::vulkan_gpus(&vulkan));
    fill_vulkan_memory(&mut gpus, &amdgpu_cards());

    let logical = cpu.logical.max(1);
    crate::Platform {
        cpu: CpuInfo {
            brand: if cpu.brand.is_empty() { std::env::consts::ARCH.to_owned() } else { cpu.brand },
            physical_cores: cpu.physical.clamp(1, logical),
            logical_cores: logical,
            performance_cores: None,
            efficiency_cores: None,
            simd: cpu.simd,
        },
        memory: MemoryInfo { total_bytes, available_bytes, unified: false },
        gpus,
        gpu_links: parse::nvlink_topology(&links),
        thunderbolt: Vec::new(),
    }
}

#[cfg(target_os = "linux")]
fn amdgpu_cards() -> Vec<(u64, u64)> {
    let mut cards = Vec::new();
    for index in 0..16 {
        let value = |name: &str| -> Option<u64> {
            std::fs::read_to_string(format!("/sys/class/drm/card{index}/device/{name}")).ok()?.trim().parse().ok()
        };
        if let (Some(total), Some(used)) = (value("mem_info_vram_total"), value("mem_info_vram_used")) {
            cards.push((total, used));
        }
    }
    cards
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(name: &str, backend: GpuBackend) -> GpuInfo {
        GpuInfo {
            index: 0,
            name: name.into(),
            backend,
            memory_total_bytes: 0,
            memory_free_bytes: 0,
            cores: None,
            compute_capability: None,
            driver_version: None,
        }
    }

    const GIB: u64 = 1 << 30;
    /// 252 GiB, of which 240 are available.
    const HOST: (&str, &str) = ("/proc/meminfo", "MemTotal: 264241152 kB\nMemAvailable: 251658240 kB\n");

    fn memory_of(files: &[(&str, &str)]) -> (u64, u64) {
        let text = |path: &str| files.iter().find(|(name, _)| *name == path).map(|(_, text)| (*text).to_owned());
        let (total, available) = memory(|path| text(path).unwrap_or_default());
        (total / GIB, available / GIB)
    }

    #[test]
    fn a_container_reports_its_own_limit() {
        let new = [
            HOST,
            ("/sys/fs/cgroup/memory.max", "66571993088\n"),
            ("/sys/fs/cgroup/memory.current", "12884901888\n"),
            ("/sys/fs/cgroup/memory.stat", "anon 2147483648\ninactive_file 10737418240\n"),
        ];
        assert_eq!(memory_of(&new), (62, 60));
        let old = [
            HOST,
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "17179869184\n"),
            ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "4294967296\n"),
        ];
        assert_eq!(memory_of(&old), (16, 12));
    }

    #[test]
    fn a_limit_never_adds_memory() {
        assert_eq!(memory_of(&[HOST]), (252, 240));
        for none in ["max\n", "9223372036854771712\n", "1099511627776\n"] {
            assert_eq!(memory_of(&[HOST, ("/sys/fs/cgroup/memory.max", none)]), (252, 240), "{none}");
        }
        // Other containers can use up the computer before this one reaches its limit.
        let busy = ("/proc/meminfo", "MemTotal: 264241152 kB\nMemAvailable: 5242880 kB\n");
        assert_eq!(memory_of(&[busy, ("/sys/fs/cgroup/memory.max", "66571993088\n")]), (62, 5));
        assert_eq!(memory_of(&[]), (0, 0));
    }

    #[test]
    fn vulkan_duplicates_of_cuda_cards_are_dropped() {
        let merged = merge_gpus(
            vec![gpu("NVIDIA RTX 4090", GpuBackend::Cuda)],
            vec![gpu("NVIDIA RTX 4090", GpuBackend::Vulkan), gpu("Intel Arc A770", GpuBackend::Vulkan)],
        );
        let names: Vec<_> = merged.iter().map(|g| (g.name.as_str(), g.backend)).collect();
        assert_eq!(names, [("NVIDIA RTX 4090", GpuBackend::Cuda), ("Intel Arc A770", GpuBackend::Vulkan)]);
    }

    #[test]
    fn kernel_memory_counts_go_to_amd_cards_only() {
        let mut gpus = [gpu("Intel Arc", GpuBackend::Vulkan), gpu("AMD Radeon RX 7900", GpuBackend::Vulkan)];
        fill_vulkan_memory(&mut gpus, &[(24, 4)]);
        assert_eq!((gpus[0].memory_total_bytes, gpus[1].memory_total_bytes, gpus[1].memory_free_bytes), (0, 24, 20));
    }
}
