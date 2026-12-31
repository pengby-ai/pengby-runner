//! Parsers for what the system tools print.

use runner_protocol::manage::{GpuBackend, GpuInfo, GpuLink, NetworkPort};

// ---------------------------------------------------------------- macOS

/// Memory a new allocation could claim without swapping: free, inactive, speculative
/// and purgeable pages.
pub fn vm_stat_available(text: &str) -> Option<u64> {
    let (_, after) = text.split_once("page size of ")?;
    let page: u64 = after.split_whitespace().next()?.parse().ok()?;
    let pages = |label: &str| -> u64 {
        text.lines().find_map(|line| line.strip_prefix(label)?.trim().trim_end_matches('.').parse().ok()).unwrap_or(0)
    };
    let reclaimable =
        pages("Pages free:") + pages("Pages inactive:") + pages("Pages speculative:") + pages("Pages purgeable:");
    Some(reclaimable * page)
}

/// How much unified memory macOS lets the GPU wire by default: two thirds of RAM on
/// machines up to 36 GiB, three quarters above that.
pub fn default_wired_limit(total: u64) -> u64 {
    if total <= 36 << 30 { total / 3 * 2 } else { total / 4 * 3 }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalAccelerator {
    pub name: String,
    pub cores: Option<u32>,
    pub vram_bytes: Option<u64>,
}

/// Reads `ioreg -rc IOAccelerator -d 1`. Only entries with a Metal plug-in count.
pub fn metal_accelerators(text: &str) -> Vec<MetalAccelerator> {
    text.split("+-o ")
        .skip(1)
        .filter_map(|entry| {
            let field = |key: &str| -> Option<&str> {
                let prefix = format!("\"{key}\" = ");
                entry
                    .lines()
                    .find_map(|l| l.trim_start_matches([' ', '|']).strip_prefix(prefix.as_str()))
                    .map(str::trim)
            };
            field("MetalPluginName")?;
            // Intel Macs store the model as raw bytes: <"AMD Radeon Pro 5500M">.
            let name = field("model").map(|v| v.trim_matches(['<', '>', '"']).to_owned());
            Some(MetalAccelerator {
                name: name.unwrap_or_else(|| "Metal GPU".to_owned()),
                cores: field("gpu-core-count").and_then(|v| v.parse().ok()),
                vram_bytes: field("VRAM,totalMB").and_then(|v| v.parse::<u64>().ok()).map(|mb| mb << 20),
            })
        })
        .collect()
}

/// Reads `networksetup -listallhardwareports` and keeps the Thunderbolt entries.
pub fn thunderbolt_ports(text: &str) -> Vec<NetworkPort> {
    let mut ports = Vec::new();
    let mut name: Option<&str> = None;
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("Hardware Port: ") {
            name = value.starts_with("Thunderbolt").then_some(value.trim());
        } else if let (Some(port), Some(device)) = (name, line.strip_prefix("Device: ")) {
            ports.push(NetworkPort {
                name: port.to_owned(),
                device: device.trim().to_owned(),
                is_bridge: port.contains("Bridge"),
            });
            name = None;
        }
    }
    ports
}

// ---------------------------------------------------------------- Linux

/// Fields asked of `nvidia-smi --query-gpu`, in the order [`nvidia_gpus`] reads them.
pub const NVIDIA_FIELDS: &str = "index,name,memory.total,memory.free,compute_cap,driver_version";

/// Reads `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`. Sizes are in MiB.
pub fn nvidia_gpus(text: &str) -> Vec<GpuInfo> {
    text.lines()
        .filter_map(|line| {
            let cells: Vec<&str> = line.split(',').map(str::trim).collect();
            let [index, name, total, free, capability, driver] = cells[..] else { return None };
            let known = |v: &str| (!v.is_empty() && !v.starts_with('[')).then(|| v.to_owned());
            // Boards that share system memory answer "[N/A]" here.
            let total = total.parse::<u64>().unwrap_or(0) << 20;
            Some(GpuInfo {
                index: index.parse().ok()?,
                name: name.to_owned(),
                backend: GpuBackend::Cuda,
                memory_total_bytes: total,
                memory_free_bytes: (free.parse::<u64>().unwrap_or(0) << 20).min(total),
                cores: None,
                compute_capability: known(capability),
                driver_version: known(driver),
            })
        })
        .collect()
}

/// Reads the matrix of `nvidia-smi topo -m`. A cell `NV4` means four NVLink lanes.
pub fn nvlink_topology(text: &str) -> Vec<GpuLink> {
    // Real terminals get an underlined header even when the output is piped.
    let text = strip_escapes(text);
    let mut lines = text.lines().skip_while(|l| l.split_whitespace().next() != Some("GPU0"));
    let Some(header) = lines.next() else { return Vec::new() };
    let columns = header.split_whitespace().take_while(|w| gpu_index(w).is_some()).count();
    let mut links = Vec::new();
    for line in lines {
        let mut cells = line.split_whitespace();
        let Some(from) = cells.next().and_then(gpu_index) else { continue };
        for (to, cell) in cells.take(columns).enumerate() {
            let to = to as u32;
            if let Some(lanes) = cell.strip_prefix("NV").and_then(|n| n.parse().ok())
                && from < to
            {
                links.push(GpuLink { from, to, nvlink_lanes: lanes });
            }
        }
    }
    links
}

fn gpu_index(word: &str) -> Option<u32> {
    word.strip_prefix("GPU")?.parse().ok()
}

fn strip_escapes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            chars.by_ref().find(char::is_ascii_alphabetic);
        } else {
            out.push(c);
        }
    }
    out
}

/// Reads `rocm-smi --showproductname --showmeminfo vram --showdriverversion --json`.
pub fn rocm_gpus(text: &str) -> Vec<GpuInfo> {
    let Ok(serde_json::Value::Object(root)) = serde_json::from_str(text) else { return Vec::new() };
    let driver = root.get("system").and_then(|s| s.get("Driver version")).and_then(|v| v.as_str()).map(str::to_owned);
    let mut gpus: Vec<GpuInfo> = root
        .iter()
        .filter_map(|(key, card)| {
            let index = key.strip_prefix("card")?.parse().ok()?;
            let field = |names: &[&str]| names.iter().find_map(|n| card.get(*n)?.as_str()).map(str::to_owned);
            let bytes = |name: &str| field(&[name]).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
            let total = bytes("VRAM Total Memory (B)");
            Some(GpuInfo {
                index,
                name: field(&["Card Series", "Card series", "Card Model", "Card model"])
                    .unwrap_or_else(|| "AMD GPU".to_owned()),
                backend: GpuBackend::Rocm,
                memory_total_bytes: total,
                memory_free_bytes: total.saturating_sub(bytes("VRAM Total Used Memory (B)")),
                cores: None,
                compute_capability: field(&["GFX Version"]),
                driver_version: driver.clone(),
            })
        })
        .collect();
    gpus.sort_by_key(|gpu| gpu.index);
    gpus
}

/// Reads `vulkaninfo --summary`. Software renderers are left out. The summary holds no
/// memory sizes, so those stay zero.
pub fn vulkan_gpus(text: &str) -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    for block in text.split("\nGPU").skip(1) {
        let field = |key: &str| {
            block.lines().find_map(|line| {
                let (name, value) = line.split_once('=')?;
                (name.trim() == key).then(|| value.trim().to_owned())
            })
        };
        let Some(name) = field("deviceName") else { continue };
        if field("deviceType").is_some_and(|kind| kind.ends_with("_CPU")) {
            continue;
        }
        gpus.push(GpuInfo {
            index: gpus.len() as u32,
            name,
            backend: GpuBackend::Vulkan,
            memory_total_bytes: 0,
            memory_free_bytes: 0,
            cores: None,
            compute_capability: field("apiVersion"),
            driver_version: field("driverInfo").or_else(|| field("driverVersion")),
        });
    }
    gpus
}

/// Total and available bytes from `/proc/meminfo`.
pub fn meminfo(text: &str) -> Option<(u64, u64)> {
    let kib = |key: &str| -> Option<u64> {
        let line = text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))?;
        line.split_whitespace().next()?.parse::<u64>().ok()
    };
    let total = kib("MemTotal")?;
    // Kernels before 3.14 have no MemAvailable line.
    let available = kib("MemAvailable")
        .or_else(|| Some(kib("MemFree")? + kib("Buffers").unwrap_or(0) + kib("Cached").unwrap_or(0)))?;
    Some((total << 10, available << 10))
}

/// What a control group may use and what is left of that, in bytes. `None` if it has no limit.
///
/// `limit` and `usage` are files with one number, and `stat` is the `memory.stat` next to them.
/// Version 2 writes `max` for no limit, and version 1 a number near 2^63.
pub fn cgroup_memory(limit: &str, usage: &str, stat: &str) -> Option<(u64, u64)> {
    let limit = limit.trim().parse::<u64>().ok().filter(|limit| (1..1 << 60).contains(limit))?;
    let used = usage.trim().parse::<u64>().unwrap_or(0);
    // Files that were read lately count as used, but the kernel drops them when it needs room.
    // Without this, a container looks full right after a model was downloaded. In version 1 the
    // names with `total_` include the groups below.
    let field = |name: &str| {
        let value = |line: &str| line.strip_prefix(name)?.strip_prefix(' ')?.trim().parse::<u64>().ok();
        stat.lines().find_map(value)
    };
    let files = field("total_inactive_file").or_else(|| field("inactive_file")).unwrap_or(0);
    Some((limit, limit.saturating_sub(used.saturating_sub(files))))
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProcCpu {
    pub brand: String,
    pub logical: u32,
    pub physical: u32,
    pub simd: Vec<String>,
}

const SIMD_FLAGS: &[(&str, &str)] = &[
    ("sse4_2", "sse4.2"),
    ("avx", "avx"),
    ("avx2", "avx2"),
    ("fma", "fma"),
    ("f16c", "f16c"),
    ("avx512f", "avx512f"),
    ("avx512_vnni", "avx512-vnni"),
    ("avx512_bf16", "avx512-bf16"),
    ("avx_vnni", "avx-vnni"),
    ("amx_tile", "amx"),
    ("amx_int8", "amx-int8"),
    ("asimd", "neon"),
    ("asimddp", "dotprod"),
    ("i8mm", "i8mm"),
    ("bf16", "bf16"),
    ("sve", "sve"),
    ("sve2", "sve2"),
];

/// Reads `/proc/cpuinfo` in its x86 and its ARM layout.
pub fn cpuinfo(text: &str) -> ProcCpu {
    let mut cpu = ProcCpu::default();
    let mut cores = std::collections::BTreeSet::new();
    let mut package = "0";
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else { continue };
        let value = value.trim();
        match key.trim() {
            "processor" => cpu.logical += 1,
            "physical id" => package = value,
            "core id" => {
                cores.insert((package.to_owned(), value.to_owned()));
            }
            "model name" | "Model" | "Hardware" if cpu.brand.is_empty() => cpu.brand = value.to_owned(),
            "flags" | "Features" if cpu.simd.is_empty() => {
                let flags: Vec<&str> = value.split_whitespace().collect();
                cpu.simd =
                    SIMD_FLAGS.iter().filter(|(f, _)| flags.contains(f)).map(|(_, name)| (*name).to_owned()).collect();
            }
            _ => {}
        }
    }
    cpu.physical = if cores.is_empty() { cpu.logical } else { cores.len() as u32 };
    cpu
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_stat_counts_only_reclaimable_pages() {
        let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
            Pages free:                                1000.\nPages active:                              9000.\n\
            Pages inactive:                             200.\nPages speculative:                           30.\n\
            Pages wired down:                          5000.\nPages purgeable:                              4.\n";
        assert_eq!(vm_stat_available(text), Some(1234 * 16384));
        assert_eq!(vm_stat_available("nothing here"), None);
    }

    #[test]
    fn wired_limit_steps_up_on_larger_machines() {
        assert_eq!(default_wired_limit(24 << 30), 16 << 30);
        assert_eq!(default_wired_limit(128 << 30), 96 << 30);
    }

    #[test]
    fn metal_entries_need_a_metal_plugin() {
        let text = "+-o AGXAcceleratorG17X  <class AGXAcceleratorG17X>\n    {\n      \"MetalPluginName\" = \"AGXMetalG17X\"\n\
            \x20     \"model\" = \"Apple M5 Max\"\n      \"gpu-core-count\" = 40\n    }\n\
            +-o SomethingElse\n    {\n      \"model\" = \"Display only\"\n    }\n\
            +-o Discrete\n    {\n      \"MetalPluginName\" = \"X\"\n      \"model\" = <\"Radeon\">\n      \"VRAM,totalMB\" = 4096\n    }\n";
        let found = metal_accelerators(text);
        assert_eq!(found.len(), 2);
        assert_eq!((found[0].name.as_str(), found[0].cores), ("Apple M5 Max", Some(40)));
        assert_eq!((found[1].name.as_str(), found[1].vram_bytes), ("Radeon", Some(4096 << 20)));
    }

    #[test]
    fn thunderbolt_ports_are_separated_from_other_ports() {
        let text = "\nHardware Port: Ethernet Adapter (en3)\nDevice: en3\nEthernet Address: a\n\n\
            Hardware Port: Thunderbolt Bridge\nDevice: bridge0\nEthernet Address: b\n\n\
            Hardware Port: Wi-Fi\nDevice: en0\n\nHardware Port: Thunderbolt 1\nDevice: en1\n";
        let ports = thunderbolt_ports(text);
        let seen: Vec<_> = ports.iter().map(|p| (p.device.as_str(), p.is_bridge)).collect();
        assert_eq!(seen, [("bridge0", true), ("en1", false)]);
    }

    #[test]
    fn nvidia_rows_convert_mebibytes_and_tolerate_missing_values() {
        let text = "0, NVIDIA H100 80GB HBM3, 81559, 80994, 9.0, 550.54.15\n\
            1, NVIDIA GH200, [N/A], [N/A], 9.0, [N/A]\ngarbage\n";
        let gpus = nvidia_gpus(text);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].memory_total_bytes, 81559 << 20);
        assert_eq!(gpus[0].memory_free_bytes, 80994 << 20);
        assert_eq!(gpus[0].compute_capability.as_deref(), Some("9.0"));
        assert_eq!((gpus[1].memory_total_bytes, gpus[1].driver_version.as_deref()), (0, None));
    }

    #[test]
    fn nvlink_matrix_yields_each_pair_once() {
        let text = "\u{1b}[4mGPU0\tGPU1\tGPU2\tNIC0\tCPU Affinity\u{1b}[0m\n\
            GPU0\t X \tNV18\tSYS\tPXB\t0-47\nGPU1\tNV18\t X \tNV4\tSYS\t0-47\nGPU2\tSYS\tNV4\t X \tSYS\t48-95\n\
            NIC0\tPXB\tSYS\tSYS\t X \n\nLegend:\n\n  X    = Self\n  NV#  = Connection traversing a bonded set of # NVLinks\n";
        assert_eq!(
            nvlink_topology(text),
            [GpuLink { from: 0, to: 1, nvlink_lanes: 18 }, GpuLink { from: 1, to: 2, nvlink_lanes: 4 }]
        );
        assert!(nvlink_topology("No devices were found").is_empty());
    }

    #[test]
    fn rocm_cards_are_ordered_and_report_free_memory() {
        let text = r#"{"card1": {"Card Series": "Instinct MI300X", "VRAM Total Memory (B)": "200", "VRAM Total Used Memory (B)": "50", "GFX Version": "gfx942"},
            "card0": {"Card Model": "0x740f", "VRAM Total Memory (B)": "100", "VRAM Total Used Memory (B)": "10"},
            "system": {"Driver version": "6.7.0"}}"#;
        let gpus = rocm_gpus(text);
        assert_eq!(gpus.iter().map(|g| (g.index, g.memory_free_bytes)).collect::<Vec<_>>(), [(0, 90), (1, 150)]);
        assert_eq!(gpus[1].compute_capability.as_deref(), Some("gfx942"));
        assert_eq!(gpus[0].driver_version.as_deref(), Some("6.7.0"));
        assert!(rocm_gpus("not json").is_empty());
    }

    #[test]
    fn vulkan_summary_skips_software_renderers() {
        let text = "Devices:\n========\nGPU0:\n\tapiVersion         = 1.3.274\n\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n\
            \tdeviceName         = Intel Arc A770\n\tdriverInfo         = Mesa 24.0\nGPU1:\n\
            \tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU\n\tdeviceName         = llvmpipe\n";
        let gpus = vulkan_gpus(text);
        assert_eq!(gpus.len(), 1);
        assert_eq!((gpus[0].name.as_str(), gpus[0].driver_version.as_deref()), ("Intel Arc A770", Some("Mesa 24.0")));
    }

    #[test]
    fn control_groups_state_their_limit_in_two_ways() {
        const GIB: u64 = 1 << 30;
        // Version 2
        let stat = "anon 1073741824\nfile 4294967296\ninactive_file 3221225472\nactive_file 1073741824\n";
        assert_eq!(cgroup_memory("66571993088\n", "5368709120\n", stat), Some((62 * GIB, 60 * GIB)));
        assert_eq!(cgroup_memory("max\n", "5368709120\n", stat), None);
        // Version 1
        let stat = "cache 1\ninactive_file 1073741824\ntotal_cache 1\ntotal_inactive_file 2147483648\n";
        assert_eq!(cgroup_memory("8589934592\n", "4294967296\n", stat), Some((8 * GIB, 6 * GIB)));
        assert_eq!(cgroup_memory("9223372036854771712\n", "4294967296\n", stat), None);
    }

    #[test]
    fn odd_control_group_files_do_no_harm() {
        assert_eq!(cgroup_memory("", "", ""), None);
        assert_eq!(cgroup_memory("0", "5", ""), None);
        assert_eq!(cgroup_memory("100", "", ""), Some((100, 100)));
        assert_eq!(cgroup_memory("100", "130", ""), Some((100, 0)), "usage can be above the limit for a moment");
        assert_eq!(cgroup_memory("100", "30", "inactive_file 50"), Some((100, 100)));
        assert_eq!(cgroup_memory("100", "30", "inactive_file x\ninactive_files 9"), Some((100, 70)));
    }

    #[test]
    fn meminfo_falls_back_when_available_is_missing() {
        assert_eq!(meminfo("MemTotal: 100 kB\nMemFree: 5 kB\nMemAvailable: 60 kB\n"), Some((102_400, 61_440)));
        assert_eq!(meminfo("MemTotal: 100 kB\nMemFree: 5 kB\nBuffers: 1 kB\nCached: 4 kB\n"), Some((102_400, 10_240)));
        assert_eq!(meminfo(""), None);
    }

    #[test]
    fn cpuinfo_counts_cores_across_sockets() {
        let cpu = |p: u32, socket: u32, core: u32| {
            format!(
                "processor : {p}\nmodel name : AMD EPYC 9654\nphysical id : {socket}\ncore id : {core}\nflags : fpu avx avx2 fma avx512f avx512_vnni\n\n"
            )
        };
        let text: String = [(0, 0, 0), (1, 0, 0), (2, 0, 1), (3, 1, 0)].map(|(p, s, c)| cpu(p, s, c)).concat();
        let parsed = cpuinfo(&text);
        assert_eq!((parsed.logical, parsed.physical), (4, 3));
        assert_eq!(parsed.brand, "AMD EPYC 9654");
        assert_eq!(parsed.simd, ["avx", "avx2", "fma", "avx512f", "avx512-vnni"]);
    }

    #[test]
    fn cpuinfo_reads_the_arm_layout() {
        let text = "processor : 0\nFeatures : fp asimd asimddp i8mm sve\n\nprocessor : 1\nFeatures : fp asimd\n\nModel : Raspberry Pi 5\n";
        let parsed = cpuinfo(text);
        assert_eq!((parsed.logical, parsed.physical, parsed.brand.as_str()), (2, 2, "Raspberry Pi 5"));
        assert_eq!(parsed.simd, ["neon", "dotprod", "i8mm", "sve"]);
    }
}
