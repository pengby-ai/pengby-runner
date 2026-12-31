//! Windows detection. The module builds everywhere, so its helpers can be tested anywhere.

use runner_protocol::manage::{GpuBackend, GpuInfo};
use std::ffi::OsString;
use std::path::PathBuf;

/// Where Windows keeps the settings of device drivers.
const DRIVERS: &str = r"SYSTEM\CurrentControlSet\Control\Class";
#[cfg(windows)]
const PROCESSOR: &str = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0";

/// Integrated graphics set aside a little RAM and call it their own, often 128 MB and at most
/// 2 GB unless someone changed it. No useful model fits in there.
const SMALLEST_USEFUL_MEMORY: u64 = 3 << 30;

/// Reads text as the registry stores it: UTF-16 that ends at the first NUL. `None` if empty.
pub fn text(bytes: &[u8]) -> Option<String> {
    let units = bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]]));
    let units: Vec<u16> = units.take_while(|unit| *unit != 0).collect();
    Some(String::from_utf16_lossy(&units).trim().to_owned()).filter(|text| !text.is_empty())
}

/// Reads a number that takes four or eight bytes. Drivers use both widths for the same value.
pub fn number(bytes: &[u8]) -> Option<u64> {
    match bytes.len() {
        4 => Some(u32::from_le_bytes(bytes.try_into().ok()?).into()),
        8 => Some(u64::from_le_bytes(bytes.try_into().ok()?)),
        _ => None,
    }
}

/// Describes the graphics cards with the given `drivers`. `read` returns a registry value by its
/// key and its name.
///
/// Only makers whose cards run Vulkan count. That leaves out the adapters of remote desktops,
/// virtual screens and virtual machines.
pub fn graphics_cards(drivers: &[String], read: impl Fn(&str, &str) -> Option<Vec<u8>>) -> Vec<GpuInfo> {
    const MAKERS: [&str; 4] = ["ven_10de", "ven_1002", "ven_8086", "ven_qcom"];
    let mut cards = Vec::new();
    for driver in drivers {
        let key = format!(r"{DRIVERS}\{driver}");
        let value = |name: &str| read(&key, name);
        let words = |name: &str| value(name).as_deref().and_then(text);
        let device = words("MatchingDeviceId").unwrap_or_default().to_ascii_lowercase();
        let Some(name) = words("DriverDesc").filter(|_| MAKERS.iter().any(|maker| device.contains(maker))) else {
            continue;
        };
        // The older value has 32 bits, so it cannot state 4 GB or more.
        let memory = ["HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"];
        let memory = memory.iter().find_map(|name| value(name).as_deref().and_then(number)).unwrap_or(0);
        let memory = if memory < SMALLEST_USEFUL_MEMORY { 0 } else { memory };
        cards.push(GpuInfo {
            index: cards.len() as u32,
            name,
            backend: GpuBackend::Vulkan,
            memory_total_bytes: memory,
            // The registry does not say what is in use. Windows moves the memory of other programs
            // out of the way when a new one needs it, so all of it is the closest answer.
            memory_free_bytes: memory,
            cores: None,
            compute_capability: None,
            driver_version: words("DriverVersion"),
        });
    }
    cards
}

/// Where NVIDIA's drivers put `nvidia-smi`: next to the system tools today, and in a folder of
/// their own before that. `variable` looks up an environment variable.
pub fn nvidia_smi_places(variable: impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let place = |root: &str, rest: &[&str]| {
        let root = variable(root).filter(|root| !root.is_empty())?;
        Some(PathBuf::from(root).join(rest.iter().collect::<PathBuf>()))
    };
    [
        place("SystemRoot", &["System32", "nvidia-smi.exe"]),
        place("ProgramFiles", &["NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"]),
    ]
    .into_iter()
    .flatten()
    .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cores {
    pub physical: u32,
    pub logical: u32,
    /// How many of the physical cores are of the fastest kind.
    pub fastest: u32,
}

/// Counts cores in the records of `GetLogicalProcessorInformationEx`, as 64-bit Windows lays them
/// out. A record holds its type, its own size, how fast its core is compared to the others, and
/// a bit for each of its logical processors.
pub fn cores(records: &[u8]) -> Option<Cores> {
    const PROCESSOR_CORE: u32 = 0;
    let (mut logical, mut speeds) = (0, Vec::new());
    let mut rest = records;
    while rest.len() >= 32 {
        let long = |at: usize| u32::from_le_bytes([rest[at], rest[at + 1], rest[at + 2], rest[at + 3]]);
        let size = long(4) as usize;
        if size < 32 || size > rest.len() {
            break;
        }
        if long(0) == PROCESSOR_CORE {
            speeds.push(rest[9]);
            let groups = u16::from_le_bytes([rest[30], rest[31]]).into();
            let masks = rest[32..size].chunks_exact(16).take(groups);
            logical += masks.flat_map(|group| &group[..8]).map(|byte| byte.count_ones()).sum::<u32>();
        }
        rest = &rest[size..];
    }
    let fastest = *speeds.iter().max()?;
    Some(Cores {
        physical: speeds.len() as u32,
        logical: logical.max(speeds.len() as u32),
        fastest: speeds.iter().filter(|speed| **speed == fastest).count() as u32,
    })
}

/// The instruction sets that matter for inference and that this processor has.
#[cfg(any(windows, test))]
fn instruction_sets() -> Vec<String> {
    #[cfg(target_arch = "x86_64")]
    let known = [
        ("sse4.2", std::arch::is_x86_feature_detected!("sse4.2")),
        ("avx", std::arch::is_x86_feature_detected!("avx")),
        ("avx2", std::arch::is_x86_feature_detected!("avx2")),
        ("fma", std::arch::is_x86_feature_detected!("fma")),
        ("f16c", std::arch::is_x86_feature_detected!("f16c")),
        ("avx512f", std::arch::is_x86_feature_detected!("avx512f")),
        ("avx512-vnni", std::arch::is_x86_feature_detected!("avx512vnni")),
        ("avx512-bf16", std::arch::is_x86_feature_detected!("avx512bf16")),
        ("avx-vnni", std::arch::is_x86_feature_detected!("avxvnni")),
    ];
    #[cfg(target_arch = "aarch64")]
    let known = [
        ("neon", std::arch::is_aarch64_feature_detected!("neon")),
        ("dotprod", std::arch::is_aarch64_feature_detected!("dotprod")),
        ("i8mm", std::arch::is_aarch64_feature_detected!("i8mm")),
        ("bf16", std::arch::is_aarch64_feature_detected!("bf16")),
        ("sve", std::arch::is_aarch64_feature_detected!("sve")),
        ("sve2", std::arch::is_aarch64_feature_detected!("sve2")),
    ];
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let known: [(&str, bool); 0] = [];
    known.iter().filter(|(_, present)| *present).map(|(name, _)| (*name).to_owned()).collect()
}

#[cfg(windows)]
pub(crate) fn detect() -> crate::Platform {
    use crate::{linux::merge_gpus, parse, probe::output_of, win32};
    use runner_protocol::manage::{CpuInfo, MemoryInfo};

    let places = nvidia_smi_places(|name| std::env::var_os(name));
    let smi = places.into_iter().find(|place| place.is_file()).unwrap_or_else(|| "nvidia-smi".into());
    let (nvidia, links) = std::thread::scope(|scope| {
        let query = format!("--query-gpu={}", parse::NVIDIA_FIELDS);
        let smi = &smi;
        let nvidia = scope.spawn(move || output_of(smi, &[&query, "--format=csv,noheader,nounits"]));
        let links = scope.spawn(move || output_of(smi, &["topo", "-m"]));
        [nvidia, links].map(|task| task.join().ok().flatten().unwrap_or_default()).into()
    });
    let cards = graphics_cards(&win32::display_drivers(), win32::registry_value);

    let counted = win32::core_records().as_deref().and_then(cores).unwrap_or_else(|| {
        let count = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
        Cores { physical: count, logical: count, fastest: count }
    });
    let is_mixed = counted.fastest < counted.physical;
    let brand = win32::registry_value(PROCESSOR, "ProcessorNameString").as_deref().and_then(text);
    let (total_bytes, available_bytes) = win32::memory().unwrap_or((0, 0));
    crate::Platform {
        cpu: CpuInfo {
            brand: brand.unwrap_or_else(|| std::env::consts::ARCH.to_owned()),
            physical_cores: counted.physical,
            logical_cores: counted.logical,
            performance_cores: is_mixed.then_some(counted.fastest),
            efficiency_cores: is_mixed.then_some(counted.physical - counted.fastest),
            simd: instruction_sets(),
        },
        memory: MemoryInfo { total_bytes, available_bytes: available_bytes.min(total_bytes), unified: false },
        gpus: merge_gpus(parse::nvidia_gpus(&nvidia), cards),
        gpu_links: parse::nvlink_topology(&links),
        thunderbolt: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn stored(text: &str) -> Vec<u8> {
        text.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect()
    }

    #[test]
    fn registry_text_ends_at_the_first_nul() {
        assert_eq!(
            text(&stored("AMD Ryzen 9 7950X 16-Core Processor            ")).unwrap(),
            "AMD Ryzen 9 7950X 16-Core Processor"
        );
        assert_eq!(text(&[stored("Größe 模型"), stored("left over")].concat()).unwrap(), "Größe 模型");
        // A value without the final NUL, and one that was cut in the middle of a character.
        assert_eq!(text(b"A\0B\0").unwrap(), "AB");
        assert_eq!(text(b"A\0B").unwrap(), "A");
        assert_eq!((text(&[]), text(&stored("")), text(&stored("  "))), (None, None, None));
    }

    #[test]
    fn registry_numbers_have_two_widths() {
        assert_eq!(number(&(24 * GIB).to_le_bytes()), Some(24 * GIB));
        assert_eq!(number(&0x4000_0000u32.to_le_bytes()), Some(GIB));
        assert_eq!((number(&[]), number(&[1, 2, 3])), (None, None));
    }

    /// A driver's name, its device, and what the registry says about memory.
    type Driver<'a> = (&'a str, &'a str, &'a [(&'a str, Vec<u8>)]);

    /// The cards of a computer whose registry lists these drivers.
    fn cards(drivers: &[Driver]) -> Vec<GpuInfo> {
        let names: Vec<String> = (0..drivers.len()).map(|n| format!(r"{{class}}\{n:04}")).collect();
        graphics_cards(&names, |key, name| {
            let at = names.iter().position(|n| key == format!(r"SYSTEM\CurrentControlSet\Control\Class\{n}"))?;
            let (label, device, memory) = drivers[at];
            match name {
                "DriverDesc" => Some(stored(label)),
                "MatchingDeviceId" => Some(stored(device)),
                "DriverVersion" => Some(stored("32.0.1")),
                _ => memory.iter().find(|(n, _)| *n == name).map(|(_, bytes)| bytes.clone()),
            }
        })
    }

    #[test]
    fn graphics_cards_report_their_own_memory() {
        let wide = "HardwareInformation.qwMemorySize";
        let narrow = "HardwareInformation.MemorySize";
        let found = cards(&[
            // The narrow value overflows on a card like this, so the wide one has to win.
            (
                "AMD Radeon RX 7900 XTX",
                r"PCI\VEN_1002&DEV_744C&REV_C8",
                &[(narrow, u32::MAX.to_le_bytes().to_vec()), (wide, (24 * GIB).to_le_bytes().to_vec())],
            ),
            ("Intel(R) Arc(TM) Graphics", r"pci\ven_8086&dev_7d55", &[(wide, (GIB / 8).to_le_bytes().to_vec())]),
            ("Radeon (TM) 780M", r"PCI\VEN_1002&DEV_15BF", &[(narrow, (2u32 << 30).to_le_bytes().to_vec())]),
            ("Intel(R) UHD Graphics", r"PCI\VEN_8086&DEV_9A60", &[]),
        ]);
        let seen: Vec<_> = found.iter().map(|g| (g.index, g.memory_total_bytes / GIB, g.backend)).collect();
        let vulkan = GpuBackend::Vulkan;
        assert_eq!(seen, [(0, 24, vulkan), (1, 0, vulkan), (2, 0, vulkan), (3, 0, vulkan)]);
        assert_eq!(found[0].memory_free_bytes, found[0].memory_total_bytes);
        assert_eq!(found[0].driver_version.as_deref(), Some("32.0.1"));
    }

    #[test]
    fn adapters_without_a_graphics_chip_are_left_out() {
        let found = cards(&[
            ("Microsoft Remote Display Adapter", r"swd\remotedisplayenum", &[]),
            ("Microsoft Hyper-V Video", r"vmbus\{da0a7802-e377-4aac-8e77-0558eb1073f8}", &[]),
            ("VMware SVGA 3D", r"PCI\VEN_15AD&DEV_0405", &[]),
            ("", r"PCI\VEN_1002&DEV_744C", &[]),
            ("Qualcomm(R) Adreno(TM) X1-85 GPU", r"ACPI\VEN_QCOM&DEV_0C36", &[]),
        ]);
        let names: Vec<_> = found.iter().map(|g| (g.index, g.name.as_str())).collect();
        assert_eq!(names, [(0, "Qualcomm(R) Adreno(TM) X1-85 GPU")]);
        assert!(graphics_cards(&["gone".into()], |_, _| None).is_empty());
    }

    #[test]
    fn a_card_that_cuda_lists_is_not_listed_twice() {
        let device = r"PCI\VEN_10DE&DEV_2684";
        let native = crate::parse::nvidia_gpus("0, NVIDIA GeForce RTX 4090, 24564, 22000, 8.9, 560.94\n");
        let registry = cards(&[("NVIDIA GeForce RTX 4090", device, &[]), ("Intel(R) UHD", r"PCI\VEN_8086&DEV_1", &[])]);
        let merged = crate::linux::merge_gpus(native, registry);
        let names: Vec<_> = merged.iter().map(|g| (g.name.as_str(), g.backend)).collect();
        assert_eq!(names, [("NVIDIA GeForce RTX 4090", GpuBackend::Cuda), ("Intel(R) UHD", GpuBackend::Vulkan)]);
    }

    #[test]
    fn nvidia_smi_is_looked_for_in_both_folders() {
        let places = nvidia_smi_places(|name| match name {
            "SystemRoot" => Some(r"C:\Windows".into()),
            "ProgramFiles" => Some(r"D:\Programme".into()),
            _ => None,
        });
        let expected = [
            [r"C:\Windows", "System32", "nvidia-smi.exe"].iter().collect::<PathBuf>(),
            [r"D:\Programme", "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"].iter().collect(),
        ];
        assert_eq!(places, expected);
        // An empty variable must not turn into a path below the working folder.
        assert!(nvidia_smi_places(|_| Some(OsString::new())).is_empty());
        assert!(nvidia_smi_places(|_| None).is_empty());
    }

    /// A record as Windows writes it, with one 16-byte mask per processor group.
    fn record(kind: u32, speed: u8, masks: &[u64]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend(kind.to_le_bytes());
        bytes.extend((32 + 16 * masks.len() as u32).to_le_bytes());
        bytes.extend([0, speed]);
        bytes.extend([0; 20]);
        bytes.extend((masks.len() as u16).to_le_bytes());
        for mask in masks {
            bytes.extend(mask.to_le_bytes());
            bytes.extend([0; 8]);
        }
        bytes
    }

    #[test]
    fn core_records_tell_fast_and_efficient_cores_apart() {
        let mixed = [record(0, 1, &[0b11]), record(0, 1, &[0b1100]), record(0, 0, &[1 << 4]), record(0, 0, &[1 << 63])];
        assert_eq!(cores(&mixed.concat()), Some(Cores { physical: 4, logical: 6, fastest: 2 }));
        let equal = [record(0, 0, &[0b11]), record(0, 0, &[0b1100])];
        assert_eq!(cores(&equal.concat()), Some(Cores { physical: 2, logical: 4, fastest: 2 }));
        // Records of other types carry something else in the same place.
        let others = [record(3, 9, &[u64::MAX]), record(0, 0, &[1])];
        assert_eq!(cores(&others.concat()), Some(Cores { physical: 1, logical: 1, fastest: 1 }));
    }

    #[test]
    fn damaged_core_records_do_no_harm() {
        assert_eq!((cores(&[]), cores(&[0; 31])), (None, None));
        assert_eq!(cores(&[0; 64]), None, "a size of zero must not loop forever");
        let good = record(0, 0, &[0b11]);
        let cut = [good.clone(), good[..40].to_vec()].concat();
        assert_eq!(cores(&cut), Some(Cores { physical: 1, logical: 2, fastest: 1 }));
    }

    #[test]
    fn instruction_sets_match_this_computer() {
        let found = instruction_sets();
        if cfg!(target_arch = "aarch64") {
            assert!(found.contains(&"neon".to_owned()));
        }
        assert!(found.iter().all(|name| !name.is_empty()));
    }
}
