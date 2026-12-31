//! Finds out what this machine can run, and how well a given model would fit.
//!
//! Detection asks the operating system directly on macOS, Linux and Windows. Every parser
//! is a plain function over text or bytes, so each one is tested on any host.

mod fit;
pub mod linux;
#[cfg(target_os = "macos")]
mod macos;
pub mod parse;
mod portable;
mod probe;
#[cfg(target_os = "macos")]
mod sysctl;
#[cfg(windows)]
mod win32;
pub mod windows;

pub use fit::{assess_fit, estimate_kv_bytes};
pub use portable::{hide_window, replace_file};

use runner_protocol::manage::{CpuInfo, HardwareProfile, MemoryInfo, StorageInfo};
use std::path::Path;

/// Describes this machine. `models_dir` picks the volume whose free space is reported;
/// it does not have to exist yet.
pub fn detect(models_dir: &Path) -> HardwareProfile {
    let found = platform();
    HardwareProfile {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        cpu: found.cpu,
        memory: found.memory,
        gpus: found.gpus,
        gpu_links: found.gpu_links,
        thunderbolt: found.thunderbolt,
        storage: storage_for(models_dir),
    }
}

#[derive(Default)]
struct Platform {
    cpu: CpuInfo,
    memory: MemoryInfo,
    gpus: Vec<runner_protocol::manage::GpuInfo>,
    gpu_links: Vec<runner_protocol::manage::GpuLink>,
    thunderbolt: Vec<runner_protocol::manage::NetworkPort>,
}

#[cfg(target_os = "macos")]
fn platform() -> Platform {
    macos::detect()
}

#[cfg(target_os = "linux")]
fn platform() -> Platform {
    linux::detect()
}

#[cfg(windows)]
fn platform() -> Platform {
    windows::detect()
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn platform() -> Platform {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    Platform {
        cpu: CpuInfo { physical_cores: cores, logical_cores: cores, ..CpuInfo::default() },
        ..Platform::default()
    }
}

/// Bytes that the container this runs in may still use, or `None` without such a limit.
pub fn container_room() -> Option<u64> {
    #[cfg(target_os = "linux")]
    return linux::container_memory(linux::read).map(|(_, left)| left);
    #[cfg(not(target_os = "linux"))]
    None
}

/// Total and free space of the volume that holds `path`, or that will once it is created.
pub fn storage_for(path: &Path) -> Option<StorageInfo> {
    // The last ancestor of a relative path is the empty path, which stands for this folder.
    let folders = path.ancestors().map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p });
    let (total_bytes, free_bytes) = folders.filter(|p| p.is_dir()).find_map(volume_space)?;
    Some(StorageInfo { path: path.display().to_string(), total_bytes, free_bytes })
}

/// Total and free bytes of the volume that holds `folder`. The free space is what a process
/// without special rights may use, which leaves out the root reserve and respects quotas.
#[cfg(unix)]
fn volume_space(folder: &Path) -> Option<(u64, u64)> {
    let stat = rustix::fs::statvfs(folder).ok()?;
    Some((stat.f_blocks.saturating_mul(stat.f_frsize), stat.f_bavail.saturating_mul(stat.f_frsize)))
}

#[cfg(windows)]
fn volume_space(folder: &Path) -> Option<(u64, u64)> {
    win32::volume_space(folder)
}

#[cfg(not(any(unix, windows)))]
fn volume_space(_folder: &Path) -> Option<(u64, u64)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_the_machine_running_the_tests() {
        let profile = detect(&std::env::temp_dir().join("pengby-not-created-yet/models"));
        assert_eq!(profile.os, std::env::consts::OS);
        assert!(profile.cpu.logical_cores >= 1);
        assert!(profile.cpu.physical_cores <= profile.cpu.logical_cores);
        if cfg!(any(target_os = "macos", target_os = "linux", windows)) {
            assert!(!profile.cpu.brand.is_empty());
            assert!(profile.memory.total_bytes > 1 << 28);
            assert!(profile.memory.available_bytes > 0);
            assert!(profile.memory.available_bytes <= profile.memory.total_bytes);
        }
        let storage = profile.storage.expect("the temp volume has a size");
        assert!(storage.free_bytes <= storage.total_bytes);
    }

    #[test]
    fn storage_is_found_for_paths_that_do_not_exist_yet() {
        let folder = std::env::temp_dir();
        let here = storage_for(&folder).expect("the temp volume has a size");
        assert!(here.total_bytes > 0);
        let later = folder.join("pengby-später-模型/a/b");
        let found = storage_for(&later).expect("the volume of the nearest folder");
        assert_eq!((found.total_bytes, found.path), (here.total_bytes, later.display().to_string()));
        // A relative path starts in the working folder, and a file has the volume of its folder.
        assert!(storage_for(Path::new("not-created-yet/models")).is_some_and(|s| s.total_bytes > 0));
        let program = std::env::current_exe().unwrap();
        assert!(storage_for(&program).is_some_and(|s| s.total_bytes > 0));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn apple_silicon_reports_one_metal_gpu_sharing_memory() {
        use runner_protocol::manage::GpuBackend;
        let profile = detect(Path::new("/"));
        assert!(profile.memory.unified);
        let cores = profile.cpu.performance_cores.unwrap() + profile.cpu.efficiency_cores.unwrap();
        assert_eq!(cores, profile.cpu.physical_cores);
        let gpu = &profile.gpus[0];
        assert_eq!(gpu.backend, GpuBackend::Metal);
        assert!(gpu.memory_total_bytes < profile.memory.total_bytes);
        assert!(gpu.memory_free_bytes <= gpu.memory_total_bytes);
    }
}
