//! Lists the devices that ggml found, and starts its backends.
//!
//! The bindings can list devices too, but they ask each one for its free memory. For a
//! device on another computer that is a network request, and ggml ends the whole process if
//! it fails. So the memory is a separate question here, asked only about devices in use.
#![allow(unsafe_code)]

use crate::{EngineError, Result};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::{LogOptions, send_logs_to_tracing};
use llama_cpp_sys_2 as sys;
use runner_protocol::manage::EngineKind;
use std::ffi::{CStr, c_char};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DeviceKind {
    Cpu,
    Gpu,
    /// Shares memory with the CPU. Only used if there is no other GPU.
    IntegratedGpu,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Device {
    /// Its position in ggml's list. Devices are only ever added to the end.
    pub index: usize,
    pub name: String,
    pub description: String,
    /// `CUDA`, `Vulkan`, `RPC` and so on.
    pub backend: String,
    pub kind: DeviceKind,
}

impl Device {
    pub fn is_remote(&self) -> bool {
        self.backend == "RPC"
    }

    /// Free and total bytes. Zero if the device does not know.
    pub fn memory(&self) -> (u64, u64) {
        let (mut free, mut total) = (0, 0);
        // SAFETY: `index` came from the list, which never shrinks. Both pointers are valid.
        unsafe { sys::ggml_backend_dev_memory(sys::ggml_backend_dev_get(self.index), &mut free, &mut total) };
        (free as u64, total as u64)
    }
}

/// Starts llama.cpp once for the whole process.
pub(super) fn backend() -> Result<&'static LlamaBackend> {
    static BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();
    let started = BACKEND.get_or_init(|| {
        send_logs_to_tracing(LogOptions::default());
        LlamaBackend::init().map_err(|e| e.to_string())
    });
    started.as_ref().map_err(|reason| EngineError::Unavailable { engine: EngineKind::Ggml, reason: reason.clone() })
}

/// All devices, including those of remote workers that were attached before.
pub(super) fn all() -> Result<Vec<Device>> {
    backend()?;
    // SAFETY: The backends are loaded. Indices below the count are valid, and each device
    // belongs to a registry.
    let devices = unsafe {
        (0..sys::ggml_backend_dev_count()).map(|index| {
            let device = sys::ggml_backend_dev_get(index);
            Device {
                index,
                name: text(sys::ggml_backend_dev_name(device)),
                description: text(sys::ggml_backend_dev_description(device)),
                backend: text(sys::ggml_backend_reg_name(sys::ggml_backend_dev_backend_reg(device))),
                kind: match sys::ggml_backend_dev_type(device) {
                    sys::GGML_BACKEND_DEVICE_TYPE_CPU => DeviceKind::Cpu,
                    sys::GGML_BACKEND_DEVICE_TYPE_GPU => DeviceKind::Gpu,
                    sys::GGML_BACKEND_DEVICE_TYPE_IGPU => DeviceKind::IntegratedGpu,
                    _ => DeviceKind::Other,
                },
            }
        })
    };
    Ok(devices.collect())
}

/// The GPUs of this computer that a model should use.
pub(super) fn local_gpus(devices: &[Device]) -> Vec<Device> {
    let of_kind = |kind| devices.iter().filter(move |d| d.kind == kind && !d.is_remote());
    let Some(first) = of_kind(DeviceKind::Gpu).next().or_else(|| of_kind(DeviceKind::IntegratedGpu).next()) else {
        return Vec::new();
    };
    // A program built with two backends sees each GPU twice. ggml lists the native one first.
    of_kind(first.kind).filter(|d| d.backend == first.backend).cloned().collect()
}

/// # Safety
///
/// `text` must be null or a valid C string.
unsafe fn text(text: *const c_char) -> String {
    // SAFETY: The caller guarantees it.
    if text.is_null() { String::new() } else { unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(index: usize, backend: &str, kind: DeviceKind) -> Device {
        Device { index, name: String::new(), description: String::new(), backend: backend.into(), kind }
    }

    #[test]
    fn each_gpu_is_used_once_and_integrated_ones_only_alone() {
        let chosen = |devices: &[Device]| local_gpus(devices).iter().map(|d| d.index).collect::<Vec<_>>();
        let (gpu, integrated) = (DeviceKind::Gpu, DeviceKind::IntegratedGpu);
        let both =
            [device(0, "CUDA", gpu), device(1, "CUDA", gpu), device(2, "Vulkan", gpu), device(3, "Vulkan", integrated)];
        assert_eq!(chosen(&both), [0, 1]);
        assert_eq!(chosen(&both[3..]), [3]);
        assert!(chosen(&[device(0, "RPC", gpu), device(1, "CPU", DeviceKind::Cpu)]).is_empty());
    }

    #[test]
    fn the_cpu_is_always_there_and_has_memory() {
        let devices = all().unwrap();
        let cpu = devices.iter().find(|d| d.kind == DeviceKind::Cpu).unwrap();
        assert!(cpu.memory().1 > 0);
    }
}
