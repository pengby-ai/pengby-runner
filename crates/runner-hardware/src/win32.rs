//! The one place in this crate that calls into Windows.
#![allow(unsafe_code)]

use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    DIGCF_PRESENT, GUID_DEVCLASS_DISPLAY, SP_DEVINFO_DATA, SPDRP_DRIVER, SetupDiDestroyDeviceInfoList,
    SetupDiEnumDeviceInfo, SetupDiGetClassDevsW, SetupDiGetDeviceRegistryPropertyW,
};
use windows_sys::Win32::Foundation::{ERROR_SUCCESS, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_ANY, RegGetValueW};
use windows_sys::Win32::System::SystemInformation::{
    GetLogicalProcessorInformationEx, GlobalMemoryStatusEx, MEMORYSTATUSEX, RelationProcessorCore,
};

/// Starts a console program without opening a window for it.
pub(crate) const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Total and available RAM in bytes.
pub(crate) fn memory() -> Option<(u64, u64)> {
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `status` is a valid, writable structure whose first field states its size, as the
    // function requires.
    let done = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    (done != 0).then_some((status.ullTotalPhys, status.ullAvailPhys))
}

/// Total bytes of the volume that holds `folder`, and the free bytes this user may use.
pub(crate) fn volume_space(folder: &Path) -> Option<(u64, u64)> {
    let folder: Vec<u16> = folder.as_os_str().encode_wide().chain([0]).collect();
    let (mut free, mut total) = (0u64, 0u64);
    // SAFETY: `folder` ends with a NUL and outlives the call. The two results go to valid
    // pointers, and null is allowed for the third, which is not needed.
    let done = unsafe { GetDiskFreeSpaceExW(folder.as_ptr(), &raw mut free, &raw mut total, null_mut()) };
    (done != 0).then_some((total, free))
}

/// One record per processor core, in the layout that [`crate::windows::cores`] reads.
pub(crate) fn core_records() -> Option<Vec<u8>> {
    let mut size = 0u32;
    // SAFETY: a null buffer with a size of zero only asks for the size that is needed.
    unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, null_mut(), &raw mut size) };
    if size == 0 {
        return None;
    }
    // Whole words, because the records have to start at a multiple of eight.
    let mut words = vec![0u64; (size as usize).div_ceil(8)];
    // SAFETY: `words` is aligned for the records and has at least `size` writable bytes. The
    // function writes no more than that and stores the count in `size`.
    let done =
        unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, words.as_mut_ptr().cast(), &raw mut size) };
    let bytes = words.into_iter().flat_map(u64::to_le_bytes).take(size as usize);
    (done != 0).then(|| bytes.collect())
}

/// The raw bytes of a value under `HKEY_LOCAL_MACHINE`, or `None` if it is missing or longer
/// than the short values this crate asks for.
pub(crate) fn registry_value(key: &str, name: &str) -> Option<Vec<u8>> {
    let wide = |text: &str| -> Vec<u16> { text.encode_utf16().chain([0]).collect() };
    let (key, name) = (wide(key), wide(name));
    let mut buffer = [0u8; 1024];
    let mut size = buffer.len() as u32;
    // SAFETY: both names end with a NUL and outlive the call. `buffer` has `size` writable bytes,
    // and the function writes no more than that and stores the count in `size`.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_ANY,
            null_mut(),
            buffer.as_mut_ptr().cast(),
            &raw mut size,
        )
    };
    (status == ERROR_SUCCESS).then(|| buffer[..(size as usize).min(buffer.len())].to_vec())
}

/// The registry names of the drivers behind the display adapters that are present right now, such
/// as `{4d36e968-e325-11ce-bfc1-08002be10318}\0000`. The registry itself also keeps the entries
/// of cards that were taken out long ago.
pub(crate) fn display_drivers() -> Vec<String> {
    // SAFETY: the class is a constant that lives for the whole call. Null stands for any bus and
    // for no parent window.
    let devices = unsafe { SetupDiGetClassDevsW(&GUID_DEVCLASS_DISPLAY, null(), null_mut(), DIGCF_PRESENT) };
    if devices == INVALID_HANDLE_VALUE as isize {
        return Vec::new();
    }
    let mut drivers = Vec::new();
    for index in 0..64 {
        let mut device = SP_DEVINFO_DATA { cbSize: size_of::<SP_DEVINFO_DATA>() as u32, ..Default::default() };
        // SAFETY: `devices` is an open list, and `device` is writable and states its own size.
        if unsafe { SetupDiEnumDeviceInfo(devices, index, &raw mut device) } == 0 {
            break;
        }
        let mut buffer = [0u8; 512];
        // SAFETY: `device` was filled in by the call above and belongs to this list. `buffer` has
        // the stated number of writable bytes, and null is allowed for the two other results.
        let done = unsafe {
            SetupDiGetDeviceRegistryPropertyW(
                devices,
                &raw const device,
                SPDRP_DRIVER,
                null_mut(),
                buffer.as_mut_ptr(),
                buffer.len() as u32,
                null_mut(),
            )
        };
        if done != 0 {
            drivers.extend(crate::windows::text(&buffer));
        }
    }
    // SAFETY: the list was opened above and is not used after this.
    unsafe { SetupDiDestroyDeviceInfoList(devices) };
    drivers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_about_this_computer_and_reports_unknown_names() {
        let (total, available) = memory().unwrap();
        assert!(total > 1 << 28 && available <= total);
        assert!(crate::windows::cores(&core_records().unwrap()).unwrap().logical >= 1);
        assert_eq!(registry_value(r"SOFTWARE\Pengby does not exist", "x"), None);
        assert_eq!(volume_space(Path::new(r"C:\pengby does not exist")), None);
        // A computer without a display adapter is fine. This only has to return.
        display_drivers();
    }
}
