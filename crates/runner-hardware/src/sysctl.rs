//! The one place in this crate that calls into the C library.
#![allow(unsafe_code)]

use std::ffi::CString;

/// Reads a kernel value as raw bytes.
fn raw(name: &str) -> Option<Vec<u8>> {
    let name = CString::new(name).ok()?;
    let mut size = 0usize;
    // SAFETY: `name` is NUL-terminated and outlives the call. A null buffer asks the
    // kernel to store only the required size, through a valid pointer to `size`.
    let status =
        unsafe { libc::sysctlbyname(name.as_ptr(), std::ptr::null_mut(), &raw mut size, std::ptr::null_mut(), 0) };
    if status != 0 || size == 0 {
        return None;
    }
    let mut buffer = vec![0u8; size];
    // SAFETY: `buffer` has `size` writable bytes and the kernel writes at most that many,
    // then stores the count it wrote back into `size`.
    let status = unsafe {
        libc::sysctlbyname(name.as_ptr(), buffer.as_mut_ptr().cast(), &raw mut size, std::ptr::null_mut(), 0)
    };
    if status != 0 {
        return None;
    }
    buffer.truncate(size);
    Some(buffer)
}

/// Reads a 4- or 8-byte integer; the kernel uses both widths.
pub(crate) fn number(name: &str) -> Option<u64> {
    let bytes = raw(name)?;
    match bytes.len() {
        4 => Some(u32::from_ne_bytes(bytes.try_into().ok()?).into()),
        8 => Some(u64::from_ne_bytes(bytes.try_into().ok()?)),
        _ => None,
    }
}

pub(crate) fn text(name: &str) -> Option<String> {
    let bytes = raw(name)?;
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    String::from_utf8(bytes[..end].to_vec()).ok().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_numbers_and_text_and_reports_unknown_names() {
        assert!(number("hw.memsize").unwrap() > 1 << 30);
        assert!(number("hw.logicalcpu").unwrap() >= 1);
        assert!(!text("machdep.cpu.brand_string").unwrap().is_empty());
        assert_eq!(number("hw.pengby_does_not_exist"), None);
    }
}
