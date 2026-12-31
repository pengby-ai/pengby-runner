//! Lets MLX read a safetensors file that is already in memory.

use super::{last_error, sys};
use crate::Result;
use std::ffi::{c_char, c_int, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// State behind a reader. MLX may read from its own threads, hence the atomics.
struct Source {
    bytes: Arc<Vec<u8>>,
    position: AtomicUsize,
    failed: AtomicBool,
}

impl Source {
    fn copy(&self, out: *mut c_char, len: usize, from: usize) -> usize {
        let Some(part) = from.checked_add(len).and_then(|end| self.bytes.get(from..end)) else {
            self.failed.store(true, Ordering::Relaxed);
            return 0;
        };
        // SAFETY: MLX provides room for `len` bytes at `out`, `part` is exactly that long,
        // and the two cannot overlap because `bytes` is never handed out for writing.
        unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), out.cast::<u8>(), len) };
        len
    }
}

/// SAFETY: callers pass the pointer that `MemoryReader::new` gave to MLX. It stays valid
/// until `free` runs, which MLX does once, after its last read.
unsafe fn source<'a>(desc: *mut c_void) -> &'a Source {
    // SAFETY: see above.
    unsafe { &*desc.cast::<Source>() }
}

// SAFETY for all callbacks: MLX passes back the descriptor it was given; see `source`.
unsafe extern "C" fn is_open(_: *mut c_void) -> bool {
    true
}

unsafe extern "C" fn good(desc: *mut c_void) -> bool {
    // SAFETY: see above.
    !unsafe { source(desc) }.failed.load(Ordering::Relaxed)
}

unsafe extern "C" fn tell(desc: *mut c_void) -> usize {
    // SAFETY: see above.
    unsafe { source(desc) }.position.load(Ordering::Relaxed)
}

unsafe extern "C" fn seek(desc: *mut c_void, offset: i64, whence: c_int) -> c_int {
    // SAFETY: see above.
    let source = unsafe { source(desc) };
    let base = match whence {
        0 => 0,
        1 => source.position.load(Ordering::Relaxed),
        2 => source.bytes.len(),
        _ => return 1,
    };
    match i64::try_from(base).ok().and_then(|b| b.checked_add(offset)).and_then(|p| usize::try_from(p).ok()) {
        Some(position) => {
            source.position.store(position, Ordering::Relaxed);
            0
        }
        None => 1,
    }
}

unsafe extern "C" fn read(desc: *mut c_void, out: *mut c_char, len: usize) -> usize {
    // SAFETY: see above.
    let source = unsafe { source(desc) };
    let copied = source.copy(out, len, source.position.load(Ordering::Relaxed));
    source.position.fetch_add(copied, Ordering::Relaxed);
    copied
}

unsafe extern "C" fn read_at(desc: *mut c_void, out: *mut c_char, len: usize, offset: usize) -> usize {
    // SAFETY: see above.
    unsafe { source(desc) }.copy(out, len, offset)
}

unsafe extern "C" fn write(_: *mut c_void, _: *const c_char, _: usize) -> usize {
    0
}

unsafe extern "C" fn label(_: *mut c_void) -> *const c_char {
    c"snapshot in memory".as_ptr()
}

unsafe extern "C" fn free(desc: *mut c_void) {
    // SAFETY: the pointer came from `Box::into_raw`, and MLX calls this exactly once.
    drop(unsafe { Box::from_raw(desc.cast::<Source>()) });
}

pub(super) struct MemoryReader(sys::mlx_io_reader);

impl MemoryReader {
    pub(super) fn new(bytes: Arc<Vec<u8>>) -> Result<Self> {
        let source = Source { bytes, position: AtomicUsize::new(0), failed: AtomicBool::new(false) };
        let vtable =
            sys::mlx_io_vtable { is_open, good, tell, seek, read, read_at_offset: read_at, write, label, free };
        let desc = Box::into_raw(Box::new(source));
        // SAFETY: `desc` is a valid pointer that the callbacks above expect. Ownership passes
        // to MLX, which returns it through `free`.
        let raw = unsafe { sys::mlx_io_reader_new(desc.cast(), vtable) };
        if raw.ctx.is_null() { Err(last_error()) } else { Ok(Self(raw)) }
    }

    pub(super) fn raw(&self) -> sys::mlx_io_reader {
        self.0
    }
}

impl Drop for MemoryReader {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the handle.
        unsafe { sys::mlx_io_reader_free(self.0) };
    }
}
