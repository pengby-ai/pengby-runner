//! Declarations for the parts of mlx-c this crate uses, taken from its headers. They are the
//! same in 0.7.0 and 0.8.0.
//!
//! Every object is a struct around one pointer and is passed by value. Functions that
//! return `int` report failure with a non-zero value, after calling the error handler.
//!
//! The library is opened when it is first needed, and not by the system when the program
//! starts. So one program runs on every Mac, and a Mac without the library only lacks the
//! native engine.
#![allow(non_camel_case_types)]

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const LIBRARY: &str = "libmlxc.dylib";
/// Names a folder. The library is then taken from there and from nowhere else.
const LIBRARY_DIR: &str = "MLX_C_LIB_DIR";
const HELP: &str = "install with `brew install mlx-c` to enable native MLX; GGUF models still run on Metal";

macro_rules! handles {
    ($($name:ident),+ $(,)?) => {$(
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name {
            pub ctx: *mut c_void,
        }
    )+};
}

handles!(
    mlx_array,
    mlx_device,
    mlx_device_info,
    mlx_io_reader,
    mlx_map_string_to_array,
    mlx_map_string_to_string,
    mlx_stream,
    mlx_string,
    mlx_vector_array,
);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_map_string_to_array_iterator {
    pub ctx: *mut c_void,
    pub map_ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_int {
    pub value: c_int,
    pub has_value: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_float {
    pub value: f32,
    pub has_value: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_dtype {
    pub value: mlx_dtype,
    pub has_value: bool,
}

/// A C enum, kept as an integer so that a value added by a later release stays valid.
pub type mlx_dtype = c_int;
pub const MLX_BOOL: mlx_dtype = 0;
pub const MLX_UINT32: mlx_dtype = 3;
pub const MLX_FLOAT16: mlx_dtype = 9;
pub const MLX_FLOAT32: mlx_dtype = 10;
pub const MLX_BFLOAT16: mlx_dtype = 12;

pub type mlx_device_type = c_int;
pub const MLX_CPU: mlx_device_type = 0;
pub const MLX_GPU: mlx_device_type = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_io_vtable {
    pub is_open: unsafe extern "C" fn(*mut c_void) -> bool,
    pub good: unsafe extern "C" fn(*mut c_void) -> bool,
    pub tell: unsafe extern "C" fn(*mut c_void) -> usize,
    pub seek: unsafe extern "C" fn(*mut c_void, i64, c_int) -> c_int,
    pub read: unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> usize,
    pub read_at_offset: unsafe extern "C" fn(*mut c_void, *mut c_char, usize, usize) -> usize,
    pub write: unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> usize,
    pub label: unsafe extern "C" fn(*mut c_void) -> *const c_char,
    pub free: unsafe extern "C" fn(*mut c_void),
}

// These are part of the system library that every program on a Mac is linked with.
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

/// Finds everything that a library needs right away, and not in the middle of an answer.
const RTLD_NOW: c_int = 2;
/// Keeps the library's names from getting in the way of others.
const RTLD_LOCAL: c_int = 4;

/// What the system says about the last call that failed.
fn system_error() -> String {
    // SAFETY: the text is NUL-terminated, belongs to this thread, and is copied at once.
    unsafe {
        let text = dlerror();
        if text.is_null() { "no reason was given".into() } else { CStr::from_ptr(text).to_string_lossy().into_owned() }
    }
}

/// Finds a function by its name, which ends with a NUL.
///
/// # Safety
/// `library` must be open, and `F` must be the type of a pointer to that very function.
unsafe fn symbol<F: Copy>(library: *mut c_void, name: &'static str) -> Result<F, String> {
    const { assert!(size_of::<F>() == size_of::<*mut c_void>()) };
    let c_name = CStr::from_bytes_with_nul(name.as_bytes()).expect("the macro below ends each name with a NUL");
    // SAFETY: the library is open and the name is NUL-terminated.
    let address = unsafe { dlsym(library, c_name.as_ptr()) };
    if address.is_null() {
        return Err(format!("it lacks `{}`; the runner needs mlx-c 0.7.0 or later", name.trim_end_matches('\0')));
    }
    // SAFETY: the caller vouches for the type, and both sides are as large as a pointer.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&address) })
}

/// Declares the functions of the library. All of them are looked up when it is opened, so a
/// library that lacks one is refused before anything runs.
macro_rules! functions {
    ($(pub fn $name:ident($($argument:ident: $kind:ty),* $(,)?) $(-> $result:ty)?;)+) => {
        #[allow(clippy::type_complexity)]
        pub struct Api {
            $($name: unsafe extern "C" fn($($kind),*) $(-> $result)?,)+
        }

        impl Api {
            /// # Safety
            /// `library` must be mlx-c, and it must stay open forever.
            unsafe fn find(library: *mut c_void) -> Result<Self, String> {
                // SAFETY: the types come from the headers of the library.
                unsafe { Ok(Self { $($name: symbol(library, concat!(stringify!($name), "\0"))?,)+ }) }
            }
        }

        $(
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn $name($($argument: $kind),*) $(-> $result)? {
                // SAFETY: the caller keeps the rules of the function.
                unsafe { (loaded().$name)($($argument),*) }
            }
        )+
    };
}

static API: OnceLock<Result<(Api, PathBuf), String>> = OnceLock::new();

/// Opens the library on the first call, and returns where it is. The answer never changes
/// after that.
pub fn library() -> Result<&'static Path, &'static str> {
    match API.get_or_init(open) {
        Ok((_, path)) => Ok(path),
        Err(reason) => Err(reason),
    }
}

fn loaded() -> &'static Api {
    match API.get_or_init(open) {
        Ok((api, _)) => api,
        // Every way to get a handle leads through `init`, which has checked this.
        Err(reason) => panic!("a function of MLX was called without the library: {reason}"),
    }
}

/// Where the library may be, best first.
fn places() -> Vec<PathBuf> {
    let program = std::env::current_exe().and_then(|path| path.canonicalize());
    let beside = program.ok().and_then(|path| path.parent().map(Path::to_owned));
    let own = beside.into_iter().flat_map(|dir| [dir.join(LIBRARY), dir.join("../lib").join(LIBRARY)]);
    // For the last one, the system also looks into the folders of DYLD_LIBRARY_PATH. A name
    // without a folder would do that too, but it would also run a file of that name from the
    // folder that the user happens to be in.
    let shared = ["/opt/homebrew/lib", "/usr/local/lib", "/usr/lib"].map(|dir| Path::new(dir).join(LIBRARY));
    own.chain(shared).collect()
}

fn open() -> Result<(Api, PathBuf), String> {
    if let Some(dir) = std::env::var_os(LIBRARY_DIR).filter(|dir| !dir.is_empty()) {
        let path = Path::new(&dir).join(LIBRARY);
        return match open_at(&path) {
            Ok(api) => Ok((api, path)),
            Err(reason) if path.exists() => {
                Err(format!("{}, which {LIBRARY_DIR} asks for, cannot be used: {reason} ({HELP})", path.display()))
            }
            Err(_) => {
                Err(format!("{LIBRARY} was not found at {}, where {LIBRARY_DIR} says it is ({HELP})", path.display()))
            }
        };
    }
    let mut broken = None;
    for path in places() {
        match open_at(&path) {
            Ok(api) => return Ok((api, path)),
            // A file that is there but does not work says more than all those that are not.
            Err(reason) if path.exists() => {
                broken.get_or_insert_with(|| format!("{} cannot be used: {reason} ({HELP})", path.display()));
            }
            Err(_) => {}
        }
    }
    Err(broken.unwrap_or_else(|| format!("{LIBRARY} was not found ({HELP})")))
}

fn open_at(path: &Path) -> Result<Api, String> {
    let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| "its path contains a NUL byte".to_owned())?;
    // SAFETY: the path is NUL-terminated. Opening a library runs its own setup, which for this
    // one has no requirements. It is never closed, so what is found in it stays valid.
    unsafe {
        let library = dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if library.is_null() { Err(system_error()) } else { Api::find(library) }
    }
}

functions! {
    // error.h, string.h, version.h
    pub fn mlx_set_error_handler(
        handler: unsafe extern "C" fn(*const c_char, *mut c_void),
        data: *mut c_void,
        dtor: Option<unsafe extern "C" fn(*mut c_void)>,
    );
    pub fn mlx_string_new() -> mlx_string;
    pub fn mlx_string_data(text: mlx_string) -> *const c_char;
    pub fn mlx_string_free(text: mlx_string) -> c_int;
    pub fn mlx_version(res: *mut mlx_string) -> c_int;

    // array.h
    pub fn mlx_array_new() -> mlx_array;
    pub fn mlx_array_free(arr: mlx_array) -> c_int;
    pub fn mlx_array_set(arr: *mut mlx_array, src: mlx_array) -> c_int;
    pub fn mlx_array_new_data(data: *const c_void, shape: *const c_int, dim: c_int, dtype: mlx_dtype) -> mlx_array;
    pub fn mlx_array_size(arr: mlx_array) -> usize;
    pub fn mlx_array_nbytes(arr: mlx_array) -> usize;
    pub fn mlx_array_ndim(arr: mlx_array) -> usize;
    pub fn mlx_array_shape(arr: mlx_array) -> *const c_int;
    pub fn mlx_array_dtype(arr: mlx_array) -> mlx_dtype;
    pub fn mlx_array_eval(arr: mlx_array) -> c_int;
    pub fn mlx_array_item_uint32(res: *mut u32, arr: mlx_array) -> c_int;
    pub fn mlx_array_data_float32(arr: mlx_array) -> *const f32;
    pub fn mlx_array_data_uint8(arr: mlx_array) -> *const u8;

    // vector.h, transforms.h
    pub fn mlx_vector_array_new() -> mlx_vector_array;
    pub fn mlx_vector_array_free(vec: mlx_vector_array) -> c_int;
    pub fn mlx_vector_array_append_value(vec: mlx_vector_array, val: mlx_array) -> c_int;
    pub fn mlx_eval(outputs: mlx_vector_array) -> c_int;
    pub fn mlx_async_eval(outputs: mlx_vector_array) -> c_int;

    // device.h, stream.h, memory.h, metal.h
    pub fn mlx_device_new_type(kind: mlx_device_type, index: c_int) -> mlx_device;
    pub fn mlx_device_free(dev: mlx_device) -> c_int;
    pub fn mlx_device_info_new() -> mlx_device_info;
    pub fn mlx_device_info_get(info: *mut mlx_device_info, dev: mlx_device) -> c_int;
    pub fn mlx_device_info_free(info: mlx_device_info) -> c_int;
    pub fn mlx_device_info_get_size(value: *mut usize, info: mlx_device_info, key: *const c_char) -> c_int;
    pub fn mlx_stream_new_device(dev: mlx_device) -> mlx_stream;
    pub fn mlx_stream_free(stream: mlx_stream) -> c_int;
    pub fn mlx_synchronize(stream: mlx_stream) -> c_int;
    pub fn mlx_clear_cache() -> c_int;
    pub fn mlx_set_wired_limit(res: *mut usize, limit: usize) -> c_int;
    pub fn mlx_metal_is_available(res: *mut bool) -> c_int;

    // map.h, io.h, io_types.h
    pub fn mlx_map_string_to_array_new() -> mlx_map_string_to_array;
    pub fn mlx_map_string_to_array_free(map: mlx_map_string_to_array) -> c_int;
    pub fn mlx_map_string_to_array_insert(map: mlx_map_string_to_array, key: *const c_char, value: mlx_array) -> c_int;
    pub fn mlx_map_string_to_array_iterator_new(map: mlx_map_string_to_array) -> mlx_map_string_to_array_iterator;
    pub fn mlx_map_string_to_array_iterator_free(it: mlx_map_string_to_array_iterator) -> c_int;
    pub fn mlx_map_string_to_array_iterator_next(
        key: *mut *const c_char,
        value: *mut mlx_array,
        it: mlx_map_string_to_array_iterator,
    ) -> c_int;
    pub fn mlx_map_string_to_string_new() -> mlx_map_string_to_string;
    pub fn mlx_map_string_to_string_free(map: mlx_map_string_to_string) -> c_int;
    pub fn mlx_map_string_to_string_insert(
        map: mlx_map_string_to_string,
        key: *const c_char,
        value: *const c_char,
    ) -> c_int;
    pub fn mlx_map_string_to_string_get(
        value: *mut *const c_char,
        map: mlx_map_string_to_string,
        key: *const c_char,
    ) -> c_int;
    pub fn mlx_load_safetensors(
        arrays: *mut mlx_map_string_to_array,
        metadata: *mut mlx_map_string_to_string,
        file: *const c_char,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_load_safetensors_reader(
        arrays: *mut mlx_map_string_to_array,
        metadata: *mut mlx_map_string_to_string,
        reader: mlx_io_reader,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_save_safetensors(
        file: *const c_char,
        param: mlx_map_string_to_array,
        metadata: mlx_map_string_to_string,
    ) -> c_int;
    pub fn mlx_io_reader_new(desc: *mut c_void, vtable: mlx_io_vtable) -> mlx_io_reader;
    pub fn mlx_io_reader_free(io: mlx_io_reader) -> c_int;

    // ops.h
    pub fn mlx_add(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_multiply(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_matmul(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_sigmoid(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_astype(res: *mut mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) -> c_int;
    pub fn mlx_contiguous(res: *mut mlx_array, a: mlx_array, allow_col_major: bool, s: mlx_stream) -> c_int;
    pub fn mlx_argmax_axis(res: *mut mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) -> c_int;
    pub fn mlx_reshape(
        res: *mut mlx_array,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_transpose_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_zeros(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: mlx_dtype,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_concatenate_axis(res: *mut mlx_array, arrays: mlx_vector_array, axis: c_int, s: mlx_stream) -> c_int;
    pub fn mlx_take_axis(res: *mut mlx_array, a: mlx_array, indices: mlx_array, axis: c_int, s: mlx_stream) -> c_int;
    pub fn mlx_slice(
        res: *mut mlx_array,
        a: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_slice_update(
        res: *mut mlx_array,
        src: mlx_array,
        update: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_quantized_matmul(
        res: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_dequantize(
        res: *mut mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        global_scale: mlx_array,
        dtype: mlx_optional_dtype,
        s: mlx_stream,
    ) -> c_int;

    // fast.h
    pub fn mlx_fast_rms_norm(res: *mut mlx_array, x: mlx_array, weight: mlx_array, eps: f32, s: mlx_stream) -> c_int;
    pub fn mlx_fast_rope(
        res: *mut mlx_array,
        x: mlx_array,
        dims: c_int,
        traditional: bool,
        base: mlx_optional_float,
        scale: f32,
        offset: c_int,
        freqs: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_scaled_dot_product_attention(
        res: *mut mlx_array,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        scale: f32,
        mask_mode: *const c_char,
        mask_arr: mlx_array,
        sinks: mlx_array,
        force_fused: bool,
        s: mlx_stream,
    ) -> c_int;
}
