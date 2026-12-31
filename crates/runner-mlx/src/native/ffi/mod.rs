//! Safe wrappers around the MLX C library. This module holds all of the crate's unsafe
//! code; everything built on top of it is ordinary safe Rust.
//!
//! Rules the wrappers keep:
//! * Each handle has exactly one owner, which frees it on drop. MLX counts references to
//!   the data behind it, so cloning an array is cheap.
//! * No failure is ignored. MLX would end the process by default, so [`init`] installs a
//!   handler that keeps the message for the [`MlxError`] returned to the caller.
//! * The library may be missing. Whatever can be called without a handle calls [`init`]
//!   first, which fails with the reason. So a handle proves that the library is there.
//! * Raw pointers make every type here `!Send`, and MLX requires just that.
#![allow(unsafe_code)]

mod memory_file;
mod sys;

use crate::pipeline::{FloatType, Hidden};
use crate::{MlxError, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::{Arc, Once};

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

unsafe extern "C" fn keep_error(message: *const c_char, _: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: MLX passes a NUL-terminated string that is valid during this call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned();
    // `try_with` because this may run while the thread is shutting down.
    let _ = LAST_ERROR.try_with(|slot| *slot.borrow_mut() = Some(text));
}

/// Whether the MLX library was found and has everything that is needed.
pub fn is_loaded() -> bool {
    sys::library().is_ok()
}

/// Why there is no MLX library, for people.
pub fn load_error() -> Option<&'static str> {
    sys::library().err()
}

fn init() -> Result<()> {
    if let Some(reason) = load_error() {
        return Err(MlxError::Unavailable(reason.to_owned()));
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: `keep_error` has the required signature and lives forever. It ignores its
        // data pointer, so null is fine and there is nothing to destroy.
        unsafe { sys::mlx_set_error_handler(keep_error, std::ptr::null_mut(), None) };
        tracing::debug!(library = ?sys::library(), version = version(), "MLX is loaded");
    });
    Ok(())
}

fn last_error() -> MlxError {
    let message = LAST_ERROR.with(|slot| slot.borrow_mut().take());
    MlxError::Runtime(message.unwrap_or_else(|| "the call failed without a message".to_owned()))
}

fn check(status: c_int) -> Result<()> {
    if status == 0 { Ok(()) } else { Err(last_error()) }
}

fn c_path(path: &Path) -> Result<CString> {
    path.to_str()
        .and_then(|p| CString::new(p).ok())
        .ok_or_else(|| MlxError::Runtime(format!("{} is not a usable path", path.display())))
}

/// The version of the MLX library, or `None` if there is none.
pub fn version() -> Option<String> {
    if !is_loaded() {
        return None;
    }
    // SAFETY: the library is there, and a new string is a valid output argument. Its data
    // stays valid until it is freed, and it is copied before that.
    unsafe {
        let mut text = sys::mlx_string_new();
        let status = sys::mlx_version(&raw mut text);
        let data = if status == 0 { sys::mlx_string_data(text) } else { std::ptr::null() };
        let version = (!data.is_null()).then(|| CStr::from_ptr(data).to_string_lossy().into_owned());
        sys::mlx_string_free(text);
        version
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Bool,
    U32,
    F16,
    F32,
    Bf16,
    Other(c_int),
}

impl Dtype {
    fn raw(self) -> sys::mlx_dtype {
        match self {
            Self::Bool => sys::MLX_BOOL,
            Self::U32 => sys::MLX_UINT32,
            Self::F16 => sys::MLX_FLOAT16,
            Self::F32 => sys::MLX_FLOAT32,
            Self::Bf16 => sys::MLX_BFLOAT16,
            Self::Other(raw) => raw,
        }
    }

    fn from_raw(raw: sys::mlx_dtype) -> Self {
        match raw {
            sys::MLX_BOOL => Self::Bool,
            sys::MLX_UINT32 => Self::U32,
            sys::MLX_FLOAT16 => Self::F16,
            sys::MLX_FLOAT32 => Self::F32,
            sys::MLX_BFLOAT16 => Self::Bf16,
            other => Self::Other(other),
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::Bf16)
    }
}

impl From<FloatType> for Dtype {
    fn from(kind: FloatType) -> Self {
        match kind {
            FloatType::F16 => Self::F16,
            FloatType::Bf16 => Self::Bf16,
            FloatType::F32 => Self::F32,
        }
    }
}

// ---------------------------------------------------------------- devices and streams

pub struct MlxDevice(sys::mlx_device);

impl MlxDevice {
    pub fn cpu() -> Result<Self> {
        Self::new(sys::MLX_CPU)
    }

    /// The Metal GPU, or an error if this machine has none.
    pub fn gpu() -> Result<Self> {
        init()?;
        let mut available = false;
        // SAFETY: `available` is a valid place for the answer.
        check(unsafe { sys::mlx_metal_is_available(&raw mut available) })?;
        if !available {
            return Err(MlxError::Runtime("no Metal GPU is available".into()));
        }
        Self::new(sys::MLX_GPU)
    }

    fn new(kind: sys::mlx_device_type) -> Result<Self> {
        init()?;
        // SAFETY: `kind` is one of the two values the library defines.
        let raw = unsafe { sys::mlx_device_new_type(kind, 0) };
        if raw.ctx.is_null() { Err(last_error()) } else { Ok(Self(raw)) }
    }

    /// How much memory Metal recommends one process to use.
    pub fn recommended_memory(&self) -> Result<usize> {
        let mut size = 0;
        // SAFETY: `info` is created and freed here, `self.0` is a live device, and the key
        // is NUL-terminated.
        unsafe {
            let mut info = sys::mlx_device_info_new();
            let mut status = sys::mlx_device_info_get(&raw mut info, self.0);
            if status == 0 {
                let key = c"max_recommended_working_set_size";
                status = sys::mlx_device_info_get_size(&raw mut size, info, key.as_ptr());
            }
            sys::mlx_device_info_free(info);
            check(status)?;
        }
        Ok(size)
    }
}

impl Drop for MlxDevice {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the handle.
        unsafe { sys::mlx_device_free(self.0) };
    }
}

/// A queue of work on one device. Only the thread that made it can use it.
pub struct MlxStream(sys::mlx_stream);

impl MlxStream {
    pub fn new(device: &MlxDevice) -> Result<Self> {
        // SAFETY: `device` is live for the duration of the call.
        let raw = unsafe { sys::mlx_stream_new_device(device.0) };
        if raw.ctx.is_null() { Err(last_error()) } else { Ok(Self(raw)) }
    }

    /// Waits for all work on this stream to finish.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the stream is live.
        check(unsafe { sys::mlx_synchronize(self.0) })
    }
}

impl Drop for MlxStream {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the handle.
        unsafe { sys::mlx_stream_free(self.0) };
    }
}

/// Lets the GPU keep up to `bytes` resident, so that large models are not paged out.
pub fn set_wired_limit(bytes: usize) -> Result<()> {
    init()?;
    let mut previous = 0;
    // SAFETY: `previous` is a valid place for the old limit.
    check(unsafe { sys::mlx_set_wired_limit(&raw mut previous, bytes) })
}

/// Returns buffers MLX keeps for reuse to the system.
pub fn clear_buffer_cache() -> Result<()> {
    init()?;
    // SAFETY: takes no arguments and only releases buffers nothing refers to.
    check(unsafe { sys::mlx_clear_cache() })
}

// ---------------------------------------------------------------- arrays

/// An array handle. Operations are lazy and run when a result is evaluated.
pub struct MlxArray(sys::mlx_array);

const NULL: sys::mlx_array = sys::mlx_array { ctx: std::ptr::null_mut() };

fn optional(array: Option<&MlxArray>) -> sys::mlx_array {
    array.map_or(NULL, |a| a.0)
}

/// Runs a call that stores its result in a new array.
fn output(call: impl FnOnce(*mut sys::mlx_array) -> c_int) -> Result<MlxArray> {
    // SAFETY: takes no arguments.
    let mut out = MlxArray(unsafe { sys::mlx_array_new() });
    check(call(&raw mut out.0))?;
    if out.0.ctx.is_null() { Err(last_error()) } else { Ok(out) }
}

impl Drop for MlxArray {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the handle, and freeing an empty one is allowed.
        unsafe { sys::mlx_array_free(self.0) };
    }
}

impl Clone for MlxArray {
    fn clone(&self) -> Self {
        // SAFETY: both handles are live. This makes a second reference to the same data and
        // can only fail when memory runs out.
        output(|out| unsafe { sys::mlx_array_set(out, self.0) }).expect("copying an array handle needs no evaluation")
    }
}

impl MlxArray {
    fn from_slice<T: Copy>(data: &[T], shape: &[i32], dtype: sys::mlx_dtype) -> Result<Self> {
        init()?;
        let count: i64 = shape.iter().map(|n| i64::from(*n)).product();
        assert!(shape.iter().all(|n| *n >= 0) && count == data.len() as i64, "the shape does not match the data");
        // SAFETY: `data` holds as many elements as `shape` describes, `dtype` matches `T` at
        // each call below, and the library copies the data before it returns.
        let raw = unsafe { sys::mlx_array_new_data(data.as_ptr().cast(), shape.as_ptr(), shape.len() as c_int, dtype) };
        if raw.ctx.is_null() { Err(last_error()) } else { Ok(Self(raw)) }
    }

    pub fn from_u32(data: &[u32], shape: &[i32]) -> Result<Self> {
        Self::from_slice(data, shape, sys::MLX_UINT32)
    }

    pub fn from_f32(data: &[f32], shape: &[i32]) -> Result<Self> {
        Self::from_slice(data, shape, sys::MLX_FLOAT32)
    }

    pub fn from_bool(data: &[bool], shape: &[i32]) -> Result<Self> {
        Self::from_slice(data, shape, sys::MLX_BOOL)
    }

    /// Makes an array from the bytes that [`MlxArray::to_raw_bytes`] has returned, here or on
    /// another computer.
    pub fn from_raw_bytes(raw: &Hidden) -> Result<Self> {
        init()?;
        raw.check()?;
        let mut aligned: Vec<u32> = Vec::new();
        let mut data = raw.bytes.as_ptr();
        if !data.cast::<u32>().is_aligned() {
            aligned.resize(raw.bytes.len().div_ceil(4), 0);
            // SAFETY: the copy has room for all bytes, and it is new, so the two do not overlap.
            unsafe { std::ptr::copy_nonoverlapping(data, aligned.as_mut_ptr().cast::<u8>(), raw.bytes.len()) };
            data = aligned.as_ptr().cast();
        }
        // SAFETY: `check` has made sure that there are as many bytes as the shape and the type
        // describe. They are aligned for any of the types, each bit pattern is a valid float,
        // and the library copies them before it returns.
        let array = unsafe {
            sys::mlx_array_new_data(
                data.cast(),
                raw.shape.as_ptr(),
                raw.shape.len() as c_int,
                Dtype::from(raw.dtype).raw(),
            )
        };
        if array.ctx.is_null() { Err(last_error()) } else { Ok(Self(array)) }
    }

    /// Copies the values out as they are, after computing them. Nothing is converted, so
    /// [`MlxArray::from_raw_bytes`] restores exactly the same numbers.
    pub fn to_raw_bytes(&self, s: &MlxStream) -> Result<Hidden> {
        let unfit =
            || MlxError::Runtime(format!("{:?} values of shape {:?} cannot be sent", self.dtype(), self.shape()));
        let dtype = match self.dtype() {
            Dtype::F16 => FloatType::F16,
            Dtype::Bf16 => FloatType::Bf16,
            Dtype::F32 => FloatType::F32,
            Dtype::Bool | Dtype::U32 | Dtype::Other(_) => return Err(unfit()),
        };
        let shape: [i32; 3] = self.shape().try_into().map_err(|_| unfit())?;
        let flat = self.contiguous(s)?;
        // SAFETY: the array is live. Once it is evaluated, its data pointer refers to `nbytes`
        // consecutive bytes, because it was made row-contiguous above. Any memory can be read as
        // bytes, and the library returns the pointer without a look at the type.
        let bytes = unsafe {
            check(sys::mlx_array_eval(flat.0))?;
            let len = sys::mlx_array_nbytes(flat.0);
            let data = sys::mlx_array_data_uint8(flat.0);
            if data.is_null() {
                return Err(last_error());
            }
            std::slice::from_raw_parts(data, len).to_vec()
        };
        let raw = Hidden { dtype, shape, bytes };
        raw.check()?;
        Ok(raw)
    }

    pub fn shape(&self) -> &[i32] {
        // SAFETY: the array is live. The shape has `ndim` entries and lives as long as the
        // array, which cannot change while it is borrowed.
        unsafe {
            let len = sys::mlx_array_ndim(self.0);
            let data = sys::mlx_array_shape(self.0);
            if len == 0 || data.is_null() { &[] } else { std::slice::from_raw_parts(data, len) }
        }
    }

    pub fn dtype(&self) -> Dtype {
        // SAFETY: the array is live.
        Dtype::from_raw(unsafe { sys::mlx_array_dtype(self.0) })
    }

    pub fn byte_len(&self) -> usize {
        // SAFETY: the array is live.
        unsafe { sys::mlx_array_nbytes(self.0) }
    }

    /// Copies the values out as `f32`, after computing them.
    pub fn to_f32_vec(&self, s: &MlxStream) -> Result<Vec<f32>> {
        let single = self.cast(Dtype::F32, s)?;
        let flat = single.contiguous(s)?;
        // SAFETY: the array is live. Once it is evaluated, its data pointer refers to `size`
        // consecutive floats: it was converted to `f32` and made row-contiguous above.
        unsafe {
            check(sys::mlx_array_eval(flat.0))?;
            let len = sys::mlx_array_size(flat.0);
            let data = sys::mlx_array_data_float32(flat.0);
            if data.is_null() {
                return Err(last_error());
            }
            Ok(std::slice::from_raw_parts(data, len).to_vec())
        }
    }

    /// Reads the only element of an unsigned array, after computing it.
    pub fn item_u32(&self) -> Result<u32> {
        // SAFETY: the array is live.
        let len = unsafe { sys::mlx_array_size(self.0) };
        if self.dtype() != Dtype::U32 || len != 1 {
            return Err(MlxError::Runtime(format!("expected one integer, found shape {:?}", self.shape())));
        }
        let mut value = 0;
        // SAFETY: the array is live, holds one u32, and `value` is a valid place for it.
        unsafe {
            check(sys::mlx_array_eval(self.0))?;
            check(sys::mlx_array_item_uint32(&raw mut value, self.0))?;
        }
        Ok(value)
    }

    pub fn cast(&self, dtype: Dtype, s: &MlxStream) -> Result<Self> {
        // SAFETY: the array and the stream are live, and the output is a fresh handle. The
        // same holds for every operation below. Shapes are checked by the library.
        output(|out| unsafe { sys::mlx_astype(out, self.0, dtype.raw(), s.0) })
    }

    /// The same values in row order and without gaps. Copies unless the buffer already has
    /// that form and is hardly larger than the values.
    pub fn contiguous(&self, s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`.
        output(|out| unsafe { sys::mlx_contiguous(out, self.0, false, s.0) })
    }

    pub fn add(&self, other: &Self, s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`.
        output(|out| unsafe { sys::mlx_add(out, self.0, other.0, s.0) })
    }

    pub fn multiply(&self, other: &Self, s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`.
        output(|out| unsafe { sys::mlx_multiply(out, self.0, other.0, s.0) })
    }

    pub fn matmul(&self, other: &Self, s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`.
        output(|out| unsafe { sys::mlx_matmul(out, self.0, other.0, s.0) })
    }

    pub fn sigmoid(&self, s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`.
        output(|out| unsafe { sys::mlx_sigmoid(out, self.0, s.0) })
    }

    pub fn reshape(&self, shape: &[i32], s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`. Pointer and length come from the same slice.
        output(|out| unsafe { sys::mlx_reshape(out, self.0, shape.as_ptr(), shape.len(), s.0) })
    }

    pub fn transpose(&self, axes: &[i32], s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`. Pointer and length come from the same slice.
        output(|out| unsafe { sys::mlx_transpose_axes(out, self.0, axes.as_ptr(), axes.len(), s.0) })
    }

    pub fn argmax_last(&self, s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`.
        output(|out| unsafe { sys::mlx_argmax_axis(out, self.0, -1, false, s.0) })
    }

    /// Picks rows by index along the first axis.
    pub fn take_rows(&self, rows: &Self, s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`.
        output(|out| unsafe { sys::mlx_take_axis(out, self.0, rows.0, 0, s.0) })
    }

    pub fn zeros(shape: &[i32], dtype: Dtype, s: &MlxStream) -> Result<Self> {
        // SAFETY: see `cast`. Pointer and length come from the same slice.
        output(|out| unsafe { sys::mlx_zeros(out, shape.as_ptr(), shape.len(), dtype.raw(), s.0) })
    }

    pub fn concat(parts: &[&Self], axis: i32, s: &MlxStream) -> Result<Self> {
        let list = ArrayList::new(parts.iter().copied())?;
        // SAFETY: see `cast`.
        output(|out| unsafe { sys::mlx_concatenate_axis(out, list.0, axis, s.0) })
    }

    /// The elements from `start` up to `stop` along each axis.
    pub fn slice(&self, start: &[i32], stop: &[i32], s: &MlxStream) -> Result<Self> {
        let strides = self.unit_strides(start, stop);
        // SAFETY: see `cast`. `unit_strides` checked that all three lists have one entry per
        // axis.
        output(|out| unsafe {
            sys::mlx_slice(
                out,
                self.0,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                s.0,
            )
        })
    }

    /// A copy with `update` written over the given range. MLX reuses the old buffer when
    /// nothing else refers to it.
    pub fn slice_update(&self, update: &Self, start: &[i32], stop: &[i32], s: &MlxStream) -> Result<Self> {
        let strides = self.unit_strides(start, stop);
        // SAFETY: as for `slice`.
        output(|out| unsafe {
            sys::mlx_slice_update(
                out,
                self.0,
                update.0,
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                s.0,
            )
        })
    }

    fn unit_strides(&self, start: &[i32], stop: &[i32]) -> Vec<i32> {
        let axes = self.shape().len();
        assert!(start.len() == axes && stop.len() == axes, "a slice needs a start and a stop for each axis");
        vec![1; axes]
    }
}

/// How attention is limited to earlier positions.
pub enum Mask<'a> {
    /// No limit. Correct when there is a single query, which comes last.
    None,
    /// Each query sees itself and everything before it, cached positions included.
    Causal,
    /// True where a query may look.
    Explicit(&'a MlxArray),
}

pub fn attention(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    mask: &Mask<'_>,
    s: &MlxStream,
) -> Result<MlxArray> {
    let (mode, array) = match mask {
        Mask::None => (c"", None),
        Mask::Causal => (c"causal", None),
        Mask::Explicit(array) => (c"array", Some(*array)),
    };
    // SAFETY: see `MlxArray::cast`. The mode is NUL-terminated, and the mask and the sinks
    // may be null.
    output(|out| unsafe {
        sys::mlx_fast_scaled_dot_product_attention(
            out,
            queries.0,
            keys.0,
            values.0,
            scale,
            mode.as_ptr(),
            optional(array),
            NULL,
            false,
            s.0,
        )
    })
}

pub fn rms_norm(x: &MlxArray, weight: &MlxArray, eps: f32, s: &MlxStream) -> Result<MlxArray> {
    // SAFETY: see `MlxArray::cast`.
    output(|out| unsafe { sys::mlx_fast_rms_norm(out, x.0, weight.0, eps, s.0) })
}

/// Where rotary frequencies come from: powers of a base, or a list of wavelengths.
pub enum RopeFrequencies<'a> {
    Base(f32),
    Wavelengths(&'a MlxArray),
}

pub fn rope(
    x: &MlxArray,
    dims: i32,
    traditional: bool,
    frequencies: &RopeFrequencies<'_>,
    scale: f32,
    offset: i32,
    s: &MlxStream,
) -> Result<MlxArray> {
    let (base, list) = match frequencies {
        RopeFrequencies::Base(base) => (sys::mlx_optional_float { value: *base, has_value: true }, None),
        RopeFrequencies::Wavelengths(list) => (sys::mlx_optional_float { value: 0.0, has_value: false }, Some(*list)),
    };
    // SAFETY: see `MlxArray::cast`. Exactly one of the base and the list is present.
    output(|out| unsafe { sys::mlx_fast_rope(out, x.0, dims, traditional, base, scale, offset, optional(list), s.0) })
}

/// The arrays of an affine-quantized matrix.
pub struct Quantized<'a> {
    pub weight: &'a MlxArray,
    pub scales: &'a MlxArray,
    pub biases: Option<&'a MlxArray>,
    pub group_size: i32,
    pub bits: i32,
}

fn some(value: i32) -> sys::mlx_optional_int {
    sys::mlx_optional_int { value, has_value: true }
}

/// Computes `x · Wᵀ` for a quantized `W`.
pub fn quantized_matmul(x: &MlxArray, w: &Quantized<'_>, s: &MlxStream) -> Result<MlxArray> {
    // SAFETY: see `MlxArray::cast`. The mode is NUL-terminated and the biases may be null.
    output(|out| unsafe {
        sys::mlx_quantized_matmul(
            out,
            x.0,
            w.weight.0,
            w.scales.0,
            optional(w.biases),
            true,
            some(w.group_size),
            some(w.bits),
            c"affine".as_ptr(),
            s.0,
        )
    })
}

pub fn dequantize(w: &Quantized<'_>, s: &MlxStream) -> Result<MlxArray> {
    let same_type = sys::mlx_optional_dtype { value: sys::MLX_FLOAT32, has_value: false };
    // SAFETY: as for `quantized_matmul`. The global scale may be null.
    output(|out| unsafe {
        sys::mlx_dequantize(
            out,
            w.weight.0,
            w.scales.0,
            optional(w.biases),
            some(w.group_size),
            some(w.bits),
            c"affine".as_ptr(),
            NULL,
            same_type,
            s.0,
        )
    })
}

struct ArrayList(sys::mlx_vector_array);

impl ArrayList {
    fn new<'a>(arrays: impl IntoIterator<Item = &'a MlxArray>) -> Result<Self> {
        init()?;
        // SAFETY: takes no arguments.
        let list = Self(unsafe { sys::mlx_vector_array_new() });
        for array in arrays {
            // SAFETY: both handles are live, and the list takes its own reference.
            check(unsafe { sys::mlx_vector_array_append_value(list.0, array.0) })?;
        }
        Ok(list)
    }
}

impl Drop for ArrayList {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the handle.
        unsafe { sys::mlx_vector_array_free(self.0) };
    }
}

/// Computes the arrays and waits for the results.
pub fn eval<'a>(arrays: impl IntoIterator<Item = &'a MlxArray>) -> Result<()> {
    let list = ArrayList::new(arrays)?;
    // SAFETY: the list is live and holds only live arrays.
    check(unsafe { sys::mlx_eval(list.0) })
}

/// Starts computing the arrays and returns right away.
pub fn async_eval<'a>(arrays: impl IntoIterator<Item = &'a MlxArray>) -> Result<()> {
    let list = ArrayList::new(arrays)?;
    // SAFETY: as for `eval`. MLX keeps its own references until the work is done.
    check(unsafe { sys::mlx_async_eval(list.0) })
}

// ---------------------------------------------------------------- safetensors

struct ArrayMap(sys::mlx_map_string_to_array);

impl Drop for ArrayMap {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the handle.
        unsafe { sys::mlx_map_string_to_array_free(self.0) };
    }
}

struct TextMap(sys::mlx_map_string_to_string);

impl Drop for TextMap {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the handle.
        unsafe { sys::mlx_map_string_to_string_free(self.0) };
    }
}

/// The arrays of a safetensors file, and the metadata value that was asked for.
pub struct Loaded {
    pub arrays: HashMap<String, MlxArray>,
    pub note: Option<String>,
}

/// Opens a safetensors file. The data is read when an array is first evaluated. `s` must
/// be a CPU stream, because MLX reads files there. `note` names a metadata entry to return.
pub fn load_safetensors(path: &Path, note: Option<&CStr>, s: &MlxStream) -> Result<Loaded> {
    init()?;
    let path = c_path(path)?;
    // SAFETY: the path is NUL-terminated, and the outputs are the fresh maps `load_with` made.
    load_with(note, |arrays, texts| unsafe { sys::mlx_load_safetensors(arrays, texts, path.as_ptr(), s.0) })
}

/// Like [`load_safetensors`], for a file that is already in memory.
pub fn load_safetensors_bytes(bytes: Arc<Vec<u8>>, note: Option<&CStr>, s: &MlxStream) -> Result<Loaded> {
    init()?;
    let reader = memory_file::MemoryReader::new(bytes)?;
    // SAFETY: the reader is live. MLX shares ownership of what is behind it, so it stays
    // usable after this handle is dropped.
    load_with(note, |arrays, texts| unsafe { sys::mlx_load_safetensors_reader(arrays, texts, reader.raw(), s.0) })
}

fn load_with(
    note: Option<&CStr>,
    call: impl FnOnce(*mut sys::mlx_map_string_to_array, *mut sys::mlx_map_string_to_string) -> c_int,
) -> Result<Loaded> {
    // SAFETY: these take no arguments.
    let (mut map, mut texts) =
        unsafe { (ArrayMap(sys::mlx_map_string_to_array_new()), TextMap(sys::mlx_map_string_to_string_new())) };
    check(call(&raw mut map.0, &raw mut texts.0))?;

    let mut arrays = HashMap::new();
    // SAFETY: the map outlives the iterator, which is freed below on every path.
    let iterator = unsafe { sys::mlx_map_string_to_array_iterator_new(map.0) };
    let result = loop {
        let mut key: *const c_char = std::ptr::null();
        // SAFETY: takes no arguments.
        let mut value = MlxArray(unsafe { sys::mlx_array_new() });
        // SAFETY: the iterator is live and both outputs are valid places.
        match unsafe { sys::mlx_map_string_to_array_iterator_next(&raw mut key, &raw mut value.0, iterator) } {
            0 if !key.is_null() => {
                // SAFETY: the key is NUL-terminated and belongs to the map, which is live.
                let name = unsafe { CStr::from_ptr(key) }.to_string_lossy().into_owned();
                arrays.insert(name, value);
            }
            // The library reports the end of the map with 2 and does not set an error.
            2 => break Ok(()),
            _ => break Err(last_error()),
        }
    };
    // SAFETY: created above and not used again.
    unsafe { sys::mlx_map_string_to_array_iterator_free(iterator) };
    result?;

    let note = note.and_then(|name| {
        let mut value: *const c_char = std::ptr::null();
        // SAFETY: the map is live and the name is NUL-terminated. On success the value points
        // into the map and is copied before the map is freed.
        unsafe {
            let status = sys::mlx_map_string_to_string_get(&raw mut value, texts.0, name.as_ptr());
            (status == 0 && !value.is_null()).then(|| CStr::from_ptr(value).to_string_lossy().into_owned())
        }
    });
    if note.is_none() {
        // A missing entry is an answer here, so its message must not surface later.
        LAST_ERROR.with(|slot| slot.borrow_mut().take());
    }
    Ok(Loaded { arrays, note })
}

/// Writes arrays to a safetensors file. The path must end in `.safetensors`, because MLX
/// appends that to any other name.
pub fn save_safetensors(path: &Path, arrays: &[(String, MlxArray)], note: (&CStr, &str)) -> Result<()> {
    init()?;
    if path.extension().is_none_or(|e| e != "safetensors") {
        return Err(MlxError::Runtime(format!("{} must end in .safetensors", path.display())));
    }
    let path = c_path(path)?;
    let text = |t: &str| CString::new(t).map_err(|_| MlxError::Runtime("a name contains a NUL byte".into()));
    // SAFETY: these take no arguments.
    let (map, texts) =
        unsafe { (ArrayMap(sys::mlx_map_string_to_array_new()), TextMap(sys::mlx_map_string_to_string_new())) };
    for (name, array) in arrays {
        let name = text(name)?;
        // SAFETY: all handles are live, and the map copies the name and shares the array.
        check(unsafe { sys::mlx_map_string_to_array_insert(map.0, name.as_ptr(), array.0) })?;
    }
    let value = text(note.1)?;
    // SAFETY: the map is live and copies both NUL-terminated strings.
    check(unsafe { sys::mlx_map_string_to_string_insert(texts.0, note.0.as_ptr(), value.as_ptr()) })?;
    // SAFETY: the path is NUL-terminated and both maps are live.
    check(unsafe { sys::mlx_save_safetensors(path.as_ptr(), map.0, texts.0) })
}

#[cfg(test)]
mod tests;
