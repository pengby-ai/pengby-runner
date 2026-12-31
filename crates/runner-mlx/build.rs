//! Compares the headers of the MLX C library with what this crate expects, if they are
//! installed. The library itself is opened when the program runs, so it is not needed here.

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=MLX_C_LIB_DIR");
    let is = |name: &str, value: &str| env::var(name).is_ok_and(|v| v == value);
    if !(is("CARGO_CFG_TARGET_OS", "macos") && is("CARGO_CFG_TARGET_ARCH", "aarch64"))
        || env::var_os("CARGO_FEATURE_MLX").is_none()
    {
        return;
    }
    match env::var_os("MLX_C_LIB_DIR").filter(|dir| !dir.is_empty()) {
        Some(dir) => check_headers(&PathBuf::from(dir).join("../include/mlx/c")),
        None => check_headers(Path::new("/opt/homebrew/include/mlx/c")),
    }
}

/// The C interface changes between releases, and a mismatch would corrupt memory instead
/// of failing. So compare the installed headers with the signatures this crate declares.
fn check_headers(headers: &Path) {
    let expected = [
        (
            "fast.h",
            "int mlx_fast_scaled_dot_product_attention(mlx_array*res,const mlx_array queries,const mlx_array keys,\
             const mlx_array values,float scale,const char*mask_mode,const mlx_array mask_arr,const mlx_array sinks,\
             bool force_fused,const mlx_stream s);",
        ),
        (
            "fast.h",
            "int mlx_fast_rope(mlx_array*res,const mlx_array x,int dims,bool traditional,mlx_optional_float base,\
             float scale,int offset,const mlx_array freqs,const mlx_stream s);",
        ),
        (
            "ops.h",
            "int mlx_quantized_matmul(mlx_array*res,const mlx_array x,const mlx_array w,const mlx_array scales,\
             const mlx_array biases,bool transpose,mlx_optional_int group_size,mlx_optional_int bits,\
             const char*mode,const mlx_stream s);",
        ),
        (
            "ops.h",
            "int mlx_dequantize(mlx_array*res,const mlx_array w,const mlx_array scales,const mlx_array biases,\
             mlx_optional_int group_size,mlx_optional_int bits,const char*mode,const mlx_array global_scale,\
             mlx_optional_dtype dtype,const mlx_stream s);",
        ),
        ("array.h", "size_t mlx_array_nbytes(const mlx_array arr);"),
        ("array.h", "const uint8_t*mlx_array_data_uint8(const mlx_array arr);"),
        ("array.h", "mlx_array mlx_array_new_data(const void*data,const int*shape,int dim,mlx_dtype dtype);"),
        ("error.h", "void mlx_set_error_handler(mlx_error_handler_func handler,void*data,void(*dtor)(void*));"),
    ];
    for (file, signature) in expected {
        let path = headers.join(file);
        // Without headers there is nothing to compare. Naming a file that does not exist below
        // would make Cargo build the crate anew each time.
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        println!("cargo::rerun-if-changed={}", path.display());
        if !normalize(&text).contains(&normalize(signature)) {
            let name = signature.split('(').next().unwrap_or_default().rsplit(' ').next().unwrap_or_default();
            panic!(
                "{} declares `{name}` differently than this crate expects. The runner is written for mlx-c 0.7.0 \
                 and 0.8.0; install one of them or build with --no-default-features.",
                path.display()
            );
        }
    }
}

/// Drops comments and all white space that does not separate two words.
fn normalize(text: &str) -> String {
    let mut code = String::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once("/*") {
        code.push_str(before);
        code.push(' ');
        rest = after.split_once("*/").map_or("", |(_, tail)| tail);
    }
    code.push_str(rest);
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = String::with_capacity(code.len());
    let mut pending = false;
    for c in code.chars() {
        if c.is_whitespace() {
            pending = true;
            continue;
        }
        if pending && word(c) && out.chars().next_back().is_some_and(word) {
            out.push(' ');
        }
        pending = false;
        out.push(c);
    }
    out
}
