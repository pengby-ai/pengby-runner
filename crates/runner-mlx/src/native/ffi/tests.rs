use super::*;

fn gpu() -> MlxStream {
    MlxStream::new(&MlxDevice::gpu().unwrap()).unwrap()
}

fn cpu() -> MlxStream {
    MlxStream::new(&MlxDevice::cpu().unwrap()).unwrap()
}

fn ramp(shape: &[i32]) -> MlxArray {
    let count: i32 = shape.iter().product();
    let data: Vec<f32> = (0..count).map(|n| n as f32).collect();
    MlxArray::from_f32(&data, shape).unwrap()
}

#[test]
fn reports_errors_instead_of_ending_the_process() {
    let s = gpu();
    let Err(MlxError::Runtime(message)) = ramp(&[2, 3]).matmul(&ramp(&[2, 3]), &s) else { panic!("shapes clash") };
    assert!(message.contains("matmul"), "{message}");
    // The failure must not leak into the next call.
    assert_eq!(ramp(&[1, 2]).matmul(&ramp(&[2, 1]), &s).unwrap().to_f32_vec(&s).unwrap(), [1.0]);
    assert!(load_safetensors(Path::new("/no/such/file.safetensors"), None, &cpu()).is_err());
}

#[test]
fn reads_transposed_and_sliced_views_in_row_order() {
    let s = gpu();
    let array = ramp(&[2, 3]);
    assert_eq!(array.transpose(&[1, 0], &s).unwrap().to_f32_vec(&s).unwrap(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    let part = array.slice(&[0, 1], &[2, 3], &s).unwrap();
    assert_eq!((part.shape(), part.to_f32_vec(&s).unwrap()), (&[2, 2][..], vec![1.0, 2.0, 4.0, 5.0]));
}

#[test]
fn updating_a_slice_leaves_other_references_unchanged() {
    let s = gpu();
    let array = ramp(&[1, 4]);
    let copy = array.clone();
    let changed = array.slice_update(&MlxArray::from_f32(&[9.0], &[1, 1]).unwrap(), &[0, 2], &[1, 3], &s).unwrap();
    assert_eq!(changed.to_f32_vec(&s).unwrap(), [0.0, 1.0, 9.0, 3.0]);
    drop(array);
    assert_eq!(copy.to_f32_vec(&s).unwrap(), [0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn argmax_returns_an_index() {
    let s = gpu();
    let array = MlxArray::from_f32(&[0.1, 3.0, -2.0], &[1, 3]).unwrap();
    assert_eq!(array.argmax_last(&s).unwrap().item_u32().unwrap(), 1);
    assert!(array.item_u32().is_err());
}

#[test]
fn causal_mode_equals_an_explicit_mask_with_cached_positions() {
    let s = gpu();
    let shape = |len: i32| [1, 2, len, 8];
    let wave = |len: i32, k: f32| {
        let data: Vec<f32> = (0..2 * len * 8).map(|n| (n as f32 * k).sin()).collect();
        MlxArray::from_f32(&data, &shape(len)).unwrap()
    };
    let (q, k, v) = (wave(3, 0.7), wave(7, 0.3), wave(7, 1.1));
    let allowed: Vec<bool> = (0..3).flat_map(|row| (0..7).map(move |col| col <= row + 4)).collect();
    let explicit = MlxArray::from_bool(&allowed, &[3, 7]).unwrap();
    let run = |mask: &Mask<'_>| attention(&q, &k, &v, 0.35, mask, &s).unwrap().to_f32_vec(&s).unwrap();
    let (causal, array, open) = (run(&Mask::Causal), run(&Mask::Explicit(&explicit)), run(&Mask::None));
    assert!(causal.iter().zip(&array).all(|(a, b)| (a - b).abs() < 1e-5));
    assert!(causal.iter().zip(&open).any(|(a, b)| (a - b).abs() > 1e-3));
}

#[test]
fn safetensors_round_trip_through_files_and_memory() {
    let (s, io) = (gpu(), cpu());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.safetensors");
    let half = ramp(&[2, 3]).cast(Dtype::Bf16, &s).unwrap();
    save_safetensors(&path, &[("a".into(), half), ("b".into(), ramp(&[4]))], (c"note", "hello")).unwrap();

    let from_file = load_safetensors(&path, Some(c"note"), &io).unwrap();
    let bytes = Arc::new(std::fs::read(&path).unwrap());
    let from_memory = load_safetensors_bytes(bytes.clone(), Some(c"note"), &io).unwrap();
    for loaded in [&from_file, &from_memory] {
        assert_eq!(loaded.note.as_deref(), Some("hello"));
        assert_eq!((loaded.arrays["a"].dtype(), loaded.arrays["a"].shape()), (Dtype::Bf16, &[2, 3][..]));
        assert_eq!(loaded.arrays["a"].to_f32_vec(&s).unwrap(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(loaded.arrays["b"].to_f32_vec(&s).unwrap(), [0.0, 1.0, 2.0, 3.0]);
    }
    assert!(load_safetensors(&path, Some(c"other"), &io).unwrap().note.is_none());
    // MLX must give the buffer back once nothing uses it.
    drop(from_memory);
    s.synchronize().unwrap();
    io.synchronize().unwrap();
    assert_eq!(Arc::strong_count(&bytes), 1);
    assert!(load_safetensors_bytes(Arc::new(vec![1, 2, 3]), None, &io).is_err());
    assert!(save_safetensors(&dir.path().join("x.pkv"), &[], (c"note", "")).is_err());
}

#[test]
fn arrays_do_not_leak() {
    let s = gpu();
    let bytes = Arc::new({
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.safetensors");
        save_safetensors(&path, &[("a".into(), ramp(&[64]))], (c"note", "")).unwrap();
        std::fs::read(&path).unwrap()
    });
    let io = cpu();
    for _ in 0..200 {
        let loaded = load_safetensors_bytes(bytes.clone(), None, &io).unwrap();
        let sum = loaded.arrays["a"].add(&loaded.arrays["a"], &s).unwrap();
        eval([&sum.clone(), &sum]).unwrap();
    }
    s.synchronize().unwrap();
    io.synchronize().unwrap();
    assert_eq!(Arc::strong_count(&bytes), 1);
}

#[test]
fn reports_a_version_and_a_memory_recommendation() {
    assert!(version().unwrap().starts_with("0."));
    assert!(MlxDevice::gpu().unwrap().recommended_memory().unwrap() > 1 << 30);
}

#[test]
fn raw_bytes_restore_every_float_type_exactly() {
    let s = gpu();
    // Values that need all the digits, and some that are easily lost.
    let mut data: Vec<f32> = (0..2 * 5 * 7).map(|n| (n as f32 * 0.37).sin() * 10f32.powi(n % 9 - 4)).collect();
    data[..4].copy_from_slice(&[-0.0, f32::INFINITY, f32::NEG_INFINITY, 0.0]);
    let full = MlxArray::from_f32(&data, &[1, 10, 7]).unwrap();
    for (kind, dtype, size) in
        [(FloatType::F16, Dtype::F16, 2), (FloatType::Bf16, Dtype::Bf16, 2), (FloatType::F32, Dtype::F32, 4)]
    {
        let array = full.cast(dtype, &s).unwrap();
        // Neither a transposed array nor a part of one is stored in the order of its rows.
        let turned = array.transpose(&[0, 2, 1], &s).unwrap();
        let part = turned.slice(&[0, 2, 3], &[1, 6, 9], &s).unwrap();
        for (view, shape) in [(&array, [1, 10, 7]), (&turned, [1, 7, 10]), (&part, [1, 4, 6])] {
            let raw = view.to_raw_bytes(&s).unwrap();
            assert_eq!((raw.dtype, raw.shape), (kind, shape));
            assert_eq!(raw.bytes.len(), shape.iter().product::<i32>() as usize * size);
            let back = MlxArray::from_raw_bytes(&raw).unwrap();
            assert_eq!((back.dtype(), back.shape()), (dtype, &shape[..]));
            let bits = |a: &MlxArray| a.to_f32_vec(&s).unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(&back), bits(view), "{kind:?} {shape:?}");
            assert_eq!(back.to_raw_bytes(&s).unwrap(), raw);
        }
    }
}

#[test]
fn raw_bytes_that_make_no_sense_are_refused() {
    let s = gpu();
    let raw = Hidden { dtype: FloatType::F32, shape: [1, 2, 3], bytes: vec![0; 23] };
    assert!(matches!(MlxArray::from_raw_bytes(&raw), Err(MlxError::Remote(_))));
    assert!(ramp(&[2, 3]).to_raw_bytes(&s).is_err(), "not three axes");
    let whole = ramp(&[1, 2, 3]).cast(Dtype::U32, &s).unwrap();
    assert!(whole.to_raw_bytes(&s).is_err(), "not a float");
}

/// The library is looked up once per process, so each of these needs a process of its own.
fn in_another_process(test: &str, dir: &Path) -> bool {
    if std::env::var_os("RUNNER_TEST_INNER").is_some() {
        return true;
    }
    let name = format!("{}::{test}", module_path!().split_once("::").unwrap().1);
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.args([&name, "--exact", "--nocapture"]).env("MLX_C_LIB_DIR", dir).env("RUNNER_TEST_INNER", "1");
    let output = command.output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout) + String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success() && text.contains("1 passed"), "{text}");
    false
}

/// Nothing works without the library, but nothing crashes either.
fn expect_unavailable(part: &str) {
    assert!(!is_loaded() && version().is_none() && crate::runtime_version().is_none());
    let reason = load_error().unwrap();
    assert!(reason.contains(part) && reason.contains("brew install mlx-c"), "{reason}");
    let errors = [
        MlxDevice::gpu().err(),
        MlxDevice::cpu().err(),
        crate::check_device().err(),
        MlxArray::from_f32(&[1.0], &[1]).err(),
        eval([]).err(),
        clear_buffer_cache().err(),
    ];
    for error in errors {
        assert!(matches!(&error, Some(MlxError::Unavailable(text)) if text == reason), "{error:?}");
    }
}

#[test]
fn a_missing_library_is_an_ordinary_error() {
    if in_another_process("a_missing_library_is_an_ordinary_error", Path::new("/nonexistent")) {
        expect_unavailable("libmlxc.dylib was not found at /nonexistent/libmlxc.dylib");
    }
}

#[test]
fn a_file_that_is_no_library_is_an_ordinary_error() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("libmlxc.dylib"), "not a library").unwrap();
    if in_another_process("a_file_that_is_no_library_is_an_ordinary_error", dir.path()) {
        expect_unavailable("cannot be used");
    }
}

#[test]
fn a_library_without_the_needed_functions_is_an_ordinary_error() {
    // Any other library will do. This one is always next to the right one.
    let Some(other) = ["/opt/homebrew/lib", "/usr/local/lib"]
        .map(|dir| Path::new(dir).join("libmlx.dylib"))
        .into_iter()
        .find(|path| path.exists())
    else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    std::os::unix::fs::symlink(other, dir.path().join("libmlxc.dylib")).unwrap();
    if in_another_process("a_library_without_the_needed_functions_is_an_ordinary_error", dir.path()) {
        expect_unavailable("it lacks `mlx_");
    }
}
