//! [`GpuResources`]'s tests, on a card (tier 4): the workspace bound
//! once, the solver's work held to its query at the caller's line with
//! nothing enqueued, and the symmetric products and the fp64 emulation
//! against host references; and [`blas_extent`]'s bound, on the host.

#![expect(clippy::let_underscore_must_use, reason = "a test module")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "test sizes are literals"
)]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::*;

use crate::device::tests::{DeviceBuf, Pinned, as_child};

// SAFETY: a test's buffer is device memory no host thread dereferences;
// moving it moves the address alone, freed once by its drop.
unsafe impl<T> Send for DeviceBuf<T> {}

#[test]
fn blas_extent_takes_i32_max_and_refuses_one_past() {
    let top = i32::MAX as usize;
    assert_eq!(blas_extent("n²", top), Ok(i32::MAX));
    let past = blas_extent("n²", top + 1).unwrap_err();
    assert_eq!(past.kind, fb_core::error_handling::ErrorKind::Unsupported);
    assert_eq!(
        past.message,
        format!("n² of {} is past the BLAS's 32-bit dispatch", top + 1)
    );
    assert_eq!(past.origin.file(), file!());
}

/// `values` on the device, through `stream`, synced.
fn device<E: Copy>(stream: &Stream, values: &[E]) -> DeviceBuf<E> {
    let mut buf = DeviceBuf::new(values.len());
    let staged = stream.upload(&mut buf, Pinned::from(values)).unwrap();
    drop(staged.sync().unwrap());
    buf
}

/// The first `len` elements of `buf`, read after `stream` drains.
fn host<E: Copy + Default>(stream: &Stream, buf: &DeviceBuf<E>, len: usize) -> Vec<E> {
    let out = Pinned::from(&vec![E::default(); len]);
    let out = stream.download(out, &part(buf, 0, len)).unwrap();
    out.sync().unwrap().read()
}

/// Uniform in [-1, 1): splitmix64, so each case's numbers are its own.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// GPU 0's resources, the runtime's own library checked first.
fn gpu0() -> std::sync::Mutex<GpuResources> {
    crate::check_library().unwrap();
    GpuResources::new(0, 0)
}

/// Once a GPU's handles exist on HIP, rocBLAS's hipBLASLt routing is off:
/// `ROCBLAS_USE_HIPBLASLT` is `0` where the runtime's library set it at load,
/// and a value the process named before that is left as it was. On CUDA the
/// library sets nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rocblas_hipblaslt_routing_is_off_on_hip() {
    let _gpu = gpu0();
    // SAFETY: a host function of no arguments that reads one static.
    let set_at_load = unsafe { crate::fb_hipblaslt_off() };
    let value = std::env::var("ROCBLAS_USE_HIPBLASLT").ok();
    if env!("FB_KERNELS_BACKEND") == "HIP" {
        if set_at_load {
            assert_eq!(value.as_deref(), Some("0"));
        } else {
            // Left alone only for a value the process already named.
            assert!(value.is_some(), "unset after the handles' create");
        }
    } else {
        assert!(!set_at_load, "a CUDA build set ROCBLAS_USE_HIPBLASLT");
    }
}

/// The workspace is bound once, and a gemm then runs on it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_gemm_runs_on_the_bound_workspace() {
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    held.bind_workspace(DeviceBuf::<u8>::new(HANDLE_WORKSPACE_BYTES))
        .unwrap();
    let a = device(held.stream(), &[1.0, 2.0, 3.0, 4.0]);
    let b = device(held.stream(), &[5.0, 6.0, 7.0, 8.0]);
    let mut c = device(held.stream(), &[0.0; 4]);
    held.gemm(OP_N, OP_N, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &mut c, 2)
        .unwrap();
    // [[1, 3], [2, 4]] [[5, 7], [6, 8]], column-major.
    assert_eq!(host(held.stream(), &c, 4), [23.0, 34.0, 31.0, 46.0]);
}

/// A second workspace is refused: the library would keep the first's
/// pointer for calls in flight.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[should_panic(expected = "Pre-condition of bind_workspace violated: the workspace is bound once")]
fn a_second_workspace_panics() {
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    held.bind_workspace(DeviceBuf::<u8>::new(HANDLE_WORKSPACE_BYTES))
        .unwrap();
    let _ = held.bind_workspace(DeviceBuf::<u8>::new(HANDLE_WORKSPACE_BYTES));
}

/// A gemm whose C is one element short panics naming it.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[should_panic(expected = "gemm: C is 2 × 2 at leading dimension 2, 4 elements")]
fn a_short_gemm_operand_panics_before_anything_is_enqueued() {
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let a = DeviceBuf::<f64>::new(4);
    let mut c = DeviceBuf::<f64>::new(3);
    let _ = held.gemm(OP_N, OP_N, 2, 2, 2, 1.0, &a, 2, &a, 2, 0.0, &mut c, 2);
}

/// A one-tile product over a long inner dimension, which `gemm` and
/// `gemm_strided_batched` run as gemvs, is the gemm's: Aᵀ B at 3 × 2
/// with beta, a row of A at `lda` 1 by a column of B (the NEVPT2 Sijrs
/// dot), a column of B transposed at `ldb` 1, and a batch of dots (the
/// Davidson's). Each element within `2 k ε Σ |a b| + ε |β c|` of the
/// host's sum, a dot's worst-case rounding (Higham, Thm. 3.5) in either
/// order.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_one_tile_product_over_a_long_inner_dimension_is_the_gemms() {
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let k = 4099usize;
    let mut state = 4104;
    let a: Vec<f64> = (0..3 * k).map(|_| uniform(&mut state)).collect();
    let b: Vec<f64> = (0..3 * k).map(|_| uniform(&mut state)).collect();
    let c0: Vec<f64> = (0..6).map(|_| uniform(&mut state)).collect();
    let (a_dev, b_dev) = (device(held.stream(), &a), device(held.stream(), &b));
    let ki = k as i32;
    // C[i, j] = alpha Σ_l a[i k + l] b[j k + l] + beta c0, against its bar.
    let check = |what: &str, got: &[f64], m: usize, alpha: f64, beta: f64| {
        for (ix, &g) in got.iter().enumerate() {
            let (i, j) = (ix % m, ix / m);
            let terms = (0..k).map(|l| alpha * a[i * k + l] * b[j * k + l]);
            let (want, size) = terms.fold((beta * c0[ix], 0.0), |(s, z), t| (s + t, z + t.abs()));
            let bar = 2.0 * k as f64 * f64::EPSILON * size + f64::EPSILON * (beta * c0[ix]).abs();
            assert!(
                (g - want).abs() <= bar,
                "{what} [{i}, {j}]: {g} against {want}, bar {bar:e}"
            );
        }
    };
    let mut c = device(held.stream(), &c0);
    held.gemm(
        OP_T, OP_N, 3, 2, ki, 1.5, &a_dev, ki, &b_dev, ki, 0.5, &mut c, 3,
    )
    .unwrap();
    check("Aᵀ B", &host(held.stream(), &c, 6), 3, 1.5, 0.5);
    let mut c = device(held.stream(), &c0);
    held.gemm(
        OP_N, OP_N, 1, 1, ki, 1.0, &a_dev, 1, &b_dev, ki, 1.0, &mut c, 1,
    )
    .unwrap();
    check("a row by b", &host(held.stream(), &c, 1), 1, 1.0, 1.0);
    let mut c = device(held.stream(), &c0);
    held.gemm(
        OP_T, OP_T, 2, 1, ki, -1.0, &a_dev, ki, &b_dev, 1, 0.0, &mut c, 2,
    )
    .unwrap();
    check("Aᵀ bᵀ", &host(held.stream(), &c, 2), 2, -1.0, 0.0);
    let mut c = device(held.stream(), &c0);
    let s = k as i64;
    held.gemm_strided_batched(
        OP_T, OP_N, 1, 1, ki, 1.0, &a_dev, ki, s, &b_dev, ki, s, 0.0, &mut c, 1, 1, 3,
    )
    .unwrap();
    let dots = host(held.stream(), &c, 3);
    for (i, &g) in dots.iter().enumerate() {
        let terms = (0..k).map(|l| a[i * k + l] * b[i * k + l]);
        let (want, size) = terms.fold((0.0, 0.0), |(s, z), t| (s + t, z + t.abs()));
        let bar = 2.0 * k as f64 * f64::EPSILON * size;
        assert!(
            (g - want).abs() <= bar,
            "dot {i}: {g} against {want}, bar {bar:e}"
        );
    }
}

/// At alpha and beta zero a batch only zeroes C, A and B unread:
/// 10⁶ one-element products over NaN operands and a NaN C are 10⁶ zeros,
/// one enqueue in place of the library's memset a batch matrix; and a C
/// whose batch is not one run (`ldc` past m) the library's, zeros too with
/// its padding rows left as they were. Each one's time is printed beside
/// the same batch at alpha one; a wall-clock bar would flake on a shared
/// card, so none is held.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_batch_at_alpha_and_beta_zero_zeroes_c_reading_nothing() {
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let batch = 1_000_000usize;
    let nan = |len: usize| {
        let mut buf = DeviceBuf::<f64>::new(len);
        held.stream().fill(&mut buf, 0xFF).unwrap();
        buf
    };
    let (a, b) = (nan(batch), nan(batch));
    let mut c = nan(batch);
    let bi = batch as i32;
    let timed = |what: &str, run: &mut dyn FnMut()| {
        drop(host(held.stream(), &a, 1));
        let start = std::time::Instant::now();
        run();
        drop(host(held.stream(), &a, 1));
        eprintln!("{what}: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
    };
    timed("10⁶ 1 × 1 products at alpha 0, beta 0", &mut || {
        held.gemm_strided_batched(
            OP_N, OP_N, 1, 1, 1, 0.0, &a, 1, 1, &b, 1, 1, 0.0, &mut c, 1, 1, bi,
        )
        .unwrap();
    });
    let got = host(held.stream(), &c, batch);
    let off = got.iter().filter(|&&x| x.to_bits() != 0).count();
    assert_eq!(off, 0, "{off} of the {batch} elements are not +0");
    let ones = device(held.stream(), &vec![1.0; batch]);
    timed("the same at alpha 1", &mut || {
        held.gemm_strided_batched(
            OP_N, OP_N, 1, 1, 1, 1.0, &ones, 1, 1, &ones, 1, 1, 0.0, &mut c, 1, 1, bi,
        )
        .unwrap();
    });
    // C 1 × 1 at ldc 2: each batch's second row is padding, kept.
    let mut padded = nan(2 * 8);
    held.gemm_strided_batched(
        OP_N,
        OP_N,
        1,
        1,
        1,
        0.0,
        &a,
        1,
        1,
        &b,
        1,
        1,
        0.0,
        &mut padded,
        2,
        2,
        8,
    )
    .unwrap();
    let got = host(held.stream(), &padded, 16);
    for (i, x) in got.iter().enumerate() {
        let kept = if i % 2 == 0 {
            x.to_bits() == 0
        } else {
            x.is_nan()
        };
        assert!(kept, "element {i} of the padded C is {x}");
    }
}

/// A C past 2²¹ columns is the host's product in every column: `C (6 ×
/// 2²¹ + 64) = A (6 × 6) B + C`, the PC-NEVPT2 Sijr walk's einsum shape at
/// L-RSB, whose columns past 2²¹ the gfx1200's rocBLAS got wrong by up to
/// 1.9, and the same as a batch of one. Each element within `2 k ε
/// Σ |a b| + ε |c|`, a six-term dot's worst-case rounding.
/// Slow (`docs/testing.md`, "Slow cases"): the host's product over 2²¹ columns; `a_one_tile_product_over_a_long_inner_dimension_is_the_gemms` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_gemm_past_two_to_the_21_columns_is_the_hosts() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let (m, k, n) = (6usize, 6usize, (1usize << 21) + 64);
    let mut state = 4118;
    let a: Vec<f64> = (0..m * k).map(|_| uniform(&mut state)).collect();
    let b: Vec<f64> = (0..k * n).map(|_| uniform(&mut state)).collect();
    let c0: Vec<f64> = (0..m * n).map(|_| uniform(&mut state)).collect();
    let (a_dev, b_dev) = (device(held.stream(), &a), device(held.stream(), &b));
    let check = |what: &str, got: &[f64]| {
        for (ix, &g) in got.iter().enumerate() {
            let (i, j) = (ix % m, ix / m);
            let terms = (0..k).map(|l| a[i + l * m] * b[l + j * k]);
            let (want, size) = terms.fold((c0[ix], 0.0), |(s, z), t| (s + t, z + t.abs()));
            let bar = 2.0 * k as f64 * f64::EPSILON * size + f64::EPSILON * c0[ix].abs();
            assert!(
                (g - want).abs() <= bar,
                "{what} [{i}, {j}]: {g} against {want}, bar {bar:e}"
            );
        }
    };
    let (mi, ki, ni) = (m as i32, k as i32, n as i32);
    let mut c = device(held.stream(), &c0);
    held.gemm(
        OP_N, OP_N, mi, ni, ki, 1.0, &a_dev, mi, &b_dev, ki, 1.0, &mut c, mi,
    )
    .unwrap();
    check("gemm", &host(held.stream(), &c, m * n));
    let mut c = device(held.stream(), &c0);
    let (sa, sb, sc) = ((m * k) as i64, (k * n) as i64, (m * n) as i64);
    held.gemm_strided_batched(
        OP_N, OP_N, mi, ni, ki, 1.0, &a_dev, mi, sa, &b_dev, ki, sb, 1.0, &mut c, mi, sc, 1,
    )
    .unwrap();
    check("gemm_strided_batched", &host(held.stream(), &c, m * n));
}

/// syevd with its queried work: the eigenvalues of `[[2, -1, 0], [-1, 2,
/// -1], [0, -1, 2]]`, `2 - √2`, 2 and `2 + √2`, and a zero flag.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn syevd_with_its_queried_work_diagonalizes() {
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let lwork = held.syevd_lwork(3).unwrap();
    let mut a = device(
        held.stream(),
        &[2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0],
    );
    let mut w = DeviceBuf::<f64>::new(3);
    let mut work = DeviceBuf::<f64>::new(lwork);
    let mut info = DeviceBuf::<i32>::new(1);
    held.syevd(3, &mut a, &mut w, &mut work, &mut info).unwrap();
    assert_eq!(host(held.stream(), &info, 1), [0]);
    let s = 2f64.sqrt();
    for (got, want) in host(held.stream(), &w, 3)
        .iter()
        .zip([2.0 - s, 2.0, 2.0 + s])
    {
        assert!((got - want).abs() < 1e-14, "{got} against {want}");
    }
}

/// The order of the short-work cases.
const SHORT: usize = 64;

/// A work buffer one element under the query panics, naming the call and
/// the query. [`a_short_syevd_work_buffer_panics_at_its_caller`] runs it as
/// a child for the line.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[should_panic(expected = "syevd at n = 64: the work buffer holds")]
fn a_short_syevd_work_buffer_panics() {
    as_child();
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let need = held.syevd_lwork(SHORT).unwrap();
    let (mut a, mut w) = (DeviceBuf::new(SHORT * SHORT), DeviceBuf::new(SHORT));
    let (mut work, mut info) = (DeviceBuf::new(need - 1), DeviceBuf::new(1));
    let _ = held.syevd(SHORT, &mut a, &mut w, &mut work, &mut info); // MARK syevd
}

/// The panic is located at the caller's line, `#[track_caller]` reaching
/// through the check: the hook's line, read from the child's stderr.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_short_syevd_work_buffer_panics_at_its_caller() {
    let name = "device::gpu_tests::a_short_syevd_work_buffer_panics";
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            name,
            "--nocapture",
            "--test-threads=1",
            "--ignored",
        ])
        .env("FB_CONTRACT_CHILD", "1")
        .output()
        .unwrap();
    let (stdout, stderr) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    // A name that matches nothing runs no test and exits 0.
    assert!(
        stdout.contains("running 1 test"),
        "{name} ran no test:\n{stdout}"
    );
    assert!(out.status.success(), "{:?}\n{stderr}", out.status);
    let line = include_str!("gpu_tests.rs")
        .lines()
        .position(|l| l.contains("// MARK syevd") && !l.contains("contains"))
        .unwrap()
        + 1;
    let want = format!("thread '{name}' panicked at {}:{line}:", file!());
    assert!(
        stderr
            .lines()
            .any(|l| l.starts_with(&want) && l.contains("syevd at n = 64")),
        "{stderr}\n  wanted a line starting {want}"
    );
}

/// With nothing enqueued: after the panic, A, w and the flag are bitwise
/// what they were.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_short_syevd_work_buffer_enqueues_nothing() {
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let need = held.syevd_lwork(SHORT).unwrap();
    let mut state = 7;
    let before: Vec<f64> = (0..SHORT * SHORT).map(|_| uniform(&mut state)).collect();
    let mut a = device(held.stream(), &before);
    let mut w = device(held.stream(), &[-3.5; SHORT]);
    let mut info = DeviceBuf::<i32>::new(1);
    held.stream().fill(&mut info, 0x5A).unwrap();
    let mut work = DeviceBuf::<f64>::new(need - 1);
    let refused = catch_unwind(AssertUnwindSafe(|| {
        held.syevd(SHORT, &mut a, &mut w, &mut work, &mut info)
    }));
    assert!(refused.is_err());
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let stream = held.stream();
    assert_eq!(
        bits(host(stream, &a, SHORT * SHORT)),
        bits(before),
        "A was written"
    );
    assert_eq!(
        bits(host(stream, &w, SHORT)),
        bits(vec![-3.5; SHORT]),
        "w was written"
    );
    assert_eq!(host(stream, &info, 1), [0x5A5A_5A5A], "info was written");
}

/// `symv` and `symm` read one triangle of A alone: with the other
/// triangle NaN, A stored inside a wider buffer at `lda` > n, each in both
/// fills (and `symm` on both sides), they match the host's product with the
/// whole symmetric A, `beta` 1 onto a nonzero y or C. Each element is an
/// n-term dot of O(1) terms, rounding `n u` relative to its size (Higham,
/// Thm. 3.5), so 1e-12 of the largest element holds with a wide margin at
/// n = 29.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn symv_and_symm_read_one_triangle() {
    let (n, k, lda) = (29usize, 3usize, 33usize);
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 23;
    // The symmetric A, whole, column-major n × n.
    let mut a = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            let v = uniform(&mut state);
            (a[i + j * n], a[j + i * n]) = (v, v);
        }
    }
    let b: Vec<f64> = (0..n * k).map(|_| uniform(&mut state)).collect();
    let y0: Vec<f64> = (0..n * k).map(|_| uniform(&mut state)).collect();
    let (ni, ki, ldi) = (n as i32, k as i32, lda as i32);
    let close = |got: &[f64], want: &[f64], what: &str| {
        let largest = want.iter().fold(0f64, |m, x| m.max(x.abs()));
        let error = (got.iter().zip(want)).fold(0f64, |m, (g, w)| m.max((g - w).abs()));
        assert!(
            error <= 1e-12 * largest,
            "{what}: max error {error:e} of largest {largest:e}"
        );
    };
    for (fill, lower) in [(LOWER, true), (UPPER, false)] {
        // A at `lda`, its unread triangle and the padding NaN.
        let stored: Vec<f64> = (0..lda * n)
            .map(|ix| {
                let (i, j) = (ix % lda, ix / lda);
                let read = i < n && if lower { i >= j } else { i <= j };
                if read { a[i + j * n] } else { f64::NAN }
            })
            .collect();
        let a_dev = device(held.stream(), &stored);
        let b_dev = device(held.stream(), &b);

        // y = 2 A x + y, x the first column of B.
        let mut y = device(held.stream(), &y0[..n]);
        held.symv(fill, ni, 2.0, &a_dev, ldi, &part(&b_dev, 0, n), 1.0, &mut y)
            .unwrap();
        let want: Vec<f64> = (0..n)
            .map(|i| 2.0 * (0..n).map(|l| a[i + l * n] * b[l]).sum::<f64>() + y0[i])
            .collect();
        close(&host(held.stream(), &y, n), &want, "symv");

        // C = 2 A B + C, A on the left, B and C n × k.
        let mut c = device(held.stream(), &y0);
        held.symm(
            LEFT, fill, ni, ki, 2.0, &a_dev, ldi, &b_dev, ni, 1.0, &mut c, ni,
        )
        .unwrap();
        let want: Vec<f64> = (0..n * k)
            .map(|ix| {
                let (i, j) = (ix % n, ix / n);
                2.0 * (0..n).map(|l| a[i + l * n] * b[l + j * n]).sum::<f64>() + y0[ix]
            })
            .collect();
        close(&host(held.stream(), &c, n * k), &want, "symm, left");

        // C = 2 Bᵀ A + C, A on the right, Bᵀ and C k × n.
        let bt: Vec<f64> = (0..k * n).map(|ix| b[ix / k + (ix % k) * n]).collect();
        let bt_dev = device(held.stream(), &bt);
        let mut c = device(held.stream(), &y0);
        held.symm(
            RIGHT, fill, ki, ni, 2.0, &a_dev, ldi, &bt_dev, ki, 1.0, &mut c, ki,
        )
        .unwrap();
        let want: Vec<f64> = (0..k * n)
            .map(|ix| {
                let (i, j) = (ix % k, ix / k);
                2.0 * (0..n).map(|l| bt[i + l * k] * a[l + j * n]).sum::<f64>() + y0[ix]
            })
            .collect();
        close(&host(held.stream(), &c, k * n), &want, "symm, right");
    }
}

/// A syr2k is two gemms in its `fill` triangle and leaves the other as it
/// was: `C = ½ (op(A) op(B)ᵀ + op(B) op(A)ᵀ) + C`, n = 37 and
/// k = 11, A and B stored inside wider buffers at leading dimensions past
/// their rows, under both operations and in both fills, against the same
/// update by `gemm(op(A), op(B)ᵀ)` then `gemm(op(B), op(A)ᵀ)` onto the same
/// C. An element of either is a sum of `2k + 1` terms of size at most 1
/// (operands and C in [-1, 1)), each within `γ_{2k+1}` of their absolute
/// sum of the exact one (Higham, Thm. 3.5), so the two differ by at most
/// `2 (2k + 1)² u` ≈ 1.2e-13; with the largest element past 1.2, held
/// below, that is 1e-13 of it. The other triangle is a finite sentinel,
/// held bit for bit.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn syr2k_is_two_gemms_in_its_triangle() {
    let (n, k, ld) = (37usize, 11usize, 41usize);
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 3151;
    let a: Vec<f64> = (0..ld * ld).map(|_| uniform(&mut state)).collect();
    let b: Vec<f64> = (0..ld * ld).map(|_| uniform(&mut state)).collect();
    let c0: Vec<f64> = (0..n * n).map(|_| uniform(&mut state)).collect();
    let (a_dev, b_dev) = (device(held.stream(), &a), device(held.stream(), &b));
    let (ni, ki, ldi) = (n as i32, k as i32, ld as i32);
    for (op, op_t) in [(OP_N, OP_T), (OP_T, OP_N)] {
        let mut want = device(held.stream(), &c0);
        for (x, y) in [(&a_dev, &b_dev), (&b_dev, &a_dev)] {
            held.gemm(
                op, op_t, ni, ni, ki, 0.5, x, ldi, y, ldi, 1.0, &mut want, ni,
            )
            .unwrap();
        }
        let want = host(held.stream(), &want, n * n);
        for (fill, lower) in [(LOWER, true), (UPPER, false)] {
            let mine = |i: usize, j: usize| if lower { i >= j } else { i <= j };
            let sentinel: Vec<f64> = (0..n * n)
                .map(|ix| if mine(ix % n, ix / n) { c0[ix] } else { 7.25 })
                .collect();
            let mut c = device(held.stream(), &sentinel);
            held.syr2k(
                fill, op, ni, ki, 0.5, &a_dev, ldi, &b_dev, ldi, 1.0, &mut c, ni,
            )
            .unwrap();
            let got = host(held.stream(), &c, n * n);
            let mut largest = 0f64;
            let mut error = 0f64;
            for (ix, (&g, &w)) in got.iter().zip(&want).enumerate() {
                if mine(ix % n, ix / n) {
                    largest = largest.max(w.abs());
                    error = error.max((g - w).abs());
                } else {
                    assert_eq!(
                        g.to_bits(),
                        7.25f64.to_bits(),
                        "{op:?} {fill:?}: [{ix}] written"
                    );
                }
            }
            assert!(
                largest > 1.2,
                "{op:?} {fill:?}: largest {largest} under the bar's 1.2"
            );
            assert!(
                error <= 1e-13 * largest,
                "{op:?} {fill:?}: max |syr2k − gemms| {error:e} of largest {largest:e}"
            );
        }
    }
}

/// fp64 emulation reaches an `f64` syrk and nothing else, at the
/// DF K pass's shape (n = 734 AOs, k = 10 000 occupied-by-aux columns) on
/// the bound workspace. At 24 mantissa bits a gemm and a gemv are bit for
/// bit what they were before emulation was turned on, the handle's mode
/// native, while the syrk's lower triangle is farther from the native
/// one's than any two products at fp64 accuracy can be. A is in [0.5, 1),
/// so every term of an element is positive and a product at fp64 accuracy
/// is within `γ_k C_ij ≈ k u C_ij` of the exact element (Higham, Thm.
/// 3.5; the emulated product at 53 bits, exact integer slices summed in
/// fp64, no worse): two such within `2 k u`, `k ε` relative, 2.2e-12,
/// element by element. At 24 bits the syrk must be past twice that (it
/// measured 2.4e-9 on an RTX 3080); at 53 within it. On a backend with no
/// emulation it returns at once, saying so.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn fp64_emulation_reaches_an_f64_syrk_alone() {
    let (n, k) = (734usize, 10_000usize);
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    held.bind_workspace(DeviceBuf::<u8>::new(HANDLE_WORKSPACE_BYTES))
        .unwrap();
    let mut state = 734;
    let a: Vec<f64> = (0..n * k)
        .map(|_| 0.5 * (uniform(&mut state) + 1.0))
        .collect();
    let x: Vec<f64> = (0..k).map(|_| uniform(&mut state)).collect();
    let (a_dev, x_dev) = (device(held.stream(), &a), device(held.stream(), &x));
    let (ni, ki) = (n as i32, k as i32);
    // The gemm, the gemv and the syrk's lower triangle, in that order.
    let products = |held: &mut GpuResources| {
        let mut c = DeviceBuf::<f64>::new(n * n);
        held.gemm(
            OP_N, OP_T, ni, ni, ki, 1.0, &a_dev, ni, &a_dev, ni, 0.0, &mut c, ni,
        )
        .unwrap();
        let mut y = DeviceBuf::<f64>::new(n);
        held.gemv(OP_N, ni, ki, 1.0, &a_dev, ni, &x_dev, 0.0, &mut y)
            .unwrap();
        let mut s = DeviceBuf::<f64>::new(n * n);
        held.syrk(LOWER, OP_N, ni, ki, 1.0, &a_dev, ni, 0.0, &mut s, ni)
            .unwrap();
        let s = host(held.stream(), &s, n * n);
        let lower: Vec<f64> = (0..n)
            .flat_map(|j| (j..n).map(move |i| i + j * n))
            .map(|ix| s[ix])
            .collect();
        (
            host(held.stream(), &c, n * n),
            host(held.stream(), &y, n),
            lower,
        )
    };
    let worst = |got: &[f64], want: &[f64]| {
        (got.iter().zip(want)).fold(0f64, |m, (g, w)| m.max((g - w).abs() / w))
    };
    let (gemm, gemv, syrk) = products(&mut held);
    if !held.emulate_fp64(24).unwrap() {
        println!("this backend has no fp64 emulation: nothing to check");
        return;
    }
    let (c24, y24, s24) = products(&mut held);
    assert!(c24 == gemm, "the gemm ran emulated");
    assert!(y24 == gemv, "the gemv ran emulated");
    let bar = k as f64 * f64::EPSILON;
    let off = worst(&s24, &syrk);
    println!("24 bits: max relative |emulated - native| syrk = {off:e}");
    assert!(off > 2.0 * bar, "the syrk ran native: {off:e}");
    assert!(held.emulate_fp64(53).unwrap());
    let (_, _, s53) = products(&mut held);
    let off = worst(&s53, &syrk);
    println!("53 bits: max relative |emulated - native| syrk = {off:e}, bar {bar:e}");
    assert!(off <= bar, "{off:e} past {bar:e}");
    assert!(!held.emulate_fp64(0).unwrap());
}
