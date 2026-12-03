//! [`GpuResources`]'s tests, all on a card (tier 4): the workspace bound
//! once, the solver's work held to its query at the caller's line with
//! nothing enqueued, the trsm and Cholesky recipes against host
//! references, and the casts against the host's rounding.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use wwr_sys::{
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode, wwr_half,
};

use super::*;

use crate::device::tests::{DeviceBuf, Pinned, as_child};

// SAFETY: a test's buffer is device memory no host thread dereferences;
// moving it moves the address alone, freed once by its drop.
unsafe impl<T> Send for DeviceBuf<T> {}

const N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;
const LOWER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_LOWER;
const UPPER: wwr_blas_fill_mode = wwr_blas_fill_mode::WWR_BLAS_FILL_MODE_UPPER;
const LEFT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_LEFT;
const RIGHT: wwr_blas_side_mode = wwr_blas_side_mode::WWR_BLAS_SIDE_RIGHT;

/// The order of the recipes' acceptance cases.
const ORDER: usize = 512;

/// The recipes' bar: a triangular solve's backward error is a small multiple
/// of `n u |L|` (Higham, *Accuracy and Stability of Numerical Algorithms*,
/// 2nd ed., Thm. 8.5), `512 × 1.1e-16 ≈ 6e-14`, and a diagonally dominant
/// factor's condition number is O(1), so the forward error relative to the
/// solution is under 1e-12 with a margin; Cholesky's backward error has the
/// same form (Thm. 10.3).
const BAR: f64 = 1e-12;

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

/// `‖x - want‖_F / ‖want‖_F`.
fn relative(x: &[f64], want: &[f64]) -> f64 {
    let diff: f64 = x.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    (diff / norm).sqrt()
}

/// Whether the gates' fast mode is on: `FREE_BREAKFAST_FAST_TESTS` set,
/// non-empty and not starting with `0`, as `FBF_SKIP_IF_FAST_TESTS` reads it.
fn fast_tests() -> bool {
    std::env::var("FREE_BREAKFAST_FAST_TESTS").is_ok_and(|v| !v.is_empty() && !v.starts_with('0'))
}

/// GPU 0's resources, its recipes library checked first.
fn gpu0() -> std::sync::Mutex<GpuResources> {
    fb_recipes_sys::check_library().unwrap();
    GpuResources::new(0, 0)
}

/// Once a GPU's handles exist on HIP, rocBLAS's hipBLASLt routing is off:
/// `ROCBLAS_USE_HIPBLASLT` is `0` where the recipes library set it at load,
/// and a value the process named before that is left as it was. On CUDA the
/// library sets nothing (#2231).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn rocblas_hipblaslt_routing_is_off_on_hip() {
    let _gpu = gpu0();
    // SAFETY: a host function of no arguments that reads one static.
    let set_at_load = unsafe { fb_recipes_sys::fb_recipes_hipblaslt_off() };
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
    held.gemm(N, N, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &mut c, 2)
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
    let mut held = gpu.lock().unwrap();
    let a = DeviceBuf::<f64>::new(4);
    let mut c = DeviceBuf::<f64>::new(3);
    let _ = held.gemm(N, N, 2, 2, 2, 1.0, &a, 2, &a, 2, 0.0, &mut c, 2);
}

/// syevd with its queried work: the eigenvalues of `[[2, -1, 0], [-1, 2,
/// -1], [0, -1, 2]]`, `2 - √2`, 2 and `2 + √2`, and a zero flag.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn syevd_with_its_queried_work_diagonalizes() {
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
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
    let mut held = gpu.lock().unwrap();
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
    let mut held = gpu.lock().unwrap();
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

/// A diagonally dominant lower-triangular `n × n` L, column-major: the
/// diagonal in [1.5, 2.5), each off-diagonal entry under `1/n`, so each
/// row's off-diagonal sum is under 1.
fn dominant_lower(n: usize, state: &mut u64) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        l[j + j * n] = 2.0 + 0.5 * uniform(state);
        for i in j + 1..n {
            l[i + j * n] = uniform(state) / n as f64;
        }
    }
    l
}

/// Solve `M y = rhs` in place for a triangular `k × k` column-major M.
fn substitute(m: &[f64], k: usize, lower: bool, rhs: &mut [f64]) {
    let rows: Vec<usize> = if lower {
        (0..k).collect()
    } else {
        (0..k).rev().collect()
    };
    for &i in &rows {
        let mut s = rhs[i];
        for j in 0..k {
            let below = if lower { j < i } else { j > i };
            if below {
                s -= m[i + j * k] * rhs[j];
            }
        }
        rhs[i] = s / m[i + i * k];
    }
}

/// trsm against substitution on the host, at order 512 with 77 right-hand
/// sides and `alpha` 1.5, for each side, each triangle of storage and each
/// operation among the four cases below; the triangle A does not store is
/// NaN, so a read of it would show.
///
/// A slow case (`docs/testing.md`, "Slow cases"): about 4.5 s on the
/// gfx1200, most of it the library loading a gemm for each operation pair
/// on first use; [`cholesky_matches_a_host_factor`], which solves on the
/// right through this same code, is the family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn trsm_matches_a_host_solve() {
    if fast_tests() {
        return;
    }
    let (k, rhs, alpha) = (ORDER, 77, 1.5);
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    let mut state = 1808;
    let l = dominant_lower(k, &mut state);
    let lt = |i: usize, j: usize| l[j + i * k];
    for (side, fill, op) in [
        (LEFT, LOWER, N),
        (LEFT, UPPER, T),
        (RIGHT, LOWER, T),
        (RIGHT, UPPER, N),
    ] {
        let upper = fill == UPPER;
        // A holds L (lower) or Lᵀ (upper), NaN elsewhere.
        let mut stored = vec![f64::NAN; k * k];
        for j in 0..k {
            for i in 0..k {
                if (i >= j) != upper || i == j {
                    stored[i + j * k] = if upper { lt(i, j) } else { l[i + j * k] };
                }
            }
        }
        // op(A) dense, then M: op(A) on the left, op(A)ᵀ on the right.
        let a_at = |i: usize, j: usize| if upper { lt(i, j) } else { l[i + j * k] };
        let op_a = |i: usize, j: usize| if op == N { a_at(i, j) } else { a_at(j, i) };
        let left = side == LEFT;
        let mut m = vec![0.0; k * k];
        for j in 0..k {
            for i in 0..k {
                m[i + j * k] = if left { op_a(i, j) } else { op_a(j, i) };
            }
        }
        // op(A) is lower for (lower, N) and (upper, T); M is its transpose
        // on the right.
        let op_lower = (fill == LOWER) == (op == N);
        let lower_m = op_lower == left;
        let (rows, cols) = if left { (k, rhs) } else { (rhs, k) };
        let b: Vec<f64> = (0..rows * cols).map(|_| uniform(&mut state)).collect();
        let mut want = vec![0.0; rows * cols];
        if left {
            for c in 0..cols {
                let mut y: Vec<f64> = (0..k).map(|r| alpha * b[r + c * rows]).collect();
                substitute(&m, k, lower_m, &mut y);
                want[c * rows..(c + 1) * rows].copy_from_slice(&y);
            }
        } else {
            for r in 0..rows {
                let mut y: Vec<f64> = (0..k).map(|c| alpha * b[r + c * rows]).collect();
                substitute(&m, k, lower_m, &mut y);
                for (c, v) in y.into_iter().enumerate() {
                    want[r + c * rows] = v;
                }
            }
        }
        let a = device(held.stream(), &stored);
        let mut x = device(held.stream(), &b);
        let diag = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;
        held.trsm(
            side,
            fill,
            op,
            diag,
            rows as i32,
            cols as i32,
            alpha,
            &a,
            k as i32,
            &mut x,
            rows as i32,
        )
        .unwrap();
        let got = host(held.stream(), &x, rows * cols);
        let error = relative(&got, &want);
        assert!(
            error <= BAR,
            "{side:?} {fill:?} {op:?}: relative error {error:e} past {BAR:e}"
        );
    }
}

/// Cholesky against the host's, at order 512: a diagonally dominant
/// symmetric A, its strict upper triangle NaN, which the factor must
/// neither read nor write; L to the bar, and a zero flag. Then again under
/// fp64 emulation where the backend has it, the upper triangle a finite
/// sentinel, kept bit for bit: the trailing update stays the library's
/// syrk, where an `f64` `syrk` would be a gemm writing it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn cholesky_matches_a_host_factor() {
    let n = ORDER;
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    for (emulated, upper) in [(false, f64::NAN), (true, 7.0)] {
        if emulated && !held.emulate_fp64(53).unwrap() {
            println!("this backend has no fp64 emulation: the native factor alone");
            break;
        }
        let mut state = 410;
        let mut a = vec![upper; n * n];
        for j in 0..n {
            a[j + j * n] = 2.0 + 0.5 * uniform(&mut state);
            for i in j + 1..n {
                a[i + j * n] = uniform(&mut state) / n as f64;
            }
        }
        // The host's factor, column by column, over the lower triangle.
        let mut want = a.clone();
        for j in 0..n {
            let d = (want[j + j * n] - (0..j).map(|p| want[j + p * n].powi(2)).sum::<f64>()).sqrt();
            want[j + j * n] = d;
            for i in j + 1..n {
                let s: f64 = (0..j).map(|p| want[i + p * n] * want[j + p * n]).sum();
                want[i + j * n] = (want[i + j * n] - s) / d;
            }
        }
        let mut factor = device(held.stream(), &a);
        let mut tile = DeviceBuf::<f64>::new(CHOLESKY_TILE * CHOLESKY_TILE);
        let mut flag = DeviceBuf::<i32>::new(1);
        held.cholesky(n, &mut factor, &mut tile, &mut flag).unwrap();
        assert_eq!(host(held.stream(), &flag, 1), [0]);
        let got = host(held.stream(), &factor, n * n);
        let lower = |m: &[f64]| -> Vec<f64> {
            (0..n)
                .flat_map(|j| (j..n).map(move |i| i + j * n))
                .map(|ix| m[ix])
                .collect()
        };
        let error = relative(&lower(&got), &lower(&want));
        assert!(
            error <= BAR,
            "emulated {emulated}: relative error {error:e} past {BAR:e}"
        );
        let kept = (0..n).all(|j| (0..j).all(|i| got[i + j * n].to_bits() == upper.to_bits()));
        assert!(
            kept,
            "emulated {emulated}: the strict upper triangle was written"
        );
    }
}

/// `inverse_sqrt` against the host's `1.0 / x.sqrt()`, bit for bit: the
/// kernel's is a correctly rounded root and division too, contraction off
/// on HIP, and the floor's elements, at and below it, 0.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn inverse_sqrt_matches_the_host() {
    const FLOOR: f64 = 1e-10;
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    let mut state = 7;
    let mut values: Vec<f64> = (0..1000)
        .map(|_| 10f64.powf(6.0 * uniform(&mut state)))
        .collect();
    values.extend([FLOOR, 0.5 * FLOOR, 0.0, -1.0]);
    let mut data = device(held.stream(), &values);
    held.inverse_sqrt(&mut data, FLOOR).unwrap();
    let got = host(held.stream(), &data, values.len());
    for (&x, &y) in values.iter().zip(&got) {
        let want = if x <= FLOOR { 0.0 } else { 1.0 / x.sqrt() };
        assert_eq!(
            y.to_bits(),
            want.to_bits(),
            "1/sqrt({x}): {y} against {want}"
        );
    }
}

/// `diis_solve` on two residuals of squared norms 1 and 4, orthogonal: the
/// coefficients minimising `|c_0 e_0 + c_1 e_1|` on `c_0 + c_1 = 1` are
/// proportional to the inverse norms squared, 0.8 and 0.2, within a few
/// ulps of an order-3 elimination (1e-14); a zero Gram is singular and gives
/// the unit selector at `newest`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn diis_solve_weighs_residuals_by_their_inverse_norms() {
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    // The Gram at leading dimension 3, of which two columns are read.
    let gram = device(held.stream(), &[1.0, 0.0, 0.0, 0.0, 4.0, 0.0]);
    let mut coeff = device(held.stream(), &[f64::NAN; 2]);
    let mut flag = DeviceBuf::<i32>::new(1);
    held.diis_solve(2, 3, 1, &gram, &mut coeff, &mut flag)
        .unwrap();
    let (c, singular) = (
        host(held.stream(), &coeff, 2),
        host(held.stream(), &flag, 1),
    );
    assert_eq!(singular, [0]);
    assert!(
        (c[0] - 0.8).abs() < 1e-14 && (c[1] - 0.2).abs() < 1e-14,
        "{c:?}"
    );

    let zero = device(held.stream(), &[0.0; 6]);
    held.diis_solve(2, 3, 1, &zero, &mut coeff, &mut flag)
        .unwrap();
    let (c, singular) = (
        host(held.stream(), &coeff, 2),
        host(held.stream(), &flag, 1),
    );
    assert_eq!((c, singular), (vec![0.0, 1.0], vec![1]));
}

/// `syrk` into the lower triangle of a C whose strict upper triangle is
/// NaN, then `mirror_triangle` from the lower: C is exactly symmetric, no
/// NaN survives, and it matches the host's `2 A Aᵀ` within a k-term dot's
/// rounding, `k u` relative to `|A|² ≈ k` (Higham, Thm. 3.5), so 1e-12 of
/// the largest element holds with a wide margin at k = 64.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_syrk_mirrored_is_the_symmetric_product() {
    let (n, k) = (37usize, 64usize);
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    let mut state = 11;
    let a: Vec<f64> = (0..n * k).map(|_| uniform(&mut state)).collect();
    let c0: Vec<f64> = (0..n * n)
        .map(|ix| if ix % n < ix / n { f64::NAN } else { 0.0 })
        .collect();
    let a_dev = device(held.stream(), &a);
    let mut c = device(held.stream(), &c0);
    let (ni, ki) = (n as i32, k as i32);
    held.syrk(LOWER, N, ni, ki, 2.0, &a_dev, ni, 1.0, &mut c, ni)
        .unwrap();
    held.mirror_triangle(LOWER, ni, &mut c, ni).unwrap();
    let got = host(held.stream(), &c, n * n);
    let want: Vec<f64> = (0..n * n)
        .map(|ix| {
            let (i, j) = (ix % n, ix / n);
            2.0 * (0..k).map(|l| a[i + l * n] * a[j + l * n]).sum::<f64>()
        })
        .collect();
    let symmetric =
        (0..n).all(|j| (0..n).all(|i| got[i + j * n].to_bits() == got[j + i * n].to_bits()));
    assert!(symmetric, "the mirrored C is not exactly symmetric");
    assert!(
        got.iter().all(|x| x.is_finite()),
        "a NaN survived the mirror"
    );
    let largest = want.iter().fold(0f64, |m, x| m.max(x.abs()));
    let error = got
        .iter()
        .zip(&want)
        .fold(0f64, |m, (g, w)| m.max((g - w).abs()));
    assert!(
        error <= 1e-12 * largest,
        "max error {error:e} of largest {largest:e}"
    );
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
    let mut held = gpu.lock().unwrap();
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

/// fp64 emulation reaches an `f64` syrk and nothing else (#2225), at the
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
            N, T, ni, ni, ki, 1.0, &a_dev, ni, &a_dev, ni, 0.0, &mut c, ni,
        )
        .unwrap();
        let mut y = DeviceBuf::<f64>::new(n);
        held.gemv(N, ni, ki, 1.0, &a_dev, ni, &x_dev, 0.0, &mut y)
            .unwrap();
        let mut s = DeviceBuf::<f64>::new(n * n);
        held.syrk(LOWER, N, ni, ki, 1.0, &a_dev, ni, 0.0, &mut s, ni)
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

/// The halves of `buf`, as their bits, read after `stream` drains.
fn halves(stream: &Stream, buf: &DeviceBuf<wwr_half>) -> Vec<u16> {
    let out = Pinned::from(&vec![wwr_half { bits: 0 }; buf.len()]);
    let out = stream.download(out, buf).unwrap();
    out.sync().unwrap().read().iter().map(|h| h.bits).collect()
}

/// The IEEE half nearest `x`, ties to even, as its bits: `x`'s binade, or
/// the subnormals' for one under 2^-14, sets the quantum `q`, a power of
/// two, so `x / q` is exact and its rounding the one rounding; a half's
/// bits then count its quanta from zero across the binades, a carry into
/// the next binade included. A NaN's bits are the quiet NaN.
fn half_bits(x: f64) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return 0x7E00;
    }
    if a >= 65520.0 {
        return sign | 0x7C00;
    }
    let binade = (((a.to_bits() >> 52) as i32) - 1023).max(-14);
    let quanta = (a / 2f64.powi(binade - 10)).round_ties_even();
    sign | (((binade + 14) * 1024) as u16 + quanta as u16)
}

/// The value of the half `bits`, exactly.
fn half_value(bits: u16) -> f64 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exponent, fraction) = (i32::from((bits >> 10) & 0x1F), f64::from(bits & 0x3FF));
    sign * match exponent {
        0 => fraction * 2f64.powi(-24),
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + fraction) * 2f64.powi(exponent - 25),
    }
}

/// `cast` from `f64` to `f32` against the host's `as f32`, which rounds to
/// nearest even, bit for bit: values spread over the float's range, the
/// two kinds of tie, a subnormal, both zeros and both overflows; a NaN
/// stays one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn cast_f64_to_f32_rounds_to_nearest_even() {
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    let mut state = 11;
    let mut values: Vec<f64> = (0..1000)
        .map(|_| uniform(&mut state) * 10f64.powf(30.0 * uniform(&mut state)))
        .collect();
    let ulp = 2f64.powi(-23);
    values.extend([
        1.0 + 0.5 * ulp,
        1.0 + 1.5 * ulp,
        1e-40,
        0.0,
        -0.0,
        1e39,
        -1e39,
        f64::NAN,
    ]);
    let src = device(held.stream(), &values);
    let mut dst = DeviceBuf::<f32>::new(values.len());
    held.cast(&src, &mut dst).unwrap();
    let got = host(held.stream(), &dst, values.len());
    for (&x, &y) in values.iter().zip(&got) {
        let want = x as f32;
        assert!(
            y.to_bits() == want.to_bits() || (x.is_nan() && y.is_nan()),
            "{x:e} as f32: {y:e} against {want:e}"
        );
    }
}

/// `cast` from `f32` to `f64` is exact: each value, a subnormal, both zeros
/// and both infinities among them, comes back as the host's `f64::from`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn cast_f32_to_f64_is_exact() {
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    let mut state = 13;
    let mut values: Vec<f32> = (0..1000)
        .map(|_| (uniform(&mut state) * 10f64.powf(30.0 * uniform(&mut state))) as f32)
        .collect();
    values.extend([1e-40, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MAX]);
    let src = device(held.stream(), &values);
    let mut dst = DeviceBuf::<f64>::new(values.len());
    held.cast(&src, &mut dst).unwrap();
    let got = host(held.stream(), &dst, values.len());
    for (&x, &y) in values.iter().zip(&got) {
        assert_eq!(y.to_bits(), f64::from(x).to_bits(), "{x:e}: {y:e}");
    }
}

/// `cast` from `f64` to a half rounds once, to nearest even, against the
/// host's [`half_bits`], itself checked on known bits first: values over
/// the half's range and its subnormals, a tie, one that rounding twice
/// through `f32` gets wrong (1 + 2^-11 + 2^-40 is 1 + 2^-10, not 1), the
/// largest half, the overflows to an infinity at and past 65520, the
/// underflow to zero at 2^-25 and both zeros; a NaN stays one.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn cast_f64_to_f16_rounds_once_to_nearest_even() {
    let known: [(f64, u16); 12] = [
        (1.0, 0x3C00),
        (-2.0, 0xC000),
        (1.0 + 2f64.powi(-11), 0x3C00),
        (1.0 + 2f64.powi(-11) + 2f64.powi(-40), 0x3C01),
        (1.0 + 3.0 * 2f64.powi(-11), 0x3C02),
        (65504.0, 0x7BFF),
        (65520.0, 0x7C00),
        (-1e5, 0xFC00),
        (2f64.powi(-24), 0x0001),
        (2f64.powi(-25), 0x0000),
        (2f64.powi(-25) * (1.0 + 2f64.powi(-30)), 0x0001),
        (-0.0, 0x8000),
    ];
    for (x, bits) in known {
        assert_eq!(half_bits(x), bits, "the reference's half of {x:e}");
    }
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    let mut state = 17;
    let mut values: Vec<f64> = (0..1000)
        .map(|_| uniform(&mut state) * 2f64.powf(30.0 * uniform(&mut state) - 10.0))
        .collect();
    values.extend(known.map(|(x, _)| x));
    values.push(f64::NAN);
    let src = device(held.stream(), &values);
    let mut dst = DeviceBuf::<wwr_half>::new(values.len());
    held.cast(&src, &mut dst).unwrap();
    let got = halves(held.stream(), &dst);
    for (&x, &y) in values.iter().zip(&got) {
        if x.is_nan() {
            assert!(half_value(y).is_nan(), "NaN as a half: {y:#06x}");
        } else {
            assert_eq!(y, half_bits(x), "{x:e} as a half: {y:#06x}");
        }
    }
}

/// `cast` from a half to `f64` is exact, over every one of the 65,536
/// halves against the host's [`half_value`], each NaN a NaN.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn cast_f16_to_f64_is_exact_for_every_half() {
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    let values: Vec<wwr_half> = (0..=u16::MAX).map(|bits| wwr_half { bits }).collect();
    let src = device(held.stream(), &values);
    let mut dst = DeviceBuf::<f64>::new(values.len());
    held.cast(&src, &mut dst).unwrap();
    let got = host(held.stream(), &dst, values.len());
    for (h, &y) in values.iter().zip(&got) {
        let want = half_value(h.bits);
        assert!(
            y.to_bits() == want.to_bits() || (want.is_nan() && y.is_nan()),
            "half {:#06x}: {y:e} against {want:e}",
            h.bits
        );
    }
}

/// `axpy` gives every element the host's `alpha.mul_add(f64::from(x), y)`
/// bit for bit: the widening is exact and an fma rounds once, so the bar
/// is equality. `alpha` is `1/√2`, so `alpha x` is rarely exact, and the
/// unfused `alpha * x + y` must differ on some element, or the case could
/// not tell one rounding from two.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn axpy_is_the_hosts_fma_for_every_element() {
    let gpu = gpu0();
    let mut held = gpu.lock().unwrap();
    let mut state = 17;
    let len = 1 << 16;
    let x: Vec<f32> = (0..len)
        .map(|_| (uniform(&mut state) * 10f64.powf(4.0 * uniform(&mut state))) as f32)
        .collect();
    let y: Vec<f64> = (0..len)
        .map(|_| uniform(&mut state) * 10f64.powf(4.0 * uniform(&mut state)))
        .collect();
    let alpha = std::f64::consts::FRAC_1_SQRT_2;
    let src = device(held.stream(), &x);
    let mut dst = device(held.stream(), &y);
    held.axpy(alpha, &src, &mut dst).unwrap();
    let got = host(held.stream(), &dst, len);
    let mut unfused = 0;
    for ((&xi, &yi), &g) in x.iter().zip(&y).zip(&got) {
        let want = alpha.mul_add(f64::from(xi), yi);
        assert_eq!(
            g.to_bits(),
            want.to_bits(),
            "{alpha} * {xi:e} + {yi:e}: {g:e} against {want:e}"
        );
        unfused += usize::from((alpha * f64::from(xi) + yi).to_bits() != want.to_bits());
    }
    assert!(unfused > 0, "no element tells the fma from the unfused sum");
}
