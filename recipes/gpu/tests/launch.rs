//! The recipes' safe calls on GPU 0 (tier 4): the blocked `trsm` and
//! Cholesky against host references, `inverse_sqrt`, the casts and the
//! mixed-precision `axpy` against the host's rounding, bit for bit, and
//! `mirror_triangle` over a `syrk`'s result.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

mod common;

use common::{device, gpu0, host, ledger, uniform};
use fb_core_gpu::device::{
    wwr_blas_diag_type, wwr_blas_fill_mode, wwr_blas_operation, wwr_blas_side_mode, wwr_half,
};
use fb_recipes::{CHOLESKY_TILE, axpy, cast, cholesky, inverse_sqrt, mirror_triangle, trsm};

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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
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
        let a = device(&budget, held.stream(), &stored);
        let mut x = device(&budget, held.stream(), &b);
        let diag = wwr_blas_diag_type::WWR_BLAS_DIAG_NON_UNIT;
        trsm(
            &held,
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
        let got = host(&budget, held.stream(), &x, rows * cols);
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
    let ledger = ledger();
    let budget = ledger.budget("test");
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
        let mut factor = device(&budget, held.stream(), &a);
        let mut tile = budget.device::<f64>(0, CHOLESKY_TILE * CHOLESKY_TILE);
        let mut flag = budget.device::<i32>(0, 1);
        cholesky(&held, n, &mut factor, &mut tile, &mut flag).unwrap();
        assert_eq!(host(&budget, held.stream(), &flag, 1), [0]);
        let got = host(&budget, held.stream(), &factor, n * n);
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 7;
    let mut values: Vec<f64> = (0..1000)
        .map(|_| 10f64.powf(6.0 * uniform(&mut state)))
        .collect();
    values.extend([FLOOR, 0.5 * FLOOR, 0.0, -1.0]);
    let mut data = device(&budget, held.stream(), &values);
    inverse_sqrt(&held, &mut data, FLOOR).unwrap();
    let got = host(&budget, held.stream(), &data, values.len());
    for (&x, &y) in values.iter().zip(&got) {
        let want = if x <= FLOOR { 0.0 } else { 1.0 / x.sqrt() };
        assert_eq!(
            y.to_bits(),
            want.to_bits(),
            "1/sqrt({x}): {y} against {want}"
        );
    }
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 11;
    let a: Vec<f64> = (0..n * k).map(|_| uniform(&mut state)).collect();
    let c0: Vec<f64> = (0..n * n)
        .map(|ix| if ix % n < ix / n { f64::NAN } else { 0.0 })
        .collect();
    let a_dev = device(&budget, held.stream(), &a);
    let mut c = device(&budget, held.stream(), &c0);
    let (ni, ki) = (n as i32, k as i32);
    held.syrk(LOWER, N, ni, ki, 2.0, &a_dev, ni, 1.0, &mut c, ni)
        .unwrap();
    mirror_triangle(&held, LOWER, ni, &mut c, ni).unwrap();
    let got = host(&budget, held.stream(), &c, n * n);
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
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
    let src = device(&budget, held.stream(), &values);
    let mut dst = budget.device::<f32>(0, values.len());
    cast(&held, &src, &mut dst).unwrap();
    let got = host(&budget, held.stream(), &dst, values.len());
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 13;
    let mut values: Vec<f32> = (0..1000)
        .map(|_| (uniform(&mut state) * 10f64.powf(30.0 * uniform(&mut state))) as f32)
        .collect();
    values.extend([1e-40, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MAX]);
    let src = device(&budget, held.stream(), &values);
    let mut dst = budget.device::<f64>(0, values.len());
    cast(&held, &src, &mut dst).unwrap();
    let got = host(&budget, held.stream(), &dst, values.len());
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 17;
    let mut values: Vec<f64> = (0..1000)
        .map(|_| uniform(&mut state) * 2f64.powf(30.0 * uniform(&mut state) - 10.0))
        .collect();
    values.extend(known.map(|(x, _)| x));
    values.push(f64::NAN);
    let src = device(&budget, held.stream(), &values);
    let mut dst = budget.device::<wwr_half>(0, values.len());
    cast(&held, &src, &mut dst).unwrap();
    let got: Vec<u16> = host(&budget, held.stream(), &dst, values.len())
        .iter()
        .map(|h| h.bits)
        .collect();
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let values: Vec<wwr_half> = (0..=u16::MAX).map(|bits| wwr_half { bits }).collect();
    let src = device(&budget, held.stream(), &values);
    let mut dst = budget.device::<f64>(0, values.len());
    cast(&held, &src, &mut dst).unwrap();
    let got = host(&budget, held.stream(), &dst, values.len());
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let mut state = 17;
    let len = 1 << 16;
    let x: Vec<f32> = (0..len)
        .map(|_| (uniform(&mut state) * 10f64.powf(4.0 * uniform(&mut state))) as f32)
        .collect();
    let y: Vec<f64> = (0..len)
        .map(|_| uniform(&mut state) * 10f64.powf(4.0 * uniform(&mut state)))
        .collect();
    let alpha = std::f64::consts::FRAC_1_SQRT_2;
    let src = device(&budget, held.stream(), &x);
    let mut dst = device(&budget, held.stream(), &y);
    axpy(&held, alpha, &src, &mut dst).unwrap();
    let got = host(&budget, held.stream(), &dst, len);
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
