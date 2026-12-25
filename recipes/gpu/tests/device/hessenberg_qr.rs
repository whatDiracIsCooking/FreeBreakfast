//! `fb_recipes::hessenberg_qr` on GPU 0 (tier 4): the eigenpairs of least
//! real part of a nonsymmetric matrix against the QR's rounding bound, and a
//! complex pair against its hand-written value.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use common::{device, gpu0, host, ledger};
use fb_core::testing::{Seeded, fast_tests};
use fb_core_gpu::budget::Budget;
use fb_core_gpu::device::GpuResources;
use fb_recipes::{FB_HESSENBERG_QR_MAX_ORDER, hessenberg_qr, hessenberg_qr_workspace_bytes};

/// What one call gives back: `values` (2k: the real parts, then the
/// imaginary ones), `vectors` (`ldv × k`) and the flag.
struct Solved {
    values: Vec<f64>,
    vectors: Vec<f64>,
    unconverged: i32,
}

/// `hessenberg_qr` of the m × m `a` at `lda`, its k vectors at `ldv`, the
/// rows of `vectors` past m set to `sentinel` first.
#[allow(clippy::too_many_arguments, reason = "the call's own arguments")]
fn solve(
    budget: &Budget<'_>,
    held: &GpuResources,
    m: usize,
    a: &[f64],
    lda: usize,
    k: usize,
    ldv: usize,
    sentinel: f64,
) -> Solved {
    let matrix = device(budget, held.stream(), a);
    let mut values = budget.device::<f64>(0, 2 * k);
    let mut vectors = device(budget, held.stream(), &vec![sentinel; ldv * k]);
    let mut flag = device(budget, held.stream(), &[7i32]);
    let bytes = hessenberg_qr_workspace_bytes(m as i32);
    let mut workspace = budget.device::<f64>(0, bytes.div_ceil(size_of::<f64>()));
    let (mi, la, ki, lv) = (m as i32, lda as i32, k as i32, ldv as i32);
    hessenberg_qr(
        held,
        mi,
        &matrix,
        la,
        ki,
        &mut values,
        &mut vectors,
        lv,
        &mut flag,
        &mut workspace,
    )
    .unwrap();
    Solved {
        values: host(budget, held.stream(), &values, 2 * k),
        vectors: host(budget, held.stream(), &vectors, ldv * k),
        unconverged: host(budget, held.stream(), &flag, 1)[0],
    }
}

/// `‖A (u + iv) − (θ + iη)(u + iv)‖₂` over the m × m `a` at `lda`.
fn residual(
    m: usize,
    a: &[f64],
    lda: usize,
    (theta, eta): (f64, f64),
    u: &[f64],
    v: &[f64],
) -> f64 {
    (0..m)
        .map(|i| {
            let au: f64 = (0..m).map(|j| a[i + j * lda] * u[j]).sum();
            let av: f64 = (0..m).map(|j| a[i + j * lda] * v[j]).sum();
            let re = au - (theta * u[i] - eta * v[i]);
            let im = av - (theta * v[i] + eta * u[i]);
            re * re + im * im
        })
        .sum::<f64>()
        .sqrt()
}

/// The Frobenius norm of the m × m `a` at `lda`.
fn frobenius(m: usize, a: &[f64], lda: usize) -> f64 {
    (0..m)
        .flat_map(|j| (0..m).map(move |i| i + j * lda))
        .map(|ix| a[ix] * a[ix])
        .sum::<f64>()
        .sqrt()
}

/// `hessenberg_qr`'s eigenpairs of `A = D S`, D a positive diagonal and S
/// symmetric with a spread diagonal: nonsymmetric, but similar to the
/// symmetric `D^½ S D^½`, so every eigenvalue is real. At each order of
/// `orders`, all m of them: the QR is backward stable, each
/// reflector accurate to ε and an element meeting O(m) of them, so each
/// pair's residual `‖A y − θ y‖₂` is within `16 m ε ‖A‖_F` (`fb_jacobi`'s
/// bar, the same analysis), each `‖y‖` within `16 m ε` of 1, the
/// imaginary parts exactly 0 (a real eigenvalue's is set, not computed),
/// the real parts ascending and the flag 0. The leading dimensions are past
/// m: the rows of `a` between are NaN, which the kernel must not read, and
/// those of the vectors a sentinel it must not write.
fn real_spectrum(orders: &[usize]) {
    const SENTINEL: f64 = 7.0;
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    for &m in orders {
        let (lda, ldv) = (m + 3, m + 1);
        let mut state = Seeded::splitmix64(3483 + m as u64);
        let d: Vec<f64> = (0..m).map(|_| 1.25 + 0.25 * state.next_f64()).collect();
        let mut a = vec![f64::NAN; lda * m];
        for j in 0..m {
            for i in 0..=j {
                let s = if i == j {
                    (i + 1) as f64
                } else {
                    0.5 * state.next_f64()
                };
                a[i + j * lda] = d[i] * s;
                a[j + i * lda] = d[j] * s;
            }
        }
        let started = std::time::Instant::now();
        let solved = solve(&budget, &held, m, &a, lda, m, ldv, SENTINEL);
        let took = started.elapsed();
        let (re, im) = solved.values.split_at(m);
        let v = &solved.vectors;

        assert_eq!(solved.unconverged, 0, "m = {m}: the QR did not converge");
        assert!(
            re.windows(2).all(|w| w[0] <= w[1]),
            "m = {m}: the eigenvalues do not ascend: {re:?}"
        );
        assert!(
            im.iter().all(|&x| x == 0.0),
            "m = {m}: an imaginary part is not 0: {im:?}"
        );
        let kept = (0..m).all(|c| (m..ldv).all(|i| v[i + c * ldv] == SENTINEL));
        assert!(kept, "m = {m}: a row of the vectors past m was written");

        let bar = 16.0 * m as f64 * f64::EPSILON;
        let norm = frobenius(m, &a, lda);
        let zero = vec![0.0; m];
        let (mut worst, mut length) = (0.0_f64, 0.0_f64);
        for c in 0..m {
            let y = &v[c * ldv..c * ldv + m];
            worst = worst.max(residual(m, &a, lda, (re[c], 0.0), y, &zero));
            let unit = y.iter().map(|x| x * x).sum::<f64>().sqrt();
            length = length.max((unit - 1.0).abs());
        }
        println!(
            "m = {m}: residual {:.3} of its bar, norm {:.3} of its bar, in {took:?}",
            worst / (bar * norm),
            length / bar
        );
        assert!(
            worst <= bar * norm,
            "m = {m}: a residual of {worst:e} past {:e}",
            bar * norm
        );
        assert!(
            length <= bar,
            "m = {m}: a vector's norm is {length:e} from 1, past {bar:e}"
        );
    }
}

/// [`real_spectrum`] at orders 1, 2 and 7.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn hessenberg_qr_solves_a_real_spectrum() {
    real_spectrum(&[1, 2, 7]);
}

/// [`real_spectrum`] at the kernel's largest order. Slow
/// (`docs/testing.md`, "Slow cases"): the QR's sweeps at that order;
/// `hessenberg_qr_solves_a_real_spectrum` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn hessenberg_qr_solves_a_real_spectrum_at_its_largest_order() {
    if fast_tests() {
        return;
    }
    real_spectrum(&[FB_HESSENBERG_QR_MAX_ORDER as usize]);
}

/// `hessenberg_qr` of a fixed 6 × 6 matrix with one complex pair, `Q B Q`
/// for B upper quasi-triangular with diagonal −3, −1, ½, the block
/// `[[1, −2], [2, 1]]` and 2, and Q the Householder reflector of
/// (1, …, 6): its eigenvalues are B's, −3, −1, ½, 1 ± 2i and 2, in that
/// order, each within 1e-12 of its written value (the solve's error is
/// `m ε ‖A‖_F` over the pair's separation, under 1e-13 here). The pair's
/// columns are the real and imaginary parts of the eigenvector of 1 + 2i,
/// its residual within the first case's bar, `‖u‖² + ‖v‖²` 1 within it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn hessenberg_qr_returns_a_complex_pair() {
    const M: usize = 6;
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    #[rustfmt::skip]
    let b: [[f64; M]; M] = [
        // Row-major, as written.
        [-3.0, 0.3, -0.7, 0.2, 0.5, -0.4],
        [0.0, -1.0, 0.6, -0.3, 0.1, 0.8],
        [0.0, 0.0, 0.5, 0.4, -0.6, 0.2],
        [0.0, 0.0, 0.0, 1.0, -2.0, 0.7],
        [0.0, 0.0, 0.0, 2.0, 1.0, -0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
    ];
    let w: Vec<f64> = (1..=M).map(|x| x as f64).collect();
    let ww: f64 = w.iter().map(|x| x * x).sum();
    let q = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2.0 * w[i] * w[j] / ww;
    let mut a = vec![0.0; M * M];
    for i in 0..M {
        for j in 0..M {
            a[i + j * M] = (0..M)
                .flat_map(|r| (0..M).map(move |s| (r, s)))
                .map(|(r, s)| q(i, r) * b[r][s] * q(s, j))
                .sum();
        }
    }
    let solved = solve(&budget, &held, M, &a, M, M, M, 0.0);
    assert_eq!(solved.unconverged, 0, "the QR did not converge");
    let expected = [
        (-3.0, 0.0),
        (-1.0, 0.0),
        (0.5, 0.0),
        (1.0, 2.0),
        (1.0, -2.0),
        (2.0, 0.0),
    ];
    for (c, &(theta, eta)) in expected.iter().enumerate() {
        let (re, im) = (solved.values[c], solved.values[M + c]);
        println!(
            "eigenvalue {c}: {re} + {im} i, {:.1e} from its value",
            (re - theta).hypot(im - eta)
        );
        assert!(
            (re - theta).abs() <= 1e-12 && (im - eta).abs() <= 1e-12,
            "eigenvalue {c} is {re} + {im} i, not {theta} + {eta} i"
        );
    }
    let v = &solved.vectors;
    let (u, iv) = (&v[3 * M..4 * M], &v[4 * M..5 * M]);
    let bar = 16.0 * M as f64 * f64::EPSILON;
    let norm = frobenius(M, &a, M);
    let pair = residual(M, &a, M, (solved.values[3], solved.values[M + 3]), u, iv);
    let length: f64 = u.iter().chain(iv).map(|x| x * x).sum();
    println!(
        "the pair: residual {:.3} of its bar, norm {:.1e} from 1",
        pair / (bar * norm),
        (length - 1.0).abs()
    );
    assert!(
        pair <= bar * norm,
        "the pair's residual {pair:e} is past {:e}",
        bar * norm
    );
    assert!(
        (length - 1.0).abs() <= bar,
        "the pair's ‖u‖² + ‖v‖² is {length}, not 1"
    );
}
