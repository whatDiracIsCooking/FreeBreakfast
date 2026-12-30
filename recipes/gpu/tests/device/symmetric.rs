//! `fb_recipes::symmetric` on GPU 0 (tier 4): the inverse root under each
//! cut, Löwdin's orthonormalization and the generalized eigenproblem, on
//! metrics built as `S = V diag(w) Vᵀ` from a seeded orthogonal V and a
//! chosen spectrum, so the condition number κ is known.
//!
//! **The bars, by analysis, one run.** syevd is backward stable: its
//! pairs are exact for `S + E`, `‖E‖ ≤ c n ε ‖S‖`, and the gemms add as
//! much. `Xᵀ S X − 1` carries E through `‖X‖² = 1 / w_min`, so with
//! `‖S‖ = 1` it is of order `κ n ε`; an eigenvalue of `Xᵀ F X` moves by
//! at most its perturbation (Weyl), `κ n ε ‖F‖`. Each bar is
//! `16 κ n ε` (times `‖F‖_F` for the eigenvalues), the constant
//! `fb_recipes::jacobi`'s case takes for the same backward error.

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use common::{device, gpu0, ledger};
use fb_core::testing::Seeded;
use fb_core_gpu::budget::{DeviceBuf, Kind, Layout};
use fb_core_gpu::device::{DeviceSlice, GpuResources};
use fb_recipes::symmetric::{Cut, Eigensolver, Symmetric};

use crate::common;

/// The order of the metrics.
const N: usize = 24;
/// The floor of every case: far above the rounding of a zero eigenvalue,
/// `n ε` of `‖S‖ = 1`, and far below the smallest kept one.
const FLOOR: f64 = 1e-10;

/// The column-major `m × n` product `op(a) b`, `a` read as `aᵀ` when
/// `transposed`, `k` the shared extent.
fn mul(a: &[f64], transposed: bool, b: &[f64], (m, k, n): (usize, usize, usize)) -> Vec<f64> {
    let at = |i: usize, l: usize| {
        if transposed {
            a[l + k * i]
        } else {
            a[i + m * l]
        }
    };
    let mut c = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            c[i + m * j] = (0..k).map(|l| at(i, l) * b[l + k * j]).sum();
        }
    }
    c
}

/// A seeded `n × n` orthogonal matrix: `n` Householder reflections of
/// uniform vectors, applied to the identity.
fn orthogonal(n: usize, seed: u64) -> Vec<f64> {
    let mut state = Seeded::splitmix64(seed);
    let mut q: Vec<f64> = (0..n * n)
        .map(|ix| f64::from(u8::from(ix % (n + 1) == 0)))
        .collect();
    for _ in 0..n {
        let v: Vec<f64> = (0..n).map(|_| state.next_f64()).collect();
        let vv: f64 = v.iter().map(|x| x * x).sum();
        for j in 0..n {
            let dot: f64 = (0..n).map(|i| v[i] * q[i + n * j]).sum();
            for i in 0..n {
                q[i + n * j] -= 2.0 * v[i] * dot / vv;
            }
        }
    }
    q
}

/// `V diag(w) Vᵀ`, and `V diag(w^p) Vᵀ` beside it.
fn spectral(v: &[f64], w: &[f64], p: f64) -> (Vec<f64>, Vec<f64>) {
    let n = w.len();
    let scaled = |f: &dyn Fn(f64) -> f64| -> Vec<f64> {
        let vd: Vec<f64> = (0..n * n).map(|ix| v[ix] * f(w[ix / n])).collect();
        mul(&vd, false, &transpose(v, n), (n, n, n))
    };
    (scaled(&|x| x), scaled(&|x| x.powf(p)))
}

/// The transpose of the `n × n` `a`.
fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|ix| a[ix / n + n * (ix % n)]).collect()
}

/// A seeded symmetric `n × n` matrix with entries in [-1, 1).
fn symmetric(n: usize, seed: u64) -> Vec<f64> {
    let mut state = Seeded::splitmix64(seed);
    let mut a = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            let x = state.next_f64();
            (a[i + n * j], a[j + n * i]) = (x, x);
        }
    }
    a
}

/// The host's cyclic Jacobi: the eigenvalues of the symmetric `n × n`
/// `a`, ascending, swept until the off-diagonal is under `ε` of the norm.
fn jacobi(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    let norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    for _ in 0..64 {
        let off = (0..n)
            .flat_map(|j| (0..n).filter(move |&i| i != j).map(move |i| (i, j)))
            .map(|(i, j)| a[i + n * j].powi(2))
            .sum::<f64>()
            .sqrt();
        if off <= f64::EPSILON * norm {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p + n * q];
                if apq == 0.0 {
                    continue;
                }
                let theta = 0.5 * (a[q + n * q] - a[p + n * p]) / apq;
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k + n * p], a[k + n * q]);
                    a[k + n * p] = c * akp - s * akq;
                    a[k + n * q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p + n * k], a[q + n * k]);
                    a[p + n * k] = c * apk - s * aqk;
                    a[q + n * k] = s * apk + c * aqk;
                }
            }
        }
    }
    let mut w: Vec<f64> = (0..n).map(|i| a[i + n * i]).collect();
    w.sort_by(f64::total_cmp);
    w
}

/// The largest `|aᵀ s a − 1|` of the `n × r` columns `a` against `s`.
fn departure(a: &[f64], s: &[f64], (n, r): (usize, usize)) -> f64 {
    let m = mul(a, true, &mul(s, false, a, (n, n, r)), (r, n, r));
    (0..r * r)
        .map(|ix| (m[ix] - f64::from(u8::from(ix % (r + 1) == 0))).abs())
        .fold(0.0, f64::max)
}

/// A spectrum of `n` eigenvalues from 1 down to `1 / kappa`,
/// log-spaced, after `zeros` exact zeros.
fn spectrum(n: usize, zeros: usize, kappa: f64) -> Vec<f64> {
    let r = n - zeros;
    (0..n)
        .map(|i| {
            if i < zeros {
                0.0
            } else {
                kappa.powf(-((i - zeros) as f64) / (r - 1) as f64)
            }
        })
        .collect()
}

/// `body` on an [`Eigensolver`] at `order` and `cut` over GPU 0, the
/// `inputs` uploaded and `outputs` device buffers of those lengths, NaN;
/// what it returned and the outputs read back.
fn run<R>(
    (order, cut): (usize, Cut),
    inputs: &[&[f64]],
    outputs: &[usize],
    body: impl FnOnce(
        &GpuResources,
        &mut Eigensolver<'_>,
        &[DeviceBuf<f64>],
        &mut [DeviceBuf<f64>],
    ) -> R,
) -> (R, Vec<Vec<f64>>) {
    let ledger = ledger();
    let budget = ledger.budget("symmetric");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    let lwork = held.syevd_lwork(order).unwrap();
    let (mut dev, mut pin) = (Layout::new(), Layout::new());
    let symmetric = Symmetric::new(&mut dev, &mut pin, (order, lwork), cut);
    budget.scratch(0, Kind::Device, dev.bytes());
    budget.scratch(0, Kind::Pinned, pin.bytes());
    let inputs: Vec<_> = inputs
        .iter()
        .map(|a| device(&budget, held.stream(), a))
        .collect();
    let mut outputs: Vec<_> = outputs
        .iter()
        .map(|&len| device(&budget, held.stream(), &vec![f64::NAN; len]))
        .collect();
    let readbacks: Vec<_> = outputs
        .iter()
        .map(|o| budget.pinned::<f64>(0, o.len()))
        .collect();
    ledger.finish(&["symmetric"], &[vec![]]).unwrap();
    let lease = ledger.lease("symmetric");
    let mut solver = symmetric.carve(&lease);
    let result = body(&held, &mut solver, &inputs, &mut outputs);
    let read = outputs
        .iter()
        .zip(readbacks)
        .map(|(o, pin)| {
            let pending = held.stream().download(pin, o).unwrap();
            pending.sync().unwrap().to_vec()
        })
        .collect();
    (result, read)
}

/// `X = S^(-1/2)` at [`Cut::Floor`] of a seeded positive-definite S of
/// condition 100: `Xᵀ S X = 1` within `16 κ n ε`, and all `n` columns
/// returned.
/// Catches a scaled copy formed over the wrong side, the transpose
/// dropped from `V D Vᵀ`, or the floor applied to the roots.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_inverse_root_orthonormalizes_a_positive_definite_metric() {
    let kappa = 100.0;
    let (s, _) = spectral(&orthogonal(N, 6859), &spectrum(N, 0, kappa), -0.5);
    let (columns, read) = run((N, Cut::Floor(FLOOR)), &[&s], &[N * N], |gpu, e, i, o| {
        e.inverse_root(gpu, &i[0], &mut o[0]).unwrap()
    });
    let bar = 16.0 * kappa * N as f64 * f64::EPSILON;
    let off = departure(&read[0], &s, (N, N));
    println!("Xᵀ S X − 1: {off:.2e} against {bar:.2e}");
    assert_eq!(columns, N);
    assert!(off <= bar, "Xᵀ S X departs from 1 by {off:e}, past {bar:e}");
}

/// [`Cut::Drop`] on a seeded S of rank 17 of 24, its kept spectrum of
/// condition 100 and the rest zero: the 17 columns returned and
/// `Xᵀ S X = 1₁₇` within `16 κ n ε`, the dropped directions' rounding,
/// about `n ε`, under the floor.
/// Catches the head of the spectrum kept for its tail, a column count
/// read before the eigensolve landed, or a zeroed column left in.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_drop_cut_keeps_the_rank_of_a_rank_deficient_metric() {
    let (kappa, rank) = (100.0, 17);
    let (s, _) = spectral(&orthogonal(N, 6860), &spectrum(N, N - rank, kappa), 1.0);
    let (columns, read) = run((N, Cut::Drop(FLOOR)), &[&s], &[N * N], |gpu, e, i, o| {
        e.inverse_root(gpu, &i[0], &mut o[0]).unwrap()
    });
    let bar = 16.0 * kappa * N as f64 * f64::EPSILON;
    let off = departure(&read[0][..N * rank], &s, (N, rank));
    println!("rank {columns}; Xᵀ S X − 1: {off:.2e} against {bar:.2e}");
    assert_eq!(columns, rank, "the kept columns");
    assert!(off <= bar, "Xᵀ S X departs from 1 by {off:e}, past {bar:e}");
    assert!(
        read[0][N * rank..].iter().all(|x| x.is_nan()),
        "a column past the rank was written"
    );
}

/// `F C = S C ε` of a seeded symmetric F over the metric of the first
/// case, through its `X`: each ε within `16 κ n ε ‖F‖_F` of the host
/// Jacobi's eigenvalues of `Xᵀ F X` at the exact `X = V diag(w^(-1/2)) Vᵀ`,
/// and `Cᵀ S C = 1` within `16 κ n ε`.
/// Catches `F'` formed as `X F` alone, the orbitals left as `C'`, or the
/// eigenvalues of another order.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_generalized_problem_matches_the_host_jacobi() {
    let kappa = 100.0;
    let (s, x) = spectral(&orthogonal(N, 6861), &spectrum(N, 0, kappa), -0.5);
    let f = symmetric(N, 6862);
    let ((), read) = run(
        (N, Cut::Floor(FLOOR)),
        &[&s, &f],
        &[N * N, N * N, N],
        |gpu, e, i, o| {
            let [x, c, epsilon] = o else { unreachable!() };
            let r = e.inverse_root(gpu, &i[0], x).unwrap();
            e.generalized(gpu, (&i[1], &*x, r), c, epsilon).unwrap();
        },
    );
    let reference = jacobi(mul(&x, true, &mul(&f, false, &x, (N, N, N)), (N, N, N)), N);
    let norm = f.iter().map(|a| a * a).sum::<f64>().sqrt();
    let bar = 16.0 * kappa * N as f64 * f64::EPSILON;
    let worst = read[2]
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let off = departure(&read[1], &s, (N, N));
    println!(
        "ε against Jacobi: {worst:.2e} against {:.2e}; Cᵀ S C − 1: {off:.2e} against {bar:.2e}",
        bar * norm
    );
    assert!(
        worst <= bar * norm,
        "an eigenvalue is {worst:e} from Jacobi's"
    );
    assert!(off <= bar, "Cᵀ S C departs from 1 by {off:e}, past {bar:e}");
}

/// Löwdin's orthonormalization of 8 seeded columns against the metric of
/// the first case: `bᵀ S b = 1` within `16 κ_M n ε`, κ_M the condition of
/// `M = bᵀ S b` by the host Jacobi.
/// Catches the root applied from the left, or `b` overwritten before its
/// last read.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lowdin_orthonormalizes_columns_against_a_metric() {
    const R: usize = 8;
    let (s, _) = spectral(&orthogonal(N, 6863), &spectrum(N, 0, 100.0), 1.0);
    let mut state = Seeded::splitmix64(6864);
    let b: Vec<f64> = (0..N * R).map(|_| state.next_f64()).collect();
    let m = jacobi(mul(&b, true, &mul(&s, false, &b, (N, N, R)), (R, N, R)), R);
    let kappa = m[R - 1] / m[0];
    let ((), read) = run(
        (R, Cut::Floor(FLOOR)),
        &[&s, &b],
        &[N * R, N * R],
        |gpu, e, i, o| {
            let [out, sb] = o else { unreachable!() };
            gpu.stream().copy_device(out, &i[1]).unwrap();
            e.lowdin(gpu, (N, &i[0]), out, sb).unwrap();
        },
    );
    let bar = 16.0 * kappa * N as f64 * f64::EPSILON;
    let off = departure(&read[0], &s, (N, R));
    println!("κ_M {kappa:.1}; bᵀ S b − 1: {off:.2e} against {bar:.2e}");
    assert!(off <= bar, "bᵀ S b departs from 1 by {off:e}, past {bar:e}");
}
