//! The PNO space's response adjoint to first order (#6107) against the
//! five-point difference of `fb_dlpno_mp2_gradient::pno::subspace`.
//!
//! The pair densities are `../mp2_gradient/tests/pno_eigen.rs`'s, `Q diag(n)
//! Qᵀ` with a gap of exactly [`GAP`] at the cut and the largest occupation
//! 1, n from 5 to 20. D moves along a unit direction, and `d̄` with it as a
//! function of the PNO space: with `P = d dᵀ` it is the derivative
//! `2 [A + B P B] d` of `⟨A, P⟩ + ½ ⟨P, B P B⟩`, A moving too, so `D̄` does not
//! depend on the frame of d.
//!
//! The bar, by the issue: [`BAR`], 1e-6 of `D̄^v`'s largest element. The
//! expansion is in `h / gap`, 1e-2 at [`STEP`]: the stencil truncates at
//! `(h / gap)⁴`, 1e-8, times a factor of order ten for the higher power of
//! the gap `D̄` starts at. `notes/subspace.md` has the step scan.

use fb_dlpno_mp2::linalg::{eigh, matmul};
use fb_dlpno_mp2::pno::Pnos;
use fb_dlpno_mp2_gradient::pno::{Input, subspace};
use fb_dlpno_mp2_hessian::pno::{Cut, PnoInputTangent, pnos_tangent};
use fb_dlpno_mp2_hessian::subspace::subspace_tangent;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const BAR: f64 = 1e-6;
const STEP: f64 = 1e-4;
const GAP: f64 = 1e-2;
const CASES: usize = 100;
const PAIR: [usize; 2] = [3, 7];

fn random(rng: &mut XorShiftRng, len: usize, scale: f64) -> Vec<f64> {
    (0..len).map(|_| rng.random_range(-scale..scale)).collect()
}

fn symmetric(rng: &mut XorShiftRng, n: usize, scale: f64) -> Vec<f64> {
    let a = random(rng, n * n, scale);
    (0..n * n)
        .map(|x| a[(x % n).max(x / n) + (x % n).min(x / n) * n])
        .collect()
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn moved(x: &[f64], h: f64, v: &[f64]) -> Vec<f64> {
    x.iter().zip(v).map(|(x, v)| x + h * v).collect()
}

fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|x| 0.5 * (a[x] + a[x / n + (x % n) * n]))
        .collect()
}

/// `Q diag(values) Qᵀ`.
fn with_spectrum(rng: &mut XorShiftRng, values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let q = eigh(&symmetric(rng, n, 1.0), n).expect("eigh converges").1;
    let scaled: Vec<f64> = (0..n * n).map(|x| q[x] * values[x / n]).collect();
    symmetrized(&matmul(&scaled, (n, n), false, &q, (n, n), true), n)
}

/// The PNOs of a density, their turn along a direction in it, and `d^v`.
/// Neither depends on k, φ or F, which stand still.
fn turned(density: &[f64], paos: &[f64], m: usize, v: &[f64]) -> (Pnos, Option<Cut>, Vec<f64>) {
    let n = paos.len();
    let pnos = Pnos::at_count(density, paos, m).expect("the PNOs");
    let still = PnoInputTangent {
        exchange: vec![0.0; n * n],
        fock: vec![0.0; n * n],
        f_ii: 0.0,
        f_jj: 0.0,
    };
    let input = Input {
        pair: PAIR,
        exchange: &still.exchange,
        energies: paos,
        f_ii: -0.8,
        f_jj: -0.5,
    };
    let pnos_v = pnos_tangent(&input, &still, &pnos, density, v).expect("a gap");
    (pnos, pnos_v.cut, pnos_v.transform)
}

/// The functional of the kept space `d̄` comes from.
struct Functional {
    a: Vec<f64>,
    a_v: Vec<f64>,
    b: Vec<f64>,
}

impl Functional {
    /// `2 [A + B P B] d`, A at step h, P = d dᵀ.
    fn bar(&self, h: f64, d: &[f64], (n, m): (usize, usize)) -> Vec<f64> {
        let p = matmul(d, (n, m), false, d, (n, m), true);
        let middle = moved(&moved(&self.a, h, &self.a_v), 1.0, &self.sandwich(&p, n));
        times_two(&matmul(&middle, (n, n), false, d, (n, m), false))
    }

    /// [`Functional::bar`]'s derivative at h = 0, d moving by `d_v`.
    fn bar_v(&self, d: &[f64], d_v: &[f64], (n, m): (usize, usize)) -> Vec<f64> {
        let half = matmul(d_v, (n, m), false, d, (n, m), true);
        let p_v = times_two(&symmetrized(&half, n));
        let middle_v = moved(&self.a_v, 1.0, &self.sandwich(&p_v, n));
        let first = times_two(&matmul(&middle_v, (n, n), false, d, (n, m), false));
        let p = matmul(d, (n, m), false, d, (n, m), true);
        let middle = moved(&self.a, 1.0, &self.sandwich(&p, n));
        let second = matmul(&middle, (n, n), false, d_v, (n, m), false);
        moved(&first, 2.0, &second)
    }

    fn sandwich(&self, p: &[f64], n: usize) -> Vec<f64> {
        let bp = matmul(&self.b, (n, n), false, p, (n, n), false);
        matmul(&bp, (n, n), false, &self.b, (n, n), false)
    }
}

fn times_two(a: &[f64]) -> Vec<f64> {
    a.iter().map(|x| 2.0 * x).collect()
}

/// `n` occupations, descending but inside each set, the first `m` kept; with
/// `degenerate`, the two either side of the cut equal in each set.
fn occupations(rng: &mut XorShiftRng, n: usize, m: usize, degenerate: bool) -> Vec<f64> {
    let cut = rng.random_range(0.05..0.8);
    let mut values: Vec<f64> = (0..n)
        .map(|x| match x {
            0 => 1.0,
            _ if x + 1 == m => cut + GAP,
            _ if x < m => rng.random_range(cut + GAP..1.0),
            _ if x == m => cut,
            _ => rng.random_range(0.0..cut),
        })
        .collect();
    if degenerate {
        values[m - 2] = values[m - 1];
        values[m + 1] = values[m];
    }
    values
}

/// The worst error over [`CASES`] planted pairs; with `degenerate`, two kept
/// and two dropped occupations exactly equal, the ones at the cut.
fn worst(seed: u64, degenerate: bool) -> f64 {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let mut worst = 0.0_f64;
    for case in 0..CASES {
        let n = rng.random_range(5..=20);
        let m = if degenerate {
            rng.random_range(3..n - 1)
        } else {
            rng.random_range(1..n)
        };
        let values = occupations(&mut rng, n, m, degenerate);
        let density = with_spectrum(&mut rng, &values);
        let paos: Vec<f64> = (0..n).map(|_| rng.random_range(0.05..5.0)).collect();
        let v = unit(symmetric(&mut rng, n, 1.0));
        let functional = Functional {
            a: symmetric(&mut rng, n, 1.0),
            a_v: symmetric(&mut rng, n, 1.0),
            b: symmetric(&mut rng, n, 0.5),
        };
        let (pnos, cut, d_v) = turned(&density, &paos, m, &v);
        let d_bar = functional.bar(0.0, &pnos.transform, (n, m));
        let d_bar_v = functional.bar_v(&pnos.transform, &d_v, (n, m));
        let tangent = subspace_tangent(&pnos, cut.as_ref(), &v, &d_bar, &d_bar_v);

        // The value beside it is the gradient's, to rounding over the gap.
        let value = subspace(PAIR, &density, &pnos, &d_bar).expect("a gap");
        let apart = max_abs(&moved(&value, -1.0, &tangent.density)) / max_abs(&value);
        assert!(apart <= 1e-11, "case {case}: D̄ {apart:e}");
        assert!((tangent.gap - values[m - 1] + values[m]).abs() <= 1e-13);
        assert!(tangent.largest > 0.0);
        assert!(
            (0..n * n).all(|x| tangent.density_v[x] == tangent.density_v[x / n + (x % n) * n]),
            "case {case}: D̄^v is symmetric"
        );

        let at = |h: f64| {
            let density = moved(&density, h, &v);
            let pnos = Pnos::at_count(&density, &paos, m).expect("the PNOs");
            let d_bar = functional.bar(h, &pnos.transform, (n, m));
            subspace(PAIR, &density, &pnos, &d_bar).expect("a gap")
        };
        let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|k| at(k * STEP));
        let largest = (0..n * n).fold(0.0_f64, |s, x| {
            let central = (8.0 * (c[x] - b[x]) - (d[x] - a[x])) / (12.0 * STEP);
            s.max((tangent.density_v[x] - central).abs())
        });
        let error = largest / max_abs(&tangent.density_v);
        worst = worst.max(error);
        assert!(error <= BAR, "case {case}, n {n}, count {m}: {error:e}");
    }
    worst
}

#[test]
fn a_planted_cut() {
    println!("worst D̄^v {:.1e}", worst(6107, false));
}

/// Neither set's own differences are divided by.
#[test]
fn degenerate_occupations_within_a_set() {
    println!("worst D̄^v, degenerate {:.1e}", worst(61070, true));
}

#[test]
fn nothing_dropped_or_kept_has_no_response() {
    let mut rng = XorShiftRng::seed_from_u64(61071);
    let density = with_spectrum(&mut rng, &[1.0, 0.5, 0.5, 0.1, 0.01]);
    let v = symmetric(&mut rng, 5, 1.0);
    for m in [0, 5] {
        let (pnos, cut, _) = turned(&density, &[0.3, 0.9, 1.4, 2.0, 3.1], m, &v);
        let bar = random(&mut rng, 5 * m, 1.0);
        let tangent = subspace_tangent(&pnos, cut.as_ref(), &v, &bar, &bar);
        let both = tangent.density.iter().chain(&tangent.density_v);
        assert_eq!(both.filter(|&&x| x == 0.0).count(), 50);
        assert!(tangent.largest == 0.0 && tangent.gap == f64::INFINITY);
    }
}
