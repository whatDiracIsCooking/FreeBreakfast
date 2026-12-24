//! `fb_grid::ks_excitations` (#6064): the singlet excitations of the
//! self-consistent DF-RKS of water, formaldehyde and H2S, `lda,vwn`,
//! `pbe,pbe` and B3LYP on the SSF grid at level 1:
//!
//! - the ten lowest TDA and TDDFT energies against PySCF's dense solve over
//!   the same fitted integrals (`ks_response.json`): 1e-7 hartree. Both
//!   lists ascend and the golden's ends in a gap, so the comparison is of
//!   sets, whatever order a multiplet's members come in;
//! - every TDDFT state summed to the golden static polarizability, `Σ 2 d_k
//!   d_l / ω`: 1e-6 a.u., an identity of the dense solve that takes `A + B`,
//!   `A − B`, the energies and the dipoles; and the strengths' `Σ f / ω²`
//!   its mean over the axes;
//! - A and B symmetric to rounding, 1e-12 of A's largest element: an
//!   element passes some `4 nao + naux + 100` additions, 4e2 roundings of
//!   1.1e-16 of its terms, and the bar leaves a factor of 20 for those terms
//!   being larger than what they sum to;
//! - the states solve `A X + B Y = ω X` and `B X + A Y = −ω Y`, `Xᵀ X −
//!   Yᵀ Y = 1` ([`residual`]).

use std::time::Instant;

use fb_grid::ks_excitations::{Excitations, Matrices, matrices, tda, tddft};
use fb_grid::ks_scf::rks;
use fb_grid::xc::Functional;
use fb_host_scf::molecules;
use fb_host_scf::rhf::Options;

#[path = "common/ks_response.rs"]
mod golden;

/// The energies, hartree.
const BAR: f64 = 1e-7;
/// The polarizability, a.u.
const SUM_BAR: f64 = 1e-6;
const SYMMETRY_BAR: f64 = 1e-12;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn asymmetry(m: &[f64], n: usize) -> f64 {
    largest((0..n * n).map(|at| m[at] - m[at / n + n * (at % n)]))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The largest residual of the equations and of the normalisation over all
/// `states`, and its bar: the solve is backward stable in the squared
/// problem, an error of `n ε ω_max²` in `ω²`, so `n ε ω_max² / ω_min` in ω
/// and in the equations.
fn residual(matrices: &Matrices, states: &Excitations, with_b: bool) -> (f64, f64) {
    let n = matrices.pairs;
    let row = |m: &[f64], r: usize, v: &[f64]| dot(&m[n * r..][..n], v);
    let columns = states.x.chunks_exact(n).zip(states.y.chunks_exact(n));
    let worst = largest(columns.zip(&states.energies).map(|((x, y), omega)| {
        let equations = (0..n).flat_map(|r| {
            let of = |x: &[f64], y: &[f64]| {
                let b = if with_b { row(&matrices.b, r, y) } else { 0.0 };
                row(&matrices.a, r, x) + b
            };
            let second = if with_b { of(y, x) + omega * y[r] } else { 0.0 };
            [of(x, y) - omega * x[r], second]
        });
        largest(equations).max((dot(x, x) - dot(y, y) - 1.0).abs())
    }));
    let (least, most) = (states.energies[0], states.energies[n - 1]);
    (worst, n as f64 * f64::EPSILON * most * most / least)
}

fn check(name: &str, key: &str, functional: Functional) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    let level = golden::LEVEL;
    let rks = rks(&test.molecule, &basis, &aux, level, functional, &options).expect("the SCF");
    let start = Instant::now();
    let built = matrices(&rks);
    let build = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let (tamm_dancoff, full) = (tda(&rks, &built).unwrap(), tddft(&rks, &built).unwrap());
    let solve = start.elapsed().as_secs_f64();

    let want = golden::response(name, key);
    let against = |got: &Excitations, want: &[f64]| {
        assert!(want.len() >= 10 && got.energies.is_sorted());
        largest(got.energies.iter().zip(want).map(|(g, w)| g - w))
    };
    let (tda_error, tddft_error) = (
        against(&tamm_dancoff, &want.tda),
        against(&full, &want.tddft),
    );
    let n = built.pairs;
    let scale = largest(built.a.iter().copied());
    let asymmetry = asymmetry(&built.a, n).max(asymmetry(&built.b, n)) / scale;
    let all = || full.energies.iter().zip(&full.dipoles);
    let sum = |k: usize, l: usize| all().map(|(w, d)| 2.0 * d[k] * d[l] / w).sum::<f64>();
    let alpha = &want.polarizability;
    let sum_error = largest((0..9).map(|x| sum(x / 3, x % 3) - alpha[x / 3][x % 3]));
    let strengths = full.strengths.iter().zip(&full.energies);
    let mean = strengths.map(|(f, w)| f / (w * w)).sum::<f64>();
    let mean_error = (mean - (alpha[0][0] + alpha[1][1] + alpha[2][2]) / 3.0).abs();
    let (tda_residual, tda_bar) = residual(&built, &tamm_dancoff, false);
    let (residual, residual_bar) = residual(&built, &full, true);
    println!(
        "{name:12} {key:7} {n} pairs  TDA {tda_error:.1e}  TDDFT {tddft_error:.1e}  α \
         {sum_error:.1e}, mean {mean_error:.1e}  asymmetry {asymmetry:.1e} of {scale:.1}  \
         residuals {tda_residual:.1e}, {residual:.1e} (bars {tda_bar:.1e}, {residual_bar:.1e})  \
         matrices {build:.2} s, solves {solve:.2} s"
    );
    println!(
        "    {name} {key} lowest: TDA {:.6}, TDDFT {:.6}, f {:.4}",
        tamm_dancoff.energies[0], full.energies[0], full.strengths[0]
    );
    for (what, error, bar) in [
        ("the TDA energies", tda_error, BAR),
        ("the TDDFT energies", tddft_error, BAR),
        ("the states' sum", sum_error, SUM_BAR),
        ("the strengths' sum", mean_error, SUM_BAR),
        ("the asymmetry", asymmetry, SYMMETRY_BAR),
        ("the TDA residual", tda_residual, tda_bar),
        ("the TDDFT residual", residual, residual_bar),
    ] {
        assert!(error <= bar, "{name} {key}: {what}: {error:e} over {bar:e}");
    }
}

macro_rules! cases {
    ($($molecule:ident)*) => {$(
        mod $molecule {
            use super::*;

            #[test]
            fn lda() {
                check(stringify!($molecule), "lda_vwn", Functional::SlaterVwn5);
            }

            #[test]
            fn pbe() {
                check(stringify!($molecule), "pbe", Functional::Pbe);
            }

            #[test]
            fn b3lyp() {
                check(stringify!($molecule), "b3lyp", Functional::B3lyp);
            }
        }
    )*};
}

cases!(water formaldehyde h2s);
