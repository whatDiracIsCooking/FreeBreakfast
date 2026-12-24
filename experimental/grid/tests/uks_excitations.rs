//! `fb_grid::uks_excitations` (#6292): the spin-conserving excitations of the
//! self-consistent DF-UKS of triplet methylene and the NH2 radical,
//! `lda,vwn`, `pbe,pbe` and B3LYP on the SSF grid at level 1:
//!
//! - the lowest TDA and TDDFT energies against PySCF's dense solve over the
//!   same fitted integrals (`uks.json`): 1e-7 hartree. Both lists ascend and
//!   the golden's cuts no multiplet, so the comparison is of sets, whatever
//!   order a multiplet's members come in;
//! - every TDDFT state summed to the golden static polarizability, `Σ 2 d_k
//!   d_l / ω`: 1e-6 a.u.; and the strengths' `Σ f / ω²` its mean over the
//!   axes;
//! - A and B symmetric to rounding, 1e-12 of A's largest element, by
//!   `tests/ks_excitations.rs`' count of the additions;
//! - `(A + B) U` against [`ucphf::product`] on seeded U of both spins, at
//!   `2e-12 ‖U‖₁` of A's largest element: the symmetry's bar on each element
//!   of A and of B, which the sum over U's elements weighs by `|U|`;
//! - the states solve `A X + B Y = ω X` and `B X + A Y = −ω Y`, `Xᵀ X −
//!   Yᵀ Y = 1` ([`residual`]).
//!
//! And **the closed-shell limit**, water's restricted SCF as a pair of equal
//! spins: `A_αα + A_αβ` is [`fb_grid::ks_excitations::matrices`]' A, B
//! likewise, and the beta blocks are the alpha ones.

use std::time::Instant;

use converged::golden;
use fb_grid::ao::Ao;
use fb_grid::ks_excitations::{self, Excitations};
use fb_grid::ks_scf::rks;
use fb_grid::uks_excitations::{Matrices, matrices, tda, tddft};
use fb_grid::uks_kernel::UksKernel;
use fb_grid::uks_scf::Uks;
use fb_host_scf::rhf::Options;
use fb_host_scf::uhf::{Spin, Uhf};
use fb_host_scf::{molecules, ucphf};

#[path = "common/uks_scf.rs"]
mod converged;

/// The energies, hartree.
const BAR: f64 = 1e-7;
/// The polarizability, a.u.
const SUM_BAR: f64 = 1e-6;
/// An element of A or B, of A's largest.
const ELEMENT_BAR: f64 = 1e-12;

fn options() -> Options {
    Options {
        tolerance: 1e-10,
        ..Options::default()
    }
}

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
    let n = matrices.pairs[0] + matrices.pairs[1];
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

/// The largest element of `(A + B) U − H U` over three seeded U, each over
/// its `‖U‖₁`.
fn against_product(uks: &Uks, built: &Matrices) -> f64 {
    let scf = &uks.scf;
    let ao = Ao::new(&uks.basis);
    let densities = [&scf.alpha.density[..], &scf.beta.density[..]];
    let kernel = UksKernel::new(&uks.grid, &ao, densities, uks.functional);
    let mut apply = |a: &[f64], b: &[f64]| kernel.apply([a, b]).into();
    let n = built.pairs[0] + built.pairs[1];
    largest((1..=3).map(|seed| {
        // A linear congruential sequence over [−1, 1).
        let mut state = seed;
        let u: Vec<f64> = (0..n)
            .map(|_| {
                state = (state * 1_103_515_245 + 12_345) % (1_u64 << 31);
                state as f64 / f64::from(1 << 30) - 1.0
            })
            .collect();
        let (ua, ub) = u.split_at(built.pairs[0]);
        let want = ucphf::product(scf, [ua, ub], Some(&mut apply)).concat();
        let mut got = vec![0.0; n];
        let columns = built.a.chunks_exact(n).zip(built.b.chunks_exact(n));
        for ((a, b), u) in columns.zip(&u) {
            for (got, (a, b)) in got.iter_mut().zip(a.iter().zip(b)) {
                *got += (a + b) * u;
            }
        }
        let error = largest(got.iter().zip(&want).map(|(g, w)| g - w));
        error / u.iter().map(|u| u.abs()).sum::<f64>()
    }))
}

fn check(name: &str, key: &str) {
    let uks = converged::radical(name, key, golden::RESPONSE_LEVEL, &options());
    let start = Instant::now();
    let built = matrices(&uks);
    let build = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let (tamm_dancoff, full) = (tda(&uks, &built).unwrap(), tddft(&uks, &built).unwrap());
    let solve = start.elapsed().as_secs_f64();

    let want = golden::response(name, key);
    assert_eq!(built.pairs, want.pairs);
    let n = built.pairs[0] + built.pairs[1];
    let against = |got: &Excitations, want: &[f64]| {
        assert!(want.len() >= 10 && got.energies.len() == n && got.energies.is_sorted());
        largest(got.energies.iter().zip(want).map(|(g, w)| g - w))
    };
    let tda_error = against(&tamm_dancoff, &want.excitations.tda);
    let tddft_error = against(&full, &want.excitations.tddft);
    let scale = largest(built.a.iter().copied());
    let asymmetry = asymmetry(&built.a, n).max(asymmetry(&built.b, n)) / scale;
    let product = against_product(&uks, &built) / scale;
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
        "{name:9} {key:7} {n} pairs  TDA {tda_error:.1e}  TDDFT {tddft_error:.1e}  α \
         {sum_error:.1e}, mean {mean_error:.1e}  asymmetry {asymmetry:.1e}, product \
         {product:.1e} of {scale:.1}  residuals {tda_residual:.1e}, {residual:.1e} (bars \
         {tda_bar:.1e}, {residual_bar:.1e})  matrices {build:.2} s, solves {solve:.2} s"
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
        ("the asymmetry", asymmetry, ELEMENT_BAR),
        ("A + B against the product", product, 2.0 * ELEMENT_BAR),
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
                check(stringify!($molecule), "lda_vwn");
            }

            #[test]
            fn pbe() {
                check(stringify!($molecule), "pbe");
            }

            #[test]
            fn b3lyp() {
                check(stringify!($molecule), "b3lyp");
            }
        }
    )*};
}

cases!(methylene nh2);

/// Water's closed-shell SCF as a [`Uks`] of the same orbitals for both spins,
/// so that an element of one module's matrices is an element of the other's.
/// Bar: each of `A_αα`, `A_αβ` and the singlet A to [`ELEMENT_BAR`] of the
/// largest.
#[test]
fn closed_shell() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    for (key, functional) in converged::FUNCTIONALS {
        let level = golden::RESPONSE_LEVEL;
        let rks =
            rks(&test.molecule, &basis, &aux, level, functional, &options()).expect("the SCF");
        let want = ks_excitations::matrices(&rks);
        let spin = Spin {
            c: rks.scf.c.clone(),
            orbital_energies: rks.scf.orbital_energies.clone(),
            density: rks.scf.density.iter().map(|d| 0.5 * d).collect(),
            fock: rks.scf.fock.clone(),
            occupied: rks.scf.occupied,
        };
        let uks = Uks {
            scf: Uhf {
                energy: rks.scf.energy,
                alpha: spin.clone(),
                beta: spin,
                s_squared: 0.0,
                iterations: rks.scf.iterations,
                exchange: rks.scf.exchange,
                fit: rks.scf.fit.clone(),
            },
            functional,
            exc: rks.exc,
            electrons: [0.5 * rks.electrons; 2],
            grid: rks.grid.clone(),
            molecule: rks.molecule.clone(),
            basis: rks.basis.clone(),
            aux: rks.aux.clone(),
        };
        let got = matrices(&uks);
        let n = want.pairs;
        assert_eq!(got.pairs, [n, n]);
        let scale = largest(want.a.iter().copied());
        let error = largest([(&got.a, &want.a), (&got.b, &want.b)].map(|(got, want)| {
            let block =
                |s: usize, t: usize, at: usize| got[s * n + at % n + 2 * n * (t * n + at / n)];
            largest((0..n * n).flat_map(|at| {
                let (aa, ab) = (block(0, 0, at), block(0, 1, at));
                [
                    aa + ab - want[at],
                    block(1, 1, at) - aa,
                    block(1, 0, at) - ab,
                ]
            }))
        })) / scale;
        println!("water {key}: {error:.1e} of {scale:.1}");
        assert!(error <= 3.0 * ELEMENT_BAR, "{key}: {error:e}");
    }
}
