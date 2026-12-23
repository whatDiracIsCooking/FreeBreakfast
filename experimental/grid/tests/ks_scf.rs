//! `fb_grid::ks_scf` (#5884): the self-consistent DF-RKS of water,
//! formaldehyde and H2S in the tree's cc-pVDZ fitted in cc-pVDZ-JKFIT, on
//! the SSF grid at levels 1 and 3, `lda,vwn` and `pbe,pbe`, against PySCF's
//! `dft.RKS(mol).density_fit` on the same grid (`ks_scf.json`).
//!
//! **The bars** are `fb_host_scf`'s `tests/rhf.rs`'s, at converged points,
//! where the two sides stop at a commutator of 1e-9 or under:
//!
//! - the energy, 1e-8 hartree: second order in the commutator, over a fixed-D
//!   E_xc that agrees to 1e-10 (`tests/ks.rs`) and the fitted J's `κ ε`;
//! - D, 1e-6 of its largest element: first order in the commutator, times
//!   the inverse HOMO-LUMO gap;
//! - E_xc, 1e-8 hartree: first order in D's error, `tr(V_xc δD)`, δD some
//!   1e-10 a side once converged (E_xc alone is not stationary);
//! - the electron count, 1e-8 N, first order in the same.

use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_grid::ao::Ao;
use fb_grid::ks::vxc;
use fb_grid::ks_density::CHUNK;
use fb_grid::ks_scf::{Rks, rks};
use fb_grid::xc::Functional;
use fb_host_scf::jk::jk;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/ks_scf.rs"]
mod golden;

const ENERGY_BAR: f64 = 1e-8;
const DENSITY_BAR: f64 = 1e-6;

/// The largest `|a_i − b_i|` over the largest `|b_i|`.
fn relative(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    worst / scale
}

fn matches_pyscf(name: &str, key: &str, functional: Functional) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    for level in golden::LEVELS {
        let want = golden::scf(name, key, level);
        let start = Instant::now();
        let got = rks(
            &test.molecule,
            &basis,
            &aux,
            level,
            functional,
            &Options::default(),
        )
        .expect("the SCF converges");
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(
            got.grid.points.len(),
            want.n_points,
            "{name}: the grid is PySCF's"
        );
        assert_eq!(got.functional, functional);

        let energy = (got.scf.energy - want.energy).abs();
        let exc = (got.exc - want.exc).abs();
        let electrons = (got.electrons - want.electrons).abs();
        let d = relative(&got.scf.density, &want.density);
        println!(
            "{name:12} {key:7} level {level}  E {:.12}  ΔE {energy:.1e}  ΔE_xc {exc:.1e}  \
             ΔN {electrons:.1e}  D {d:.1e}  {} builds (PySCF's {})  {seconds:.1} s",
            got.scf.energy, got.scf.iterations, want.cycles
        );
        let count = 2.0 * got.scf.occupied as f64;
        for (what, error, bar) in [
            ("the energy", energy, ENERGY_BAR),
            ("E_xc", exc, ENERGY_BAR),
            ("the electron count", electrons, 1e-8 * count),
            ("D over its largest element", d, DENSITY_BAR),
        ] {
            assert!(
                error <= bar,
                "{name} {key} level {level}: {what} is {error:e} off"
            );
        }
    }
}

const SEED: u64 = 5884;
/// The central difference's step along a unit-norm rotation, and the wider
/// one its third derivative is measured at.
const STEP: f64 = 1e-3;
const WIDE_STEP: f64 = 1e-2;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `A B`, column-major, `A` `n × k`, `B` `k × m`.
fn product(a: &[f64], b: &[f64], n: usize, k: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * (b.len() / k)];
    for (out, b) in out.chunks_exact_mut(n).zip(b.chunks_exact(k)) {
        for (a, b) in a.chunks_exact(n).zip(b) {
            out.iter_mut().zip(a).for_each(|(o, a)| *o += a * b);
        }
    }
    out
}

/// `2 (A Bᵀ + B Aᵀ)` over the first `occupied` columns of the `n`-row `a`
/// and `b`: twice the density `2 C Cᵀ` at `a = b = C`.
fn symmetric_product(a: &[f64], b: &[f64], n: usize, occupied: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for (a, b) in a.chunks_exact(n).zip(b.chunks_exact(n)).take(occupied) {
        for nu in 0..n {
            for mu in 0..n {
                out[mu + n * nu] += 2.0 * (a[mu] * b[nu] + b[mu] * a[nu]);
            }
        }
    }
    out
}

/// `C exp(t K)`'s closed-shell density, `C` `n × nmo`, by the Taylor series
/// (`‖t K‖ <= 0.02`, so ten terms are past rounding).
fn rotated(c: &[f64], kappa: &[f64], t: f64, n: usize, occupied: usize) -> Vec<f64> {
    let nmo = c.len() / n;
    let mut term = c.to_vec();
    let mut sum = c.to_vec();
    for order in 1..=10 {
        term = product(&term, kappa, n, nmo);
        for (term, sum) in term.iter_mut().zip(&mut sum) {
            *term *= t / f64::from(order);
            *sum += *term;
        }
    }
    let mut d = symmetric_product(&sum, &sum, n, occupied);
    d.iter_mut().for_each(|d| *d *= 0.5);
    d
}

/// (a) The Kohn-Sham energy functional is stationary at the converged
/// orbitals: its central difference along a seeded occupied-virtual
/// rotation `C exp(t K)`, `‖K‖_F = 1`, vanishes; and at the Hartree-Fock
/// orbitals, where it does not, it is `⟨F, δD⟩` of the functional's own
/// Fock matrix, so the check sees a slope where there is one.
///
/// **The bar** is the difference's own error: its truncation
/// `h² |E‴| / 6`, `E‴` measured by the four-point difference at `H = 1e-2`
/// and doubled for what `H` leaves out of it; and its rounding, `ε Σ|terms|
/// / h` times the longest chain of sums under a term, a contraction's `nao`
/// or the quadrature's `CHUNK` points and then its chunks. The slope left
/// by the SCF's 1e-9 residual is under both.
fn is_stationary(name: &str, functional: Functional) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options::default();
    let Rks { scf, grid, .. } =
        rks(&test.molecule, &basis, &aux, 1, functional, &options).expect("the SCF converges");
    let core = core_hamiltonian(&basis, &test.molecule);
    let hartree_fock = rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
    let ao = Ao::new(&basis);
    let nuclear = nuclear_repulsion_energy(&test.molecule);
    let x = scf.exchange;
    let energy = |d: &[f64]| {
        let (j, k) = jk(&scf.fit, d);
        let terms = [
            dot(d, &core),
            0.5 * dot(d, &j),
            -0.25 * x * dot(d, &k),
            vxc(&grid, &ao, d, functional).unwrap().exc,
            nuclear,
        ];
        (
            terms.iter().sum::<f64>(),
            terms.iter().map(|t| t.abs()).sum::<f64>(),
        )
    };
    let at_converged = (energy(&scf.density).0 - scf.energy).abs();
    assert!(at_converged <= 1e-10, "{name}: E is {at_converged:e} off");

    let (n, nmo, occupied) = (basis.nao_sphe() as usize, scf.nmo(), scf.occupied);
    let mut rng = XorShiftRng::seed_from_u64(SEED);
    let mut kappa = vec![0.0; nmo * nmo];
    for i in 0..occupied {
        for a in occupied..nmo {
            let value: f64 = rng.random_range(-1.0..1.0);
            kappa[a + nmo * i] = value;
            kappa[i + nmo * a] = -value;
        }
    }
    let norm = dot(&kappa, &kappa).sqrt();
    kappa.iter_mut().for_each(|k| *k /= norm);
    let chain = n + CHUNK + grid.points.len().div_ceil(CHUNK);

    for (c, stationary) in [(&scf.c, true), (&hartree_fock.c, false)] {
        let at = |t: f64| energy(&rotated(c, &kappa, t, n, occupied));
        let slope = (at(STEP).0 - at(-STEP).0) / (2.0 * STEP);
        let third = (at(2.0 * WIDE_STEP).0 - 2.0 * at(WIDE_STEP).0 + 2.0 * at(-WIDE_STEP).0
            - at(-2.0 * WIDE_STEP).0)
            / (2.0 * WIDE_STEP.powi(3));
        let d = rotated(c, &kappa, 0.0, n, occupied);
        let magnitude = energy(&d).1;
        let bar = STEP * STEP * third.abs() / 3.0 + chain as f64 * f64::EPSILON * magnitude / STEP;
        if stationary {
            println!("{name:12} {functional:?}: dE/dt {slope:+.1e} converged (bar {bar:.1e})");
            assert!(
                slope.abs() <= bar,
                "{name}: dE/dt is {slope:e}, over {bar:e}"
            );
        } else {
            // δD = 2 (C_occ' C_occᵀ + C_occ C_occ'ᵀ), C' = C K.
            let tangent = product(c, &kappa, n, nmo);
            let delta = symmetric_product(&tangent, c, n, occupied);
            let (j, k) = jk(&scf.fit, &d);
            let v = vxc(&grid, &ao, &d, functional).unwrap().matrix;
            let fock: Vec<f64> = (0..n * n)
                .map(|i| core[i] + j[i] - 0.5 * x * k[i] + v[i])
                .collect();
            let inner = dot(&fock, &delta);
            let error = (slope - inner).abs();
            println!(
                "{name:12} {functional:?}: dE/dt {slope:+.6e} at the Hartree-Fock orbitals, \
                 ⟨F, δD⟩ {inner:+.6e}, apart {error:.1e} (bar {bar:.1e})"
            );
            assert!(error <= bar, "{name}: {error:e} apart, over {bar:e}");
            assert!(inner.abs() > 1e2 * bar, "{name}: the check does not bite");
        }
    }
}

macro_rules! cases {
    ($($molecule:ident)*) => {$(
        mod $molecule {
            use super::*;

            #[test]
            fn lda_matches_pyscf() {
                matches_pyscf(stringify!($molecule), "lda_vwn", Functional::SlaterVwn5);
            }

            #[test]
            fn pbe_matches_pyscf() {
                matches_pyscf(stringify!($molecule), "pbe", Functional::Pbe);
            }

            #[test]
            fn lda_is_stationary() {
                is_stationary(stringify!($molecule), Functional::SlaterVwn5);
            }

            #[test]
            fn pbe_is_stationary() {
                is_stationary(stringify!($molecule), Functional::Pbe);
            }
        }
    )*};
}

cases!(water formaldehyde h2s);

/// A hybrid is refused by name, not run without its exact exchange.
#[test]
fn a_hybrid_is_refused() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options::default();
    let error = rks(&test.molecule, &basis, &aux, 1, Functional::B3lyp, &options).unwrap_err();
    assert!(error.to_string().contains("B3lyp is a hybrid"), "{error}");
}
