//! The dense triples residual (#6237) against PySCF's canonical DF-CCSDT,
//! and against itself in rotated orbitals.
//!
//! - **The residual** at `h2o`'s golden amplitudes is at most
//!   [`RESIDUAL_BAR`]: PySCF stops at 1e-8 in the norm of the amplitudes'
//!   last step, and a residual element is that step times a gap of a few
//!   hartree. Every term is much larger there, so none can be missing.
//! - **Covariance**: at seeded random amplitudes, each term in rotated
//!   occupied and virtual orbitals is the rotated term to
//!   [`COVARIANCE_BAR`] relative, rounding of O(1) contractions. So nothing
//!   in a term reads a canonical orbital.
//! - **Symmetry**: each term is unchanged by the simultaneous permutations
//!   of its (orbital, virtual) pairs and has no totally symmetric part, to
//!   [`SYMMETRY_BAR`] of its largest element; the terms add up to the
//!   residual.

// ccsd's own helpers: molecules' integrals, seeded rotations, norms.
#[path = "../../ccsd/tests/common/mod.rs"]
mod common;

use common::{canonical, max_abs, orthogonal, relative, rng};
use fb_dlpno_ccsd::dense::{Amplitudes, Integrals, dress};
use fb_dlpno_ccsdt::dense::{self, Triples, random_amplitudes};
use fb_dlpno_ccsdt::goldens;
use fb_dlpno_mp2::molecules;

const RESIDUAL_BAR: f64 = 1e-7;
const COVARIANCE_BAR: f64 = 1e-10;
const SYMMETRY_BAR: f64 = 1e-12;

/// The seven named terms at dressed integrals.
fn terms(d: &Integrals, t: &Amplitudes, t3: &Triples) -> Vec<(&'static str, Triples)> {
    vec![
        ("source_particle", dense::source_particle_term(d, t)),
        ("source_hole", dense::source_hole_term(d, t)),
        ("fock", dense::fock_term(d, t, t3)),
        ("pp", dense::pp_term(d, t, t3)),
        ("hh", dense::hh_term(d, t, t3)),
        ("ring", dense::ring_term(d, t, t3)),
        ("quadratic", dense::quadratic_term(d, t, t3)),
    ]
}

#[test]
fn the_residual_vanishes_at_the_golden_amplitudes() {
    let integrals = canonical(&molecules::load("h2o").unwrap());
    let stored = goldens::load("h2o").unwrap().amplitudes.unwrap();
    let (o, v) = (integrals.o, integrals.v);
    let t = Amplitudes::from_golden(o, v, &stored.t1, &stored.t2);
    let t3 = Triples::from_golden(o, v, &stored.t3);
    let d = dress(&integrals, &t.t1);
    for (term, x) in terms(&d, &t, &t3) {
        let size = max_abs(&x.t3);
        println!("{term}: max {size:.2e}");
        assert!(size > 100.0 * RESIDUAL_BAR, "{term} is not seen: {size:e}");
    }
    let r = max_abs(&dense::triples_residual(&d, &t, &t3).t3);
    println!("max |R3| {r:.2e}, bar {RESIDUAL_BAR:.0e}");
    assert!(r < RESIDUAL_BAR, "{r:e}");
}

#[test]
fn every_term_is_covariant() {
    for name in ["h2o", "h2o_dimer"] {
        let integrals = canonical(&molecules::load(name).unwrap());
        let (o, v) = (integrals.o, integrals.v);
        let (t, t3) = random_amplitudes(o, v, 0.05, 6237);
        let mut rng = rng(6237);
        let (u_occ, u_vir) = (orthogonal(&mut rng, o), orthogonal(&mut rng, v));
        let rotated = integrals.rotated(&u_occ, &u_vir);
        let t_rotated = t.rotated(&u_occ, &u_vir);
        let start = std::time::Instant::now();
        let want = terms(&dress(&integrals, &t.t1), &t, &t3);
        println!(
            "{name}: the seven terms in {:.1} s",
            start.elapsed().as_secs_f64()
        );
        let t3_rotated = t3.rotated(&u_occ, &u_vir);
        let got = terms(&dress(&rotated, &t_rotated.t1), &t_rotated, &t3_rotated);
        for ((term, want), (_, got)) in want.iter().zip(&got) {
            let error = relative(&got.t3, &want.rotated(&u_occ, &u_vir).t3);
            println!("{name}, {term}: {error:.2e} relative, bar {COVARIANCE_BAR:.0e}");
            assert!(error < COVARIANCE_BAR, "{name}, {term}: {error:e}");
        }
    }
}

/// The worst elements of `x` that a simultaneous permutation changes and of
/// its totally symmetric part, relative to `x`'s largest.
fn asymmetries(x: &Triples) -> [f64; 2] {
    let (o, v) = (x.o, x.v);
    let at = |a: usize, b: usize, c: usize| a + v * (b + v * c);
    let [mut changed, mut symmetric] = [0.0_f64; 2];
    for (i, j, k) in (0..o * o * o).map(|ijk| (ijk % o, ijk / o % o, ijk / (o * o))) {
        // The swap of the first two pairs and of the last two generate all.
        let (block, first, last) = (x.block(i, j, k), x.block(j, i, k), x.block(i, k, j));
        for (a, b, c) in (0..v * v * v).map(|n| (n % v, n / v % v, n / (v * v))) {
            let element = block[at(a, b, c)];
            changed = changed
                .max((element - first[at(b, a, c)]).abs())
                .max((element - last[at(a, c, b)]).abs());
            let sum = element
                + block[at(b, a, c)]
                + block[at(c, b, a)]
                + block[at(a, c, b)]
                + block[at(b, c, a)]
                + block[at(c, a, b)];
            symmetric = symmetric.max(sum.abs() / 6.0);
        }
    }
    [changed, symmetric].map(|worst| worst / max_abs(&x.t3))
}

#[test]
fn every_term_has_the_residuals_symmetries() {
    let integrals = canonical(&molecules::load("h2o").unwrap());
    let (t, t3) = random_amplitudes(integrals.o, integrals.v, 0.05, 1);
    let d = dress(&integrals, &t.t1);
    let mut all = terms(&d, &t, &t3);
    let mut sum = Triples::zeros(t3.o, t3.v);
    for (_, term) in &all {
        sum.t3.iter_mut().zip(&term.t3).for_each(|(x, y)| *x += y);
    }
    let residual = dense::triples_residual(&d, &t, &t3);
    let error = relative(&residual.t3, &sum.t3);
    println!("the residual against the terms' sum: {error:.2e} relative, bar {SYMMETRY_BAR:.0e}");
    assert!(error < SYMMETRY_BAR);
    all.push(("the random triples", t3));
    for (term, x) in &all {
        let [changed, symmetric] = asymmetries(x);
        println!(
            "{term}: permuted {changed:.2e}, symmetric part {symmetric:.2e}, bar {SYMMETRY_BAR:.0e}"
        );
        assert!(
            changed < SYMMETRY_BAR && symmetric < SYMMETRY_BAR,
            "{term}: {changed:e}, {symmetric:e}"
        );
    }
}
