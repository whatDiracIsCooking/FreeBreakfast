//! The dense oracle (#5733) against PySCF's canonical DF-CCSD, and against
//! itself in rotated orbitals.
//!
//! - **The energy**: [`dense::solve`] in the golden's canonical orbitals,
//!   and in Foster–Boys LMOs, where the occupied Fock block is not
//!   diagonal, gives the golden's to [`ENERGY_BAR`]. The solve stops at a
//!   residual norm of 1e-9 and the golden at 1e-10 in the energy; the energy
//!   is linear in the amplitudes' error, the residual over a gap of about
//!   0.5 Eh, against integrals whose norm is about 1.
//! - **The residual** at the golden's own amplitudes is at most
//!   [`RESIDUAL_BAR`]: PySCF's stopping point, 1e-8 in the amplitudes' norm
//!   (its own residual is 3.3e-9, printed by the generator).
//! - **Covariance**: at seeded random amplitudes, each term in rotated
//!   occupied and virtual orbitals is the rotated term to
//!   [`COVARIANCE_BAR`] relative, rounding of O(1) contractions. So nothing
//!   in a term reads a canonical orbital.

mod common;

use common::{amplitudes, canonical, max_abs, orthogonal, relative, rng};
use fb_dlpno_ccsd::dense::{self, Amplitudes, Integrals};
use fb_dlpno_ccsd::goldens;
use fb_dlpno_ccsd::linalg::matmul;
use fb_dlpno_mp2::localize::{self, charge_center, dipole_integrals, localize};
use fb_dlpno_mp2::molecules;

const TOLERANCE: f64 = 1e-9;
const ENERGY_BAR: f64 = 1e-8;
const RESIDUAL_BAR: f64 = 1e-7;
const COVARIANCE_BAR: f64 = 1e-10;

/// Solves `name` in its canonical orbitals, then in its LMOs.
fn solve_matches_the_golden(name: &str) {
    let molecule = molecules::load(name).unwrap();
    let want = goldens::load(name).unwrap().e_corr;
    let integrals = canonical(&molecule);
    let golden = molecule.golden().unwrap();
    let origin = charge_center(&molecule.molecule);
    let dipoles = dipole_integrals(&molecule.basis().unwrap(), origin);
    let lmos = localize(
        &dipoles,
        golden.nao,
        golden.valence(),
        golden.valence_energies(),
        origin,
        &localize::Options::default(),
    )
    .unwrap();
    let v = integrals.v;
    let identity = common::diagonal(&vec![1.0; v]);
    let localized = integrals.rotated(&lmos.unitary, &identity);
    let o = integrals.o;
    let coupling = (0..o * o)
        .filter(|at| !at.is_multiple_of(o + 1))
        .fold(0.0_f64, |m, at| m.max(lmos.fock[at].abs()));
    assert!(coupling > 0.01, "{name}: the LMOs' Fock is not diagonal");
    for (orbitals, integrals) in [("canonical", &integrals), ("LMOs", &localized)] {
        let solution = dense::solve(integrals, TOLERANCE).unwrap();
        let error = (solution.energy - want).abs();
        println!(
            "{name}, {orbitals}: E {:.10}, |Δ| {error:.2e}, bar {ENERGY_BAR:.0e}; {} iterations",
            solution.energy, solution.iterations
        );
        assert!(error < ENERGY_BAR, "{name}, {orbitals}: |Δ| {error:e}");
    }
}

#[test]
fn water_solves_to_the_golden() {
    solve_matches_the_golden("h2o");
}

#[test]
fn water_dimer_solves_to_the_golden() {
    solve_matches_the_golden("h2o_dimer");
}

#[test]
fn butane_solves_to_the_golden() {
    solve_matches_the_golden("butane");
}

fn the_residual_vanishes_at_the_golden(name: &str) {
    let integrals = canonical(&molecules::load(name).unwrap());
    let golden = goldens::load(name).unwrap();
    let stored = golden.amplitudes.unwrap();
    let t = Amplitudes::from_golden(golden.n_valence, golden.n_virtual, &stored.t1, &stored.t2);
    assert!(max_abs(&t.t1) > 1e-3, "{name}: the singles are not zero");
    let r = dense::residuals(&integrals, &t);
    let (r1, r2) = (max_abs(&r.t1), max_abs(&r.t2));
    println!("{name}: max |R1| {r1:.2e}, max |R2| {r2:.2e}, bar {RESIDUAL_BAR:.0e}");
    assert!(r1 < RESIDUAL_BAR && r2 < RESIDUAL_BAR, "{name}");
}

#[test]
fn water_residual_vanishes_at_the_golden_amplitudes() {
    the_residual_vanishes_at_the_golden("h2o");
}

#[test]
fn water_dimer_residual_vanishes_at_the_golden_amplitudes() {
    the_residual_vanishes_at_the_golden("h2o_dimer");
}

#[test]
fn every_term_is_covariant() {
    type Term = fn(&Integrals, &Amplitudes) -> Vec<f64>;
    let terms: [(&str, Term); 3] = [
        ("fock", dense::fock_term),
        ("ladder", dense::ladder_term),
        ("ring", dense::ring_term),
    ];
    let integrals = canonical(&molecules::load("h2o_dimer").unwrap());
    let (o, v) = (integrals.o, integrals.v);
    let mut rng = rng(5733);
    let t = amplitudes(&mut rng, o, v);
    let (u_occ, u_vir) = (orthogonal(&mut rng, o), orthogonal(&mut rng, v));
    let rotated = integrals.rotated(&u_occ, &u_vir);
    let t_rotated = t.rotated(&u_occ, &u_vir);
    let report = |what: &str, error: f64| {
        println!("{what}: {error:.2e} relative, bar {COVARIANCE_BAR:.0e}");
        assert!(error < COVARIANCE_BAR, "{what}: {error:e}");
    };

    let (e, e_rotated) = (
        dense::energy(&integrals, &t),
        dense::energy(&rotated, &t_rotated),
    );
    report("energy", ((e - e_rotated) / e).abs());

    // The dressing commutes with the rotation.
    let d = dense::dress(&integrals, &t.t1);
    let d_rotated = dense::dress(&rotated, &t_rotated.t1);
    let want = d.rotated(&u_occ, &u_vir);
    report("dressed B", relative(&d_rotated.b, &want.b));
    report("dressed F", relative(&d_rotated.fock, &want.fock));

    let blank = |t1: Vec<f64>, t2: Vec<f64>| Amplitudes { o, v, t1, t2 };
    for (name, term) in terms {
        let r = blank(vec![0.0; o * v], term(&d, &t)).rotated(&u_occ, &u_vir);
        report(name, relative(&term(&d_rotated, &t_rotated), &r.t2));
    }
    let half = matmul(
        &u_vir,
        (v, v),
        true,
        &dense::singles_residual(&d, &t),
        (v, o),
        false,
    );
    let want = matmul(&half, (v, o), false, &u_occ, (o, o), false);
    report(
        "r1",
        relative(&dense::singles_residual(&d_rotated, &t_rotated), &want),
    );
}

#[test]
fn an_undressed_set_is_its_own_dressing_at_zero_singles() {
    let integrals = canonical(&molecules::load("h2o").unwrap());
    let d = dense::dress(&integrals, &vec![0.0; integrals.o * integrals.v]);
    assert_eq!(d.b, integrals.b);
    assert_eq!(d.fock, integrals.fock);
}
