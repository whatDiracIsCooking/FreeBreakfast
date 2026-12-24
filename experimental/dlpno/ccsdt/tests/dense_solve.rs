//! The dense triples' feedback, solve and (T0) energy (#6242) against
//! PySCF's canonical DF-CCSDT and DF-CCSD(T).
//!
//! - **The residuals**, all three, at `h2o`'s golden amplitudes are at most
//!   [`RESIDUAL_BAR`], and each feedback term is over ten times that there
//!   (`fock`, which vanishes with the singles, is the smallest).
//! - **The solve** gives the golden energy to [`ENERGY_BAR`]: `h2o` in
//!   canonical orbitals and in Foster–Boys LMOs, whose Fock block is not
//!   diagonal, `h2o_dimer` in LMOs, and in canonical orbitals when asked. It
//!   stops at a residual norm of 1e-9 and 1e-8, and the golden at 1e-10 in
//!   the energy.
//! - **T3 held at zero** gives ccsd's own solve, to [`CCSD_BAR`].
//! - **The (T0) energy** at the converged CCSD amplitudes in canonical
//!   orbitals is the golden (T), to [`ENERGY_BAR`]; each triple's in LMOs does
//!   not depend on the virtual orbitals, to [`COVARIANCE_BAR`] relative.

// ccsd's own helpers: molecules' integrals, seeded rotations, norms.
#[path = "../../ccsd/tests/common/mod.rs"]
mod common;

use common::{canonical, diagonal, max_abs, orthogonal, relative, rng};
use fb_dlpno_ccsd::dense::{self as ccsd, Amplitudes, Integrals, dress};
use fb_dlpno_ccsdt::dense::{self, Method, Triples, random_amplitudes};
use fb_dlpno_ccsdt::goldens;
use fb_dlpno_mp2::localize::{self, charge_center, dipole_integrals, localize};
use fb_dlpno_mp2::molecules::{self, TestMolecule};

const RESIDUAL_BAR: f64 = 1e-7;
const ENERGY_BAR: f64 = 1e-8;
const CCSD_BAR: f64 = 1e-9;
const COVARIANCE_BAR: f64 = 1e-10;

/// `integrals`, in the canonical orbitals, in the LMOs and the same virtuals.
fn localized(molecule: &TestMolecule, integrals: &Integrals) -> Integrals {
    let golden = molecule.golden().unwrap();
    let origin = charge_center(&molecule.molecule);
    let lmos = localize(
        &dipole_integrals(&molecule.basis().unwrap(), origin),
        golden.nao,
        golden.valence(),
        golden.valence_energies(),
        origin,
        &localize::Options::default(),
    )
    .unwrap();
    integrals.rotated(&lmos.unitary, &diagonal(&vec![1.0; integrals.v]))
}

#[test]
fn every_residual_vanishes_at_the_golden_amplitudes() {
    let integrals = canonical(&molecules::load("h2o").unwrap());
    let stored = goldens::load("h2o").unwrap().amplitudes.unwrap();
    let (o, v) = (integrals.o, integrals.v);
    let t = Amplitudes::from_golden(o, v, &stored.t1, &stored.t2);
    let t3 = Triples::from_golden(o, v, &stored.t3);
    let d = dress(&integrals, &t.t1);
    for (term, x) in [
        ("singles", dense::feedback_singles(&d, &t3)),
        ("fock", dense::feedback_fock(&d, &t3)),
        ("particle", dense::feedback_particle(&d, &t3)),
        ("hole", dense::feedback_hole(&d, &t3)),
    ] {
        let size = max_abs(&x);
        println!("feedback, {term}: max {size:.2e}");
        assert!(size > 10.0 * RESIDUAL_BAR, "{term} is not seen: {size:e}");
    }
    let (r, r3) = dense::residuals(&integrals, &t, &t3);
    for (name, r) in [("R1", &r.t1), ("R2", &r.t2), ("R3", &r3.t3)] {
        let r = max_abs(r);
        println!("max |{name}| {r:.2e}, bar {RESIDUAL_BAR:.0e}");
        assert!(r < RESIDUAL_BAR, "{name}: {r:e}");
    }
}

fn solves_to_the_golden(name: &str, orbitals: &str, integrals: &Integrals, tolerance: f64) {
    let got = dense::solve(integrals, Method::Ccsdt, tolerance).unwrap();
    println!("{name}, {orbitals}: residual {:.1e}", got.residual);
    let want = goldens::load(name).unwrap().e_corr;
    let error = (got.energy - want).abs();
    println!(
        "{name}, {orbitals}: E {:.10}, |Δ| {error:.2e}, bar {ENERGY_BAR:.0e}; {} iterations",
        got.energy, got.iterations
    );
    assert!(error < ENERGY_BAR, "{name}, {orbitals}: {error:e}");
}

#[test]
fn water_solves_to_the_golden() {
    let molecule = molecules::load("h2o").unwrap();
    let integrals = canonical(&molecule);
    solves_to_the_golden("h2o", "canonical", &integrals, 1e-9);
    solves_to_the_golden("h2o", "LMOs", &localized(&molecule, &integrals), 1e-9);
}

#[test]
fn water_dimer_solves_to_the_golden() {
    let molecule = molecules::load("h2o_dimer").unwrap();
    let integrals = localized(&molecule, &canonical(&molecule));
    solves_to_the_golden("h2o_dimer", "LMOs", &integrals, 1e-8);
}

#[test]
#[ignore = "minutes; the LMO case above covers the dimer, h2o the canonical orbitals"]
fn water_dimer_solves_to_the_golden_in_canonical_orbitals() {
    let integrals = canonical(&molecules::load("h2o_dimer").unwrap());
    solves_to_the_golden("h2o_dimer", "canonical", &integrals, 1e-8);
}

#[test]
fn without_triples_the_solve_is_ccsds() {
    let integrals = canonical(&molecules::load("h2o").unwrap());
    let want = ccsd::solve(&integrals, 1e-10).unwrap().energy;
    let got = dense::solve(&integrals, Method::Ccsd, 1e-10).unwrap();
    let error = (got.energy - want).abs();
    println!("h2o, T3 = 0: |Δ| {error:.2e}, bar {CCSD_BAR:.0e}");
    assert!(error < CCSD_BAR && max_abs(&got.triples.t3) == 0.0);
}

#[test]
fn the_t0_energy_is_the_golden_in_canonical_orbitals() {
    for name in ["h2o", "h2o_dimer"] {
        let integrals = canonical(&molecules::load(name).unwrap());
        let t = ccsd::solve(&integrals, 1e-9).unwrap().amplitudes;
        let t0 = dense::t0_energy(&integrals, &t).unwrap();
        let energy: f64 = t0.energies.iter().sum();
        let error = (energy - goldens::load(name).unwrap().e_t).abs();
        println!("{name}: E(T) {energy:.10}, |Δ| {error:.2e}, bar {ENERGY_BAR:.0e}");
        assert!(error < ENERGY_BAR, "{name}: {error:e}");
    }
}

#[test]
fn a_triples_t0_energy_is_invariant_to_the_virtuals() {
    let molecule = molecules::load("h2o").unwrap();
    let integrals = localized(&molecule, &canonical(&molecule));
    let (o, v) = (integrals.o, integrals.v);
    let (t, _) = random_amplitudes(o, v, 0.05, 6242);
    let one = diagonal(&vec![1.0; o]);
    let u = orthogonal(&mut rng(6242), v);
    let want = dense::t0_energy(&integrals, &t).unwrap();
    let got = dense::t0_energy(&integrals.rotated(&one, &u), &t.rotated(&one, &u)).unwrap();
    let errors = [
        relative(&got.energies, &want.energies),
        relative(&got.amplitudes.t3, &want.amplitudes.rotated(&one, &u).t3),
    ];
    println!("(T0) energies and amplitudes: {errors:?} relative, bar {COVARIANCE_BAR:.0e}");
    assert!(errors.iter().all(|&e| e < COVARIANCE_BAR));
    let all_one = want.energies[goldens::triple_index(o, [1, 1, 1])];
    assert_eq!(all_one, 0.0, "i = j = k is not a triple");
}
