//! The frozen energy at the reference (#5751): on h2o, h2o_dimer and
//! butane, at zero thresholds and at the defaults, with C and
//! `F_ao = S C ε Cᵀ S` of the pipeline's own SCF, `Frozen::reference`:
//!
//! - it equals `dlpno_mp2`'s `iterated + delta_e_pno` to [`ENERGY_BAR`],
//!   with every pair's PNO count the pipeline's, both residuals iterated
//!   to the pipeline's 1e-9: `E_iterated` is linear in the residual left, so butane's own energy at 1e-9 is 1.7e-10 from its
//!   converged one (`notes/frozen.md`, "The residual's tolerance");
//! - the residual reaches [`TOLERANCE`], what the finite differences of the
//!   gradient's tests run at;
//! - the two stages composed equal [`frozen_energy`] to the bit, which is
//!   also two evaluations agreeing to the bit.
//!
//! And any orthogonal mix of the valence orbitals gives the same LMOs, by
//! order and sign, and the same energy: the start is carried, not the
//! canonical orbitals'.

use fb_dlpno_mp2::energy::dlpno_mp2;
use fb_dlpno_mp2::linalg::{inverse_sqrt, matmul};
use fb_dlpno_mp2::molecules;
use fb_dlpno_mp2::residual::Solver;
use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::{
    Frozen, Integrals, OrbitalInputs, ao_fock, frozen_energy, orbital_stage, pair_stage,
};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// Hartree. Both sides run the one SCF; the pair stage's iterations are
/// the pipeline's own.
const ENERGY_BAR: f64 = 1e-10;
/// The residual's largest element, hartree.
const TOLERANCE: f64 = 1e-11;
/// `max |ΔC_loc|` between two mixes of the valence orbitals: the 1e-12 rad
/// the localization stops at, times the inverse of its sweeps' contraction
/// and the planes a column turns in, as `../mp2/tests/localize.rs`'s
/// `TIGHT_BAR`.
const LMO_BAR: f64 = 1e-10;

fn equals_the_pipeline(name: &str, thresholds: &Thresholds) {
    let molecule = molecules::load(name).unwrap();
    let frozen = Frozen::capture(&molecule, thresholds).unwrap();
    let scf = &frozen.reference;
    let integrals = Integrals::new(
        molecule.basis().unwrap(),
        molecule.aux_basis().unwrap(),
        frozen.origin,
    );
    let f_ao = ao_fock(scf);
    let orbitals = OrbitalInputs {
        c_core: &scf.c[..scf.nao * scf.n_frozen],
        c_val: scf.valence(),
        f_ao: &f_ao,
    };
    let stage = orbital_stage(&frozen, &integrals, &orbitals).unwrap();
    let pairs = pair_stage(&frozen, &stage.inputs, TOLERANCE).unwrap();
    let whole = frozen_energy(&frozen, &integrals, &orbitals, TOLERANCE).unwrap();
    let reference = dlpno_mp2(&molecule, thresholds).unwrap();
    let alike = pair_stage(&frozen, &stage.inputs, Solver::default().tolerance).unwrap();

    let expected = reference.iterated + reference.delta_e_pno;
    let error = (alike.energy() - expected).abs();
    eprintln!(
        "{name}: E {:.12}, |Δ| {error:.1e} at the pipeline's tolerance, {:.1e} at {TOLERANCE:e}; \
         residual {:.1e} in {} updates",
        pairs.energy(),
        (pairs.energy() - expected).abs(),
        pairs.solution.residual,
        pairs.solution.iterations
    );
    assert!(
        error < ENERGY_BAR,
        "{name}: |Δ| {error:e}, bar {ENERGY_BAR:e}"
    );
    assert!(pairs.solution.residual <= TOLERANCE);
    assert_eq!(
        pairs.energy().to_bits(),
        whole.to_bits(),
        "{name}: the composition"
    );
    assert_eq!(pairs.pairs.len(), reference.pairs.len());
    for (pair, reference) in pairs.pairs.iter().zip(&reference.pairs) {
        assert_eq!(pair.pno.pnos.len(), reference.pnos, "{:?}", reference.pair);
    }
}

#[test]
fn h2o_at_zero_thresholds() {
    equals_the_pipeline("h2o", &Thresholds::zero());
}

#[test]
fn h2o_at_the_defaults() {
    equals_the_pipeline("h2o", &Thresholds::default());
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    equals_the_pipeline("h2o_dimer", &Thresholds::zero());
}

#[test]
fn h2o_dimer_at_the_defaults() {
    equals_the_pipeline("h2o_dimer", &Thresholds::default());
}

#[test]
fn butane_at_zero_thresholds() {
    equals_the_pipeline("butane", &Thresholds::zero());
}

#[test]
fn butane_at_the_defaults() {
    equals_the_pipeline("butane", &Thresholds::default());
}

#[test]
fn a_valence_mix_changes_nothing() {
    let molecule = molecules::load("h2o_dimer").unwrap();
    let golden = molecule.golden().unwrap();
    let frozen = Frozen::capture(&molecule, &Thresholds::default()).unwrap();
    let integrals = Integrals::new(
        molecule.basis().unwrap(),
        molecule.aux_basis().unwrap(),
        frozen.origin,
    );
    let f_ao = ao_fock(&golden);
    let (nao, n) = (golden.nao, golden.n_valence());
    let mut rng = XorShiftRng::seed_from_u64(5751);
    let a: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
    let gram = matmul(&a, (n, n), true, &a, (n, n), false);
    let mix = matmul(
        &a,
        (n, n),
        false,
        &inverse_sqrt(&gram, n).unwrap(),
        (n, n),
        false,
    );
    let mixed = matmul(golden.valence(), (nao, n), false, &mix, (n, n), false);
    let run = |c_val: &[f64]| {
        let orbitals = OrbitalInputs {
            c_core: &golden.c[..nao * golden.n_frozen],
            c_val,
            f_ao: &f_ao,
        };
        let stage = orbital_stage(&frozen, &integrals, &orbitals).unwrap();
        let energy = pair_stage(&frozen, &stage.inputs, TOLERANCE)
            .unwrap()
            .energy();
        (stage.localized.coefficients, energy)
    };
    let (lmos, energy) = run(golden.valence());
    let (lmos_mixed, energy_mixed) = run(&mixed);
    let moved = lmos
        .iter()
        .zip(&lmos_mixed)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let error = (energy - energy_mixed).abs();
    eprintln!("a mix: max |ΔC_loc| {moved:.1e}, |ΔE| {error:.1e}");
    assert!(moved < LMO_BAR, "max |ΔC_loc| {moved:e}, bar {LMO_BAR:e}");
    assert!(error < ENERGY_BAR, "|ΔE| {error:e}, bar {ENERGY_BAR:e}");
}
