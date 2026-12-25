//! `[ccsd]` with `[hessian]` on a card (tier 4, `docs/ccsd_hessian.md`,
//! "The bars"): the closed-shell DF-CCSD Hessian and its dipole derivative
//! through the calculation's own plan, `hessian` after the three parts,
//! against the generated Richardson references of `data/ccsd_hessian.json`
//! (`data/ccsd_hessian_reference.py`, central differences of the dense
//! script's analytic gradient over PySCF's integrals, the same fit and the
//! tree's own basis documents).
//!
//! The waters are the dense script's skew water
//! (`experimental/ccsd/water_skew.xyz`), in STO-3G every electron, the
//! family's representative, and in cc-pVDZ every electron and oxygen's 1s
//! frozen, slow (`docs/testing.md`, "Slow cases"), each over cc-pVDZ-JKFIT
//! and run from the geometry; the ammonium cation's SCF is loaded from
//! its run directory (`common::loaded`). Each is unscreened, the SCF to
//! 1e-12 Eh and a commutator of 1e-10, the CCSD, Λ and the Z-vector to
//! 1e-10, the CPHF at the chain's request of 1e-10 and the first-order
//! amplitudes at their default 1e-9.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The Hessian against the Richardson reference, 1e-7 hartree/bohr² an
//!   element**: the reference's own error, the dense gradient's 1e-10 over
//!   h = 1e-3 bohr; the form is first order in the solves' residuals, the
//!   CPHF at 1e-10 3e-13, Λ and t^x at their tolerances under 2e-8
//!   (`docs/ccsd_hessian.md`, "The bars"), under it.
//! - **The sum's asymmetry, 1e-10 of max |H|**: each part is symmetric by
//!   construction at any residual of the solves, so what is left is
//!   rounding.
//! - **The sum over the atoms per axis, 1e-8**: translational invariance,
//!   the solves' tolerances over the atoms.
//! - **The frequencies within 1e-2 cm⁻¹ of the reference's**, the
//!   Hessian's 1e-7 through the mass-weighting (`docs/hessian.md`, "The
//!   bars").
//! - **The dipole derivative against the Richardson difference of the
//!   dense relaxed dipole, 1e-6 e an element**: the reference's own
//!   error, the dipole's 1e-10 over h = 1e-3 bohr with the difference's
//!   residual truncation (`docs/mp2_hessian.md`'s row, by the same
//!   analysis, `docs/ccsd_hessian.md`, "The bars").
//! - **Against the dense analytic one, 1e-8 e**: the solves' tolerances
//!   through dipole integrals of a few bohr, the dense derivative's
//!   coefficients (`docs/ccsd_hessian.md`, "What the equations were
//!   checked against") at the CPHF's and the Z-vector's 1e-10 and the
//!   first-order amplitudes' and Λ's tolerances.
//! - **Its sum over the atoms per axis less the charge times the
//!   identity, 1e-8 e**: translational invariance at the solves'
//!   tolerances.
//! - **The IR intensities within 0.1 km/mol of the reference's**:
//!   `docs/hessian.md`'s intensities' row at the dipole derivative's 1e-6.
//! - **Two logical GPUs of one card against the plain run, 1e-7 of an
//!   element**: each placement's solves stop on their own, first order in
//!   the Hessian, under the references' bar. No bitwise check.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;

use fb_core::primitives::max_abs;
use fb_core_gpu::flow::Plan;
use fb_steps::{
    Ccsd, CcsdHessianAmplitudesStep, Config, Gradient, Hessian, HessianResponseStep, MainBus,
};
use serde_json::Value;

/// The bar on an element against the Richardson reference,
/// hartree/bohr².
const REFERENCE_BAR: f64 = 1e-7;
/// The bar on the sum's asymmetry, of max |H|.
const ASYMMETRY_BAR: f64 = 1e-10;
/// The bar on the sum over the atoms, an axis.
const SUM_BAR: f64 = 1e-8;
/// The bar on a frequency, cm⁻¹.
const FREQUENCY_BAR: f64 = 1e-2;
/// The bar on the dipole derivative against the Richardson reference, e.
const DIPOLE_BAR: f64 = 1e-6;
/// The bar on the dipole derivative against the dense analytic one, e.
const DIPOLE_DENSE_BAR: f64 = 1e-8;
/// The bar on the dipole derivative's sum over the atoms, e.
const DIPOLE_SUM_BAR: f64 = 1e-8;
/// The bar on an intensity, km/mol.
const INTENSITY_BAR: f64 = 0.1;
/// The bar on two logical GPUs against the plain run, hartree/bohr².
const PLACEMENT_BAR: f64 = 1e-7;

/// The solves' tolerances, `[ccsd]` through `[ccsd_response]`.
const TABLES: &str = "energy_tolerance = 1e-12\namplitude_tolerance = 1e-10\n\
                      [ccsd_lambda]\ntolerance = 1e-10\n[ccsd_response]\ntolerance = 1e-10\n";

/// The reference case `name` of `ccsd_hessian.json`.
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data("ccsd_hessian.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// `value`'s numbers, rows flattened.
fn floats(value: &Value) -> Vec<f64> {
    (value.as_array().unwrap().iter())
        .flat_map(|v| match v.as_array() {
            Some(row) => row.iter().map(|x| x.as_f64().unwrap()).collect(),
            None => Vec::from([v.as_f64().unwrap()]),
        })
        .collect()
}

/// The skew water in the carried set `basis` at `frozen` orbitals frozen,
/// run from its geometry.
// FULL CHAIN: the references' skew water is another geometry than the h2o_ccpvdz run directories', and its CCSD takes a second on the card.
fn water(basis: &str, frozen: usize) -> Config {
    let xyz = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../experimental/ccsd/water_skew.xyz");
    let text = format!(
        "[molecule]\nxyz = \"{}\"\n[basis]\nname = \"{basis}\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\nschwarz_threshold = 0.0\n[scf]\n\
         energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n\
         [ccsd]\nfrozen_core = {frozen}\n{TABLES}[hessian]\n",
        xyz.display()
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.resources.nan_fill = true;
    config
}

/// `config` planned and run, timed, its solves' record printed.
fn ran(config: Config) -> Plan<MainBus> {
    let start = std::time::Instant::now();
    let plan = common::planned_and_run(config);
    {
        let gradient = plan.output(Gradient::<Ccsd>(PhantomData));
        let (iterations, update) = plan.output(CcsdHessianAmplitudesStep).convergence();
        println!(
            "the chain in {:.1?}: CPHF residual {:.1e}, Λ's last update {:.1e}, the Z-vector's \
         residual {:.1e}, t^x's most iterations {iterations} and worst update {update:.1e}",
            start.elapsed(),
            max_abs(plan.output(HessianResponseStep).residuals()),
            gradient.lambda_update().expect("CCSD's field"),
            gradient.response_residual().expect("CCSD's field"),
        );
    }
    plan
}

/// The plan's Hessian against the reference case `name`: every element
/// within [`REFERENCE_BAR`], the asymmetry within [`ASYMMETRY_BAR`] of
/// max |H|, the sum rule within [`SUM_BAR`] and the frequencies within
/// [`FREQUENCY_BAR`]; the dipole derivative within [`DIPOLE_BAR`] of the
/// Richardson one and [`DIPOLE_DENSE_BAR`] of the dense analytic one, its
/// sum over the atoms less the charge within [`DIPOLE_SUM_BAR`], and the
/// intensities within [`INTENSITY_BAR`].
fn check(name: &str, plan: &Plan<MainBus>) {
    let case = case(name);
    let h = plan.output(Hessian::<Ccsd>(PhantomData));
    let reference = floats(&case["hessian"]);
    assert_eq!(h.total().len(), reference.len(), "{name}: 3 n_atom square");
    assert!(h.total().iter().all(|x| x.is_finite()), "{name}: finite");
    let off = common::max_abs_difference(h.total(), &reference);
    let largest = max_abs(&reference);
    let want = floats(&case["frequencies"]);
    let frequencies = h.frequencies();
    let worst = common::max_abs_difference(frequencies, &want);
    println!(
        "{name}: max |H| {largest:.3e}, {off:.2e} off the Richardson reference; asymmetry \
         {:.2e} ({:.2e} of max |H|), sum rule {:.2e}; frequencies {frequencies:?}, {worst:.2e} \
         cm⁻¹ off the reference's {want:?}",
        h.asymmetry(),
        h.asymmetry() / largest,
        h.sum_rule(),
    );
    assert!(off <= REFERENCE_BAR, "{name}: {off:e} off the reference");
    assert!(
        h.asymmetry() <= ASYMMETRY_BAR * largest,
        "{name}: asymmetry {:e}",
        h.asymmetry()
    );
    assert!(
        h.sum_rule() <= SUM_BAR,
        "{name}: sum rule {:e}",
        h.sum_rule()
    );
    assert_eq!(frequencies.len(), want.len(), "{name}: the internal modes");
    assert!(worst <= FREQUENCY_BAR, "{name}: frequencies {worst:e} off");

    let mu = h.dipole_derivative();
    assert!(mu.iter().all(|x| x.is_finite()), "{name}: dipole finite");
    let richardson = floats(&case["dipole_derivative"]);
    let dense = floats(&case["dipole_derivative_analytic"]);
    assert_eq!(mu.len(), richardson.len(), "{name}: 3 n_atom × 3");
    let (off_fd, off_dense) = (
        common::max_abs_difference(mu, &richardson),
        common::max_abs_difference(mu, &dense),
    );
    let charge = case["charge"].as_f64().unwrap();
    let sum = (0..9)
        .map(|kc| {
            let (k, c) = (kc / 3, kc % 3);
            let s: f64 = mu
                .as_chunks::<9>()
                .0
                .iter()
                .map(|atom| atom[3 * k + c])
                .sum();
            (s - if k == c { charge } else { 0.0 }).abs()
        })
        .fold(0.0_f64, f64::max);
    let intensities = h.intensities();
    let want = floats(&case["intensities"]);
    assert_eq!(intensities.len(), want.len(), "{name}: an intensity a mode");
    let intensity_off = common::max_abs_difference(intensities, &want);
    println!(
        "{name}: dipole derivative {off_fd:.2e} e off the Richardson reference, {off_dense:.2e} \
         off the dense one (its largest {:.3e}); sum over atoms less the charge {sum:.2e}; \
         intensities {intensities:?}, {intensity_off:.2e} km/mol off the reference's",
        max_abs(&dense)
    );
    assert!(
        off_fd <= DIPOLE_BAR,
        "{name}: dipole {off_fd:e} off the reference"
    );
    assert!(
        off_dense <= DIPOLE_DENSE_BAR,
        "{name}: dipole {off_dense:e} off the dense one"
    );
    assert!(sum <= DIPOLE_SUM_BAR, "{name}: dipole sum rule {sum:e}");
    assert!(
        intensity_off <= INTENSITY_BAR,
        "{name}: intensities {intensity_off:e} off"
    );
}

/// The skew water in STO-3G, every electron correlated: the family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_hessian_matches_the_richardson_references() {
    let _card = common::hold_the_card();
    check("h2o_sto3g", &ran(water("sto-3g", 0)));
}

/// The skew water in cc-pVDZ, every electron correlated.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// [`ccsd_hessian_matches_the_richardson_references`] is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_hessian_in_cc_pvdz_matches_the_richardson_references() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    check("h2o_ccpvdz", &ran(water("cc-pvdz", 0)));
}

/// The skew water, oxygen's 1s frozen, on one GPU and on two logical GPUs
/// of the card, the second within [`PLACEMENT_BAR`] of the first.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// [`ccsd_hessian_matches_the_richardson_references`] is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_hessian_with_its_core_frozen_and_on_two_gpus_matches_the_references() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let plain = ran(water("cc-pvdz", 1));
    check("h2o_ccpvdz_fc", &plain);
    let mut config = water("cc-pvdz", 1);
    config.resources.devices = vec![0, 0];
    let two = ran(config);
    let (plain, two) = (
        plain.output(Hessian::<Ccsd>(PhantomData)),
        two.output(Hessian::<Ccsd>(PhantomData)),
    );
    let off = common::max_abs_difference(two.total(), plain.total());
    println!("two logical GPUs: {off:.2e} off the plain run");
    assert!(off <= PLACEMENT_BAR, "two GPUs {off:e} off the plain run");
}

/// The ammonium cation, every electron correlated, its SCF loaded.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// [`ccsd_hessian_matches_the_richardson_references`] is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ccsd_hessian_of_the_ammonium_matches_the_richardson_reference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let config = common::loaded(
        "nh4_ccpvdz",
        &format!("[ccsd]\nfrozen_core = 0\n{TABLES}[hessian]\n"),
    );
    check("nh4_ccpvdz", &ran(config));
}
