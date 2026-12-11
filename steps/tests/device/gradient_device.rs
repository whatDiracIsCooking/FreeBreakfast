//! `[scf]` with `[gradient]` on a card (tier 4): the whole DF-RHF
//! gradient against PySCF's `df.grad.rhf` total over the same documents
//! and geometry, the `df_rhf` cases of fb-integrals-host's
//! `tests/data/gradient.json` (written by `tools/emit/gradient_reference.py`,
//! its provenance inside; the `df_rhf` section of the C++ tree's
//! `cpp-final:test/gtest/data/gradient/gradient.json`):
//! H₂O, NH₄⁺ and a distorted H₂O in cc-pVDZ / cc-pVDZ-JKFIT, H₂O in
//! cc-pVDZ / cc-pVDZ-acCD-6-6 and in cc-pVTZ / cc-pVTZ-JKFIT, and a skew
//! ZnH₂ in cc-pVTZ / cc-pVTZ-acCD-6-6, g shells on the zinc and l = 7 and
//! 8 in its fitting set, a slow case (`docs/testing.md`, "Slow cases";
//! `water_in_cc_pvdz_matches_pyscf` is its representative). Each runs the
//! calculation's plan, `[gradient] terms = true`, the SCF converged to
//! 1e-12 Eh and a commutator of 1e-10, no Schwarz screen
//! (`schwarz_threshold = 0`), `[eri]` otherwise at its defaults: loaded
//! from the case's run directory under `tests/data/runs`, written at those
//! tolerances (`common::loaded`), but for water in cc-pVDZ, the family's
//! representative, which runs the whole chain. The total is the
//! `gradient` step's own sum (`steps/src/steps/gradient/sum.rs`, whose
//! move to its crate is #3668): its terms are held to PySCF's in the
//! crates that compute them, the one-electron ones by fb-integrals-host's
//! `tests/gradient.rs` and Coulomb and exchange by fb-integrals'
//! `tests/gradient_device.rs`, at the committed orbitals of these runs.
//! Here `[gradient] terms` is held as the wrapper's: six terms, by name,
//! summing to the total.
//!
//! **The bars, one run, the C++ `df_rhf` test's.** Every component of the
//! total within 1e-8 hartree/bohr of PySCF's, set by the SCF's tolerance:
//! the analytic gradient is not stationary in the orbitals, so it moves at
//! first order in their residual, a commutator of 1e-10 through derivative
//! integrals of a few hartree/bohr, and the two integral codes agree to
//! about 1e-12. The total's sum over the atoms, per axis, within
//! 1e-9: zero by translational invariance in exact arithmetic, the terms'
//! residual errors cancelling but for the three-center term's, whose aux
//! centre is derived on its own (`docs/gradient.md`, "Which centre is
//! derived"). Water's fused pass, `terms = false`, is held to the same
//! total at the same bar, once. The terms' sum against the total within
//! 1e-14 of the largest term: the step adds them in one order, a few
//! roundings.
//!
//! **The defaults.** Two cases hold the gradient where `[eri]` and `[scf]`
//! keep their defaults, on a stretched water dimer whose default screen
//! drops shell pairs: at the default `schwarz_threshold` against 0, the SCF
//! tight in both, and at the default `[scf]` tolerances against the tight
//! ones, the screen at its default in both. Each bar is first order in
//! what moves, from the runs' own quantities (the screen's an estimate,
//! not a proven bound, as its case says): each SCF's
//! final commutator, the CPHF's U of the tight run, a Hessian
//! (`AtDefaults::u`), the dropped columns' bound the build measures, the
//! energy's and the Fock matrix's sensitivity to those columns formed from
//! the unscreened run's B and D (`column_sensitivities`), C's norms and
//! the molecule's extent, all of `tests/common/dimer.rs`. Both measured differences are in
//! `docs/gradient.md`, "The screen".
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_steps::{Config, EriStep, GradientStep, GradientTable, ScfStep, ScfTable, run};
use serde_json::Value;

use common::dimer::{
    REDUCED_EXPONENT, TIGHT_COMMUTATOR, at_defaults, column_sensitivities, convergence_error,
    largest_distance,
};
use common::{fast_tests, max_abs_difference};

/// The bar on each component of the total, hartree/bohr.
const TERM_BAR: f64 = 1e-8;
/// The bar on the terms' sum against the total, relative to the largest
/// term.
const SUM_OF_TERMS_BAR: f64 = 1e-14;
/// The bar on the total's sum over the atoms, per axis, hartree/bohr.
const SUM_BAR: f64 = 1e-9;

/// The case `name` of fb-integrals-host's `tests/data/gradient.json`'s
/// `df_rhf`, a singlet.
fn case(name: &str) -> Value {
    let path = common::data("../../../integrals/host/tests/data/gradient.json");
    let json: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut case = json["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone();
    // The closed shell the reference does not write.
    case["multiplicity"] = 1.into();
    case
}

/// An `n_atom × 3` reference, its rows in turn.
fn rows(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// What a gradient calculation left: the total, the terms by name, and the
/// SCF's energy less PySCF's.
struct Found {
    total: Vec<f64>,
    terms: Vec<(&'static str, Vec<f64>)>,
    de: f64,
}

/// The gradient calculation's config of `case`: its SCF loaded from the
/// case's run directory ([`common::loaded`]), or with `full` the whole
/// chain, the SCF converged to 1e-12 Eh and a commutator of 1e-10, as the
/// run directory's was.
fn config(case: &Value, full: bool) -> Config {
    if !full {
        return common::loaded(case["name"].as_str().unwrap(), "[gradient]\n");
    }
    // FULL CHAIN: the family's representative, the gradient on the chain
    // from the SAD guess.
    let mut config = common::reference_config(case, "gradient_");
    config.set_table("gradient", "").unwrap();
    *config.options_mut::<fb_steps::GradientStep>() = GradientTable::default();
    config.options_mut::<EriStep>().schwarz_threshold = 0.0;
    let scf = config.options_mut::<ScfStep>();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = 1e-10;
    config
}

/// The gradient calculation of `case`, its terms apart when `terms`, run:
/// the whole chain with `full`, else its SCF loaded.
fn gradient(case: &Value, terms: bool, full: bool) -> Found {
    let mut config = config(case, full);
    config.options_mut::<fb_steps::GradientStep>().terms = terms;
    let run = run(config, Backing::Real).expect("the gradient calculation runs");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let de = scf.energy() - case["energy"].as_f64().unwrap();
    let out = run.plan.output(GradientStep);
    let found = out.terms().map(|(name, t)| (name, t.to_vec())).collect();
    Found {
        total: out.total().to_vec(),
        terms: found,
        de,
    }
}

/// `case`'s total against PySCF's within [`TERM_BAR`], its six terms
/// summing to it within [`SUM_OF_TERMS_BAR`], and its sum over the atoms
/// within [`SUM_BAR`]; with `fused`, the fused pass's total at the same
/// bar too; each run the whole chain with `full`, else its SCF loaded.
fn check(name: &str, fused: bool, full: bool) {
    let case = case(name);
    let Found { total, terms, de } = gradient(&case, true, full);
    let n_atom = case["atoms"].as_array().unwrap().len();
    assert_eq!(total.len(), 3 * n_atom, "n_atom × 3");
    assert!(total.iter().all(|g| g.is_finite()), "{total:?}");
    let names: Vec<_> = terms.iter().map(|t| t.0).collect();
    assert_eq!(
        names,
        [
            "kinetic",
            "potential",
            "overlap",
            "coulomb",
            "exchange",
            "nuclear_repulsion"
        ],
        "six terms, by name"
    );
    let largest = terms
        .iter()
        .flat_map(|t| t.1.iter())
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    let summed: Vec<f64> = (0..total.len())
        .map(|i| terms.iter().map(|t| t.1[i]).sum())
        .collect();
    let apart = max_abs_difference(&summed, &total);
    let mut report = format!("{name}: E - E_pyscf = {de:.1e}, terms' sum {apart:.1e}");
    let mut worst_all = 0.0_f64;
    let mut held = Vec::from([("total", total.clone(), rows(&case["total"]))]);
    if fused {
        held.push((
            "total (fused)",
            gradient(&case, false, full).total,
            rows(&case["total"]),
        ));
    }
    for (key, got, want) in &held {
        assert_eq!(got.len(), want.len(), "{key}: n_atom × 3");
        let worst = max_abs_difference(got, want);
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    let drift = (0..3)
        .map(|k| (0..n_atom).map(|a| total[3 * a + k]).sum::<f64>().abs())
        .fold(0.0, f64::max);
    report += &format!("; sum over atoms {drift:.1e}");
    println!("{report}");
    assert!(apart <= SUM_OF_TERMS_BAR * largest, "{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
    assert!(drift <= SUM_BAR, "{report}");
}

/// Water in cc-pVDZ / cc-pVDZ-JKFIT, split and fused: the family's
/// representative, the whole chain.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o_ccpvdz", true, true);
}

/// The ammonium cation in cc-pVDZ / cc-pVDZ-JKFIT: a charge, five atoms.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonium_in_cc_pvdz_matches_pyscf() {
    check("nh4_ccpvdz", false, false);
}

/// A distorted water in cc-pVDZ / cc-pVDZ-JKFIT: no symmetry to hide a
/// sign.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn distorted_water_in_cc_pvdz_matches_pyscf() {
    check("h2o_distorted_ccpvdz", false, false);
}

/// Water in cc-pVDZ over the generated cc-pVDZ-acCD-6-6 aux set, general
/// contractions, oxygen's through g.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_over_cc_pvdz_accd_matches_pyscf() {
    check("h2o_ccpvdz_accd", false, false);
}

/// Water in cc-pVTZ / cc-pVTZ-JKFIT: f orbital shells.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvtz_matches_pyscf() {
    check("h2o_ccpvtz", false, false);
}

/// A skew ZnH₂ in cc-pVTZ / cc-pVTZ-acCD-6-6: g orbital shells on the zinc,
/// the first through the derivative integrals, and its fitting set's l = 7
/// and 8. Slow: the whole gradient over the larger sets.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn zinc_hydride_in_cc_pvtz_matches_pyscf() {
    if fast_tests() {
        return;
    }
    check("znh2_ccpvtz_accd", false, false);
}

/// The default screen against none, each SCF at the tight commutator, the
/// unscreened run a Hessian for its U and the screened one too, the run
/// [`the_default_scf_tolerances_keep_the_gradient`] compares, shared.
///
/// **The bar,** per component: the two runs' convergence errors, each
/// `convergence_error` at its own final commutator, and the screen's own.
/// The dropped columns of B are zero, their 2-norms summing to at most the
/// build's measured `dropped_bound` `β` (the fit a projection, each pair's
/// bound at least its every `sqrt((mn|mn))`). The gradient moves by their
/// explicit derivative, `‖∂B/∂x‖ <= 2 μR ‖B‖` from the Gaussian product
/// `exp(-μR²)`, μ at most [`REDUCED_EXPONENT`] and R at most the dimer's
/// largest interatomic distance, through the energy's sensitivity to a
/// column `S_E`; and by the orbitals' response to the dropped columns, the
/// Fock matrix moved by up to `S_F` times a column's norm in the AO basis,
/// its MO block `C_vᵀ δF C_o` by at most `‖C_o‖₂ ‖C_v‖₂` times that, the
/// orbital gradient `4` times it, and so, as [`convergence_error`] has it,
/// the gradient by `‖U^x‖_F` times that; `S_E` and `S_F` the largest over
/// the zeroed columns ([`column_sensitivities`]). Together,
/// `β (2 μ R S_E + 4 u ‖C_o‖₂ ‖C_v‖₂ S_F)`.
///
/// **An estimate, not a proven bound.** It leaves out a first-order term:
/// the screen also changes the energy's sensitivity to the kept columns,
/// and that change meets their derivative,
/// `T_x = Σ_Q tr(ω_Q · C_oᵀ Bˣ_Q C_o)`, with `ω_Q` built from the dropped
/// columns, D and C_o. It needs the occupied-occupied block of the fitted
/// Bˣ, which no step reads back. And `2 μ R ‖B‖` for the dropped columns'
/// derivative leaves out the Gaussian's own shift, `2a (x − P_x)`, so it
/// dominates only at large `μ R²`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_screen_keeps_the_gradient() {
    let none = at_defaults(Some(0.0), true, true);
    // A Hessian run, as `the_default_scf_tolerances_keep_the_gradient`'s
    // tight one is, so the binary runs it once (`at_defaults`).
    let screened = at_defaults(None, true, true);
    assert_eq!(none.dropped, 0, "threshold 0 drops nothing");
    assert!(screened.dropped >= 1, "the default screen drops a pair");
    assert_eq!(none.dropped_bound, 0.0, "nothing dropped, nothing bound");
    let u = none.u;
    let (s_e, s_f) = column_sensitivities(none, screened);
    let explicit = 2.0 * REDUCED_EXPONENT * largest_distance() * s_e;
    let response = 4.0 * u * none.c_norms * s_f;
    let bar = screened.dropped_bound * (explicit + response)
        + convergence_error(none.residual, u)
        + convergence_error(screened.residual, u);
    let miss = max_abs_difference(&screened.total, &none.total);
    println!(
        "water dimer: the default screen drops {} shell pairs, their columns' bound \
         {:.1e}; sensitivities {s_e:.1e} (energy) and {s_f:.1e} (Fock) Eh; \
         ‖C_o‖‖C_v‖ {:.1e}; commutators {:.1e} and {:.1e}; max ‖U^x‖ {u:.2e}; \
         |ΔE| = {:.1e}; max |Δg| = {miss:.1e} hartree/bohr, bar {bar:.1e}",
        screened.dropped,
        screened.dropped_bound,
        none.c_norms,
        none.residual,
        screened.residual,
        (screened.energy - none.energy).abs()
    );
    assert!(miss <= bar, "max |Δg| = {miss:e} over {bar:e}");
}

/// The default `[scf]` tolerances against the tight ones, the screen at its
/// default in both, the tight run a Hessian for its U.
///
/// **The bar,** per component: the two runs' convergence errors, each
/// `convergence_error` at its own final commutator (at most 1e-7 and
/// 1e-10) through the tight run's U; the energy tolerance, 1e-10 between
/// builds, binds the orbitals less than the commutator does.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_scf_tolerances_keep_the_gradient() {
    let tight = at_defaults(None, true, true);
    let default = at_defaults(None, false, false);
    let u = tight.u;
    assert!(default.residual <= ScfTable::default().commutator_tolerance);
    assert!(tight.residual <= TIGHT_COMMUTATOR);
    let bar = convergence_error(default.residual, u) + convergence_error(tight.residual, u);
    let miss = max_abs_difference(&default.total, &tight.total);
    println!(
        "water dimer: default [scf] against tight; commutators {:.1e} and {:.1e}; \
         max ‖U^x‖ {u:.2e}; |ΔE| = {:.1e}; max |Δg| = {miss:.1e} hartree/bohr, bar {bar:.1e}",
        default.residual,
        tight.residual,
        (default.energy - tight.energy).abs()
    );
    assert!(miss <= bar, "max |Δg| = {miss:e} over {bar:e}");
}
