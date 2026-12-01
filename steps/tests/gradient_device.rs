//! `calculation = "gradient"` on a card (tier 4): the whole DF-RHF
//! gradient, term by term, against PySCF's `df.grad.rhf` over the same
//! documents and geometry, the `df_rhf` cases of `tests/data/gradient.json`
//! (copied from `experimental/rhf_gradient/tests/data/gradient.json`, the
//! C++ tree's reference `cpp-final:test/gtest/data/gradient/gradient.json`,
//! its provenance inside, written by `tools/emit/gradient_reference.py`):
//! H₂O, NH₄⁺ and a distorted H₂O in cc-pVDZ / cc-pVDZ-JKFIT, H₂O in
//! cc-pVDZ / cc-pVDZ-acCD and in cc-pVTZ / cc-pVTZ-JKFIT. Each runs the
//! calculation's plan, `[gradient] terms = true`, the SCF converged to
//! 1e-12 Eh and a commutator of 1e-10, no Schwarz screen
//! (`schwarz_threshold = 0`), `[eri]` otherwise at its defaults.
//!
//! **The bars, one run, the C++ `df_rhf` test's.** Every component of
//! each of the six terms and of the total within 1e-8 hartree/bohr of
//! PySCF's, set by the SCF's tolerance: a term is not stationary in the
//! orbitals, so it moves at first order in their residual, a commutator of
//! 1e-10 through derivative integrals of a few hartree/bohr, and the two
//! integral codes agree to about 1e-12. The total's sum over the atoms,
//! per axis, within 1e-9: zero by translational invariance in exact
//! arithmetic, the terms' residual errors cancelling but for the
//! three-center term's, whose aux centre is derived on its own
//! (`docs/gradient.md`, "Which centre is derived"). Water's fused pass,
//! `terms = false`, is held to the same total at the same bar, once.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_steps::{Calculation, GradientStep, GradientTable, ScfStep, run};
use serde_json::Value;

use common::max_abs_difference;

/// The bar on each component of a term and of the total, hartree/bohr.
const TERM_BAR: f64 = 1e-8;
/// The bar on the total's sum over the atoms, per axis, hartree/bohr.
const SUM_BAR: f64 = 1e-9;

/// The case `name` of `tests/data/gradient.json`'s `df_rhf`, a singlet.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("gradient.json")).unwrap())
            .unwrap();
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

/// The gradient calculation of `case`, its terms apart when `terms`, run.
fn gradient(case: &Value, terms: bool) -> Found {
    let mut config = common::reference_config(case, "gradient_");
    config.calculation = Some(Calculation::Gradient);
    let mut table = GradientTable::default();
    table.terms = terms;
    config.gradient = Some(table);
    config.eri.as_mut().unwrap().schwarz_threshold = 0.0;
    let scf = config.scf.as_mut().unwrap();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = 1e-10;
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

/// `case`'s six terms and total against PySCF's within [`TERM_BAR`], and
/// the total's sum over the atoms within [`SUM_BAR`]; with `fused`, the
/// fused pass's total at the same bar too.
fn check(name: &str, fused: bool) {
    let case = case(name);
    let Found { total, terms, de } = gradient(&case, true);
    let n_atom = case["atoms"].as_array().unwrap().len();
    assert_eq!(total.len(), 3 * n_atom, "n_atom × 3");
    assert!(total.iter().all(|g| g.is_finite()), "{total:?}");
    assert_eq!(terms.len(), 6, "six terms: {:?}", terms.iter().map(|t| t.0));
    let mut report = format!("{name}: E - E_pyscf = {de:.1e}");
    let mut worst_all = 0.0_f64;
    let mut held = Vec::from([("total", total.clone(), rows(&case["total"]))]);
    for (key, got) in terms {
        held.push((key, got, rows(&case["terms"][key])));
    }
    if fused {
        held.push((
            "total (fused)",
            gradient(&case, false).total,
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
    assert!(worst_all <= TERM_BAR, "{report}");
    assert!(drift <= SUM_BAR, "{report}");
}

/// Water in cc-pVDZ / cc-pVDZ-JKFIT, split and fused.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_matches_pyscf() {
    check("h2o_ccpvdz", true);
}

/// The ammonium cation in cc-pVDZ / cc-pVDZ-JKFIT: a charge, five atoms.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonium_in_cc_pvdz_matches_pyscf() {
    check("nh4_ccpvdz", false);
}

/// A distorted water in cc-pVDZ / cc-pVDZ-JKFIT: no symmetry to hide a
/// sign.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn distorted_water_in_cc_pvdz_matches_pyscf() {
    check("h2o_distorted_ccpvdz", false);
}

/// Water in cc-pVDZ over the generated cc-pVDZ-acCD aux set.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_over_cc_pvdz_accd_matches_pyscf() {
    check("h2o_ccpvdz_accd", false);
}

/// Water in cc-pVTZ / cc-pVTZ-JKFIT: f orbital shells.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvtz_matches_pyscf() {
    check("h2o_ccpvtz", false);
}
