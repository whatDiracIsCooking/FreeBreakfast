//! `calculation = "hessian"` on a card (tier 4): the whole DF-RHF
//! Hessian, term by term, against PySCF's `df.hessian.rhf` (auxbasis
//! response 2) over the same documents, fitting set and geometry
//! (`data/hessian_reference.py`, its CPHF column by column to 1e-12): a
//! skew water and a skew formaldehyde (no symmetry to hide a sign) in
//! cc-pVDZ / cc-pVDZ-JKFIT, and the skew water in cc-pVTZ / cc-pVTZ-JKFIT,
//! f shells on the oxygen and g in the fitting set, a slow case
//! (`docs/testing.md`, "Slow cases"; `the_skew_water_in_cc_pvdz_matches_pyscf`
//! is its representative). Each runs the calculation's plan, `[hessian]
//! terms = true`, the SCF converged to 1e-12 Eh and a commutator of 1e-10,
//! no Schwarz screen, `[eri]` otherwise at its defaults, NaN-filled, under
//! the allocation record every test binary of the steps installs
//! (`tests/common`).
//!
//! **The bars, one run, by analysis** (`docs/hessian.md`, "The bars").
//!
//! - **The total and each of the five terms within 1e-7 hartree/bohr²** of
//!   PySCF's: the response part carries the two CPHF tolerances (1e-10
//!   here, 1e-12 there) through B, whose elements are a few hartree/bohr,
//!   over the orbital gap of about half a hartree; the explicit terms move
//!   at first order in the SCF's commutator of 1e-10 through second
//!   derivative integrals of a few to ten hartree/bohr², and the two codes'
//!   fits differ by their solves' rounding at the JKFIT metric's
//!   conditioning, about 1e-10 (`df_hessian_device.rs`). The water's fused
//!   pass, `terms = false`, is held to the same total at the same bar.
//! - **The terms' sum asymmetric by under 1e-10 of max |H|** before it is
//!   symmetrized: every explicit term is symmetric but for rounding and
//!   the response part is `R + Rᵀ`, so what is left is the explicit
//!   passes' rounding, about `√N ε` of the largest element over N added
//!   cells, far under the bar.
//! - **The translational sum rule within 1e-8** hartree/bohr²: zero in
//!   exact arithmetic, since every coordinate is solved; its residual is
//!   the CPHF tolerance, 1e-10, through the response part's sums over the
//!   atoms of B, a few hartree/bohr, over the gap.
//!
//! Beside them, what the run writes holds the frequencies of every
//! internal mode, `3 n_atom − 6`, whatever the gradient (here not
//! stationary).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_steps::{Calculation, GradientTable, HessianStep, HessianTable, ScfStep, run};
use serde_json::Value;

use common::{fast_tests, max_abs, max_abs_difference};

/// The bar on each element of a term and of the total, hartree/bohr².
const TERM_BAR: f64 = 1e-7;
/// The bar on the terms' sum's asymmetry, of its largest element.
const ASYMMETRY_BAR: f64 = 1e-10;
/// The bar on the translational sum rule, hartree/bohr².
const SUM_RULE_BAR: f64 = 1e-8;

/// The case `name` of `data/hessian.json`.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("hessian.json")).unwrap())
            .unwrap();
    json["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// The `.npy` the case's `key` names, its flat data row-major.
fn array(case: &Value, key: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&common::data(case[key].as_str().unwrap()))
        .unwrap()
        .data
}

/// What a Hessian calculation left.
struct Found {
    total: Vec<f64>,
    terms: Vec<(&'static str, Vec<f64>)>,
    asymmetry: f64,
    sum_rule: f64,
    frequencies: usize,
    de: f64,
}

/// The Hessian calculation of `case`, its terms apart when `terms`, run.
fn hessian(case: &Value, terms: bool) -> Found {
    let mut config = common::reference_config(case, "hessian_");
    config.calculation = Some(Calculation::Hessian);
    let mut table = HessianTable::default();
    table.terms = terms;
    config.hessian = Some(table);
    let mut gradient = GradientTable::default();
    gradient.terms = terms;
    config.gradient = Some(gradient);
    config.eri.as_mut().unwrap().schwarz_threshold = 0.0;
    let scf = config.scf.as_mut().unwrap();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = 1e-10;
    let run = run(config, Backing::Real).expect("the Hessian calculation runs");
    for line in run.report() {
        println!("{line}");
    }
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let de = scf.energy() - case["energy"].as_f64().unwrap();
    let out = run.plan.output(HessianStep);
    Found {
        total: out.total().to_vec(),
        terms: out.terms().map(|(name, t)| (name, t.to_vec())).collect(),
        asymmetry: out.asymmetry(),
        sum_rule: out.sum_rule(),
        frequencies: out.frequencies().len(),
        de,
    }
}

/// `name`'s total and five terms against PySCF's within [`TERM_BAR`], its
/// asymmetry within [`ASYMMETRY_BAR`] of the largest element, its sum rule
/// within [`SUM_RULE_BAR`], and its frequencies one per internal mode; with
/// `fused`, the fused run's total at the same bar too.
fn check(name: &str, fused: bool) {
    let case = case(name);
    let found = hessian(&case, true);
    let n_atom = case["atoms"].as_array().unwrap().len();
    let x = 3 * n_atom;
    assert_eq!(found.total.len(), x * x, "3 n_atom square");
    assert!(
        found.total.iter().all(|h| h.is_finite()),
        "{:?}",
        found.total
    );
    assert_eq!(found.terms.len(), 5, "five terms");
    let mut report = format!("{name}: E - E_pyscf = {:.1e}", found.de);
    let mut held = Vec::from([("total", found.total.clone(), array(&case, "total"))]);
    for (key, got) in &found.terms {
        held.push((key, got.clone(), array(&case, key)));
    }
    if fused {
        held.push((
            "total (fused)",
            hessian(&case, false).total,
            array(&case, "total"),
        ));
    }
    let mut worst_all = 0.0_f64;
    for (key, got, want) in &held {
        assert_eq!(got.len(), want.len(), "{key}: 3 n_atom square");
        let worst = max_abs_difference(got, want);
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    let largest = max_abs(&found.total);
    report += &format!(
        "; max |H| {largest:.4}, asymmetry {:.1e} of it, sum rule {:.1e}, {} frequencies",
        found.asymmetry / largest,
        found.sum_rule,
        found.frequencies
    );
    println!("{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
    assert!(found.asymmetry <= ASYMMETRY_BAR * largest, "{report}");
    assert!(found.sum_rule <= SUM_RULE_BAR, "{report}");
    assert_eq!(found.frequencies, x - 6, "{report}");
}

/// The skew water in cc-pVDZ / cc-pVDZ-JKFIT, split and fused.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_in_cc_pvdz_matches_pyscf() {
    check("h2o", true);
}

/// The skew formaldehyde in cc-pVDZ / cc-pVDZ-JKFIT: two heavy atoms,
/// twelve coordinates.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehyde_in_cc_pvdz_matches_pyscf() {
    check("h2co", false);
}

/// The skew water in cc-pVTZ / cc-pVTZ-JKFIT: f shells, g in the fitting
/// set. Slow: the whole calculation over the larger sets.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_in_cc_pvtz_matches_pyscf() {
    if fast_tests() {
        return;
    }
    check("h2o_tz", false);
}
