//! `calculation = "gradient"` on a card (tier 4): the whole DF-RHF
//! gradient, term by term, against PySCF's `df.grad.rhf` over the same
//! documents and geometry, the `df_rhf` cases of `tests/data/gradient.json`
//! (the C++ tree's reference
//! `cpp-final:test/gtest/data/gradient/gradient.json`, its provenance
//! inside, written by `tools/emit/gradient_reference.py`):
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
//! **The defaults.** Two cases hold the gradient where `[eri]` and `[scf]`
//! keep their defaults, on a stretched water dimer whose default screen
//! drops shell pairs: at the default `schwarz_threshold` against 0, the SCF
//! tight in both, and at the default `[scf]` tolerances against the tight
//! ones, the screen at its default in both. Each bar is an analytic bound
//! from the runs' own quantities, each SCF's final commutator and HOMO-LUMO
//! gap, the dropped columns' bound the build measures and the molecule's
//! extent, through two estimated magnitudes, [`DERIVATIVE_SCALE`] and
//! [`COLUMN_SENSITIVITY`], argued where they are set; both measured
//! differences are in `docs/gradient.md`, "The screen".
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Calculation, EriStep, GradientStep, GradientTable, ScfStep, ScfTable, run};
use serde_json::{Value, json};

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

/// The scale of a skeleton derivative matrix's occupied-virtual block,
/// hartree/bohr, per component, in the Frobenius norm: the derivative
/// integrals of a few hartree/bohr the term bars above stand on, taken at
/// 10. An estimate, not read from the run: no step forms the skeleton
/// derivative Fock matrix but the Hessian's response, whose CPHF is a
/// Hessian's cost, and the gradient contracts its integrals with D
/// without one. The water terms PySCF checks above, those integrals
/// contracted with D, reach 8.5 hartree/bohr a component (the nuclear
/// attraction's): the scale the block's integrals are taken at.
const DERIVATIVE_SCALE: f64 = 10.0;

/// The tight commutator, the PySCF cases' above.
const TIGHT_COMMUTATOR: f64 = 1e-10;

/// A spherical column's sensitivity, `‖∂E/∂B_{:,mn}‖₂`, hartree: Coulomb's
/// `2 γ_Q D_mn`, `‖γ‖ = sqrt(2 E_J)` about 14 for the dimer and the
/// density's elements at most 2, and exchange's `(D B_Q D)_mn`, smaller,
/// bounded together by 100. An estimate, not read from the run: E_J is
/// not an output of the SCF, and a dropped pair's `D_mn`, across the gap
/// and far smaller than 2, would need the dropped pairs themselves, which
/// the build counts and bounds but does not list.
const COLUMN_SENSITIVITY: f64 = 100.0;
/// The largest reduced exponent `ab / (a + b)` of the most diffuse
/// primitives of two cc-pVDZ shells that can fall under the screen, 1/bohr²:
/// every contracted shell of H and O carries a diffuse primitive but the
/// polarization ones, H's p at 0.727 and O's d at 1.185, whose own pair is
/// 0.59; taken at 0.6.
const REDUCED_EXPONENT: f64 = 0.6;

/// A stretched water dimer in cc-pVDZ / cc-pVDZ-JKFIT, bohr: the PySCF
/// water beside the distorted water moved by (1.3, 5.2, 7.6), its O 9.3
/// bohr and its nearest H 8.6 bohr from the first molecule's atoms, so the
/// default screen drops the polarization pairs across the gap.
fn stretched_dimer() -> Value {
    let a = case("h2o_ccpvdz");
    let b = case("h2o_distorted_ccpvdz");
    let shift = [1.3, 5.2, 7.6];
    let mut atoms = a["atoms"].as_array().unwrap().clone();
    for atom in b["atoms"].as_array().unwrap() {
        let mut atom = atom.clone();
        for (k, s) in shift.iter().enumerate() {
            atom["coord"][k] = (atom["coord"][k].as_f64().unwrap() + s).into();
        }
        atoms.push(atom);
    }
    json!({
        "name": "water_dimer_stretched",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "atoms": atoms,
    })
}

/// The dimer's gradient at the default `[eri]` and `[scf]` but for an
/// explicit `schwarz` threshold and the tight commutator when `tight`: its
/// total, the pairs the build dropped and their bound
/// (`EriManager::dropped_bound`), the SCF's final commutator, its
/// HOMO-LUMO gap and its energy.
struct AtDefaults {
    total: Vec<f64>,
    dropped: usize,
    dropped_bound: f64,
    residual: f64,
    gap: f64,
    energy: f64,
}

/// [`AtDefaults`] of the stretched dimer, run.
fn at_defaults(schwarz: Option<f64>, tight: bool) -> AtDefaults {
    let mut config = common::reference_config(&stretched_dimer(), "gradient_");
    config.calculation = Some(Calculation::Gradient);
    config.gradient = Some(GradientTable::default());
    let eri = config.eri.as_mut().unwrap();
    if let Some(t) = schwarz {
        eri.schwarz_threshold = t;
    }
    if tight {
        let scf = config.scf.as_mut().unwrap();
        scf.max_iterations = 200;
        scf.energy_tolerance = 1e-12;
        scf.commutator_tolerance = TIGHT_COMMUTATOR;
    }
    let run = run(config, Backing::Real).expect("the gradient calculation runs");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged());
    let n_occ = run.plan.bus().shared().dims.n_beta;
    let eps = scf.epsilon();
    let total = run.plan.output(GradientStep).total().to_vec();
    assert!(total.iter().all(|g| g.is_finite()), "{total:?}");
    let eri = run.plan.output(EriStep);
    AtDefaults {
        total,
        dropped: eri.dropped_pairs(),
        dropped_bound: eri.dropped_bound(),
        residual: scf.residual(),
        gap: eps[n_occ] - eps[n_occ - 1],
        energy: scf.energy(),
    }
}

/// The stretched dimer's largest distance between two of its atoms, bohr:
/// the farthest a shell pair's centres lie apart.
fn largest_distance() -> f64 {
    let atoms = stretched_dimer()["atoms"].as_array().unwrap().clone();
    let at = |a: &Value| -> Vec<f64> { (0..3).map(|k| a["coord"][k].as_f64().unwrap()).collect() };
    let mut r = 0.0_f64;
    for a in &atoms {
        for b in &atoms {
            let (a, b) = (at(a), at(b));
            r = r.max((0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt());
        }
    }
    r
}

/// The convergence error of a gradient whose SCF stopped at a commutator
/// `r = ‖Xᵀ(FDS - SDF)X‖_F`, per component, hartree/bohr. The analytic
/// formula omits the orbital response, so it moves at first order in the
/// orbitals' distance κ from the stationary point. In the orthonormal MO
/// basis `r = 2√2 ‖F_ov‖_F`, the orbital Hessian is about `4(ε_a - ε_i)`,
/// at least `4 gap`, against a gradient of `4 F_ai`, so `‖κ‖_F <=
/// r / (2√2 gap)`; the gradient's derivative in κ is `4` times a skeleton
/// derivative Fock block, [`DERIVATIVE_SCALE`]: `√2 · scale · r / gap`.
fn convergence_error(r: f64, gap: f64) -> f64 {
    std::f64::consts::SQRT_2 * DERIVATIVE_SCALE * r / gap
}

/// The default screen against none, each SCF at the tight commutator.
///
/// **The bar,** per component: the two runs' convergence errors, each
/// `convergence_error` at its own final commutator, and the screen's own.
/// The dropped columns of B are zero, their 2-norms summing to at most the
/// build's measured `dropped_bound` `β` (the fit a projection, each pair's
/// bound at least its every `sqrt((mn|mn))`). The gradient moves by their
/// explicit derivative, `‖∂B/∂x‖ <= 2 μR ‖B‖` from the Gaussian product
/// `exp(-μR²)`, μ at most [`REDUCED_EXPONENT`] and R at most the dimer's
/// largest interatomic distance; and by the orbitals' response to the
/// dropped columns, the Fock matrix moved by up to [`COLUMN_SENSITIVITY`]
/// times a column's norm, `‖κ‖ <= that / gap`, through the derivative Fock
/// block, `4 scale ‖κ‖`. Together, `β S (2 μ R + 4 scale / gap)`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_screen_keeps_the_gradient() {
    let none = at_defaults(Some(0.0), true);
    let screened = at_defaults(None, true);
    assert_eq!(none.dropped, 0, "threshold 0 drops nothing");
    assert!(screened.dropped >= 1, "the default screen drops a pair");
    assert_eq!(none.dropped_bound, 0.0, "nothing dropped, nothing bound");
    let gap = none.gap.min(screened.gap);
    let explicit = 2.0 * REDUCED_EXPONENT * largest_distance();
    let response = 4.0 * DERIVATIVE_SCALE / gap;
    let bar = screened.dropped_bound * COLUMN_SENSITIVITY * (explicit + response)
        + convergence_error(none.residual, gap)
        + convergence_error(screened.residual, gap);
    let miss = max_abs_difference(&screened.total, &none.total);
    println!(
        "water dimer: the default screen drops {} shell pairs, their columns' bound \
         {:.1e}; commutators {:.1e} and {:.1e}; gap {gap:.3} Eh; |ΔE| = {:.1e}; \
         max |Δg| = {miss:.1e} hartree/bohr, bar {bar:.1e}",
        screened.dropped,
        screened.dropped_bound,
        none.residual,
        screened.residual,
        (screened.energy - none.energy).abs()
    );
    assert!(miss <= bar, "max |Δg| = {miss:e} over {bar:e}");
}

/// The default `[scf]` tolerances against the tight ones, the screen at its
/// default in both.
///
/// **The bar,** per component: the two runs' convergence errors, each
/// `convergence_error` at its own final commutator (at most 1e-7 and
/// 1e-10), the gap the conditioning estimate of the orbital response; the
/// energy tolerance, 1e-10 between builds, binds the orbitals less than
/// the commutator does.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_scf_tolerances_keep_the_gradient() {
    let tight = at_defaults(None, true);
    let default = at_defaults(None, false);
    let gap = tight.gap.min(default.gap);
    assert!(default.residual <= ScfTable::default().commutator_tolerance);
    assert!(tight.residual <= TIGHT_COMMUTATOR);
    let bar = convergence_error(default.residual, gap) + convergence_error(tight.residual, gap);
    let miss = max_abs_difference(&default.total, &tight.total);
    println!(
        "water dimer: default [scf] against tight; commutators {:.1e} and {:.1e}; \
         gap {gap:.3} Eh; |ΔE| = {:.1e}; max |Δg| = {miss:.1e} hartree/bohr, bar {bar:.1e}",
        default.residual,
        tight.residual,
        (default.energy - tight.energy).abs()
    );
    assert!(miss <= bar, "max |Δg| = {miss:e} over {bar:e}");
}
