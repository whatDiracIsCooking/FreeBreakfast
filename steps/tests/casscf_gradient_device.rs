//! `[casscf]` with `[gradient]` on a card (tier 4): cases of `fb-mcscf`'s
//! `casscf_gradient.json` through [`fb_steps::run`], the chain from the
//! run's own DF-RHF or DF-ROHF over the fixture's geometry, cc-pVDZ and
//! cc-pVDZ-JKFIT to the CASSCF and its gradient's two steps, against
//! PySCF's `df.grad.casscf` over the same aux set and the tree's basis
//! JSON.
//!
//! **The bars, by analysis, one run** (`docs/casscf_gradient.md`, "The
//! bars").
//! - **Every term and the total to 1e-8 hartree/bohr**, the densities'
//!   bar: the gradient is first order in the CASSCF's ‖g‖, held under
//!   [`CONV_TOL_GRAD`] by `[casscf] conv_tol_grad`, and in the CI's
//!   residual; PySCF's reference is polished to ‖g‖ < 1e-10. The start is
//!   the run's own SCF, at tight `[scf]` tolerances; the converged CASSCF
//!   does not depend on it, only on the stationary point it reaches,
//!   which the energy against the reference's (second order in ‖g‖, to
//!   1e-9) checks first.
//! - **The total's sum over atoms under 1e-9 per component**: translation
//!   invariance, up to the same residuals.
//!
//! H₂O CAS(4,4) from the RHF over `active` [2, 3, 5, 6] is the fast case;
//! CH₂'s triplet CAS(6,6) from the ROHF, frontier, is a slow one, which
//! returns at once under `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`,
//! "Slow cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

mod common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::fast_tests;
use fb_steps::{CasscfGradientStep, run};

/// Every term and the total, hartree/bohr.
const TERM_BAR: f64 = 1e-8;
/// The total's sum over atoms, each component.
const TRANSLATION_BAR: f64 = 1e-9;
/// The root's energy against the reference's, hartree: second order in ‖g‖.
const ENERGY_BAR: f64 = 1e-9;
/// `[casscf] conv_tol_grad`: the gradient is first order in it.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The terms in the reference's names and the step's order.
const TERMS: [&str; 5] = [
    "kinetic",
    "potential",
    "overlap",
    "two_electron",
    "nuclear_repulsion",
];

/// `fb-mcscf`'s `casscf_gradient.json` case `name`.
fn case(name: &str) -> serde_json::Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/casscf_gradient.json");
    let text = std::fs::read_to_string(path).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = json["cases"].as_array().unwrap().iter();
    let case = case.clone().find(|c| c["name"] == name).expect("the case");
    assert_eq!(case["aux_basis"]["name"], "cc-pVDZ-JKFIT", "{name}");
    assert_eq!(case["weights"], serde_json::json!([1.0]), "{name}");
    case.clone()
}

/// An `n_atom × 3` array of rows, flattened at `3 A + k`.
fn rows(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().unwrap().iter())
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// `name`'s run and every check of the module's list.
// FULL CHAIN: the fixture's geometries have no committed run directory,
// and the CASSCF's start is the run's own SCF.
fn matches_pyscf(name: &str) {
    let case = case(name);
    let mut reference = case.clone();
    reference["aux_basis"] = "cc-pvdz-jkfit".into();
    let mut config = common::reference_config(&reference, "casscf_gradient_");
    let active: Vec<String> = (case["active"].as_array().unwrap().iter())
        .map(ToString::to_string)
        .collect();
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nactive = [{}]\nconv_tol = 1e-12\nconv_tol_grad = \
         {CONV_TOL_GRAD:e}\n",
        case["ncas"],
        case["nelecas"],
        active.join(", "),
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    config.set_table("gradient", "terms = true\n").unwrap();
    config.output = None;
    let ran = run(config, Backing::Real).expect("the chain runs");
    let out = ran.plan.output(CasscfGradientStep);
    let root = &case["roots"][0];
    let energy = root["energy"].as_f64().unwrap();
    let miss = (out.energy() - energy).abs();
    println!(
        "{name}: E = {:.12}, |dE| = {miss:.1e}, |g| = {:.1e}",
        out.energy(),
        out.gradient_norm()
    );
    assert!(miss <= ENERGY_BAR, "{name}: |dE| = {miss:e}");
    assert!(out.gradient_norm() < CONV_TOL_GRAD, "{name}: |g|");
    let terms: Vec<(&str, &[f64])> = out.terms().collect();
    assert_eq!(terms.len(), TERMS.len(), "{name}: the terms apart");
    let named = (terms.iter().map(|(n, t)| (*n, *t))).chain([("total", out.total())]);
    for (term, got) in named {
        let want = match term {
            "total" => rows(&root["total"]),
            _ => rows(&root["parts"][term]),
        };
        let worst = (got.iter().zip(&want))
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f64, f64::max);
        let size = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        println!("{name}: {term:17} off {worst:.2e} (max |g| {size:.2e})");
        assert!(worst <= TERM_BAR, "{name}: {term} is off by {worst:e}");
    }
    let total = out.total();
    for k in 0..3 {
        let sum: f64 = total.iter().skip(k).step_by(3).sum();
        println!("{name}: the total's sum over atoms, component {k}: {sum:.2e}");
        assert!(sum.abs() <= TRANSLATION_BAR, "{name}: translation {k}");
    }
    assert_eq!(
        terms.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
        TERMS,
        "{name}: the terms' names"
    );
}

/// H₂O CAS(4,4) cc-pVDZ from the RHF: every term, the total and its sum
/// over atoms at the bars.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2o_gradient_matches_pyscfs_df_casscf() {
    matches_pyscf("h2o_ccpvdz");
}

/// CH₂'s triplet CAS(6,6) cc-pVDZ from the ROHF, the multiplicity refusal
/// of the SCF's gradient not applying: the total and the sum over atoms at
/// the bars. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triplet_from_the_rohf_matches_pyscfs_df_casscf() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    matches_pyscf("ch2_ccpvdz_rohf");
}
