//! `[casscf] response_solve = "coupled"` on a card (tier 4,
//! `docs/casscf_gradient.md`, "The state-averaged Lagrangian", "Config"):
//! `casscf_response`'s Z-vector by the coupled solve, the cases of
//! `casscf_gradient_device.rs` and `casscf_nac_device.rs` beside their
//! block-solve runs, against the same references at the same bars, the
//! SCF and the CASSCF loaded from each case's run directory
//! (`common::loaded`).
//!
//! **The bars, by analysis, one run**, the block solve's cases' own: the
//! coupled solve holds the unreduced residual, in the block solve's
//! coordinates, to the same tolerance (`fb_mcscf::coupled`, step 4), so
//! the multipliers and every bar downstream of them are the block solve's.
//! - **H₂CO SA-2 CAS(4,3) [0.5, 0.5]** root 1, every term and the total
//!   against PySCF's `df.grad.sacasscf` to 1e-8 hartree/bohr, the root's
//!   energy to 1e-9 first; the Z-vector's residual under `[casscf]
//!   response_tolerance`, 1e-10.
//! - **The skew H₂CO SA-3 CAS(4,3) at equal weights**, pair (0, 1): the
//!   numerator, the CSF term and the total against `nac.sacasscf`'s to
//!   1e-8 of the total's largest, up to the sign s_I s_J h_IJ's overlap
//!   gives; the residual under 1e-10 times the gap.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, Config, Gradient, Nac, run};

/// Every term and the total, hartree/bohr; the coupling's, of its total's
/// largest.
const TERM_BAR: f64 = 1e-8;
/// The roots' energies against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-9;
/// `[casscf] conv_tol_grad`: the gradient is first order in it.
const CONV_TOL_GRAD: f64 = 1e-9;
/// `[casscf] response_tolerance`'s default, before a coupling's gap
/// scaling.
const RESPONSE_TOLERANCE: f64 = 1e-10;
/// The terms in the reference's names and the step's order.
const TERMS: [&str; 5] = [
    "kinetic",
    "potential",
    "overlap",
    "two_electron",
    "nuclear_repulsion",
];

/// `fb-mcscf`'s test data file `file`'s case `name`.
fn case(file: &str, name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(file);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    assert_eq!(case["aux_basis"]["name"], "cc-pVDZ-JKFIT", "{name}");
    case
}

/// An `n_atom × 3` array of rows, flattened at `3 A + k`.
fn rows(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().unwrap().iter())
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The largest |a_i − b_i|.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// The largest |a_i|.
fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// `case`'s `[casscf]` at its weights with the coupled solve, `tail`
/// after it, the SCF and the CASSCF loaded from the case's run directory.
fn config(case: &serde_json::Value, tail: &str) -> Config {
    let weights: Vec<String> = (case["weights"].as_array().unwrap().iter())
        .map(ToString::to_string)
        .collect();
    let tables = format!(
        "[casscf]\nncas = {}\nnelecas = {}\nnroots = {}\nweights = [{}]\nconv_tol = 1e-12\n\
         conv_tol_grad = {CONV_TOL_GRAD:e}\nresponse_solve = \"coupled\"\n{tail}",
        case["ncas"],
        case["nelecas"],
        weights.len(),
        weights.join(", "),
    );
    common::loaded(case["name"].as_str().unwrap(), &tables)
}

/// H₂CO SA-2 [0.5, 0.5]'s root 1 by the coupled solve: every term and the
/// total against PySCF's `df.grad.sacasscf`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_sa2_root_by_the_coupled_solve_matches_pyscfs_sacasscf() {
    let name = "h2co_ccpvdz_sa2";
    let case = case("casscf_gradient.json", name);
    assert_eq!(case["weights"], serde_json::json!([0.5, 0.5]), "{name}");
    let root = 1;
    let mut config = config(&case, &format!("[gradient]\nterms = true\nroot = {root}\n"));
    config.output = None;
    let ran = run(config, Backing::Real).expect("the chain runs");
    for step in ["scf", "casscf"] {
        assert!(ran.loaded(step), "{name}: {step} loaded");
    }
    let out = ran.plan.output(Gradient::<Casscf>(PhantomData));
    let casscf = out.casscf().expect("the CASSCF's record");
    let want = case["energies"][root].as_f64().unwrap();
    let miss = (casscf.energy(0) - want).abs();
    let (residual, products) = casscf.response().expect("a state average's Z-vector");
    println!(
        "{name} root {root}: |dE| = {miss:.1e}, the coupled Z-vector's residual {residual:.1e} \
         in {products} products"
    );
    assert!(miss <= ENERGY_BAR, "{name} root {root}: |dE| = {miss:e}");
    assert!(residual <= RESPONSE_TOLERANCE, "{name}: the residual");
    let r = &case["roots"][root];
    let terms: Vec<(&str, &[f64])> = out.terms().chain([("total", out.total())]).collect();
    for term in TERMS.iter().chain(&["total"]) {
        let want = rows(if *term == "total" {
            &r["total"]
        } else {
            &r["parts"][term]
        });
        let got = terms.iter().find(|(n, _)| n == term).expect("the term").1;
        let worst = off(got, &want);
        println!("{name} root {root}: {term:17} off {worst:.2e}");
        assert!(worst <= TERM_BAR, "{name}: {term} is off by {worst:e}");
    }
}

/// The skew H₂CO SA-3's pair (0, 1) at equal weights by the coupled
/// solve: the numerator, the CSF term and the total against PySCF's
/// `nac.sacasscf`, up to the sign h_IJ's overlap gives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_coupling_by_the_coupled_solve_matches_pyscfs() {
    let name = "h2co_skew_ccpvdz_sa3";
    let case = case("casscf_nac.json", name);
    let config = config(&case, "[nac]\nstates = [0, 1]\n");
    let ran = run(config, Backing::Real).expect("the chain runs");
    let out = ran.plan.output(Nac::<Casscf>(PhantomData));
    let ((e_bra, e_ket), (residual, products)) = {
        let record = out.casscf().expect("the CASSCF's record");
        (record.energies(), record.response())
    };
    let gap = e_ket - e_bra;
    println!("{name} (0, 1): gap {gap:.6}, residual {residual:.1e} in {products} products");
    for (root, e) in [(0, e_bra), (1, e_ket)] {
        let miss = (e - case["energies"][root].as_f64().unwrap()).abs();
        assert!(miss <= ENERGY_BAR, "{name} root {root}: |dE| = {miss:e}");
    }
    let tolerance = RESPONSE_TOLERANCE * gap.abs().clamp(1e-2, 1.0);
    assert!(residual <= tolerance, "{name}: the residual");
    let want = (case["couplings"].as_array().unwrap().iter())
        .find(|c| c["bra"] == 0 && c["ket"] == 1)
        .expect("the pair");
    let (h, csf, total) = (rows(&want["h"]), rows(&want["csf"]), rows(&want["total"]));
    let dot: f64 = out.numerator().iter().zip(&h).map(|(x, y)| x * y).sum();
    let (sign, size) = (dot.signum(), largest(&total));
    for (what, got, want) in [
        ("the numerator", out.numerator(), &h),
        ("the CSF term", out.csf(), &csf),
        ("the total", out.total(), &total),
    ] {
        let signed: Vec<f64> = got.iter().map(|x| sign * x).collect();
        let miss = off(&signed, want);
        println!("(0, 1) at s_I s_J = {sign}: {what:13} off {miss:.2e} of {size:.2e}");
        assert!(miss <= TERM_BAR * size, "(0, 1): {what} is off by {miss:e}");
    }
}
