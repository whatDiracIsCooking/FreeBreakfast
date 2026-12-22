//! The state-specific CASSCF cubic end to end (tier 4,
//! `docs/casscf_cubic.md`, "The bars"): one chain from the SCF at the
//! directional reference's case `ss` (`fb-mcscf`'s
//! `casscf_cubic_directional.json`, `tools/emit/casscf_cubic_reference.py`),
//! the skew formaldehyde, cc-pVDZ / cc-pVDZ-JKFIT CAS(4,3), root 0, at the
//! case's own `xyz` and `config` with `[cubic]` beside them.
//!
//! - **The point is the reference's**: the root's energy within 1e-8 of
//!   the case's `energies`, and the Hessian within its `epsilon`, the
//!   centre's error at the run's tolerances, of the case's `hessian`.
//! - **Check (a)**: `Σ_z E^xyz v_z` along the case's `direction` against
//!   the committed Richardson value within twice its `bound` plus "The
//!   residuals"' S, `3 (τ + ‖g‖) ‖A⁻¹‖ (2 + ‖z‖) max|H|` at the page's
//!   worked `‖A⁻¹‖ = 20` and `‖z‖ = 1`, `180 (τ + ‖g‖) max|H|`: τ the CP
//!   columns' largest unreduced residual, ‖g‖ the CASSCF's, max|H| the
//!   run's Hessian's largest element. The chain reports no ‖A⁻¹‖.
//!
//! Slow, the nightly's (`docs/testing.md`, "Slow cases"): about 35 s on
//! the A100, the chain from the SCF in cc-pVDZ; `casscf_cubic_device.rs`'
//! `the_planned_cubic_is_the_harnesss_and_round_trips` is its fast
//! representative, the planned chain at the harness.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own config, run and host sums, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, CasscfHessianResponseStep, CasscfStep, Config, Cubic, Hessian, run};

/// The reference's case.
const CASE: &str = "ss";
/// The root's energy against the case's, hartree: the CASSCF converged to
/// `conv_tol` 1e-12, an energy second order in ‖g‖.
const ENERGY_BAR: f64 = 1e-8;
/// "The residuals"' worked `3 ‖A⁻¹‖ (2 + ‖z‖)`, at ‖A⁻¹‖ = 20, ‖z‖ = 1.
const WORKED: f64 = 180.0;

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |l, v| l.max(v.abs()))
}

/// Check (a) after the point (the module's list).
// FULL CHAIN: the end-to-end check is the chain's: the reference's CASSCF
// converged from the SCF at its own config, and this run's must too.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehydes_cubic_is_the_directional_difference() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data");
    let text = std::fs::read_to_string(data.join("casscf_cubic_directional.json")).unwrap();
    let reference: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = &reference["cases"][CASE];
    assert_eq!(case["root"], 0, "state-specific, root 0");
    let dir = common::fresh_output("casscf_cubic_directional_ss");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("molecule.xyz"), case["xyz"].as_str().unwrap()).unwrap();
    let mut config = Config::parse(case["config"].as_str().unwrap(), &dir).unwrap();
    config.output = None;
    config.set_table("cubic", "write = false\n").unwrap();
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).unwrap();
    println!(
        "{CASE}: the chain in {:.2} s",
        started.elapsed().as_secs_f64()
    );

    // The point.
    let casscf = ran.plan.output(CasscfStep);
    let number = |key: &str| case[key].as_f64().expect("a number");
    let energy = casscf.energies()[0];
    let want = case["energies"][0].as_f64().unwrap();
    println!("{CASE}: E = {energy:.12} against {want:.12}");
    assert!(
        (energy - want).abs() <= ENERGY_BAR,
        "the root's energy: {energy} against {want}"
    );
    let g = casscf.gradient_norm();
    drop(casscf);
    let hessian = ran.plan.output(Hessian::<Casscf>(PhantomData));
    let h = hessian.total().to_vec();
    drop(hessian);
    let n3 = h.len().isqrt();
    let rows = case["hessian"].as_array().unwrap();
    assert_eq!(rows.len(), n3, "the case's coordinates");
    let mut off = 0.0_f64;
    for (x, row) in rows.iter().enumerate() {
        for (y, v) in row.as_array().unwrap().iter().enumerate() {
            off = off.max((h[x * n3 + y] - v.as_f64().unwrap()).abs());
        }
    }
    let epsilon = number("epsilon");
    println!("{CASE}: the Hessian off by {off:.2e} (epsilon {epsilon:.2e})");
    assert!(off <= epsilon, "the Hessian: {off:e} against {epsilon:e}");

    // Check (a).
    let tau = largest(ran.plan.output(CasscfHessianResponseStep).residuals());
    let s = WORKED * (tau + g) * largest(&h);
    let v: Vec<f64> = (case["direction"].as_array().unwrap().iter())
        .map(|d| d.as_f64().unwrap())
        .collect();
    assert_eq!(v.len(), n3, "the direction's coordinates");
    let want = fb_io::npy::read_npy(&data.join("casscf_cubic_directional_ss.npy"))
        .unwrap()
        .data;
    let cubic = ran.plan.output(Cubic::<Casscf>(PhantomData));
    let total = cubic.total();
    let mut gap = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            let along: f64 = (0..n3).map(|z| total[(x * n3 + y) * n3 + z] * v[z]).sum();
            // The reference is symmetric, so its order is either.
            gap = gap.max((along - want[x * n3 + y]).abs());
        }
    }
    let bound = number("bound");
    let bar = 2.0 * bound + s;
    println!(
        "{CASE} Σ_z E^xyz v_z: {gap:.2e} of max {:.3e} (bar {bar:.2e}: bound {bound:.1e}, S \
         {s:.1e} at τ {tau:.1e}, ‖g‖ {g:.1e})",
        largest(&want)
    );
    assert!(
        largest(&want) > 0.0 && gap <= bar,
        "check (a): off by {gap:e} (bar {bar:e})"
    );
}
