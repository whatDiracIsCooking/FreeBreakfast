//! A dynamically weighted CASSCF cubic end to end (tier 4,
//! `docs/casscf_cubic.md`, "Dynamic weights", "The bars"): one chain from
//! the SCF at the directional reference's case `dw` (`fb-mcscf`'s
//! `casscf_cubic_directional.json`, `tools/emit/casscf_cubic_reference.py`),
//! the skew formaldehyde, 6-31G / cc-pVDZ-JKFIT SA-2 CAS(4,3) at
//! `dynamic_weights_beta = 3`, root 1, at the case's own `xyz` and
//! `config` with `[cubic] root = 1` beside them: eq. dw's sum through the
//! binary's steps. The basis is the small one, eq. dw's terms the roots'
//! densities' and energies' whatever it is; the d shells' third
//! derivatives through the steps are
//! `casscf_sa_cubic_directional_device.rs`' and
//! `casscf_cubic_directional_device.rs`' in cc-pVDZ. Check (a):
//! `Σ_z E^xyz v_z` along the case's `direction` against the committed
//! Richardson value within twice its `bound` plus
//! "The residuals"' S, `3 (τ + ‖g‖) ‖A⁻¹‖ (2 + ‖z‖) max|H|` at the page's
//! worked ‖A⁻¹‖ = 20 and the run's ‖z‖: τ the CP columns' and z^x's
//! largest unreduced residual.
//!
//! Slow, the nightly's (`docs/testing.md`, "Slow cases"), the chain from
//! the SCF; `casscf_cubic_host.rs`'
//! `at_dynamic_weights_alone_cubic_reads_each_roots_third` is its fast
//! representative.

use std::marker::PhantomData;
use std::path::Path;

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_steps::{
    Casscf, CasscfCubicResponseStep, CasscfHessianResponseStep, CasscfStep, Config, Cubic, Hessian,
    run,
};

use crate::common;

/// "The residuals"' worked ‖A⁻¹‖.
const A_INVERSE_NORM: f64 = 20.0;

/// Check (a) (the module doc).
// FULL CHAIN: the end-to-end check is the chain's: the reference's CASSCF
// converged from the SCF at its own config, and this run's must too.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehydes_dynamically_weighted_cubic_is_the_directional_difference() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    along_the_direction("dw");
}

/// Check (a) at the directional reference's case `case_name`.
// FULL CHAIN: the end-to-end check is the chain's: the reference's CASSCF
// converged from the SCF at its own config, and this run's must too.
fn along_the_direction(case_name: &str) {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data");
    let text = std::fs::read_to_string(data.join("casscf_cubic_directional.json")).unwrap();
    let reference: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = &reference["cases"][case_name];
    assert_eq!(case["root"], 1, "root 1 of the average");
    assert!(
        case["config"]
            .as_str()
            .unwrap()
            .contains("dynamic_weights_beta"),
        "the case's weights are dynamic"
    );
    let dir = common::fresh_output(&format!("casscf_cubic_directional_{case_name}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("molecule.xyz"), case["xyz"].as_str().unwrap()).unwrap();
    let mut config = Config::parse(case["config"].as_str().unwrap(), &dir).unwrap();
    config.output = None;
    config
        .set_table("cubic", "root = 1\nwrite = false\n")
        .unwrap();
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).unwrap();
    println!(
        "{case_name}: the chain in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let cp = max_abs(ran.plan.output(CasscfHessianResponseStep).residuals());
    let response = ran.plan.output(CasscfCubicResponseStep);
    let (tau, z) = (cp.max(max_abs(response.zx_residuals())), response.z_norm());
    drop(response);
    let g = ran.plan.output(CasscfStep).gradient_norm();
    let h = max_abs(ran.plan.output(Hessian::<Casscf>(PhantomData)).total());
    let s = 3.0 * (tau + g) * A_INVERSE_NORM * (2.0 + z) * h;
    let v: Vec<f64> = (case["direction"].as_array().unwrap().iter())
        .map(|d| d.as_f64().unwrap())
        .collect();
    let n3 = v.len();
    let want =
        fb_io::npy::read_npy(&data.join(format!("casscf_cubic_directional_{case_name}.npy")))
            .unwrap()
            .data;
    let out = ran.plan.output(Cubic::<Casscf>(PhantomData));
    let total = out.total();
    assert_eq!(total.len(), n3.pow(3), "the direction's coordinates");
    let mut gap = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            let along: f64 = (0..n3).map(|z| total[(x * n3 + y) * n3 + z] * v[z]).sum();
            // The reference is symmetric, so its order is either.
            gap = gap.max((along - want[x * n3 + y]).abs());
        }
    }
    let bound = case["bound"].as_f64().unwrap();
    let bar = 2.0 * bound + s;
    println!(
        "{case_name} Σ_z E^xyz v_z: {gap:.2e} of max {:.3e} (bar {bar:.2e}: bound {bound:.1e}, S \
         {s:.1e} at τ {tau:.1e})",
        max_abs(&want)
    );
    assert!(
        max_abs(&want) > 0.0 && gap <= bar,
        "check (a): off by {gap:e} (bar {bar:e})"
    );
}
