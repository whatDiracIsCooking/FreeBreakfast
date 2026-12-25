//! `Cubic<Casscf>` at a state average's root in an equal-weight block
//! (tier 4, `docs/casscf_cubic.md`, "Root rotations", "The pair bound",
//! "Config"), planned by the registry, slow: LiH at 3.2 bohr in
//! STO-3G / def2-universal-JKFIT, SA-2 CAS(2,2) over a core of one at the
//! default equal weights, root 1, the pair eliminated. The solve's ℍ^x and
//! φ^x reach `casscf_cubic_response`'s eq. elim, every z^x column's
//! unreduced residual is under `[casscf] response_tolerance`, and
//! `cubic.json` records the block's φ, under the cubic's bound of 1 per
//! bohr, its χ, and z^x's products beside the root and the residuals.
//!
//! The harness's arrays at the block are `casscf_sa_cubic_device.rs`'
//! nightly check, the directional reference's `sa_equal`
//! `casscf_sa_cubic_directional_device.rs`', and this case too is the
//! nightly's (`docs/testing.md`, "Slow cases"): its chain is about 6 s on
//! the GH200 against the bar's 1.5 s. The state-specific
//! `casscf_cubic_device.rs`' case is the cubic chain's fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own config, run and host sums, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfCubicResponseStep, Config, run};

/// The cubic's bound on an eliminated pair's mixing rate, per bohr.
const MIXING: f64 = 1.0;

/// The case's config writing into `output`.
// FULL CHAIN: the SCF's guess, the case's small system: the record is the
// steps' own, with no reference to start from.
fn config(output: &Path) -> Config {
    // In bohr.
    let reference = serde_json::json!({
        "name": "lih_sto3g",
        "atoms": [
            {"symbol": "Li", "coord": [0.0, 0.0, 0.0]},
            {"symbol": "H", "coord": [0.0, 0.0, 3.2]},
        ],
        "charge": 0,
        "multiplicity": 1,
        "basis": "sto-3g",
        "aux_basis": "def2-universal-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_sa_equal_cubic_");
    let casscf = "ncas = 2\nnelecas = 2\nnroots = 2\nconv_tol = 1e-12\nconv_tol_grad = 1e-9\n\
                  response_tolerance = 1e-10\n";
    config.set_table("casscf", casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    config.set_table("cubic", "root = 1\n").unwrap();
    config.output = Some(output.to_path_buf());
    config
}

/// The record at the block (the module doc).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_weight_blocks_cubic_records_its_phi_and_products() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let output = common::fresh_output("casscf_sa_equal_cubic_ran");
    let started = std::time::Instant::now();
    let ran = run(config(&output), Backing::Real).unwrap();
    println!("the chain in {:.2} s", started.elapsed().as_secs_f64());
    let response = ran.plan.output(CasscfCubicResponseStep);
    let tolerance = 1e-10;
    let (residuals, products) = (response.zx_residuals(), response.zx_products());
    assert!(
        !residuals.is_empty() && residuals.iter().all(|r| *r <= tolerance),
        "every z^x column under the tolerance: {residuals:?}"
    );
    let products: usize = products.iter().sum();
    let phi = response.phi().expect("φ beside the eliminated pair");
    let chi = response.chi().expect("χ beside the eliminated pair");
    drop(response);
    let text = std::fs::read_to_string(output.join("cubic.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    println!("cubic.json: φ {phi:.3e}, χ {chi:.3e}, {products} products; {text}");
    assert_eq!(record["root"], 1, "{text}");
    assert_eq!(record["response_products"], products, "{text}");
    assert!(products > 0, "z^x was solved");
    assert_eq!(record["phi"].as_f64(), Some(phi), "{text}");
    assert_eq!(record["chi"].as_f64(), Some(chi), "{text}");
    assert!(
        chi.is_finite() && chi > 0.0,
        "the pair's ℍ^xy couples it: χ {chi:e}"
    );
    assert!(
        phi > 0.0 && phi <= MIXING,
        "the block's φ {phi:e} mixes the pair, within the cubic's bound"
    );
}
