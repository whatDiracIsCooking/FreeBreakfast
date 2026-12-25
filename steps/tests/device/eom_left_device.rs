//! `eom_left` on a card (tier 4, `docs/eom_ccsd.md`, "The bars"): the
//! chain run under `[eom] properties = true` on `fb-cc`'s
//! `tests/data/eom_ccsd.json` water with every electron (`h2o_ccpvdz`),
//! cc-pVDZ over cc-pVDZ-JKFIT, its SCF and CCSD loaded from the committed
//! run directory (`common::loaded`), `mo_store`, `eom` and `eom_left` run
//! at the case's `[ccsd]` and `[eom]` keys: `amplitude_tolerance` 1e-10,
//! `tolerance` 1e-9, 4 roots. The left sigma's numbers, against the dense
//! script and against the right sigma by the adjoint, are `fb-cc`'s
//! `tests/eom_left_device.rs`.
//!
//! **The bars, by analysis, one run.**
//!
//! - **Each left ω against its right one, 1e-8 Eh**: both are eigenvalues
//!   of one A, each within its residual times the root's condition of it,
//!   1e-9 times a condition under 10 here.
//! - **`L_k·R_k = 1` to 1e-12**: the scaling's own rounding over the
//!   pairing's `o v + o² v²` products.
//! - **`|L_j·R_k| ≤ 1e-7`, j ≠ k**: exact eigenvectors of distinct ω are
//!   biorthogonal, and the converged ones miss it at first order in both
//!   residuals, 1e-9 each, over the roots' gap, at least 1e-2 Eh here.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{EomLeftStep, EomStep, run};
use serde_json::Value;

/// The bar on the left ω against the right one, hartree.
const OMEGA: f64 = 1e-8;
/// The bar on `L_k·R_k` against one.
const PAIRED: f64 = 1e-12;
/// The bar on `|L_j·R_k|`, j ≠ k.
const CROSS: f64 = 1e-7;

/// `fb-cc`'s `eom_ccsd.json`, from this test's data (a steps test reads a
/// method crate's data, never the reverse).
const EOM_CCSD: &str = "../../../cc/gpu/tests/data/eom_ccsd.json";

/// Water in cc-pVDZ, every electron: the left vectors of its four roots.
///
/// Slow (`docs/testing.md`, "Slow cases"): the EOM chain through the left
/// solve; `water_strengths_match_the_dense_hbar`, whose strengths take the left
/// vectors, is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_left_vectors_pair_with_the_right_ones() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let text = std::fs::read_to_string(common::data(EOM_CCSD)).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_ccpvdz")
        .unwrap();
    let mut tables = String::new();
    for table in ["ccsd", "eom"] {
        tables.push_str(&format!("[{table}]\n"));
        for (key, value) in case["config"][table].as_object().unwrap() {
            tables.push_str(&format!("{key} = {value}\n"));
        }
    }
    tables.push_str("properties = true\n");
    let mut config = common::loaded(case["run"].as_str().unwrap(), &tables);
    config.output = None;
    let start = std::time::Instant::now();
    let run = run(config, Backing::Real).expect("the EOM-CCSD left vectors run");
    let (right, left) = (run.plan.output(EomStep), run.plan.output(EomLeftStep));
    println!(
        "eom {} iterations, eom_left {} iterations, in {:.1?}",
        right.iterations(),
        left.iterations(),
        start.elapsed()
    );
    let roots = right.omega().len();
    assert_eq!((roots, left.omega().len()), (4, 4));
    let overlaps = left.overlaps();
    for k in 0..roots {
        let (l, r) = (left.omega()[k], right.omega()[k]);
        let paired = overlaps[k * roots + k];
        println!(
            "root {}: left ω {l:.12}, right ω {r:.12}, off {:.1e}; L·R {paired:.15}; |r| {:.1e}",
            k + 1,
            (l - r).abs(),
            left.residual_norms()[k]
        );
        assert!((l - r).abs() <= OMEGA, "root {}: {l} against {r}", k + 1);
        assert!((paired - 1.0).abs() <= PAIRED, "root {}: {paired}", k + 1);
    }
    let cross = left.largest_overlap();
    println!("the largest |L_j·R_k|, j ≠ k: {cross:.1e}");
    assert!(cross <= CROSS, "{overlaps:?}");
    let gaps = right.omega().windows(2).map(|w| w[1] - w[0]);
    assert!(gaps.fold(f64::INFINITY, f64::min) >= 1e-2, "the bar's gap");
    assert!(run.plan.bus().shared().config.output.is_none());
}
