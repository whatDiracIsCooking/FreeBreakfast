//! SC-NEVPT2's refusal of `nh3_cs_sto3g`'s A″ × A″ off-diagonal block
//! through the steps (tier 4, #4049; `docs/nevpt2_hessian.md`, "SC", "The
//! bars"): `[hessian]` beside `[nevpt2]` from the config on
//! `tests/data/nevpt2_hessian/nh3_cs_sto3g.toml` (Cs ammonia, CAS(2,2)
//! over `[3, 5]`, STO-3G / cc-pVDZ-JKFIT), in the golden's
//! symmetry-adapted coordinates (`fb-mcscf`'s carried
//! `nevpt2_hessian/nh3_cs_sto3g.json`, its `coordinates.vectors`: 7 A′,
//! 5 A″). The port of `cpp-final:test/gtest/pipeline_nevpt2_analytic_hessian_gpu.cpp`'s
//! `ScSymmetricRefusalNamesTheAPrimePrimeBlock`.
//!
//! A `[hessian] coordinates` key is square (`docs/nevpt2_hessian.md`,
//! "Config"), so the run takes all twelve coordinates and meets #3987's
//! settled refusal (`cpp-final:src/hessian/README.md`'s
//! `RefusesTheSymmetricFixturesKinkBlock`, #816's amended acceptance): at
//! the symmetric geometry the A″ coordinates populate empty perturbers,
//! whose energy along a pair of them is a second derivative along every
//! line but no bilinear form, so the call is `Numerical` and returns no
//! Hessian. **The check, one run** (check (d)): the error is `Numerical`;
//! the pairs it names hold each of the golden's `sc.failing_pairs`, (7, 8),
//! (8, 10) and (8, 11), every one lies in the A″ × A″ off-diagonal block
//! (i < j, both A″), and they are that whole block, its ten pairs, as the
//! C++ case asked; and no `hessian.json` is written. Each pair's largest
//! weighted defect, Sir's perturber 2 or 5, is 2.4e-5 or more on the
//! RTX 3080, over twenty times the 1e-6 that refuses it, so the count is
//! no card's rounding.
//!
//! A slow case (`docs/testing.md`, "Slow cases"): the chain runs the
//! CASSCF Hessian's steps and the NEVPT2 response before the product
//! refuses, 25 s on the RTX 3080 in debug, past the push gate's ~2 s for
//! a case of its own;
//! `nevpt2_hessian_device.rs`'s
//! `the_sc_hessian_of_skew_formaldehyde_in_turned_coordinates_matches_the_reference`,
//! the SC chain in coordinates through the same product, is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, run};

/// The golden.
const CASE: &str = "nh3_cs_sto3g";

/// `fb-mcscf`'s carried golden.
fn golden() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../mcscf/gpu/tests/data/nevpt2_hessian/{CASE}.json"
    ));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `coordinates = q` as a TOML line, each double as Rust spells it, which
/// TOML reads back exactly.
fn key(q: &serde_json::Value) -> String {
    let rows: Vec<String> = (q.as_array().unwrap().iter())
        .map(|row| {
            let r: Vec<String> = (row.as_array().unwrap().iter())
                .map(|v| format!("{:?}", v.as_f64().unwrap()))
                .collect();
            format!("[{}]", r.join(", "))
        })
        .collect();
    format!("coordinates = [{}]\n", rows.join(", "))
}

/// The pairs `(i, j)` the product's refusal names, each after `"; ("`.
fn named_pairs(message: &str) -> Vec<(usize, usize)> {
    (message.split("; (").skip(1))
        .filter_map(|piece| {
            let (pair, _) = piece.split_once("):")?;
            let (i, j) = pair.split_once(", ")?;
            Some((i.trim().parse().ok()?, j.trim().parse().ok()?))
        })
        .collect()
}

/// The module's check, one run.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn the_sc_hessian_of_cs_ammonia_refuses_its_a2_block() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let doc = golden();
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join(format!("{CASE}.toml"))).unwrap();
    let text = format!("{text}[hessian]\n{}", key(&doc["coordinates"]["vectors"]));
    let mut config = Config::parse(&text, &dir).unwrap();
    let output = common::fresh_output("nevpt2_sc_nh3_refusal");
    config.output = Some(output.clone());
    let Err(error) = run(config, Backing::Real) else {
        panic!("the SC Hessian of {CASE} in its coordinates is refused");
    };
    println!("{CASE}: {error}");
    assert_eq!(error.kind, ErrorKind::Numerical, "{error}");
    let named = named_pairs(&error.message);
    println!("named pairs {named:?}");
    let failing: Vec<(usize, usize)> =
        serde_json::from_value(doc["sc"]["failing_pairs"].clone()).unwrap();
    assert_eq!(failing, [(7, 8), (8, 10), (8, 11)], "the golden's");
    for pair in &failing {
        assert!(named.contains(pair), "{pair:?} not named: {error}");
    }
    let irreps: Vec<String> = serde_json::from_value(doc["coordinates"]["irreps"].clone()).unwrap();
    let symmetric = doc["coordinates"]["irreps_order"][0].as_str().unwrap();
    for &(i, j) in &named {
        assert!(
            i < j && irreps[i] != symmetric && irreps[j] != symmetric,
            "({i}, {j}) outside the A″ × A″ off-diagonal block"
        );
    }
    let mut block: Vec<(usize, usize)> = (0..irreps.len())
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .filter(|&(i, j)| irreps[i] != symmetric && irreps[j] != symmetric)
        .collect();
    let mut sorted = named.clone();
    block.sort();
    sorted.sort();
    assert_eq!(block.len(), 10, "the A″ × A″ block's pairs");
    assert_eq!(sorted, block, "the whole block, each pair once");
    assert!(
        !output.join("hessian.json").exists(),
        "no Hessian, so no hessian.json"
    );
}
