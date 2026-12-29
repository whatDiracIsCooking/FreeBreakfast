//! A PC-QD state's Hessian at `[hessian] pc_floor`
//! (`docs/nevpt2_hessian.md`, "PC"): the QD Lagrangian's walks, term
//! (ii)'s couplings and the product all at one floor, the config's.
//!
//! `h4_631g_sa2`'s QD state 0 (6-31G / cc-pVDZ-JKFIT, CAS(2,2), two equal
//! weights) at the default floor, 1e-10, against the same chain at
//! `pc_floor = 0`, in one process, slow. Every class of every ket keeps a
//! metric at or past 1e-10 of its largest there (`hessian.json`'s
//! `ket_kept`, the fixture case's), so the floor drops no mode the
//! round-off cut keeps; each class's dropped count, `nevpt2_response.json`'s,
//! is the same at both floors, and the Hessian with each of its parts
//! is the floor-0 run's.
//!
//! **The bar, by analysis, one run:** the two runs take the same modes and
//! the same arithmetic, the floor a comparison alone; what is left between
//! them is the two plans' rounding in one process, which on the gfx1200 is
//! about 1e-10 of the largest element of unchanged code's results.
//! Each part and the total within 1e-9 of the total's largest element,
//! that rounding's bar, and its worst printed.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use std::marker::PhantomData;

use fb_core::primitives::max_abs;
use fb_steps::{Casscf, Config, Hessian, run};

/// Two plans' rounding of the same arithmetic in one process, relative
/// to the total's largest element.
const SAME: f64 = 1e-9;
/// The floor PC's `[hessian] pc_floor` defaults to.
const DEFAULT_FLOOR: f64 = 1e-10;

/// What a run leaves that the case reads: the total, the parts by name,
/// `hessian.json` and `nevpt2_response.json`.
struct Ran {
    total: Vec<f64>,
    terms: Vec<(&'static str, Vec<f64>)>,
    record: serde_json::Value,
    response: serde_json::Value,
}

/// One run of `h4_631g_sa2`'s PC-QD state 0 under `[hessian]` `floor`
/// (a `pc_floor` line, or none) into `output`.
// FULL CHAIN: these fixtures' SCF and CASSCF take 0.07 to 0.32 s a run
// (gfx1200, release), and each has at most two push cases or three slow
// ones: a run directory's guard, about 0.6 s, costs what they save.
fn h4_state_zero(floor: &str, output: &str) -> Ran {
    let dir = common::data("nevpt2_hessian");
    let text = std::fs::read_to_string(dir.join("h4_631g_sa2.toml")).unwrap();
    let text = format!(
        "{text}contraction = \"pc\"\n[hessian]\nroot = 0\nterms = true\n{floor}\
         [nevpt2_response]\nwrite = true\n"
    );
    let mut config = Config::parse(&text, &dir).unwrap();
    let output = common::fresh_output(output);
    config.output = Some(output.clone());
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the PC-QD state's run");
    println!(
        "h4_631g_sa2 PC-QD state 0 ({}) ran in {:.1} s",
        floor.trim(),
        started.elapsed().as_secs_f64()
    );
    let out = ran.plan.output(Hessian::<Casscf>(PhantomData));
    let terms = out.terms().map(|(name, p)| (name, p.to_vec())).collect();
    let read = |file: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(output.join(file)).unwrap()).unwrap()
    };
    Ran {
        total: out.total().to_vec(),
        terms,
        record: read("hessian.json"),
        response: read("nevpt2_response.json"),
    }
}

/// Each class's dropped count in `record`, `nevpt2_response.json`.
fn dropped(record: &serde_json::Value) -> Vec<u64> {
    (record["classes"].as_array().unwrap().iter())
        .map(|c| c["dropped"].as_u64().expect("PC's dropped count"))
        .collect()
}

/// `h4_631g_sa2`'s PC-QD state 0 at the default `pc_floor`, 1e-10, is its
/// run at `pc_floor = 0` where the floor drops nothing: the
/// records' `pc_floor` each run's, every ket's class kept 0 or at or past
/// 1e-10 at floor 0, the same dropped counts at both, and the total and
/// each part within 1e-9 of the total's largest element.
/// Slow: `nevpt2_hessian_device.rs`'
/// `the_pc_qd_hessian_of_skew_h3_plus_over_a_span_matches_the_reference_at_state_zero`
/// is its fast representative, the push gate's PC-QD chain.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_pc_qd_hessian_at_the_default_floor_is_floor_zeros_where_nothing_is_dropped() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let Ran {
        total: zero,
        terms: zero_terms,
        record: zero_record,
        response: zero_response,
    } = h4_state_zero("pc_floor = 0\n", "nevpt2_pc_qd_floor_zero");
    let Ran {
        total: floor,
        terms: floor_terms,
        record: floor_record,
        response: floor_response,
    } = h4_state_zero("", "nevpt2_pc_qd_floor_default");
    assert_eq!(zero_record["pc_floor"].as_f64(), Some(0.0), "floor 0's");
    assert_eq!(
        floor_record["pc_floor"].as_f64(),
        Some(DEFAULT_FLOOR),
        "the default's"
    );
    println!(
        "ket_kept at floor 0 {}, at 1e-10 {}",
        zero_record["ket_kept"], floor_record["ket_kept"]
    );
    for ket in zero_record["ket_kept"].as_array().unwrap() {
        for k in ket.as_array().unwrap() {
            let k = k.as_f64().expect("a kept a class");
            assert!(k == 0.0 || k >= DEFAULT_FLOOR, "kept {k:e} at floor 0");
        }
    }
    let (at_zero, at_floor) = (dropped(&zero_response), dropped(&floor_response));
    println!("dropped at floor 0 {at_zero:?}, at 1e-10 {at_floor:?}");
    assert_eq!(at_zero, at_floor, "the floor drops nothing more");
    let top = max_abs(&zero);
    let worst = common::max_abs_difference(&zero, &floor);
    println!(
        "total: max |H| {top:.6e}, max |H(1e-10) − H(0)| {worst:.2e}, {:.2e} of max |H|",
        worst / top
    );
    assert!(worst <= SAME * top, "total {worst:e} of {top:e}");
    assert_eq!(zero_terms.len(), floor_terms.len(), "the parts");
    for ((name, a), (other, b)) in zero_terms.iter().zip(&floor_terms) {
        assert_eq!(name, other, "the parts' order");
        let miss = common::max_abs_difference(a, b);
        println!(
            "{name}: max |P| {:.6e}, max |P(1e-10) − P(0)| {miss:.2e}",
            max_abs(a)
        );
        assert!(miss <= SAME * top, "{name}: {miss:e} of {top:e}");
    }
}
