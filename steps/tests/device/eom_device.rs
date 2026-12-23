//! `[eom]` on a card (tier 4, `docs/eom_ccsd.md`, "The bars"): the lowest
//! four singlet ω against PySCF's `EOMEESinglet` over the SCF's own fit,
//! `fb-cc`'s `tests/data/eom_ccsd.json` (written by its
//! `eom_ccsd_reference.py` over the tree's own basis documents), on its
//! water with every electron (`h2o_ccpvdz`), cc-pVDZ over cc-pVDZ-JKFIT,
//! the chain run; and the vectors' round trip. Its formaldehyde with the
//! cores frozen is `fb-cc`'s `tests/eom_device.rs`, the solve over a
//! committed MO store. Each case loads its SCF and its CCSD from
//! its committed run directory (`common::loaded`), the CCSD's at the
//! case's `frozen_core`, its update stopped at 1e-10 as the case's
//! `amplitude_tolerance` asks, and runs `mo_store` and `eom` at the
//! `[eom]` keys the case records: `tolerance` 1e-9, 4 roots.
//!
//! **The bars, by analysis, one run.**
//!
//! - **Against PySCF, 1e-8 Eh** on each ω: a converged ω is within its
//!   residual times the root's condition of the operator's, 1e-9 times a
//!   condition under 10 here, and the reference stopped at amplitudes of
//!   1e-10 and a Davidson of 1e-10, through which ω moves at first order;
//!   the tree's B meets PySCF's to 1e-10 of its largest element
//!   (`chain_device.rs`, `waters_b_matches_pyscf`).
//! - **`eom.json`** holds the four roots, ω ascending.
//! - **The round trip, exactly**: `eom.json` and the vectors written, then
//!   loaded by a second run with no iteration, its ω the first's bit for
//!   bit, since `eom.json` writes each ω in its shortest round-trip form.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{CcsdStep, Config, EomStep, Run, run};
use serde_json::Value;

/// The bar on ω against PySCF, hartree.
const BAR: f64 = 1e-8;

/// `fb-cc`'s `eom_ccsd.json`, from this test's data (a steps test reads a
/// method crate's data, never the reverse).
const EOM_CCSD: &str = "../../../cc/gpu/tests/data/eom_ccsd.json";

/// The case `name` of `eom_ccsd.json`.
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data(EOM_CCSD)).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The case's config: its SCF loaded from its run directory, and the
/// `[ccsd]` and `[eom]` keys it records.
fn config(case: &Value) -> Config {
    let mut tables = String::new();
    for table in ["ccsd", "eom"] {
        tables.push_str(&format!("[{table}]\n"));
        for (key, value) in case["config"][table].as_object().unwrap() {
            tables.push_str(&format!("{key} = {value}\n"));
        }
    }
    common::loaded(case["run"].as_str().unwrap(), &tables)
}

/// `config` run on the card, timed.
fn ran(config: Config) -> Run {
    let start = std::time::Instant::now();
    let run = run(config, Backing::Real).expect("the EOM-CCSD calculation runs");
    {
        let (ccsd, eom) = (run.plan.output(CcsdStep), run.plan.output(EomStep));
        println!(
            "ccsd {} iterations, eom {} iterations, in {:.1?}",
            ccsd.iterations(),
            eom.iterations(),
            start.elapsed()
        );
    }
    run
}

/// `eom.json` of the run directory `dir`: its ω, root by root.
fn written(dir: &std::path::Path) -> Vec<f64> {
    let text = std::fs::read_to_string(dir.join("eom.json")).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    (json["roots"].as_array().unwrap().iter())
        .map(|root| root["omega"].as_f64().unwrap())
        .collect()
}

/// The reference case `name`: each ω at [`BAR`], `eom.json`'s roots
/// ascending.
fn check(name: &str) {
    let _card = common::hold_the_card();
    let case = case(name);
    let mut config = config(&case);
    config.output = Some(common::fresh_output(&format!("eom_{name}")));
    let run = ran(config);
    assert!(run.loaded("ccsd"), "the CCSD is the run directory's");
    let out = run.plan.output(EomStep);
    let ccsd = run.plan.output(CcsdStep);
    assert_eq!(ccsd.frozen() as u64, case["frozen"].as_u64().unwrap());
    let want: Vec<f64> = (case["omega"].as_array().unwrap().iter())
        .map(|w| w.as_f64().unwrap())
        .collect();
    assert_eq!(out.omega().len(), want.len());
    for (k, (got, want)) in out.omega().iter().zip(&want).enumerate() {
        let miss = (got - want).abs();
        println!(
            "{name} root {}: ω {got:.12} against {want:.12}, {miss:.1e}; |r| {:.1e}, singles \
             weight {:.4}",
            k + 1,
            out.residual_norms()[k],
            out.singles_weight(k)
        );
        assert!(miss <= BAR, "{name} root {}: {got} against {want}", k + 1);
    }
    let dir = run.plan.bus().shared().config.output.clone().unwrap();
    let omega = written(&dir);
    assert_eq!(omega.len(), 4, "eom.json's roots");
    assert!(
        omega.windows(2).all(|w| w[0] <= w[1]),
        "{omega:?} ascending"
    );
}

/// Water in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_all_electrons_matches_pyscf() {
    check("h2o_ccpvdz");
}

/// The vectors written, then loaded by a second run, `input` the first's
/// output: no iteration, and every ω and vector the first's bit for bit.
///
/// Slow (`docs/testing.md`, "Slow cases"): the EOM chain run twice, to write
/// and to load; `water_with_all_electrons_matches_pyscf` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_round_trip_with_no_iteration() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let case = case("h2o_ccpvdz");
    let mut writes = config(&case);
    writes.options_mut::<EomStep>().write = Some(true);
    // The second run loads its CCSD from this run's output.
    writes.options_mut::<CcsdStep>().write = Some(true);
    writes.output = Some(common::fresh_output("eom_written"));
    let first = ran(writes);
    let dir = first.plan.bus().shared().config.output.clone().unwrap();
    let mut loads = config(&case);
    loads.input = Some(dir);
    loads.options_mut::<EomStep>().load = true;
    loads.output = Some(common::fresh_output("eom_loaded"));
    let second = run(loads, Backing::Real).expect("the load runs");
    assert!(second.loaded("eom"), "the roots are the files'");
    let (a, b) = (first.plan.output(EomStep), second.plan.output(EomStep));
    assert_eq!(b.iterations(), a.iterations(), "the record's count");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a.omega()), bits(b.omega()));
    assert_eq!(bits(a.residual_norms()), bits(b.residual_norms()));
    assert_eq!(bits(a.r1()), bits(b.r1()));
    assert_eq!(bits(a.r2()), bits(b.r2()));
}
