//! `ccsd_lambda` on a card (tier 4, `docs/ccsd_gradient.md`, "The
//! bars"): the DF-CCSD multipliers of water in cc-pVDZ over cc-pVDZ-JKFIT,
//! with every electron (the frozen-core water's case is `fb-cc`'s
//! `tests/lambda_device.rs`, over the iteration itself, #3677), from its committed
//! run directory (`common::loaded`): the SCF converged to 1e-12 Eh and a
//! commutator of 1e-10 and the CCSD, its update stopped at 1e-10, tighter
//! than the cases' `amplitude_tolerance` 1e-9, each loaded (the round
//! trip's frozen-core water from `h2o_ccpvdz_fc`); then `mo_store` and
//! `ccsd_lambda` at its default `tolerance`, 1e-9.
//!
//! **The reference** is `fb-cc`'s `tests/data/ccsd_gradient.json`, PySCF's `solve_lambda`
//! over the same fitted integrals at those run directories' geometry,
//! stopped at an update of 1e-10 (`ccsd_gradient_reference.py`), whose
//! `l1_norm` and `l2_norm` are of PySCF's normalisation: λ is mapped to it
//! by "The decisions", `l1 = ½ λ1` and `l2 = (2 λ2 + λ2ᵀ) / 3`, `ᵀ`
//! exchanging a and b. `ccsd_gradient_terms.json`'s water, the dense
//! script's, is another geometry, with no run directory.
//!
//! **The bars, by analysis, one run.**
//!
//! - **Against PySCF, 1e-8** on each norm: the two solves' stopping
//!   points, 1e-9 each in the update's largest element, times ten.
//! - **Between placements, 1e-8** in λ's largest difference, two logical
//!   GPUs of one card and the narrowest blocks `[ccsd] mem_per_gpu`
//!   allows against the plain run, each converged to 1e-9: each slice is
//!   one task's and gpu0 adds in a fixed order, so only the stopping
//!   points differ. No bitwise check.
//! - **The round trip, exactly**: λ written, then loaded by a second run
//!   with no iteration, bit for bit.
//!
//! And where the step's `run` goes, by stage (`docs/ccsd_gradient.md`,
//! "Λ"; `docs/diagnostics.md`, "Scopes"): its rows, held to no bar; and
//! on one GPU its host waits, counted exactly: none in a turn past its
//! phases' rings and one an update.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, ScopeTime};
use fb_steps::{CcsdLambdaStep, CcsdStep, Config, Run, run};
use serde_json::Value;

/// The bar on λ's norms against PySCF's and between placements.
const BAR: f64 = 1e-8;
/// `[ccsd_lambda] tolerance`'s default, which each run stops at.
const TOLERANCE: f64 = 1e-9;

/// The case `name` of `fb-cc`'s `tests/data/ccsd_gradient.json` (a
/// steps test reads a method crate's data, never the reverse).
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data(
        "../../../cc/gpu/tests/data/ccsd_gradient.json",
    ))
    .unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// Water's chain to `ccsd_lambda` over its run directory, its SCF loaded,
/// `frozen` orbitals frozen, at the cases' tolerances.
fn lambda(frozen: usize) -> Config {
    common::ccsd_gradient(
        if frozen == 0 {
            "h2o_ccpvdz"
        } else {
            "h2o_ccpvdz_fc"
        },
        frozen,
    )
}

/// `config` run on the card, timed.
fn ran(config: Config) -> Run {
    let start = std::time::Instant::now();
    let run = run(config, Backing::Real).expect("the Λ iteration runs");
    {
        let out = run.plan.output(CcsdLambdaStep);
        let ([lambda, ladder, batch], resident) = out.widths();
        println!(
            "{} Λ iterations (CCSD {}) in {:.1?}; Λ blocks of {lambda} (B_vv resident: \
         {resident}), ladder blocks of {ladder}, density batches of {batch}; {:?}",
            out.iterations(),
            run.plan.output(CcsdStep).iterations(),
            start.elapsed(),
            out.convergence()
        );
        assert!(out.convergence().0 < TOLERANCE, "converged");
    }
    run
}

/// The Frobenius norm.
fn norm(x: &[f64]) -> f64 {
    x.iter().map(|y| y * y).sum::<f64>().sqrt()
}

/// λ mapped to PySCF's `l1` and `l2`, `(o, v)` orbitals.
fn pyscf(l1: &[f64], l2: &[f64], (o, v): (usize, usize)) -> (Vec<f64>, Vec<f64>) {
    let at = |i: usize, j: usize, a: usize, b: usize| b + v * (a + v * (j + o * i));
    let mut m2 = vec![0.0; l2.len()];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    m2[at(i, j, a, b)] = (2.0 * l2[at(i, j, a, b)] + l2[at(i, j, b, a)]) / 3.0;
                }
            }
        }
    }
    (l1.iter().map(|x| 0.5 * x).collect(), m2)
}

/// The case `name`, its λ's norms held to PySCF's at [`BAR`].
fn check(name: &str) {
    let _card = common::hold_the_card();
    let case = case(name);
    let frozen = case["frozen"].as_u64().unwrap() as usize;
    let run = ran(lambda(frozen));
    assert!(run.loaded("ccsd"), "the CCSD is the run directory's");
    let out = run.plan.output(CcsdLambdaStep);
    // The reference's `nocc` counts the active occupied orbitals.
    let o = case["nocc"].as_u64().unwrap() as usize;
    let v = case["nvir"].as_u64().unwrap() as usize;
    assert_eq!((out.l1().len(), out.l2().len()), (o * v, o * o * v * v));
    let (l1, l2) = pyscf(out.l1(), out.l2(), (o, v));
    for (what, got, key) in [("l1", norm(&l1), "l1_norm"), ("l2", norm(&l2), "l2_norm")] {
        let want = case[key].as_f64().unwrap();
        let miss = (got - want).abs();
        println!("{name} |{what}|: {got:.12} against {want:.12}, {miss:.1e}");
        assert!(miss <= BAR, "{name} |{what}|: {got} against {want}");
    }
}

/// Water in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_all_electrons_matches_pyscfs_lambda() {
    check("h2o_ccpvdz");
}

/// The least `[ccsd] mem_per_gpu` water's chain takes, by bisection over
/// dry budgets: the refusal below it.
fn least() -> u64 {
    let takes = |limit: u64| {
        let mut config = lambda(0);
        config.options_mut::<CcsdStep>().mem_per_gpu = Some(limit);
        config.output = None;
        run(config, Backing::Dry).is_ok()
    };
    let (mut lo, mut hi) = (0u64, 1u64 << 31);
    assert!(takes(hi), "2 GiB holds water");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if takes(mid) { hi = mid } else { lo = mid }
    }
    hi
}

/// Water's λ, every electron correlated, at `limit` on `devices`.
fn water(limit: Option<u64>, devices: &[i32]) -> (Vec<f64>, Run) {
    let mut config = lambda(0);
    config.options_mut::<CcsdStep>().mem_per_gpu = limit;
    config.resources.devices = devices.to_vec();
    let run = ran(config);
    let mut lam = run.plan.output(CcsdLambdaStep).l2().to_vec();
    lam.extend_from_slice(run.plan.output(CcsdLambdaStep).l1());
    (lam, run)
}

/// Two logical GPUs of one card, and one GPU at the least `[ccsd]
/// mem_per_gpu`, the Λ phase's blocks of one orbital with `B̃_vv`
/// streamed, against the plain one-GPU run at [`BAR`].
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"):
/// `water_with_all_electrons_matches_pyscfs_lambda` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_and_the_narrowest_blocks_give_the_plain_runs_lambda() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let (plain, run) = water(None, &[0]);
    assert!(run.plan.output(CcsdLambdaStep).widths().1, "B_vv resident");
    let least = least();
    for (what, limit, devices) in [
        ("two logical GPUs", None, &[0, 0][..]),
        ("the least grant", Some(least), &[0][..]),
    ] {
        let (found, run) = water(limit, devices);
        if limit.is_some() {
            let ([width, ..], resident) = run.plan.output(CcsdLambdaStep).widths();
            println!("[ccsd] mem_per_gpu = {least}: Λ blocks of {width}, resident {resident}");
            assert!(width == 1 && !resident, "the Λ phase at its least");
        }
        let miss = common::max_abs_difference(&found, &plain);
        println!("{what}: max |dλ| = {miss:.1e} from the plain run");
        assert!(miss <= BAR, "{what}: {miss:e}");
    }
}

/// λ written, then loaded by a second run, `input` the first's output: no
/// iteration, and λ and the record the first's bit for bit.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn lambda_round_trips_with_no_iteration() {
    let _card = common::hold_the_card();
    let mut config = lambda(1);
    config.options_mut::<CcsdLambdaStep>().write = Some(true);
    // The second run loads its CCSD from this run's output.
    config.options_mut::<CcsdStep>().write = Some(true);
    config.output = Some(common::fresh_output("ccsd_lambda_written"));
    let first = ran(config);
    let dir = first.plan.bus().shared().config.output.clone().unwrap();
    let mut config = lambda(1);
    config.input = Some(dir);
    config.options_mut::<CcsdLambdaStep>().load = true;
    config.output = Some(common::fresh_output("ccsd_lambda_loaded"));
    let second = run(config, Backing::Real).expect("the load runs");
    assert!(second.loaded("ccsd_lambda"), "λ is the files'");
    let (a, b) = (
        first.plan.output(CcsdLambdaStep),
        second.plan.output(CcsdLambdaStep),
    );
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a.l1()), bits(b.l1()));
    assert_eq!(bits(a.l2()), bits(b.l2()));
    assert_eq!(a.iterations(), b.iterations(), "the record's count");
    assert_eq!(a.convergence(), b.convergence(), "the record's update");
}

/// A Λ turn's stages on gpu0's thread, in order: gpu0's rows stay where g
/// is summed, so it brings nothing down.
const ON_GPU0: [&str; 4] = ["ladder", "lambda", "density", "lambda1"];

/// A Λ turn's stages on another GPU's thread, in order.
const ON_ANOTHER: [&str; 5] = ["ladder", "lambda", "density", "download", "lambda1"];

/// The `ccsd_lambda` step says where its `run` went: its rows `start`
/// once, a `turn` and an `update` each iteration; a turn's stages on
/// each GPU's thread and its `sum` on the step's; an update's `jacobi`,
/// `diis` and `download` on the step's; each parent holding its
/// children's time on one thread, and the three no more than the step's
/// `run`. Water on two logical GPUs of the card under `sync_stages`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_lambda_turn_reports_its_stages() {
    let _card = common::hold_the_card();
    let mut config = lambda(0);
    config.resources.devices = Vec::from([0, 0]);
    config.sync_stages = true;
    let run = ran(config);
    let iterations = run.plan.output(CcsdLambdaStep).iterations() as u64;
    assert!(iterations > 1, "the iteration takes more than one turn");
    let time = (run.steps.iter())
        .find(|t| t.name == "ccsd_lambda")
        .expect("ccsd_lambda ran");
    let total = |rows: &[&ScopeTime]| -> std::time::Duration { rows.iter().map(|r| r.total).sum() };
    let names = |rows: &[&ScopeTime]| -> Vec<&str> { rows.iter().map(|r| r.name).collect() };
    let under = |parent: Option<usize>, gpu: Option<usize>| -> Vec<&ScopeTime> {
        (time.scopes.iter())
            .filter(|r| r.parent == parent && r.gpu == gpu)
            .collect()
    };
    let at = |name: &str| -> usize {
        (time.scopes.iter())
            .position(|r| r.parent.is_none() && r.name == name)
            .unwrap_or_else(|| panic!("no top-level row {name}"))
    };
    let top = under(None, None);
    assert_eq!(names(&top), ["start", "turn", "update"], "the step's rows");
    let counts: Vec<u64> = top.iter().map(|r| r.count).collect();
    assert_eq!(counts, [1, iterations, iterations], "start, turns, updates");
    assert!(total(&top) <= time.run, "the step's rows within its run");

    let (turn, update) = (at("turn"), at("update"));
    let host = under(Some(turn), None);
    assert_eq!(names(&host), ["sum"], "a turn's step-thread stages");
    for (gpu, want) in [(0, &ON_GPU0[..]), (1, &ON_ANOTHER[..])] {
        let on = under(Some(turn), Some(gpu));
        assert_eq!(names(&on), want, "a turn's stages on GPU {gpu}");
        assert!(
            on.iter().all(|r| r.count == iterations),
            "each closed once a turn on GPU {gpu}"
        );
        assert!(
            total(&host) + total(&on) <= top[1].total,
            "a turn holds its stages on GPU {gpu}"
        );
    }
    let stages = under(Some(update), None);
    assert_eq!(
        names(&stages),
        ["jacobi", "diis", "download"],
        "an update's stages"
    );
    assert!(
        stages.iter().all(|r| r.count == iterations),
        "each closed once an update"
    );
    assert!(total(&stages) <= top[2].total, "an update holds its stages");
    println!(
        "ccsd_lambda: run {:.3?} over {iterations} iterations, its rows {:.3?}",
        time.run,
        total(&top)
    );
}

/// On one GPU a Λ turn makes no host wait of its own past its phases'
/// rings (`docs/ccsd_gradient.md`, "Λ"): the turn's waits are its
/// GPU-thread stages', the rings' inside them, its `sum` makes none, and
/// an update makes one, its `download`'s read of the update, λ, the ring's
/// flag and g1's upload. A row's `syncs` are the process's
/// (`fb_core_gpu::flow::ScopeTime::syncs`), so the counts are exact only
/// while no other step runs: the case asserts that no other step of the
/// chain overlaps `ccsd_lambda` in time, which the chain's DAG gives, every
/// other step reading it or read by it. Water on one GPU, `sync_stages`
/// off, whose own syncs a row would count.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_gpus_lambda_turn_waits_only_in_its_rings() {
    let _card = common::hold_the_card();
    let mut config = lambda(0);
    config.resources.devices = Vec::from([0]);
    let run = ran(config);
    let iterations = run.plan.output(CcsdLambdaStep).iterations() as u64;
    let time = (run.steps.iter())
        .find(|t| t.name == "ccsd_lambda")
        .expect("ccsd_lambda ran");
    for other in run.steps.iter().filter(|t| t.name != "ccsd_lambda") {
        assert!(
            other.ended <= time.began || time.ended <= other.began,
            "step '{}' ran beside ccsd_lambda, so the process's syncs are not its alone",
            other.name
        );
    }
    let rows = &time.scopes;
    let at = |parent: Option<usize>, name: &str| -> usize {
        (rows.iter())
            .position(|r| r.parent == parent && r.gpu.is_none() && r.name == name)
            .unwrap_or_else(|| panic!("no row {name} under {parent:?}"))
    };
    let (turn, update) = (at(None, "turn"), at(None, "update"));
    let (sum, download) = (at(Some(turn), "sum"), at(Some(update), "download"));
    let stages: u64 = (rows.iter())
        .filter(|r| r.parent == Some(turn))
        .map(|r| r.syncs)
        .sum();
    println!(
        "ccsd_lambda on one GPU, {iterations} iterations: a turn's waits {}, its stages' {stages}, \
         its sum's {}; an update's {}, its download's {}",
        rows[turn].syncs, rows[sum].syncs, rows[update].syncs, rows[download].syncs
    );
    assert_eq!(rows[sum].syncs, 0, "the sum waits on nothing");
    assert_eq!(rows[turn].syncs, stages, "a turn waits only in its stages");
    assert_eq!(rows[update].syncs, iterations, "one wait an update");
    assert_eq!(
        rows[download].syncs, iterations,
        "the update's wait is its read"
    );
}
