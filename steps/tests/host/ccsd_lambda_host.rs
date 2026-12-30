//! `[ccsd]` with `[gradient]` and `[ccsd_lambda]` with no device (tier 3,
//! `docs/ccsd_gradient.md`, "Config", "What it holds"): the plan to
//! `ccsd_lambda` and its dry budget, and setup's refusals, each an
//! `Error` value from parsing, setup or a dry budget naming its key.
//!
//! - The plan holds `ccsd_lambda` (the whole chain's plan is
//!   `ccsd_gradient_host.rs`'s); its
//!   phases and heap charged from `fb-cc`'s lengths. The examples' budget
//!   and report lines are `steps/tests/data/dry/ccsd_gradient.budget.txt`'s
//!   and `ccsd_gradient.report.txt`'s (`examples/ccsd_gradient.toml`).
//! - A tolerance that is not a positive finite number and a
//!   `max_iterations` of 0, `InvalidConfig` naming the key.
//! - An unknown key, at its line.
//! - `[ccsd_lambda]` with no `[gradient]`, a table for a step the plan
//!   does not hold.
//! - A multiplicity above 1, `Unsupported` at `[molecule]`'s spin line, as
//!   `[mp2]` with `[gradient]` refuses it.
//! - A set `[ccsd] mem_per_gpu` the amplitudes take but Λ does not,
//!   `InvalidConfig` from `ccsd_lambda`'s `mem_budget` naming the key.

use crate::common;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::Bus;
use fb_steps::{CcsdLambdaStep, CcsdStep, Config, MainBus, Run, run};

/// Water's `[ccsd]` with `molecule` appended to `[molecule]` and `tables`
/// after `[eri]`.
fn text(molecule: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\n[ccsd]\n{tables}"
    )
}

/// Water's CCSD with `tables` appended, parsed and run on a dry budget.
fn dry(tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text("", tables), &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// `result`, refused, of `kind`, its message holding each of `holds`.
fn refused(result: Result<Run>, kind: ErrorKind, holds: &[&str]) {
    let Err(error) = result else {
        panic!("{holds:?} is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, kind, "{error}");
    for part in holds {
        assert!(error.message.contains(part), "{part}: {error}");
    }
}

/// `[ccsd]` with `[gradient]` plans the chain to `ccsd_lambda` and
/// budgets dry: oxygen's 1s frozen, every phase in one block, `B̃_vv`
/// resident; gpu0's device and pinned scratch declared, and on the heap
/// λ2 and `B̃_vv`'s exchanged copy among the step's.
#[test]
fn waters_gradient_plans_to_ccsd_lambda() {
    let run = dry("[gradient]\n").expect("water's Λ budgets");
    assert!(run.table.contains("ccsd_lambda"), "{}", run.table);
    let out = run.plan.output(CcsdLambdaStep);
    assert_eq!(out.widths(), ([4, 4, 116], true), "one block each");
    let ledger = run.plan.bus().ledger();
    let regions: Vec<_> = (ledger.regions().into_iter())
        .filter(|r| r.step == "ccsd_lambda")
        .map(|r| (r.gpu, r.kind == Kind::Pinned))
        .collect();
    assert_eq!(regions, [(0, false), (0, true)], "gpu0's device and pinned");
    // λ2, 4² 19² doubles, and B̃_vv twice, 116 × 19², are among the heap's.
    assert!(ledger.heap_total() >= 8 * (16 * 361 + 2 * 116 * 361));
}

/// A tolerance that is no positive finite number, and a `max_iterations`
/// of 0, refused naming the key.
#[test]
fn a_tolerance_that_is_not_positive_or_no_turn_is_refused() {
    for value in ["0.0", "-1e-9", "nan", "inf"] {
        refused(
            dry(&format!("[gradient]\n[ccsd_lambda]\ntolerance = {value}\n")),
            ErrorKind::InvalidConfig,
            &["[ccsd_lambda] tolerance", "not a positive finite number"],
        );
    }
    refused(
        dry("[gradient]\n[ccsd_lambda]\nmax_iterations = 0\n"),
        ErrorKind::InvalidConfig,
        &["[ccsd_lambda] max_iterations = 0"],
    );
}

/// An unknown key in `[ccsd_lambda]` is refused at its line.
#[test]
fn an_unknown_key_is_refused() {
    let text = text("", "[gradient]\n[ccsd_lambda]\ndiis_space = 4\n");
    let error = Config::parse(&text, &common::geometry("")).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error
            .message
            .starts_with("config:10: unknown field `diis_space`"),
        "{error}"
    );
}

/// `[ccsd_lambda]` with no `[gradient]` tunes a step the plan does not
/// hold, refused naming the table.
#[test]
fn ccsd_lambda_without_the_gradient_is_refused() {
    refused(
        dry("[ccsd_lambda]\ntolerance = 1e-10\n"),
        ErrorKind::InvalidConfig,
        &["[ccsd_lambda] is set", "ccsd_lambda"],
    );
}

/// A doublet with `[gradient]` is refused at setup, `Unsupported` at
/// `[molecule]`'s spin line.
#[test]
fn a_multiplicity_above_one_is_refused() {
    let text = text("charge = 1\nmultiplicity = 2\n", "[gradient]\n");
    let config = Config::parse(&text, &common::geometry("")).unwrap();
    let error = MainBus::setup(config, Backing::Dry).err().expect("refused");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        (error.message).starts_with("config:4: [molecule] multiplicity = 2: [ccsd]"),
        "{error}"
    );
}

/// A `[ccsd] mem_per_gpu` at the amplitudes' least, which `ccsd` takes,
/// is under Λ's, which holds λ beside them: refused by `ccsd_lambda`'s
/// `mem_budget`, `InvalidConfig` naming the key and the step.
#[test]
fn a_limit_the_amplitudes_take_but_lambda_does_not_is_refused() {
    let takes = |limit: u64, gradient: bool| {
        let tables = format!(
            "mem_per_gpu = {limit}\n{}",
            if gradient { "[gradient]\n" } else { "" }
        );
        dry(&tables)
    };
    // The amplitudes' least, by bisection over dry budgets.
    let (mut lo, mut hi) = (0u64, 1u64 << 31);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if takes(mid, false).is_ok() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert!(takes(hi, false).is_ok(), "ccsd alone at its least");
    refused(
        takes(hi, true),
        ErrorKind::InvalidConfig,
        &["[ccsd] mem_per_gpu", "ccsd_lambda"],
    );
    assert!(
        dry("[gradient]\n").unwrap().plan.output(CcsdStep).frozen() == 1,
        "the default grant holds both"
    );
}
