//! `mp2_hessian_response` with no device (tier 3, `docs/mp2_hessian.md`,
//! "What it holds"): the step planned and budgeted dry on water, and its
//! plan's refusal by name, an `Error` value from a dry budget. Each case
//! builds the graph itself under `[mp2]` with `[hessian]`, the step's
//! own chain without the `mp2_hessian` step after it.
//!
//! - Water with its core frozen: the step in the budget's table, and its
//!   seven stacks, `7 n_mo² 3 n_atom` doubles, and `mp2_response`'s
//!   `G(P_AO)` charged to the heap beyond the plan without it.
//! - The step in a graph under `[mp2]` with `[gradient]`, whose
//!   `hessian_response` keeps no whole stacks: `InvalidConfig` naming
//!   `"mp2_hessian"`.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Config, CoreHamiltonianStep, EriStep, GuessStep, HessianResponseStep, HessianShellStep,
    MainBus, MetricStep, MoStoreStep, Mp2DensityStep, Mp2HessianAmplitudesStep,
    Mp2HessianResponseStep, Mp2LagrangianStep, Mp2PairsStep, Mp2ResponseStep, Mp2Step,
    OrthogonalizerStep, OverlapStep, ScfStep,
};

/// Water's config in cc-pVDZ / cc-pVDZ-JKFIT under `[mp2]` with `[hessian]`, `tables` after `[scf]`.
fn config(tables: &str) -> Config {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \
         \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[mp2]\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config
}

/// The tables of a plan with the step.
const TABLES: &str = "[hessian]\n[mp2_hessian_amplitudes]\n[mp2_hessian_response]\n";

/// The plan of `config`, the chain to the SCF, the Hessian's response, the
/// gradient's chain to the Z-vector, the amplitudes' loop and, with
/// `step`, the step, budgeted dry.
fn dry(config: Config, step: bool) -> Result<Plan<MainBus>> {
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(HessianShellStep)
        .add(HessianResponseStep)
        .add(Mp2PairsStep)
        .add(Mp2Step)
        .add(Mp2DensityStep)
        .add(Mp2LagrangianStep)
        .add(Mp2ResponseStep)
        .add(Mp2HessianAmplitudesStep);
    if step {
        dag.add(Mp2HessianResponseStep);
    }
    let plan = dag.build(MainBus::setup(config, Backing::Dry)?)?;
    plan.budget(&executor)?;
    Ok(plan)
}

/// The error of `result`, which is refused.
fn refused(what: &str, result: Result<Plan<MainBus>>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

/// Water's plan budgets dry with the step: the step planned, its seven
/// stacks of `n_mo² 3 n_atom` doubles and `G(P_AO)` charged beyond the plan
/// without it.
#[test]
fn waters_step_plans_and_budgets_its_stacks() {
    let plan = dry(config(TABLES), true).expect("water's plan budgets");
    let table = plan.bus().ledger().table();
    assert!(table.contains("mp2_hessian_response"), "{table}");
    let dims = &plan.bus().shared().dims;
    let (n, x) = (dims.n_ao, 3 * dims.n_atom);
    assert_eq!((n, x), (24, 9));
    // A dry budget allocates nothing: the part is charged, not made.
    assert!(plan.output(Mp2HessianResponseStep).total().is_empty());
    let without = dry(config(TABLES), false).unwrap();
    let (with, without) = (
        plan.bus().ledger().heap_total(),
        without.bus().ledger().heap_total(),
    );
    assert!(
        with - without >= (7 * n * n * x * 8) as u64,
        "the seven stacks are charged: {with} against {without}"
    );
}

/// The step in a graph whose config does not plan it, `[mp2]` with
/// `[gradient]` and no `[hessian]`: `InvalidConfig` naming the tables
/// that plan it.
#[test]
fn the_step_unplanned_is_refused_by_name() {
    let unplanned = config("[gradient]\n[mp2_hessian_amplitudes]\n[mp2_hessian_response]\n");
    let error = refused("unplanned", dry(unplanned, true));
    assert!(
        error
            .to_string()
            .contains("the mp2_hessian_response step runs under [mp2] with [hessian]"),
        "{error}"
    );
}
