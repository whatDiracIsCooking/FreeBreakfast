//! `mp2_hessian_response` with no device (tier 3, `docs/mp2_hessian.md`,
//! "What it holds"): the step planned and budgeted dry on water, and its
//! plan's refusals by name, an `Error` value from a dry budget. Each case
//! builds the graph itself, `[mp2_hessian_amplitudes]` and
//! `[mp2_hessian_response]` beside `calculation = "mp2_gradient"` and
//! `[hessian]` beside `[mp2]` standing in for `"mp2_hessian"`.
//!
//! - Water with its core frozen: the step in the budget's table, and its
//!   seven stacks, `7 n_mo² 3 n_atom` doubles, and `mp2_response`'s
//!   `G(P_AO)` charged to the heap beyond the plan without it.
//! - The step in a graph whose config lacks `[mp2_hessian_response]`:
//!   `InvalidConfig` naming the table.
//! - The step with no `[hessian]`, so `hessian_response` keeps no whole
//!   stacks: the step's refusal naming `[hessian]`.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's run"
)]

mod common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Config, CoreHamiltonianStep, EriStep, GuessStep, HessianResponseStep, HessianShellStep,
    HessianTable, MainBus, MetricStep, MoStoreStep, Mp2DensityStep, Mp2HessianAmplitudesStep,
    Mp2HessianResponseStep, Mp2LagrangianStep, Mp2PairsStep, Mp2ResponseStep, OrthogonalizerStep,
    OverlapStep, ScfStep,
};

/// Water's config in cc-pVDZ / cc-pVDZ-JKFIT under `calculation =
/// "mp2_gradient"`, `tables` after `[scf]`; then `[hessian]` at its
/// defaults when `hessian`, which parsing that calculation reads no line
/// of.
fn config(tables: &str, hessian: bool) -> Config {
    let text = format!(
        "calculation = \"mp2_gradient\"\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \
         \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.hessian = hessian.then(HessianTable::default);
    config
}

/// The tables of a plan with the step.
const TABLES: &str = "[mp2]\n[mp2_hessian_amplitudes]\n[mp2_hessian_response]\n";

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
    let plan = dry(config(TABLES, true), true).expect("water's plan budgets");
    let table = plan.bus().ledger().table();
    assert!(table.contains("mp2_hessian_response"), "{table}");
    let dims = &plan.bus().shared().dims;
    let (n, x) = (dims.n_ao, 3 * dims.n_atom);
    assert_eq!((n, x), (24, 9));
    // A dry budget allocates nothing: the part is charged, not made.
    assert!(plan.output(Mp2HessianResponseStep).total().is_empty());
    let without = dry(config(TABLES, true), false).unwrap();
    let (with, without) = (
        plan.bus().ledger().heap_total(),
        without.bus().ledger().heap_total(),
    );
    assert!(
        with - without >= (7 * n * n * x * 8) as u64,
        "the seven stacks are charged: {with} against {without}"
    );
}

/// The step in a graph whose config lacks `[mp2_hessian_response]`:
/// `InvalidConfig` naming the table.
#[test]
fn the_step_unplanned_is_refused_by_name() {
    let tables = "[mp2]\n[mp2_hessian_amplitudes]\n";
    let error = refused("unplanned", dry(config(tables, true), true));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error
            .message
            .contains("the mp2_hessian_response step runs beside calculation = \"mp2_gradient\"")
            && error.message.contains("[mp2_hessian_response]"),
        "{error}"
    );
}

/// The step with no `[hessian]`, whose `hessian_response` keeps no whole
/// stacks: refused, the step's own refusal among the budget's naming
/// `[hessian]`.
#[test]
fn the_step_with_no_hessian_table_is_refused_by_name() {
    let error = refused("no [hessian]", dry(config(TABLES, false), true));
    assert!(
        error.to_string().contains(
            "the mp2_hessian_response step runs beside calculation = \"mp2_gradient\" with \
             [mp2_hessian_response], [mp2_hessian_amplitudes] and [hessian] set"
        ),
        "{error}"
    );
}
