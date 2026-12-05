//! `mp2_hessian_amplitudes` with no device (tier 3, `docs/mp2_hessian.md`,
//! "What it holds"): the step planned and budgeted dry on water, and each
//! of its plan's refusals by name, an `Error` value from a dry budget.
//! Each case builds the graph itself under `calculation = "mp2_hessian"`,
//! the step's own chain without the rest of the calculation's plan.
//!
//! - Water with its core frozen: the step in the budget's table, every
//!   atom in one batch at the default limits, and the batch's first-order
//!   `B_ia` and R^x, `9 n_aux n_act n_vir` doubles each, charged to the
//!   heap beyond the plan without the step.
//! - `[mp2] mem_per_gpu` at the step's least, one atom's first-order
//!   `B_ia` and the response phase's least: one atom a batch, whose two
//!   slabs are a third of the whole batch's (nothing of `3 n_atom n_aux
//!   n_act n_vir` is held: the slabs go with the batch); a byte under
//!   it, `InvalidConfig` naming the key, its value and the bytes.
//! - `[mp2] mem_per_gpu` where every atom's batch fits but leaves the
//!   phase narrow: the batch of the fewest phase tasks, one atom.
//! - The step in a graph under `calculation = "mp2_gradient"`:
//!   `InvalidConfig` naming `"mp2_hessian"`.
//! - `[eri] mem_per_gpu` a byte under the least of the calculation's
//!   calls, the fitted derivative transform's among them: `Unsupported`
//!   from `eri`'s budget naming the key, its value and the bytes.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's run"
)]

mod common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Calculation, Config, CoreHamiltonianStep, EriManager, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, Mp2DensityStep, Mp2HessianAmplitudesStep,
    Mp2PairsStep, Mp2Step, OrthogonalizerStep, OverlapStep, ScfStep,
};

/// Water's config in cc-pVDZ / cc-pVDZ-JKFIT under `calculation =
/// "mp2_hessian"`, `eri` appended to `[eri]` and `tables` after `[scf]`.
fn config(eri: &str, tables: &str) -> Config {
    let text = format!(
        "calculation = \"mp2_hessian\"\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \
         \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}[scf]\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config
}

/// The tables of a plan with the step: `[mp2]` with `mp2` in it, and
/// `[mp2_hessian_amplitudes]`.
fn tables(mp2: &str) -> String {
    format!("[mp2]\n{mp2}[mp2_hessian_amplitudes]\n")
}

/// The plan of `config`, the chain to the SCF, the Hessian's response, the
/// pairs, the density phase and, with `step`, the step, budgeted dry.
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
        .add(Mp2DensityStep);
    if step {
        dag.add(Mp2HessianAmplitudesStep);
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

/// Water, oxygen's 1s frozen: 116 aux functions, 4 active occupied and 19
/// virtual orbitals.
const SLAB: usize = 116 * 4 * 19;

/// The step's least `[mp2] mem_per_gpu` on water: one atom's first-order
/// `B_ia`, three of the slab, and the response phase's least.
fn least_mp2() -> usize {
    3 * 8 * SLAB + fb_mp2::ResponsePhase::least_bytes(116, 4, 19)
}

/// Water's plan at the tables' defaults budgets dry: the step planned,
/// every atom one batch, and the batch's first-order `B_ia` and R^x,
/// `9 n_aux n_act n_vir` doubles each, charged beyond the plan without it.
#[test]
fn waters_step_plans_and_budgets_every_atom_in_one_batch() {
    let plan = dry(config("", &tables("")), true).expect("water's plan budgets");
    let table = plan.bus().ledger().table();
    assert!(table.contains("mp2_hessian_amplitudes"), "{table}");
    let dims = &plan.bus().shared().dims;
    assert_eq!((dims.n_core, dims.n_beta, dims.eri.n_aux), (1, 5, 116));
    let out = plan.output(Mp2HessianAmplitudesStep);
    assert_eq!(out.atoms(), 3, "every atom in one batch");
    // A dry budget allocates nothing: the stacks are charged, not made.
    assert!(out.rows().is_empty() && out.y().is_empty());
    let without = dry(config("", &tables("")), false).unwrap();
    let (with, without) = (
        plan.bus().ledger().heap_total(),
        without.bus().ledger().heap_total(),
    );
    assert!(
        with - without >= 2 * 9 * 8 * SLAB as u64,
        "the batch's two slabs are charged: {with} against {without}"
    );
}

/// `[mp2] mem_per_gpu` at the step's least plans one atom a batch, the
/// batch's two slabs three coordinates each rather than nine; a byte
/// under it is refused by the step's `mem_budget`, `InvalidConfig` naming
/// the key, its value and the bytes.
#[test]
fn the_least_mp2_limit_holds_one_atom_and_a_byte_under_is_refused() {
    let least = least_mp2();
    let plan = dry(
        config("", &tables(&format!("mem_per_gpu = {least}\n"))),
        true,
    )
    .expect("the least plans");
    assert_eq!(plan.output(Mp2HessianAmplitudesStep).atoms(), 1);
    // The batch's first-order B_ia and R^x go with the batch, not the
    // molecule: at one atom a batch the heap holds six slabs fewer of each
    // than at every atom in one.
    let every = dry(config("", &tables("")), true).unwrap();
    let (one, all) = (
        plan.bus().ledger().heap_total(),
        every.bus().ledger().heap_total(),
    );
    assert!(
        all - one >= 2 * 6 * 8 * SLAB as u64,
        "the batch's slabs scale with the batch: {one} against {all}"
    );
    let error = refused(
        "a byte under the least",
        dry(
            config("", &tables(&format!("mem_per_gpu = {}\n", least - 1))),
            true,
        ),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains(&format!(
            "[mp2] mem_per_gpu = {} holds no batch of the mp2_hessian_amplitudes step",
            least - 1
        )) && error.message.contains(&format!("need {least} bytes")),
        "{error}"
    );
}

/// `[mp2] mem_per_gpu = 1000000` holds every atom's first-order `B_ia`
/// in one batch, 634,752 bytes, beside the phase's least, 125,832; but
/// what that batch leaves cuts the phase to one orbital a block and two
/// perturbations a pass, 20 tasks, where a batch of one atom leaves it
/// all four orbitals and the atom's three coordinates in one pass, three
/// batches of one task each. The step takes the batch of the fewest
/// tasks, one atom.
#[test]
fn the_batch_is_the_one_of_the_fewest_tasks_not_the_widest() {
    let limit = 1_000_000;
    assert!(9 * 8 * SLAB + fb_mp2::ResponsePhase::least_bytes(116, 4, 19) <= limit);
    let plan = dry(
        config("", &tables(&format!("mem_per_gpu = {limit}\n"))),
        true,
    )
    .expect("the limit plans");
    assert_eq!(plan.output(Mp2HessianAmplitudesStep).atoms(), 1);
}

/// The step in a graph whose config does not plan it, `calculation =
/// "mp2_gradient"` with `[hessian]` filled in: `InvalidConfig` naming
/// `"mp2_hessian"`.
#[test]
fn the_step_unplanned_is_refused_by_name() {
    let mut unplanned = config("", "[mp2]\n");
    unplanned.calculation = Some(Calculation::Mp2Gradient);
    let error = refused("unplanned", dry(unplanned, true));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error
            .message
            .contains("the mp2_hessian_amplitudes step runs under calculation = \"mp2_hessian\""),
        "{error}"
    );
}

/// `[eri] mem_per_gpu` a byte under the least of every call the
/// calculation's plan makes, the fitted derivative transform's
/// (`EriManager::transform_derivative_least` between the active occupied
/// orbitals and the virtuals) among them, and over setup's: `Unsupported`
/// naming the key and its value, before the manager is made. The largest
/// call is `hessian_response`'s batch of one atom since the derivative J/K
/// at P's least is a block of one column a factor (#2746), so that step's
/// own budget refuses it before `eri`'s fold does.
#[test]
fn an_eri_limit_under_the_plans_least_is_refused() {
    let bus = MainBus::setup(config("", &tables("")), Backing::Dry).unwrap();
    let (d, aux) = (&bus.shared().dims, bus.shared().aux.as_ref().unwrap());
    let (a, v) = (d.n_beta - 1, d.n_ao - d.n_beta);
    let least = common::mp2_hessian_least_eri(&config("", &tables("")), 1);
    let transform = EriManager::transform_derivative_least(&d.eri, aux, (a, v)).0 as u64;
    assert!(transform <= least && EriStep::least_mem_per_gpu(d, 2) < least);
    let eri = |limit: u64| config(&format!("mem_per_gpu = {limit}\n"), &tables(""));
    let error = refused("a byte under", dry(eri(least - 1), true));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    let named = format!("[eri] mem_per_gpu = {}:", least - 1);
    assert!(error.message.contains(&named), "{error}");
}
