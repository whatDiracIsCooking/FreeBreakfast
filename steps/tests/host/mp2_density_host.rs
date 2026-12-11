//! `mp2_density`, `mp2_lagrangian` and `mp2_response` with no device
//! (tier 3, `docs/mp2_gradient.md`, "What it holds", "Config"): the three
//! steps planned and budgeted dry, and their plan's refusals, each an
//! `Error` value from a dry budget. Each case builds the graph of the
//! three itself, its config's `calculation` the `"mp2_gradient"` that sizes
//! the ERI buffer for them.
//!
//! - Water with its core frozen: the three steps in the budget's table,
//!   the density phase resident in one block, Γ_ia, the transposed Γ and
//!   the blocks' shares charged to the heap.
//! - `[mp2_response] tolerance` parsed, 1e-10 when absent, and one that
//!   is not a positive finite number refused by setup, `InvalidConfig`
//!   naming the key.
//! - A `[mp2] mem_per_gpu` that holds the pair phase and not the density
//!   phase, `InvalidConfig` from `mp2_density`'s `mem_budget` naming the
//!   key and the bytes.
//! - gly10's Γ_ia, 1.9 GB, beside its B_ia under a host cap of 2 GiB:
//!   `mp2_density`'s `mem_budget` refuses it by name, `Unsupported`, its
//!   bytes and the cap's in the message; and under 5 GiB, which holds the
//!   two, `mp2_lagrangian`'s refuses the transposed Γ the same way.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Config, CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep, Mp2DensityStep,
    Mp2LagrangianStep, Mp2PairsStep, Mp2ResponseStep, Mp2Step, OrthogonalizerStep, OverlapStep,
    ScfStep,
};

/// `xyz`'s config in cc-pVDZ / cc-pVDZ-JKFIT with `[scf]`, `eri` appended
/// to `[eri]` and `tables` after them, the tables present read; then
/// `[mp2]` with `[gradient]` set, which sizes the ERI buffer.
fn config(xyz: &str, eri: &str, tables: &str) -> Config {
    let text = format!(
        "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\naux_basis = \
         \"cc-pvdz-jkfit\"\n{eri}[scf]\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    if !config.written::<fb_steps::Mp2Step>() {
        config.set_table("mp2", "").unwrap();
    }
    config.set_table("gradient", "").unwrap();
    config
}

/// The plan of `config`, the chain to the SCF, `mp2_pairs`, `mp2` and the
/// three steps, budgeted dry.
fn dry(config: Config) -> Result<Plan<MainBus>> {
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(Mp2PairsStep)
        .add(Mp2Step)
        .add(Mp2DensityStep)
        .add(Mp2LagrangianStep)
        .add(Mp2ResponseStep);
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

/// Water's plan at the tables' defaults budgets dry: the three steps planned,
/// oxygen's 1s frozen, the density phase resident in one block, and on
/// the heap Γ_ia and its transposed copy, 116 × 4 × 19 doubles each,
/// beside B_ia.
#[test]
fn waters_steps_budget_with_the_core_frozen() {
    let plan = dry(config("h2o.xyz", "", "[mp2]\n")).expect("water's plan budgets");
    let table = plan.bus().ledger().table();
    assert!(
        table.contains("mp2_density")
            && table.contains("mp2_lagrangian")
            && table.contains("mp2_response"),
        "{table}"
    );
    let dims = &plan.bus().shared().dims;
    assert_eq!((dims.n_core, dims.n_beta, dims.eri.n_aux), (1, 5, 116));
    let out = plan.output(Mp2DensityStep);
    assert!(out.resident() && out.block_width() == 4, "one block");
    // A dry budget allocates nothing: the slabs are charged, not made.
    assert!(out.gamma().is_empty());
    assert!(plan.output(Mp2LagrangianStep).lagrangian().is_empty());
    let response = plan.output(Mp2ResponseStep);
    assert!(response.z().is_empty() && response.sweeps() == 0);
    let slab = 8 * 116 * 4 * 19;
    assert!(plan.bus().ledger().heap_total() >= 3 * slab);
    // The same plan without the two steps' slabs: B_ia alone.
    let mut energy = Dag::new();
    energy
        .add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(Mp2PairsStep)
        .add(Mp2Step);
    let bus = MainBus::setup(config("h2o.xyz", "", "[mp2]\n"), Backing::Dry).unwrap();
    let energy = energy.build(bus).unwrap();
    energy.budget(&Executor::new(2)).unwrap();
    let (with, without) = (
        plan.bus().ledger().heap_total(),
        energy.bus().ledger().heap_total(),
    );
    assert!(
        with - without >= 2 * slab,
        "Γ_ia and its transposed copy are charged: {with} against {without}"
    );
}

/// `[mp2_response] tolerance` is the Z-vector's stopping rule: 1e-10 when
/// absent, the value spelled when set, and a value that is not a positive
/// finite number refused by setup, `InvalidConfig` naming the key and its
/// line, whatever the plan.
#[test]
fn the_response_tolerance_is_parsed_and_a_non_positive_one_refused() {
    let default = config("h2o.xyz", "", "[mp2]\n");
    assert_eq!(default.options::<Mp2ResponseStep>().tolerance, 1e-10);
    let set = config("h2o.xyz", "", "[mp2]\n[mp2_response]\ntolerance = 1e-8\n");
    assert_eq!(set.options::<Mp2ResponseStep>().tolerance, 1e-8);
    dry(set).expect("a positive tolerance plans");
    for value in ["0.0", "-1e-10", "nan", "inf"] {
        let tables = format!("[mp2]\n[mp2_response]\ntolerance = {value}\n");
        let error = refused(value, dry(config("h2o.xyz", "", &tables)));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[mp2_response] tolerance = ")
                && error
                    .message
                    .contains("which is not a positive finite number")
                && error.message.starts_with("config:"),
            "{error}"
        );
    }
}

/// `[mp2] mem_per_gpu` at the pair phase's least, which setup takes, is
/// under the density phase's: `mp2_density`'s `mem_budget` refuses it,
/// naming the key, its value and the bytes the phase needs; that least
/// itself plans a streamed phase of one orbital a block.
#[test]
fn a_limit_under_the_density_phases_least_is_refused() {
    // Water, the core frozen: 116 aux, 4 occupied, 19 virtual.
    let pair = fb_mp2::PairPhase::least_bytes(116, 4, 19);
    let least = fb_mp2::DensityPhase::least_bytes(116, 4, 19);
    assert!(
        pair < least,
        "the density phase needs more: {pair}, {least}"
    );
    let error = refused(
        "the pair phase's least",
        dry(config(
            "h2o.xyz",
            "",
            &format!("[mp2]\nmem_per_gpu = {}\n", least - 1),
        )),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains(&format!(
            "[mp2] mem_per_gpu = {} holds no block of the density phase",
            least - 1
        )) && error.message.contains(&format!("need {least} bytes")),
        "{error}"
    );
    let plan = dry(config(
        "h2o.xyz",
        "",
        &format!("[mp2]\nmem_per_gpu = {least}\n"),
    ))
    .expect("the least");
    let out = plan.output(Mp2DensityStep);
    assert!(!out.resident() && out.block_width() == 1);
}

/// gly10's Γ_ia, 3606 aux functions × 114 active occupied × 579 virtual
/// orbitals, 1.9 GB: under a host cap of 2 GiB, which holds B_ia, it is
/// refused by `mp2_density`'s `mem_budget`, and under 5 GiB, which holds
/// the two, its transposed copy by `mp2_lagrangian`'s; each `Unsupported`
/// naming the slab, its bytes and the cap's.
#[test]
fn a_gamma_past_the_host_heap_is_refused() {
    let bytes = 8u64 * 3606 * 114 * 579;
    for (mib, what, copies) in [(2048u64, "Γ_ia", 2), (5120, "Γ_ia transposed", 3)] {
        let mut config = config("gly10.xyz", "", "[mp2]\n");
        config.resources.host_cap_mib = Some(mib);
        let error = refused(what, dry(config));
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert!(
            error.message.contains(&format!(
                "{what}, 3606 aux functions × 114 occupied × 579 virtual orbitals, takes {bytes} \
                 bytes of the host heap, the {copies} slabs of that size the plan then holds \
                 past the host cap's {}",
                mib << 20
            )),
            "{error}"
        );
    }
}

// No case sets `[eri] mem_per_gpu` under the Lagrangian's passes' least
// (`EriManager::lambda_fits`, which `mp2_lagrangian`'s `mem_budget` asks):
// the device bytes of a pass at one aux row are under the J/K pass's, the
// least setup itself refuses below (18.8 MB against 36.7 MB on gly10), so
// no config reaches that refusal today. `lambda_fits`' own doc example
// holds it.
