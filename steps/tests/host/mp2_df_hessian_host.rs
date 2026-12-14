//! `mp2_df_hessian` with no device (tier 3, `docs/mp2_hessian.md`,
//! "Steps", "What it holds"): the step planned and budgeted dry beside
//! the gradient's chain, and its refusals, each an `Error` value.
//!
//! - Water with its core frozen under `[mp2]` with `[hessian]`: the
//!   step in a `Dag` of its own after the gradient's chain, the cross
//!   sides requested of `df_gradient` by hand as the sum would, and
//!   the budget charges MP2's `df_gradient`'s store and partner with the
//!   sides kept for it, `2 n_aux n_occ n_mo + n_aux n_act n_vir` doubles
//!   each, and the step's eight terms and their sum.
//! - The budget refuses the step under `[mp2]` with `[gradient]`,
//!   whose MP2's `df_gradient` keeps nothing for it, naming the calculation.
//! - The budget refuses gly10's store and partner with the kept sides past
//!   a 16 GiB host cap, which holds them without, naming the cross sides
//!   and the bytes.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;
use std::marker::PhantomData;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Config, CoreHamiltonianStep, DfGradient, EriStep, GuessStep, MainBus, MetricStep, Mp2,
    Mp2DensityStep, Mp2DfHessianStep, Mp2LagrangianStep, Mp2PairsStep, Mp2ResponseStep, Mp2Step,
    OrthogonalizerStep, OverlapStep, ScfStep, Terms, plan,
};

/// `xyz`'s `[mp2]` with `[hessian]` in cc-pVDZ / cc-pVDZ-JKFIT with
/// its 1s cores frozen, `tables` after `[eri]`.
fn text(xyz: &str, tables: &str) -> String {
    format!(
        "[mp2]\n[hessian]\n[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \
         \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    )
}

/// The config of `text`, writing nothing.
fn config(text: &str) -> Result<Config> {
    let mut config = Config::parse(text, &common::geometry(""))?;
    config.output = None;
    Ok(config)
}

/// The gradient's chain and `mp2_df_hessian`, a `Dag` of their own over
/// `config` with `df_gradient`'s cross sides requested by hand, as
/// `mp2_hessian` would, budgeted dry.
// FULL CHAIN: the step's host case builds the gradient's chain and the step itself, dry, without the rest of the calculation's plan.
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
        .add(Mp2ResponseStep)
        .add(DfGradient::<Mp2>(PhantomData))
        .add(Mp2DfHessianStep)
        .request(
            DfGradient::<Mp2>(PhantomData),
            Terms {
                terms: false,
                cross_sides: true,
            },
        );
    let plan = dag.build(MainBus::setup(config, Backing::Dry)?)?;
    plan.budget(&executor)?;
    Ok(plan)
}

/// The error of `result`, which is refused.
fn refused<T>(what: &str, result: Result<T>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

/// Water's step planned and budgeted dry after the chain, and the kept
/// sides charged.
#[test]
fn waters_explicit_part_is_planned_and_budgeted() {
    let config = config(&text("h2o.xyz", "[mp2_df_hessian]\n")).unwrap();
    assert!(!config.writes("mp2_df_hessian"));
    let plan = dry(config).expect("water's plan budgets");
    let steps: Vec<&str> = plan.edges().into_iter().map(|(name, _)| name).collect();
    assert!(steps.contains(&"mp2_df_hessian"), "{steps:?}");
    let dims = &plan.bus().shared().dims;
    let (q, o, n) = (dims.eri.n_aux, dims.n_beta, dims.n_ao);
    let (a, v) = (o - 1, n - o);
    assert_eq!((q, o, n), (116, 5, 24));
    // A dry budget allocates nothing: the slabs are charged, not made.
    assert!(plan.output(Mp2DfHessianStep).total().is_empty());
    let kept = 8 * (2 * q * o * n + q * a * v) as u64;
    let terms = 8 * 9 * (9 * 9) as u64;
    assert!(plan.bus().ledger().heap_total() >= 2 * kept + terms);
}

/// The step under `[mp2]` with `[gradient]` and no `[hessian]` is
/// refused, naming the tables that plan it: MP2's `df_gradient` keeps
/// nothing for it.
#[test]
fn the_step_under_another_request_is_refused() {
    let text = text("h2o.xyz", "").replace("[hessian]\n", "[gradient]\n");
    let error = refused("mp2_gradient", dry(config(&text).unwrap()));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("runs under [mp2] with [hessian]"),
        "{error}"
    );
}

/// gly10's store and partner with the kept sides past a 16 GiB host cap,
/// which holds them without (`mp2_gradient_steps_host.rs` holds the
/// gradient's at 9 GiB): `Unsupported`, naming the cross sides, the
/// slabs' bytes and the cap's. The calculation's own plan, since the
/// refusal is MP2's `df_gradient`'s.
#[test]
fn the_kept_sides_past_the_host_heap_are_refused() {
    let mut config = config(&text("gly10.xyz", "[mp2_df_hessian]\n")).unwrap();
    config.resources.host_cap_mib = Some(16 << 10);
    let executor = Executor::new(config.resources.host_task_threads);
    let budgeted = MainBus::setup(config, Backing::Dry)
        .and_then(plan)
        .and_then(|plan| plan.budget(&executor));
    let error = refused("gly10's kept sides", budgeted);
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    let (q, o, n, a, v) = (3606u64, 155, 734, 114, 579);
    let bytes = 8 * (2 * (2 * q * o * n + q * a * v) + 3 * q * a * v);
    assert!(
        error.message.contains(&format!(
            "the gradient's store and its partner, with c and L⁻ᵀ T D̄ kept for the \
             Hessian's cross sides, {q} aux functions × {o} occupied × {n} orbitals each, take \
             {bytes} bytes of the host heap with B_ia, Γ_ia and its transposed copy, past the \
             host cap's {}",
            16u64 << 30
        )),
        "{error}"
    );
}
