//! `casscf_df_hessian` with no device (tier 3, `docs/casscf_hessian.md`,
//! "Steps", "What it holds"): water's CAS(4,4) in cc-pVDZ over
//! cc-pVDZ-JKFIT, the chain to the step built by hand (no table plans it
//! yet) and budgeted dry.
//!
//! - Unset, `[eri] mem_per_gpu` budgets and the derivative takes every
//!   atom in one run.
//! - At the plan's least it budgets, and a byte under it is refused
//!   `Unsupported` naming the key, before the SCF runs: the step demands
//!   its calls' least of the `eri` step.
//! - A `[casscf]` of two roots is refused `Unsupported`: a state average's
//!   root has no Hessian yet.

mod common;

use std::sync::Arc;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    CasscfDfHessianStep, CasscfStep, Config, CoreHamiltonianStep, EriStep, GuessStep,
    HessianShellStep, MainBus, MetricStep, OrthogonalizerStep, OverlapStep, ScfStep,
};

/// Water's CAS(4,4) at `[eri]`'s further keys `eri` and `[casscf]`'s
/// `casscf`, the chain to `casscf_df_hessian` budgeted dry.
fn dry(eri: &str, casscf: &str) -> Result<Plan<MainBus>> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}[casscf]\nncas = 4\nnelecas = 4\n{casscf}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
    config.output = None;
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(HessianShellStep)
        .add(CasscfDfHessianStep);
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Dry)?;
    let plan = dag.build(bus)?;
    plan.budget(&Executor::new(2))?;
    Ok(plan)
}

/// The plan's least `[eri] mem_per_gpu`, from the refusals' sizes.
fn least() -> u64 {
    let mut limit = 1;
    for _ in 0..4 {
        let Err(error) = dry(&format!("mem_per_gpu = {limit}\n"), "") else {
            return limit;
        };
        let text = error.to_string();
        let words: Vec<&str> = text.split_whitespace().collect();
        limit = (words.windows(2))
            .filter(|w| w[1].starts_with("bytes"))
            .filter_map(|w| w[0].parse::<u64>().ok())
            .max()
            .unwrap_or_else(|| panic!("a size in {error}"));
    }
    panic!("no least within four refusals: {limit}")
}

/// Unset, one run of every atom.
#[test]
fn unset_the_derivative_takes_every_atom_at_once() {
    let plan = dry("", "").unwrap();
    let atoms = plan.output(CasscfDfHessianStep).atoms();
    assert_eq!(atoms, plan.bus().shared().dims.n_atom);
}

/// The plan at its least budgets; a byte under it is refused naming the
/// key.
#[test]
fn an_eri_buffer_under_the_steps_least_is_refused() {
    let least = least();
    let plan = dry(&format!("mem_per_gpu = {least}\n"), "").unwrap();
    let atoms = plan.output(CasscfDfHessianStep).atoms();
    println!("the ERI buffer's least: {least} bytes, the derivative's runs of {atoms} atoms");
    let Err(error) = dry(&format!("mem_per_gpu = {}\n", least - 1), "") else {
        panic!("a byte under the least is refused");
    };
    println!("a byte under: {error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("[eri] mem_per_gpu"), "{error}");
}

/// Two roots, `Unsupported` naming the key.
#[test]
fn a_state_average_is_refused() {
    let Err(error) = dry("", "nroots = 2\n") else {
        panic!("a state average is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("[casscf] nroots = 2"), "{error}");
}
