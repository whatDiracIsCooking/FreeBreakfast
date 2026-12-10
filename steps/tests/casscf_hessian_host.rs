//! The CASSCF Hessian's steps with no device (tier 3,
//! `docs/casscf_hessian.md`, "Steps", "Config", "What it holds"): water's
//! CAS(4,4) in cc-pVDZ over cc-pVDZ-JKFIT budgeted dry, the chain to
//! `casscf_df_hessian` built by hand for the step's own checks, and
//! `[hessian]` beside `[casscf]` through `plan` for the table's.
//!
//! - Unset, `[eri] mem_per_gpu` budgets and the derivative takes every
//!   atom in one run.
//! - At the plan's least it budgets, and a byte under it is refused
//!   `Unsupported` naming the key, before the SCF runs: the step demands
//!   its calls' least of the `eri` step.
//! - A state average's root at (0.7, 0.3), the chain with
//!   `casscf_response`, budgets; with `dynamic_weights_beta` it is refused
//!   `Unsupported` naming the key: a dynamically weighted root has no
//!   Hessian yet.
//! - `[hessian]` beside `[casscf]` plans `hessian_shell` and the three
//!   steps after `casscf`, and none of the DF-RHF Hessian's; beside it a
//!   `[casscf]` of two roots or with `dynamic_weights_beta` is refused at
//!   setup `Unsupported` naming the key, `[hessian]`'s `load` and `write`
//!   `InvalidConfig` naming `[casscf_hessian]`.

mod common;

use std::sync::Arc;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    CasscfDfHessianStep, CasscfResponseStep, CasscfStep, Config, CoreHamiltonianStep, EriStep,
    GuessStep, HessianShellStep, MainBus, MetricStep, OrthogonalizerStep, OverlapStep, ScfStep,
    plan,
};

/// Water's CAS(4,4) at `[eri]`'s further keys `eri` and `[casscf]`'s
/// `casscf`, the chain to `casscf_df_hessian` budgeted dry, with
/// `casscf_response` past one root.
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
    if config.options::<CasscfStep>().nroots > 1 {
        dag.add(CasscfResponseStep);
    }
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

/// A state average's root budgets; a dynamically weighted one is
/// refused, `Unsupported` naming the key.
#[test]
fn a_state_averages_root_budgets_and_a_dynamic_one_is_refused() {
    dry("", "nroots = 2\nweights = [0.7, 0.3]\n").expect("the plan budgets");
    let Err(error) = dry("", "nroots = 2\ndynamic_weights_beta = 3.0\n") else {
        panic!("a dynamically weighted root is refused");
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.contains("dynamic_weights_beta = 3"),
        "{error}"
    );
}

/// Water's CAS(4,4) with `[hessian]`, `[casscf]`'s further keys `casscf`
/// and the further tables `more`, planned through [`plan`] and budgeted
/// dry.
fn planned(casscf: &str, more: &str) -> Result<Plan<MainBus>> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[casscf]\nncas = 4\nnelecas = 4\n{casscf}\
         [hessian]\n{more}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
    config.output = None;
    let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
    plan.budget(&Executor::new(2))?;
    Ok(plan)
}

/// `[hessian]` beside `[casscf]` plans the CASSCF Hessian's steps alone.
#[test]
fn hessian_beside_casscf_plans_the_three_steps() {
    let plan = planned("", "terms = true\n").expect("the plan");
    let names: Vec<&str> = plan.edges().into_iter().map(|(n, _)| n).collect();
    println!("{names:?}");
    for step in [
        "hessian_shell",
        "casscf",
        "casscf_df_hessian",
        "casscf_hessian_response",
        "casscf_hessian",
    ] {
        assert!(names.contains(&step), "{step} is planned: {names:?}");
    }
    for step in ["df_hessian", "hessian_response", "hessian", "df_gradient"] {
        assert!(!names.contains(&step), "{step} is not: {names:?}");
    }
}

/// The refusals of the module's list, each by its kind and what it names.
#[test]
fn a_state_average_or_misplaced_files_beside_hessian_are_refused() {
    for (casscf, more, kind, names) in [
        (
            "nroots = 2\n",
            "",
            ErrorKind::Unsupported,
            "[casscf] nroots = 2",
        ),
        (
            "dynamic_weights_beta = 3.0\n",
            "",
            ErrorKind::Unsupported,
            "[casscf] dynamic_weights_beta = 3",
        ),
        (
            "",
            "write = true\n",
            ErrorKind::InvalidConfig,
            "[casscf_hessian]",
        ),
    ] {
        let Err(error) = planned(casscf, more) else {
            panic!("{casscf}{more} is refused");
        };
        println!("{error}");
        assert_eq!(error.kind, kind, "{error}");
        assert!(error.message.contains(names), "{error}");
    }
}
