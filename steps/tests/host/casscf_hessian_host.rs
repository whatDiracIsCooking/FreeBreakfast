//! The CASSCF Hessian's steps with no device (tier 3,
//! `docs/casscf_hessian.md`, "Steps", "Config", "What it holds"): water's
//! CAS(4,4) in cc-pVDZ over cc-pVDZ-JKFIT budgeted dry, the chain to
//! `DfHessian<Casscf>` built by hand for the step's own checks, and
//! `[hessian]` beside `[casscf]` through `plan` for the table's.
//!
//! - Unset, `[eri] mem_per_gpu` budgets and the derivative takes every
//!   atom in one run.
//! - At the plan's least it budgets, and a byte under it is refused
//!   `Unsupported` naming the key, before the SCF runs: the step demands
//!   its calls' least of the `eri` step. At decapentaene's `[hessian]`
//!   plan's least the CP batch's block's one J/K call is within it.
//! - A state average's root at (0.7, 0.3), the chain with
//!   `casscf_response`, budgets, and so does a dynamically weighted one,
//!   every root's stacks resident, whose one root's stacks past the host
//!   cap are refused naming the walk a root at a time.
//! - A state average of decapentaene's CAS(6,6) walks runs wider than two
//!   atoms and narrower than its atoms, `sa_terms`' scratch in
//!   `casscf_hessian_response` alone, and its plan's device total within
//!   a 10 GB card's cap.
//! - `[hessian]` beside `[casscf]` plans `hessian_shell` and the three
//!   steps after `casscf`, `df_hessian` the CASSCF's, and none of the
//!   DF-RHF Hessian's others; beside a
//!   state average `casscf_response` too, at distinct weights, at two
//!   equal ones, at a pair of equal weights beside a third and at
//!   `dynamic_weights_beta`; at one root `dynamic_weights_beta` changes
//!   nothing, and no `casscf_response` is planned. Two converged dynamic
//!   weights that agree are refused by `DfHessian<Casscf>`, not at setup:
//!   the weights are the run's. The field's columns, and the dipole
//!   derivative, are charged at any weights, (0.5, 0.5) and (0.4, 0.4,
//!   0.2) among them, and at `dynamic_weights_beta` (`docs/casscf_hessian.md`,
//!   "The dipole derivative").
//! - Refused, each naming what it found: `[casscf_hessian]`, folded into
//!   `[hessian]`, whose `load` and `write` are the CASSCF Hessian's,
//!   `InvalidConfig` naming `[hessian]`; a `[hessian] root` past
//!   the last root, other than `[gradient] root` beside it, or beside
//!   `[scf]` (the RHF Hessian), `InvalidConfig` naming the key; and a
//!   `[df_hessian] cross_pair_threshold`, whose screen is the SCF's
//!   occupied pairs', `InvalidConfig` naming `[casscf]`.

use std::marker::PhantomData;
use std::sync::Arc;

use fb_core::error_handling::{ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_integrals::df_eri::EriManager;
use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfResponseStep, CasscfStep, Config, CoreHamiltonianStep,
    DfHessian, EriStep, GuessStep, HessianShellStep, MainBus, MetricStep, OrthogonalizerStep,
    OverlapStep, PassSize, ScfStep, plan,
};

use crate::common;

/// Water's CAS(4,4) at `[eri]`'s further keys `eri` and `[casscf]`'s
/// `casscf`, the chain to `DfHessian<Casscf>` budgeted dry, with
/// `casscf_response` past one root.
fn dry(eri: &str, casscf: &str) -> Result<Plan<MainBus>> {
    dry_at(eri, casscf, None)
}

/// [`dry`] with no `[eri]` keys and the host cap at `mib` MiB.
fn dry_capped(casscf: &str, mib: u64) -> Result<Plan<MainBus>> {
    dry_at("", casscf, Some(mib))
}

/// [`dry`] at the host cap `mib` MiB, unset the default.
fn dry_at(eri: &str, casscf: &str, mib: Option<u64>) -> Result<Plan<MainBus>> {
    dry_of(("h2o.xyz", "ncas = 4\nnelecas = 4\n"), eri, casscf, mib)
}

/// [`dry_at`] of the molecule `xyz` and the active space `space`,
/// `[casscf]`'s keys before `casscf`.
fn dry_of(
    (xyz, space): (&str, &str),
    eri: &str,
    casscf: &str,
    mib: Option<u64>,
) -> Result<Plan<MainBus>> {
    let text = format!(
        "[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}[casscf]\n{space}{casscf}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
    config.output = None;
    config.resources.host_cap_mib = mib;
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
        .add(DfHessian::<Casscf>(PhantomData));
    if config.options::<CasscfStep>().nroots > 1 {
        dag.add(CasscfResponseStep).add(CasscfHessianResponseStep);
    }
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Dry)?;
    let plan = dag.build(bus)?;
    plan.budget(&Executor::new(2))?;
    Ok(plan)
}

/// The plan's least `[eri] mem_per_gpu`, from the refusals' sizes.
fn least() -> u64 {
    least_of(|eri| dry(eri, "").map(drop))
}

/// The least `[eri] mem_per_gpu` at which `budget`, given `[eri]`'s
/// further keys, budgets, from its refusals' sizes.
fn least_of(budget: impl Fn(&str) -> Result<()>) -> u64 {
    let mut limit = 1;
    for _ in 0..4 {
        let Err(error) = budget(&format!("mem_per_gpu = {limit}\n")) else {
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
    let atoms = plan.output(DfHessian::<Casscf>(PhantomData)).atoms();
    assert_eq!(atoms, plan.bus().shared().dims.n_atom);
}

/// The plan at its least budgets; a byte under it is refused naming the
/// key.
#[test]
fn an_eri_buffer_under_the_steps_least_is_refused() {
    let least = least();
    let plan = dry(&format!("mem_per_gpu = {least}\n"), "").unwrap();
    let atoms = plan.output(DfHessian::<Casscf>(PhantomData)).atoms();
    println!("the ERI buffer's least: {least} bytes, the derivative's runs of {atoms} atoms");
    let Err(error) = dry(&format!("mem_per_gpu = {}\n", least - 1), "") else {
        panic!("a byte under the least is refused");
    };
    println!("a byte under: {error}");
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("[eri] mem_per_gpu"), "{error}");
}

/// A state average's root budgets, and so does a dynamically weighted one,
/// every root's stacks resident under the host cap; one root's past it
/// are refused `Unsupported` naming the walk a root at a time, which the
/// step takes where every root's pass it and one root's do not
/// (`dynamic.rs`' own test of the choice).
#[test]
fn a_state_averages_root_and_a_dynamic_one_budget_and_past_the_host_cap_are_refused() {
    dry("", "nroots = 2\nweights = [0.7, 0.3]\n").expect("the plan budgets");
    let dynamic = "nroots = 2\ndynamic_weights_beta = 3.0\n";
    let plan = dry("", dynamic).expect("a dynamically weighted root budgets");
    let out = plan.output(DfHessian::<Casscf>(PhantomData));
    assert!(
        !out.walked(),
        "every root's stacks are resident under the cap"
    );
    drop(out);
    let Err(error) = dry_capped(dynamic, 0) else {
        panic!("one root's stacks past the host cap are refused");
    };
    // Every step's refusal is gathered; the step's names the walk.
    let text = error.to_string();
    println!("{text}");
    assert!(
        text.contains("with [casscf] dynamic_weights_beta one root's derivative stacks")
            && text.contains("walked a root at a time"),
        "{text}"
    );
}

/// A state average's run of atoms is the widest whose scratch, every
/// buffer the run carves a coordinate at a time with `sa_terms`' `3 s
/// n_aux n_mo²` among it, is within `[eri] mem_per_gpu`, not the
/// derivative J/K's alone: all-trans decapentaene C₁₀H₁₂ (22 atoms, 200
/// AOs, 976 aux functions), CAS(6,6) at (0.7, 0.3), whose every-atom run
/// held 19.2 GiB of it, walks narrower runs. `sa_terms`' w is
/// laid out in `casscf_hessian_response` alone, which reads it, so the
/// plan's device total, 5.04e9 bytes with it in `DfHessian<Casscf>` too,
/// is within 4,200 MiB, under the RTX 3080's default cap. Its
/// runs are wider than two atoms, 9 at the default `mem_per_gpu`: the
/// connection's R a chunk of the aux functions at a time, L_xλ's run its
/// own, and `casscf_hessian_response`'s walk laid out at L_xλ's run, so
/// its scratch is the same at any run of the derivative's.
#[test]
fn a_state_averages_run_of_atoms_fits_its_scratch() {
    let space = "ncas = 6\nnelecas = 6\nactive = [33, 34, 35, 36, 37, 42]\n";
    let plan = dry_of(
        ("decapentaene.xyz", space),
        "",
        "nroots = 2\nweights = [0.7, 0.3]\n",
        None,
    )
    .expect("the state average budgets");
    let n_atom = plan.bus().shared().dims.n_atom;
    let atoms = plan.output(DfHessian::<Casscf>(PhantomData)).atoms();
    let device = plan.bus().ledger().device_total(0);
    println!("runs of {atoms} of {n_atom} atoms; gpu0's device total {device} bytes");
    assert!(
        2 < atoms && atoms < n_atom,
        "runs of {atoms} of {n_atom} atoms"
    );
    assert!(device <= 4_200 << 20, "gpu0's device total {device} bytes");
}

/// Water's CAS(4,4) with `[hessian]`, `[casscf]`'s further keys `casscf`
/// and the further tables `more`, planned through [`plan`] and budgeted
/// dry.
fn planned(casscf: &str, more: &str) -> Result<Plan<MainBus>> {
    planned_from(&planned_text(casscf, more))
}

/// [`planned`]'s tables: water's CAS(4,4) at `casscf`, `[hessian]` at
/// `more`.
fn planned_text(casscf: &str, more: &str) -> String {
    format!("[casscf]\nncas = 4\nnelecas = 4\n{casscf}[hessian]\n{more}")
}

/// Water in cc-pVDZ over cc-pVDZ-JKFIT with the tables `tables`, planned
/// through [`plan`] and budgeted dry.
fn planned_from(tables: &str) -> Result<Plan<MainBus>> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
    config.output = None;
    let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
    plan.budget(&Executor::new(2))?;
    Ok(plan)
}

/// `[hessian]` beside `[casscf]` plans the CASSCF Hessian's steps alone,
/// its `hessian` `Hessian<Casscf>`, whose `write` is `[hessian]`'s.
#[test]
fn hessian_beside_casscf_plans_the_three_steps() {
    planned("", "write = false\n").expect("[hessian] write beside [casscf]");
    let plan = planned("", "terms = true\n").expect("the plan");
    let names: Vec<&str> = plan.edges().into_iter().map(|(n, _)| n).collect();
    println!("{names:?}");
    for step in [
        "hessian_shell",
        "casscf",
        "df_hessian",
        "casscf_hessian_response",
        "hessian",
    ] {
        assert!(names.contains(&step), "{step} is planned: {names:?}");
    }
    for step in [
        "hessian_response",
        "response_hessian",
        "df_gradient",
        "casscf_response",
    ] {
        assert!(!names.contains(&step), "{step} is not: {names:?}");
    }
    let one = planned("dynamic_weights_beta = 3.0\n", "").expect("the plan");
    let names: Vec<&str> = one.edges().into_iter().map(|(n, _)| n).collect();
    assert!(
        names.contains(&"hessian") && !names.contains(&"casscf_response"),
        "one root at dynamic_weights_beta: {names:?}"
    );
    for weights in ["[0.7, 0.3]", "[0.5, 0.5]", "[0.4, 0.4, 0.2]", "beta"] {
        let nroots = weights.matches(',').count() + 1;
        let casscf = match weights {
            "beta" => "nroots = 2\ndynamic_weights_beta = 3.0\n".to_owned(),
            _ => format!("nroots = {nroots}\nweights = {weights}\n"),
        };
        let plan = planned(&casscf, "root = 1\n").expect("the plan");
        let names: Vec<&str> = plan.edges().into_iter().map(|(n, _)| n).collect();
        println!("{weights}: {names:?}");
        for step in ["casscf_response", "hessian"] {
            assert!(names.contains(&step), "{step} is planned: {names:?}");
        }
        // The field's columns run, and are charged, at any weights, the
        // dynamic ones among them: the batch holds water's nine and three.
        let columns = plan.output(CasscfHessianResponseStep).columns();
        println!("{weights}: CP batches of {columns}");
        assert_eq!(columns, 12, "{weights}");
    }
}

/// At the `[hessian]` plan's least `[eri] mem_per_gpu` the CP batch's
/// block takes one J/K call of two densities a column, each a left factor
/// of `n_occ` columns with its own sum, and the limit holds it: on
/// decapentaene's CAS(6,6), 69 columns, whose every column's pass the
/// plan's least holds, all in one batch.
#[test]
fn the_cp_batchs_block_pass_is_within_the_limit() {
    let tables = |eri: &str| {
        format!(
            "[molecule]\nxyz = \"decapentaene.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}[casscf]\nncas = 6\nnelecas = 6\n\
             active = [33, 34, 35, 36, 37, 42]\n[hessian]\n"
        )
    };
    let budget = |eri: &str| -> Result<Plan<MainBus>> {
        let mut config = Config::parse(&tables(eri), &common::geometry(""))?;
        config.output = None;
        let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
        plan.budget(&Executor::new(2))?;
        Ok(plan)
    };
    let least = least_of(|eri| budget(eri).map(drop));
    let plan = budget(&format!("mem_per_gpu = {least}\n")).expect("the plan");
    let columns = plan.output(CasscfHessianResponseStep).columns();
    let shared = plan.bus().shared();
    let n_occ = 33 + 6;
    let ring = shared.config.options::<EriStep>().ring;
    let pass = EriManager::jk_least(
        &shared.dims.eri,
        (Some(n_occ), 1),
        PassSize::new(2 * columns, ring),
    );
    println!("at the plan's least, {least} bytes, CP batches of {columns}, their pass {pass:?}");
    assert_eq!(columns, 69);
    assert!(pass.0 as u64 <= least, "the pass's {} bytes", pass.0);
}

/// The refusals of the module's list, each by its kind and what it names.
#[test]
fn the_refusals_beside_hessian_name_what_they_found() {
    let distinct = "nroots = 2\nweights = [0.7, 0.3]\n";
    let sa = format!("[casscf]\nncas = 4\nnelecas = 4\n{distinct}");
    for (tables, kind, names) in [
        (
            planned_text("", "[casscf_hessian]\nwrite = true\n"),
            ErrorKind::InvalidConfig,
            "[casscf_hessian] is now [hessian]",
        ),
        (
            planned_text(distinct, "root = 2\n"),
            ErrorKind::InvalidConfig,
            "[hessian] root = 2: past the last",
        ),
        (
            format!("{sa}[gradient]\nroot = 0\n[hessian]\nroot = 1\n"),
            ErrorKind::InvalidConfig,
            "[hessian] root = 1 beside [gradient] root = 0",
        ),
        (
            "[scf]\n[hessian]\nroot = 1\n".to_owned(),
            ErrorKind::InvalidConfig,
            "[hessian] root = 1: a root is the CASSCF's",
        ),
        (
            planned_text("", "[df_hessian]\ncross_pair_threshold = 1e-6\n"),
            ErrorKind::InvalidConfig,
            "[casscf]'s cross terms take every pair",
        ),
    ] {
        let Err(error) = planned_from(&tables) else {
            panic!("{tables} is refused");
        };
        println!("{error}");
        assert_eq!(error.kind, kind, "{error}");
        assert!(error.message.contains(names), "{error}");
    }
}
