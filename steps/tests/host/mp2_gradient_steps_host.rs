//! `[mp2]` with `[gradient]` with no device (tier 3,
//! `docs/mp2_gradient.md`, "Steps", "Config", "What it holds"): the chain
//! planned and budgeted dry, and its refusals, each an `Error` value.
//!
//! - Water with its core frozen: the plan is the chain to the SCF,
//!   `mp2_pairs`, `mp2`, the five gradient steps and MP2's `densities`
//!   and `one_electron_gradient`, and neither the DF-RHF gradient's
//!   `df_gradient` nor its `gradient`; `mp2_gradient` writes by default
//!   and the other six do not; the budget charges the store and its partner, `n_aux n_occ
//!   n_mo` doubles each; `mp2` reads `mp2_density`, whose walk gives the
//!   energy, and `mp2_density` reads `scf` and `mp2_pairs` alone.
//! - `[mp2] load = true` is `mp2`'s load, refused at setup for its missing
//!   `mp2.json`; `[mp2_density] load = true` asks for its three files
//!   alone.
//! - Setup refuses an open shell, `[eri] mode = "conventional"` and a
//!   `[gradient] load` or `write`, whose files are `[mp2_gradient]`'s.
//! - The budget refuses `[df_gradient] write` beside `[gradient]
//!   terms`, an `[eri] mem_per_gpu` a byte under the least of the plan's
//!   calls, naming the key (on water setup's J/K least is the largest), and gly10's store and partner past a 9 GiB host
//!   cap that holds B_ia, Γ_ia and its transposed copy, naming the bytes.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;
use std::marker::PhantomData;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Executor, Plan};
use fb_steps::{Config, DfGradient, EriManager, EriStep, MainBus, Mp2, plan};

/// `xyz`'s `[mp2]` with `[gradient]` in cc-pVDZ / cc-pVDZ-JKFIT,
/// `molecule` appended to `[molecule]`, `eri` to `[eri]` and `tables`
/// after them.
fn text(xyz: &str, molecule: &str, eri: &str, tables: &str) -> String {
    // The request, but a table `tables` spells.
    let request: String = ["[mp2]\n", "[gradient]\n"]
        .into_iter()
        .filter(|h| !tables.contains(h))
        .collect();
    format!(
        "{request}[molecule]\nxyz = \"{xyz}\"\n{molecule}[basis]\nname = \
         \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}{tables}"
    )
}

/// The config of `text`, writing nothing.
fn config(text: &str) -> Result<Config> {
    let mut config = Config::parse(text, &common::geometry(""))?;
    config.output = None;
    Ok(config)
}

/// The calculation's plan of `config`, budgeted dry.
fn dry(config: Config) -> Result<Plan<MainBus>> {
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = plan(MainBus::setup(config, Backing::Dry)?)?;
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

/// Water's chain planned and budgeted dry, `mp2`, the five steps and
/// MP2's two property steps, neither `df_gradient` nor `gradient`, and the
/// store and its partner charged.
#[test]
fn waters_chain_is_planned_and_budgeted() {
    let config = config(&text("h2o.xyz", "", "", "")).unwrap();
    assert!(config.writes("mp2_gradient") && !config.writes("df_gradient"));
    assert!(!config.writes("mp2_density") && !config.writes("mp2_response"));
    let plan = dry(config).expect("water's plan budgets");
    let steps: Vec<&str> = plan.edges().into_iter().map(|(name, _)| name).collect();
    let tail = [
        "mp2_pairs",
        "mp2",
        "mp2_density",
        "mp2_lagrangian",
        "mp2_response",
        "densities",
        "one_electron_gradient",
        "df_gradient",
        "mp2_gradient",
    ];
    for step in tail {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    assert!(!steps.contains(&"gradient"), "{steps:?}");
    let dims = &plan.bus().shared().dims;
    let (q, o, n) = (dims.eri.n_aux, dims.n_beta, dims.n_ao);
    assert_eq!((q, o, n), (116, 5, 24));
    // A dry budget allocates nothing: the slabs are charged, not made.
    assert!(
        plan.output(DfGradient::<Mp2>(PhantomData))
            .store()
            .is_empty()
    );
    let slab = 8 * (q * o * n) as u64;
    assert!(plan.bus().ledger().heap_total() >= 2 * slab);
    the_density_phase_gives_the_energy(&plan);
}

/// `mp2` in `plan` reading `mp2_density`, whose walk gives the energy
/// (`docs/mp2_gradient.md`, "Steps"), and `mp2_density` reading `scf` and
/// `mp2_pairs` alone.
fn the_density_phase_gives_the_energy(plan: &Plan<MainBus>) {
    let edges = plan.edges();
    let reads = |step: &str| {
        let mut reads = (edges.iter().find(|(name, _)| *name == step))
            .map(|(_, reads)| reads.clone())
            .unwrap_or_else(|| panic!("{step} is planned: {edges:?}"));
        reads.sort_unstable();
        reads
    };
    assert_eq!(
        reads("mp2"),
        ["mp2_density", "mp2_pairs", "scf"],
        "mp2's reads"
    );
    assert_eq!(
        reads("mp2_density"),
        ["mp2_pairs", "scf"],
        "mp2_density's reads"
    );
}

/// Setup refuses what `"mp2"` and `"gradient"` refuse, and a `[gradient]`
/// load or write.
#[test]
fn setup_refuses_an_open_shell_the_conventional_mode_and_gradients_files() {
    let open = text("h2o.xyz", "charge = 1\nmultiplicity = 2\n", "", "");
    let error = refused("an open shell", config(&open).and_then(dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("multiplicity = 2"), "{error}");

    let conventional = "[mp2]\n[gradient]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                        [basis]\nname = \"cc-pvdz\"\n[eri]\nmode = \"conventional\"\n";
    let error = refused("the conventional mode", config(conventional).and_then(dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("conventional"), "{error}");

    for key in ["load = true", "write = true"] {
        let spelled = text("h2o.xyz", "", "", &format!("[gradient]\n{key}\n"));
        let error = refused(key, config(&spelled).and_then(dry));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[gradient] load or write")
                && error.message.contains("[mp2_gradient]"),
            "{error}"
        );
    }
}

/// The budget refuses a write of MP2's `df_gradient` beside `[gradient]
/// terms`, naming its table.
#[test]
fn a_write_beside_the_terms_is_refused() {
    let spelled = text(
        "h2o.xyz",
        "",
        "",
        "[gradient]\nterms = true\n[df_gradient]\nwrite = true\n",
    );
    let error = refused("a write beside terms", config(&spelled).and_then(dry));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.starts_with("[df_gradient]"), "{error}");
}

/// `[mp2] load = true` is the chain's `mp2`'s load: setup refuses it over
/// an empty input for its `mp2.json`, naming the key. `[mp2_density] load =
/// true` asks for its own three files, never the energy's.
#[test]
fn an_mp2_load_is_mp2s() {
    let input = common::fresh_output("mp2_gradient_steps_host_empty");
    std::fs::create_dir_all(&input).unwrap();
    let spelled = text("h2o.xyz", "", "", "[mp2]\nload = true\n");
    let mut loads = config(&spelled).unwrap();
    loads.input = Some(input.clone());
    let error = refused("an [mp2] load", dry(loads));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.starts_with("[mp2] load = true") && error.message.contains("mp2.json"),
        "{error}"
    );
    let spelled = text("h2o.xyz", "", "", "[mp2_density]\nload = true\n");
    let mut loads = config(&spelled).unwrap();
    loads.input = Some(input);
    let error = refused("an [mp2_density] load", dry(loads));
    assert!(
        error.message.starts_with("[mp2_density] load = true")
            && error.message.contains("mp2_gamma.npy"),
        "{error}"
    );
}

/// A set `[eri] mem_per_gpu` a byte under the largest least of the plan's
/// calls is refused, naming the key and its value; at that least the plan
/// budgets. On water the J/K pass's least is the largest, so setup's
/// `InvalidConfig` is what refuses it: the gradient's calls each take
/// fewer bytes at one aux row or shell, and their own refusals
/// (`EriManager::transform_fits`, `coulomb_vector_fits`,
/// `three_center_fits`, each held by its doc example or its unit test) are
/// asked by MP2's `df_gradient`'s `mem_budget` for a molecule where one is
/// larger.
#[test]
fn a_limit_under_the_plans_least_is_refused() {
    let base = config(&text("h2o.xyz", "", "", "")).unwrap();
    let least = {
        let bus = MainBus::setup(base, Backing::Dry).unwrap();
        let shared = bus.shared();
        let (d, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
        let (n, o) = (d.n_ao, d.n_beta);
        let (a, v) = (o - 1, n - o);
        [
            EriManager::transform_least(&d.eri, (a, v)).0,
            EriManager::lambda_least(&d.eri, (v, a)).0,
            EriManager::lambda_least(&d.eri, (a, v)).0,
            EriManager::transform_least(&d.eri, (n, o)).0,
            EriManager::coulomb_vector_least(&d.eri).0,
            EriManager::three_center_least(&d.eri, aux, (o, n), 2, 1).0,
        ]
        .into_iter()
        .map(|bytes| bytes as u64)
        .fold(EriStep::least_mem_per_gpu(d, 2), u64::max)
    };
    let at = |limit: u64| {
        config(&text(
            "h2o.xyz",
            "",
            &format!("mem_per_gpu = {limit}\n"),
            "",
        ))
    };
    dry(at(least).unwrap()).expect("the least budgets");
    let error = refused("a byte under", at(least - 1).and_then(dry));
    assert!(
        matches!(
            error.kind,
            ErrorKind::Unsupported | ErrorKind::InvalidConfig
        ),
        "{error}"
    );
    assert!(
        error
            .message
            .contains(&format!("[eri] mem_per_gpu = {}", least - 1)),
        "{error}"
    );
}

/// gly10's store and partner past a 9 GiB host cap, which holds B_ia,
/// Γ_ia and its transposed copy: `Unsupported`, naming the slabs' bytes
/// and the cap's.
#[test]
fn a_store_past_the_host_heap_is_refused() {
    let mut config = config(&text("gly10.xyz", "", "", "")).unwrap();
    config.resources.host_cap_mib = Some(9 << 10);
    let error = refused("gly10's store", dry(config));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    let (q, o, n, a, v) = (3606u64, 155, 734, 114, 579);
    let bytes = 8 * (2 * q * o * n + 3 * q * a * v);
    assert!(
        error.message.contains(&format!(
            "the gradient's store and its partner, {q} aux functions × {o} occupied × {n} \
             orbitals each, take {bytes} bytes of the host heap with B_ia, Γ_ia and its \
             transposed copy, past the host cap's {}",
            9u64 << 30
        )),
        "{error}"
    );
}
