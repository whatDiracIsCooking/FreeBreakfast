//! `calculation = "mp2_hessian"` with no device (tier 3,
//! `docs/mp2_hessian.md`, "Steps", "Config"): the chain planned and
//! budgeted dry, and its refusals, each an `Error` value.
//!
//! - Water with its core frozen: the plan is the gradient's chain,
//!   `hessian_shell`, `mo_store`, `hessian_response` and the four DF-MP2
//!   Hessian steps, and none of the DF-RHF gradient's or Hessian's other
//!   steps; `mp2_gradient` and `mp2_hessian` write by default and the other
//!   steps do not; `[hessian] tolerance` is 1e-10 unless the table sets it;
//!   `mp2_density` reads `mp2`, so no gpu's device scratch has the two
//!   phases in its lower bound's set.
//! - Setup refuses an open shell, `[eri] mode = "conventional"`, a
//!   `[hessian] load` or `write`, whose files are `[mp2_hessian]`'s, a
//!   `[hessian] moment_derivatives` past the dipole, and a `[gradient]`,
//!   which the calculation does not read.
//! - `"mp2_gradient"` no longer reads the DF-MP2 Hessian's tables, which
//!   stood in for this calculation: `[mp2_hessian_amplitudes]` beside it is
//!   refused at parsing.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's run"
)]

mod common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Executor, Plan};
use fb_steps::{Config, MainBus, plan};

/// `xyz`'s `calculation = "mp2_hessian"` in cc-pVDZ / cc-pVDZ-JKFIT,
/// `molecule` appended to `[molecule]`, `eri` to `[eri]` and `tables`
/// after them.
fn text(xyz: &str, molecule: &str, eri: &str, tables: &str) -> String {
    format!(
        "calculation = \"mp2_hessian\"\n[molecule]\nxyz = \"{xyz}\"\n{molecule}[basis]\nname = \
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

/// Water's chain planned and budgeted dry: the gradient's chain, the
/// DF-RHF Hessian's response and the four DF-MP2 Hessian steps, and none
/// of the DF-RHF gradient's or Hessian's others; the defaults' writes and
/// the CPHF's tolerance.
#[test]
fn waters_chain_is_planned_and_budgeted() {
    let config = config(&text("h2o.xyz", "", "", "")).unwrap();
    assert!(config.writes("mp2_hessian") && config.writes("mp2_gradient"));
    for step in [
        "mp2_df_gradient",
        "hessian_response",
        "mp2_df_hessian",
        "mp2_hessian_amplitudes",
        "mp2_hessian_response",
    ] {
        assert!(!config.writes(step), "{step} writes by default");
    }
    assert_eq!(config.hessian.as_ref().unwrap().tolerance, 1e-10);
    assert!(config.gradient.is_none());
    let plan = dry(config).expect("water's plan budgets");
    let steps: Vec<&str> = plan.edges().into_iter().map(|(name, _)| name).collect();
    for step in [
        "mp2_pairs",
        "mp2",
        "mp2_density",
        "mp2_lagrangian",
        "mp2_response",
        "mp2_df_gradient",
        "mp2_gradient",
        "hessian_shell",
        "mo_store",
        "hessian_response",
        "mp2_df_hessian",
        "mp2_hessian_amplitudes",
        "mp2_hessian_response",
        "mp2_hessian",
    ] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    for step in [
        "one_electron_gradient",
        "df_gradient",
        "gradient",
        "one_electron_hessian",
        "df_hessian",
        "hessian",
    ] {
        assert!(!steps.contains(&step), "{step} in {steps:?}");
    }
    mp2_orders_the_density_phase(&plan);
}

/// `mp2_density` reads `mp2`, so the two phases' scratch shares
/// (`docs/memory.md`, "Step scratch"): the edge is in `plan`, and no
/// gpu's device scratch has both in its lower bound's set.
fn mp2_orders_the_density_phase(plan: &Plan<MainBus>) {
    let edges = plan.edges();
    let reads = edges
        .iter()
        .find(|(name, _)| *name == "mp2_density")
        .map(|(_, reads)| reads)
        .expect("mp2_density is planned");
    assert!(reads.contains(&"mp2"), "mp2_density reads {reads:?}");
    let table = plan.bus().ledger().table();
    let bounds: Vec<&str> = table
        .lines()
        .filter(|line| line.starts_with("scratch device "))
        .collect();
    assert!(!bounds.is_empty(), "{table}");
    for line in bounds {
        let set: Vec<&str> = line
            .rsplit_once('(')
            .and_then(|(_, set)| set.strip_suffix(')'))
            .map(|set| set.split(" + ").collect())
            .unwrap_or_default();
        assert!(
            !(set.contains(&"mp2") && set.contains(&"mp2_density")),
            "{line}"
        );
    }
}

/// A `[hessian] tolerance` the table sets is kept, looser or tighter.
#[test]
fn a_set_tolerance_is_kept() {
    for tolerance in ["1e-6", "1e-12"] {
        let spelled = text(
            "h2o.xyz",
            "",
            "",
            &format!("[hessian]\ntolerance = {tolerance}\n"),
        );
        let config = config(&spelled).unwrap();
        let want: f64 = tolerance.parse().unwrap();
        assert_eq!(config.hessian.unwrap().tolerance, want);
    }
    let spelled = text("h2o.xyz", "", "", "[hessian]\nterms = true\n");
    assert_eq!(config(&spelled).unwrap().hessian.unwrap().tolerance, 1e-10);
}

/// Setup refuses what `"mp2_gradient"` and `"hessian"` refuse, a
/// `[hessian]` load or write, a moment's derivative past none, and a
/// `[gradient]`.
#[test]
fn setup_refuses_an_open_shell_the_conventional_mode_and_hessians_files() {
    let open = text("h2o.xyz", "charge = 1\nmultiplicity = 2\n", "", "");
    let error = refused("an open shell", config(&open).and_then(dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("multiplicity = 2"), "{error}");

    let conventional = "calculation = \"mp2_hessian\"\n[molecule]\nxyz = \"h2o.xyz\"\n\
                        [basis]\nname = \"cc-pvdz\"\n[eri]\nmode = \"conventional\"\n";
    let error = refused("the conventional mode", config(conventional).and_then(dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("conventional"), "{error}");

    for key in ["load = true", "write = true"] {
        let spelled = text("h2o.xyz", "", "", &format!("[hessian]\n{key}\n"));
        let error = refused(key, config(&spelled).and_then(dry));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.contains("[hessian] load or write")
                && error.message.contains("[mp2_hessian]"),
            "{error}"
        );
    }

    let spelled = text("h2o.xyz", "", "", "[hessian]\nmoment_derivatives = 2\n");
    let error = refused("moment_derivatives = 2", config(&spelled).and_then(dry));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("moment_derivatives = 2"), "{error}");

    let spelled = text("h2o.xyz", "", "", "[gradient]\nterms = true\n");
    let error = refused("a [gradient]", config(&spelled));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[gradient] is set"), "{error}");
}

/// The stand-ins are gone: `"mp2_gradient"` reads none of the DF-MP2
/// Hessian's step tables.
#[test]
fn mp2_gradient_reads_no_hessian_table() {
    for table in [
        "mp2_df_hessian",
        "mp2_hessian_amplitudes",
        "mp2_hessian_response",
        "mp2_hessian",
    ] {
        let spelled = format!(
            "calculation = \"mp2_gradient\"\n[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \
             \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[{table}]\n"
        );
        let error = refused(table, config(&spelled));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains("does not read it"), "{error}");
    }
}
