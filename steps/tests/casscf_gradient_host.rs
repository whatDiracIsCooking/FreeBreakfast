//! `[casscf]` with `[gradient]` with no device (tier 3,
//! `docs/casscf_gradient.md`, "Config"): the plan and its refusals, each an
//! `Error` value from setup or a dry budget.
//!
//! - Water's CAS(4,4) with `[gradient]` plans `casscf_df_gradient` and
//!   `casscf_gradient` after `casscf`, and not the DF-RHF gradient's
//!   steps, and budgets dry.
//! - A `[casscf]` of two roots, or with `dynamic_weights_beta`, is
//!   refused, `Unsupported` naming the key: the state-averaged chain is
//!   not built.
//! - `[gradient] load` or `write` beside `[casscf]`, whose gradient's files
//!   are `[casscf_gradient]`'s, `InvalidConfig`.
//! - An `[eri] mem_per_gpu` a byte under the plan's least, `Unsupported`
//!   naming the key, on a dry budget, before the SCF runs.

mod common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, Run, run};

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, `eri` the `[eri]` table's further
/// keys, its CAS(4,4) with `casscf` further keys, then `tables`.
fn text(eri: &str, casscf: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{eri}\
         [casscf]\nncas = 4\nnelecas = 4\n{casscf}{tables}"
    )
}

/// `text`'s run on a dry budget.
fn dry(eri: &str, casscf: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(eri, casscf, tables), &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `result`, which is refused.
fn refused(what: &str, result: Result<Run>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

/// The gradient's two steps after the CASSCF, and no DF-RHF gradient step.
#[test]
fn the_casscf_gradient_plans_its_two_steps() {
    let run = dry("", "", "[gradient]\nterms = true\n").unwrap();
    println!("{}", run.table);
    for step in [
        "scf",
        "eri",
        "casscf",
        "casscf_df_gradient",
        "casscf_gradient",
    ] {
        assert!(run.table.contains(step), "{step}: {}", run.table);
    }
    let steps: Vec<_> = (run.plan.edges().into_iter())
        .map(|(name, _)| name)
        .collect();
    for step in ["df_gradient", "gradient", "one_electron_gradient"] {
        assert!(!steps.contains(&step), "{step}: {steps:?}");
    }
}

/// Two roots are refused naming the key: the state-averaged chain is the
/// next issue's.
#[test]
fn a_state_average_is_refused_naming_nroots() {
    let error = refused("nroots = 2", dry("", "nroots = 2\n", "[gradient]\n"));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.contains("[casscf] nroots") && error.message.contains("not built"),
        "{error}"
    );
}

/// Dynamic weights are refused naming the key, as two roots are.
#[test]
fn dynamic_weights_are_refused_naming_the_key() {
    let casscf = "nroots = 2\ndynamic_weights_beta = 3.0\n";
    let error = refused("dynamic_weights_beta", dry("", casscf, "[gradient]\n"));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.contains("[casscf] dynamic_weights_beta")
            && error.message.contains("not built"),
        "{error}"
    );
}

/// `[gradient] write` under `[casscf]`: the files are `[casscf_gradient]`'s.
#[test]
fn a_gradient_write_beside_the_casscf_is_refused() {
    let error = refused("write", dry("", "", "[gradient]\nwrite = true\n"));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[casscf_gradient]"), "{error}");
}

/// The least `[eri] mem_per_gpu` a dry budget of `tables` holds, read off
/// its refusals: each names the bytes it takes, the largest raised to
/// until the plan budgets.
fn least(tables: &str) -> u64 {
    let mut limit = 1;
    for _ in 0..4 {
        let Err(error) = dry(&format!("mem_per_gpu = {limit}\n"), "", tables) else {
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

/// The gradient's plan at its least `[eri] mem_per_gpu` budgets, and a
/// byte under it is refused naming the key, before the SCF runs; that
/// least holds the CASSCF's alone too, its calls among the plan's.
#[test]
fn an_eri_buffer_under_the_gradients_least_is_refused() {
    let (alone, with) = (least(""), least("[gradient]\n"));
    println!("the ERI buffer's least: {alone} bytes for the CASSCF, {with} with its gradient");
    assert!(
        alone <= with,
        "the gradient's plan holds the CASSCF's calls"
    );
    let under = format!("mem_per_gpu = {}\n", with - 1);
    let error = refused("a byte under", dry(&under, "", "[gradient]\n"));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("[eri] mem_per_gpu"), "{error}");
}
