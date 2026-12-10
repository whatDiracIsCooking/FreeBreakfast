//! `[gradient]` beside `[nevpt2]` with no device (tier 3,
//! `docs/nevpt2_gradient.md`, "Steps", "Config"): the plan and the
//! config's refusals, each an `Error` value from setup.
//!
//! - Water's one-root CAS(4,4) plans `casscf` and `nevpt2_response`, and
//!   neither the `nevpt2` energy step nor `casscf_response`, at either
//!   contraction, and budgets dry.
//! - Refused at setup, each `InvalidConfig` naming its key: a `[casci]`
//!   reference, `quasi_degenerate = true` (#3330), a `[casscf]` of two
//!   roots, `[gradient] root` other than 0, and a `frozen_core` (#3531).

mod common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, Run, run};

/// Water in cc-pVDZ with `tables` after `[eri]`.
fn dry(tables: &str) -> Result<Run> {
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    );
    let mut config = Config::parse(&text, &common::geometry(""))?;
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

const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";

/// The plan: `casscf`, then `nevpt2_response`, `[gradient]`'s target, and
/// no `nevpt2` or `casscf_response`.
#[test]
fn the_gradient_beside_nevpt2_plans_nevpt2_response_alone() {
    for contraction in ["sc", "pc"] {
        let tables = format!("{CASSCF}[nevpt2]\ncontraction = \"{contraction}\"\n[gradient]\n");
        let run = dry(&tables).unwrap();
        let steps: Vec<&str> = (run.plan.edges().into_iter())
            .map(|(name, _)| name)
            .collect();
        for step in ["scf", "eri", "casscf", "nevpt2_response"] {
            assert!(steps.contains(&step), "{step}: {steps:?}");
        }
        for step in ["nevpt2", "casscf_response", "gradient", "casscf_gradient"] {
            assert!(!steps.contains(&step), "{step}: {steps:?}");
        }
    }
}

/// Each refusal of `[nevpt2_response]`'s check, naming its key.
#[test]
fn each_refusal_names_its_key() {
    let casci = "[casci]\nncas = 4\nnelecas = 4\n";
    let sa2 = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
    for (tables, names) in [
        (
            format!("{casci}[nevpt2]\n[gradient]\n"),
            ["[casci]", "[gradient]"],
        ),
        (
            format!("{sa2}[nevpt2]\nquasi_degenerate = true\n[gradient]\n"),
            ["quasi_degenerate", "#3330"],
        ),
        (
            format!("{sa2}[nevpt2]\n[gradient]\n"),
            ["[casscf] nroots", "[gradient]"],
        ),
        (
            format!("{sa2}[nevpt2]\n[gradient]\nroot = 1\n"),
            ["[casscf] nroots", "[gradient]"],
        ),
        (
            format!("{CASSCF}[nevpt2]\n[gradient]\nroot = 1\n"),
            ["[gradient] root", "root"],
        ),
        (
            format!("{CASSCF}[nevpt2]\nfrozen_core = true\n[gradient]\n"),
            ["frozen_core", "#3531"],
        ),
    ] {
        let error = refused(&tables, dry(&tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}
