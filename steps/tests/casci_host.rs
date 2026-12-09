//! `[casci]` with no device (tier 3, `docs/casscf.md`, "Config"): the
//! plan and the config's and the plan's refusals, each an `Error` value
//! from setup or a dry budget.
//!
//! - Water's CAS(4,4) plans the chain to the SCF and `casci`, the run's
//!   method, and budgets dry.
//! - A `nelecas` and multiplicity that do not fit `ncas`, `InvalidConfig`
//!   naming `[casci] nelecas`, at setup, before anything is allocated.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - A property table under `[casci]`, which implements none,
//!   `InvalidConfig` naming the property and the method.

mod common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{CasciStep, Config, Run, run};

/// Water in cc-pVDZ, `molecule` appended to `[molecule]`, `eri` the
/// `[eri]` table's keys and `tables` after them.
fn text(molecule: &str, eri: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n[eri]\n{eri}\
         {tables}"
    )
}

/// `text`'s run on a dry budget.
fn dry(molecule: &str, eri: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(molecule, eri, tables), &common::geometry(""))?;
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

const FITTED: &str = "aux_basis = \"cc-pvdz-jkfit\"\n";

/// The example's CAS(4,4) plans `casci` after the SCF and budgets dry.
#[test]
fn waters_casci_plans_and_budgets() {
    let run = dry("", FITTED, "[casci]\nncas = 4\nnelecas = 4\nnroots = 3\n").unwrap();
    for step in ["scf", "eri", "casci"] {
        assert!(run.table.contains(step), "{step}: {}", run.table);
    }
    // A dry budget allocates nothing: the roots are charged, not made.
    assert!(run.plan.output(CasciStep).energies().is_empty());
}

/// A `nelecas` and multiplicity that do not fit `ncas` are refused at
/// setup, naming the key: an odd count at a singlet, two unpaired
/// electrons over one, and N_alpha past `ncas`.
#[test]
fn a_nelecas_that_does_not_fit_is_refused_naming_the_key() {
    let cases = [
        ("", "ncas = 4\nnelecas = 3\n"),
        ("multiplicity = 3\n", "ncas = 4\nnelecas = 0\n"),
        ("multiplicity = 5\n", "ncas = 3\nnelecas = 4\n"),
    ];
    for (molecule, keys) in cases {
        let error = refused(keys, dry(molecule, FITTED, &format!("[casci]\n{keys}")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains("[casci] nelecas"), "{error}");
        assert!(
            error.message.contains("config:"),
            "at the table's line: {error}"
        );
    }
    let error = refused("no ncas", dry("", FITTED, "[casci]\nnelecas = 4\n"));
    assert!(
        error.message.contains("[casci] ncas: is required"),
        "{error}"
    );
}

/// `[eri] mode = "conventional"` is refused, `Unsupported` naming the key
/// (`docs/casscf.md`, "The decisions").
#[test]
fn the_conventional_eri_is_refused_naming_the_key() {
    let casci = "[casci]\nncas = 4\nnelecas = 4\n";
    let error = refused("conventional", dry("", "mode = \"conventional\"\n", casci));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.contains("[eri] mode = \"conventional\""),
        "{error}"
    );
}

/// The CASCI implements no property, so a property table beside it is
/// refused naming the property and the method.
#[test]
fn a_property_of_the_casci_is_refused() {
    let tables = "[casci]\nncas = 4\nnelecas = 4\n[gradient]\n";
    let error = refused("[gradient]", dry("", FITTED, tables));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains("[gradient]") && error.message.contains("casci"),
        "{error}"
    );
}
