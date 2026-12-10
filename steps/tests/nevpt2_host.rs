//! `[nevpt2]` with no device (tier 3, `docs/nevpt2.md`, "Config"): the
//! plan and the config's refusals, each an `Error` value from setup,
//! before anything is allocated and before any SCF runs.
//!
//! - Water's CAS(4,4) under `[casscf]` plans the chain to the CASSCF and
//!   `nevpt2`, the run's method, and budgets dry at either contraction.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - An unknown `contraction`, and an unknown key, refused by the parse
//!   at their line.
//! - Both `[casscf]` and `[casci]`, and neither, `InvalidConfig` naming
//!   the two tables; a `[casci]` reference, naming #3500.
//! - `quasi_degenerate = true`, naming #3284; a `frozen_core` other than
//!   `false`, naming #3499; N_α ≠ N_β, `Unsupported` naming #3285.

mod common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, Contraction, Nevpt2Step, Run, run};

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
const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";
const CASCI: &str = "[casci]\nncas = 4\nnelecas = 4\n";

/// The CAS(4,4) plans `nevpt2` after the CASSCF and budgets dry, SC and
/// PC, PC the default.
#[test]
fn waters_nevpt2_plans_and_budgets_at_either_contraction() {
    for (keys, contraction) in [
        ("", Contraction::Pc),
        ("contraction = \"sc\"\n", Contraction::Sc),
    ] {
        let run = dry("", FITTED, &format!("{CASSCF}[nevpt2]\n{keys}")).unwrap();
        for step in ["scf", "eri", "casscf", "nevpt2"] {
            assert!(run.table.contains(step), "{step}: {}", run.table);
        }
        let out = run.plan.output(Nevpt2Step);
        assert_eq!(out.contraction(), contraction);
        // A dry budget allocates nothing: the roots are charged, not made.
        assert!(out.correlation_energies().is_empty());
    }
}

/// The conventional ERI is refused when the config is read, naming the
/// key.
#[test]
fn the_conventional_eri_is_refused_naming_the_key() {
    let tables = format!("{CASSCF}[nevpt2]\n");
    let error = refused(
        "conventional",
        dry("", "mode = \"conventional\"\n", &tables),
    );
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("[eri] mode"), "{error}");
}

/// An unknown `contraction` and an unknown key are refused by the parse
/// at their line, naming them.
#[test]
fn an_unknown_contraction_or_key_is_refused_at_its_line() {
    for (keys, names) in [
        ("contraction = \"both\"\n", "unknown variant `both`"),
        ("floor = 0.1\n", "unknown field `floor`"),
    ] {
        let tables = format!("{CASSCF}[nevpt2]\n{keys}");
        let error = refused(keys, dry("", FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains(names), "{error}");
        assert!(error.message.contains("config:"), "at its line: {error}");
    }
}

/// Both references, neither, and a `[casci]` alone are refused at the
/// table's line, naming the tables and, for `[casci]`, the issue that
/// builds it.
#[test]
fn both_references_neither_and_a_casci_are_refused_naming_the_tables() {
    for (tables, names) in [
        (format!("{CASSCF}{CASCI}"), ["[casscf]", "[casci]"]),
        (String::new(), ["[casscf]", "[casci]"]),
        (CASCI.to_owned(), ["[casci]", "#3500"]),
    ] {
        let error = refused(&tables, dry("", FITTED, &format!("{tables}[nevpt2]\n")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
        assert!(error.message.contains("[nevpt2]"), "{error}");
    }
}

/// `quasi_degenerate` and a frozen core are refused until their issues
/// build them, naming the key and the issue; `frozen_core = false` is
/// the default and runs.
#[test]
fn quasi_degenerate_and_a_frozen_core_are_refused_naming_their_issues() {
    for (keys, names) in [
        ("quasi_degenerate = true\n", ["quasi_degenerate", "#3284"]),
        ("frozen_core = true\n", ["frozen_core = true", "#3499"]),
        ("frozen_core = 1\n", ["frozen_core = 1", "#3499"]),
    ] {
        let tables = format!("{CASSCF}[nevpt2]\n{keys}");
        let error = refused(keys, dry("", FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
    let tables = format!("{CASSCF}[nevpt2]\nfrozen_core = false\n");
    dry("", FITTED, &tables).unwrap();
}

/// An open shell is refused, `Unsupported`, naming the issue that lifts
/// it.
#[test]
fn an_open_shell_is_refused_naming_its_issue() {
    let tables = "[casscf]\nncas = 4\nnelecas = 3\n[nevpt2]\n";
    let error = refused(
        "a doublet",
        dry("charge = 1\nmultiplicity = 2\n", FITTED, tables),
    );
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(error.message.contains("#3285"), "{error}");
}
