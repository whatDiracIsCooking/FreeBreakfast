//! `[caspt2]` with no device (tier 3, `docs/caspt2.md`, "Config"): the
//! plan and the config's refusals, each an `Error` value from setup or
//! the parse, before anything is allocated and before any SCF runs, each
//! naming its key.
//!
//! - Water's CAS(4,4) under `[casscf]`, and under `[casci]`, and its
//!   [2, 2, 2] under `[rasscf]` and under `[rasci]`, plans the chain to
//!   the reference and `caspt2`, the run's method, and budgets dry.
//! - `[eri] mode = "conventional"`, `Unsupported` naming the key.
//! - Two references, none, and `[casci] load = true` or `[rasci] load =
//!   true`, `InvalidConfig` naming the tables; a multistate form over one
//!   root of a RAS reference, naming `multistate`; and `[nevpt2]` beside
//!   `[rasscf]`, naming both tables.
//! - A multistate form over one root, `zeta` beside `"none"`, `"xms"`
//!   or `"rms"` (RMS reads no ζ), a negative `zeta`, a `frozen_core` past the reference's core (a count,
//!   or `true` over a 1s active), a negative `shift`, `imaginary_shift`
//!   or `ipea`, and both shifts nonzero, each `InvalidConfig` naming its
//!   key; an unknown `multistate` and an unknown key refused by the parse
//!   at their line.
//! - The shifts and IPEA in range, `frozen_core` as `[mp2]` spells it,
//!   and each multistate form over two roots of a `[casscf]` or a
//!   `[rasscf]`, fixed or dynamic, and of a `[casci]` or a `[rasci]`,
//!   plan.

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2Step, Config, Run, run};

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, `eri` the `[eri]` table's keys
/// and `tables` after them.
fn text(eri: &str, tables: &str) -> String {
    format!("[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n{eri}{tables}")
}

/// `text`'s run on a dry budget.
fn dry(eri: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(eri, tables), &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `result`, which is refused, of `kind` and naming `key`.
fn refused(key: &str, kind: ErrorKind, result: Result<Run>) -> Error {
    let Err(error) = result else {
        panic!("{key} is refused");
    };
    println!("{key}: {error}");
    assert_eq!(error.kind, kind, "{key}: {error}");
    assert!(error.message.contains(key), "{key}: {error}");
    error
}

const FITTED: &str = "aux_basis = \"cc-pvdz-jkfit\"\n";
const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";
const CASCI: &str = "[casci]\nncas = 4\nnelecas = 4\nnroots = 3\n";
/// Water's [2, 2, 2] at two holes and two electrons, `rasscf.toml`'s keys
/// after the table's name.
const RAS: &str = "ras = [2, 2, 2]\nnelecas = 6\nmax_holes = 2\nmax_electrons = 2\n";

/// The CAS(4,4) plans `caspt2` after the CASSCF, and after the CASCI
/// (over three roots), and budgets dry.
#[test]
fn waters_caspt2_plans_and_budgets() {
    for (reference, step) in [(CASSCF, "casscf"), (CASCI, "casci")] {
        let run = dry(FITTED, &format!("{reference}[caspt2]\n")).unwrap();
        for step in ["scf", "eri", step, "caspt2"] {
            assert!(run.table.contains(step), "{step}: {}", run.table);
        }
        // A dry budget allocates nothing: the roots are charged, not made.
        assert!(run.plan.output(Caspt2Step).results().is_empty());
    }
}

/// The conventional ERI, naming `[eri] mode`; both references, none,
/// and `[casci] load = true`, naming the tables.
#[test]
fn the_conventional_eri_and_the_references_are_refused() {
    let conventional = "mode = \"conventional\"\n";
    let tables = format!("{CASSCF}[caspt2]\n");
    refused(
        "mode = \"conventional\"",
        ErrorKind::Unsupported,
        dry(conventional, &tables),
    );
    let both = format!("{CASSCF}{CASCI}[caspt2]\n");
    let error = refused("[casci]", ErrorKind::InvalidConfig, dry(FITTED, &both));
    assert!(error.message.contains("[casscf]"), "{error}");
    let error = refused(
        "[casci]",
        ErrorKind::InvalidConfig,
        dry(FITTED, "[caspt2]\n"),
    );
    for table in ["[casscf]", "[rasscf]", "[rasci]"] {
        assert!(error.message.contains(table), "{table}: {error}");
    }
    let loaded = format!("{CASCI}load = true\n[caspt2]\n");
    refused(
        "load = true",
        ErrorKind::InvalidConfig,
        dry(FITTED, &loaded),
    );
}

/// Water's [2, 2, 2] under `[rasscf]`, and its two roots under `[rasci]`,
/// plan `caspt2` after the reference and budget dry; and each multistate
/// form over two roots of a `[rasscf]`, fixed or dynamic, and of a
/// `[rasci]`.
#[test]
fn waters_raspt2_plans_over_either_ras_reference() {
    let two = "nroots = 2\n";
    let dynamic = "nroots = 2\ndynamic_weights_beta = 3.0\n";
    let mut cases = Vec::from([
        (format!("[rasscf]\n{RAS}[caspt2]\n"), "rasscf"),
        (format!("[rasci]\n{RAS}{two}[caspt2]\n"), "rasci"),
    ]);
    for (reference, step, roots) in [
        ("rasscf", "rasscf", two),
        ("rasscf", "rasscf", dynamic),
        ("rasci", "rasci", two),
    ] {
        for form in ["xms", "xdw", "rms"] {
            let keys = format!("[{reference}]\n{RAS}{roots}[caspt2]\nmultistate = \"{form}\"\n");
            cases.push((keys, step));
        }
    }
    for (tables, step) in cases {
        let run = dry(FITTED, &tables).unwrap_or_else(|e| panic!("{tables}: {e}"));
        for step in ["scf", "eri", step, "caspt2"] {
            assert!(run.table.contains(step), "{step}: {}", run.table);
        }
        assert!(run.plan.output(Caspt2Step).results().is_empty());
    }
}

/// Beside a RAS reference: a second reference, CAS or RAS, naming both
/// tables; `[rasci] load = true`, naming it; a multistate form over one
/// root, naming `multistate`; and `[nevpt2]` beside `[rasscf]`, still
/// refused naming both tables.
#[test]
fn the_ras_references_refusals_name_their_tables() {
    let (rasscf, rasci) = (format!("[rasscf]\n{RAS}"), format!("[rasci]\n{RAS}"));
    for (pair, other) in [
        (format!("{CASSCF}{rasscf}"), "[casscf]"),
        (format!("{CASCI}{rasci}"), "[casci]"),
        (format!("{rasscf}{rasci}"), "[rasci]"),
    ] {
        let tables = format!("{pair}[caspt2]\n");
        let error = refused(other, ErrorKind::InvalidConfig, dry(FITTED, &tables));
        assert!(error.message.contains("[ras"), "{error}");
    }
    let loaded = format!("{rasci}load = true\n[caspt2]\n");
    let error = refused(
        "load = true",
        ErrorKind::InvalidConfig,
        dry(FITTED, &loaded),
    );
    assert!(error.message.contains("[rasci]"), "{error}");
    for (reference, form) in [(&rasscf, "xms"), (&rasci, "xdw"), (&rasscf, "rms")] {
        let tables = format!("{reference}[caspt2]\nmultistate = \"{form}\"\n");
        refused("multistate", ErrorKind::InvalidConfig, dry(FITTED, &tables));
    }
    let tables = format!("{rasscf}[nevpt2]\n");
    let error = refused("[nevpt2]", ErrorKind::InvalidConfig, dry(FITTED, &tables));
    assert!(error.message.contains("[rasscf]"), "{error}");
}

/// Each key past what is built, or out of range, refused naming itself.
#[test]
fn each_refused_key_names_itself() {
    for (keys, key, kind) in [
        (
            "multistate = \"xms\"\n",
            "multistate",
            ErrorKind::InvalidConfig,
        ),
        (
            "multistate = \"xdw\"\n",
            "multistate",
            ErrorKind::InvalidConfig,
        ),
        (
            "multistate = \"rms\"\n",
            "multistate",
            ErrorKind::InvalidConfig,
        ),
        ("frozen_core = 4\n", "frozen_core", ErrorKind::InvalidConfig),
        ("zeta = 10.0\n", "zeta", ErrorKind::InvalidConfig),
        ("shift = -0.1\n", "shift", ErrorKind::InvalidConfig),
        (
            "imaginary_shift = -0.1\n",
            "imaginary_shift",
            ErrorKind::InvalidConfig,
        ),
        (
            "shift = 0.1\nimaginary_shift = 0.1\n",
            "imaginary_shift",
            ErrorKind::InvalidConfig,
        ),
        ("ipea = -0.25\n", "ipea", ErrorKind::InvalidConfig),
    ] {
        let tables = format!("{CASSCF}[caspt2]\n{keys}");
        refused(key, kind, dry(FITTED, &tables));
    }
    // Over two roots: ζ read with "xdw" alone, and at least 0.
    for keys in [
        "multistate = \"xms\"\nzeta = 10.0\n",
        "multistate = \"rms\"\nzeta = 10.0\n",
        "multistate = \"xdw\"\nzeta = -1.0\n",
    ] {
        let tables = format!("{CASSCF}nroots = 2\n[caspt2]\n{keys}");
        refused("zeta", ErrorKind::InvalidConfig, dry(FITTED, &tables));
    }
    // Every electron active: no core, so the chemical core's 1 is past it.
    let all = "[casscf]\nncas = 6\nnelecas = 10\n[caspt2]\nfrozen_core = true\n";
    refused("frozen_core", ErrorKind::InvalidConfig, dry(FITTED, all));
    for (keys, said) in [
        ("multistate = \"ms\"\n", "unknown variant `ms`"),
        ("level_shift = 0.1\n", "unknown field `level_shift`"),
    ] {
        let tables = format!("{CASSCF}[caspt2]\n{keys}");
        let error = Config::parse(&text(FITTED, &tables), &common::geometry("")).unwrap_err();
        let line = text(FITTED, CASSCF).matches('\n').count() + 2;
        assert_eq!(error.kind, ErrorKind::InvalidConfig);
        assert!(
            error.message.contains(said) && error.message.contains(&format!(":{line}")),
            "{keys}: {}",
            error.message
        );
    }
}

/// The shifts and IPEA in range, `frozen_core` up to the core of 3, and
/// the multistate forms over two roots or three, plan and budget dry.
#[test]
fn the_shifts_in_range_plan() {
    for keys in [
        "shift = 0.2\n",
        "imaginary_shift = 0.2\n",
        "ipea = 0.25\n",
        "frozen_core = true\n",
        "frozen_core = 3\n",
    ] {
        dry(FITTED, &format!("{CASSCF}[caspt2]\n{keys}")).unwrap();
    }
    let fixed = format!("{CASSCF}nroots = 2\n");
    let dynamic = format!("{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n");
    for reference in [&fixed, &dynamic, CASCI] {
        for keys in [
            "multistate = \"xms\"\n",
            "multistate = \"xdw\"\n",
            "multistate = \"xdw\"\nzeta = 5.0\n",
            "multistate = \"rms\"\n",
        ] {
            dry(FITTED, &format!("{reference}[caspt2]\n{keys}"))
                .unwrap_or_else(|e| panic!("{reference}{keys}: {e}"));
        }
    }
}
