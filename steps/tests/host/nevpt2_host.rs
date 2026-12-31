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
//!   the two tables; a `[casci]` that loads.
//! - Over a `[casci]`, `casci` and `nevpt2` planned, `casci` asked to keep
//!   its C and CI vectors.
//! - `quasi_degenerate = true` over two roots planned; beside `[casci]`
//!   refused naming both, and over one root.
//! - `perturbers = "uniform"` planned over PC-QD, its tenants charged,
//!   beside `[gradient]` the response's too; with `contraction = "sc"` or
//!   without `quasi_degenerate` refused naming both keys; beside `[nac]`
//!   or `[hessian]` `Unsupported` naming the table and the key; an
//!   unknown value refused by the parse at its line.
//! - A doublet planned and budgeted dry at either contraction, QD among
//!   them, over `[casscf]` and over `[casci]`.
//! - `frozen_core` resolved to a count the run reports, and a count past
//!   the `[casscf]` core refused, `true` resolving past it among them.
//! - `naf_threshold` planned, its tenants charged; beside a derivative or
//!   `load = true`, negative or not finite, refused naming the key.

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, Contraction, Nevpt2Step, Perturbers, Run, run};

use crate::common;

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
        assert_eq!(out.correlation_energies(), [] as [f64; 0]);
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

/// Both references and neither are refused at the table's line, naming
/// the tables; so is a `[casci]` that loads, whose files hold no CI
/// vectors.
#[test]
fn both_references_neither_and_a_loaded_casci_are_refused_naming_the_tables() {
    for (tables, names) in [
        (format!("{CASSCF}{CASCI}"), ["[casscf]", "[casci]"]),
        (String::new(), ["[casscf]", "[casci]"]),
        (
            format!("{CASCI}load = true\n"),
            ["[casci] load", "CI vectors"],
        ),
    ] {
        let error = refused(&tables, dry("", FITTED, &format!("{tables}[nevpt2]\n")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
        assert!(error.message.contains("[nevpt2]"), "{error}");
    }
}

/// Over a `[casci]` the run plans `casci` and `nevpt2` and no `casscf`,
/// NEVPT2 the run's method, at either contraction and with a frozen core;
/// `casci` keeps its C and CI vectors only for it: the plan's request of
/// `casci` is to keep them, and without `[nevpt2]` there is none.
#[test]
fn over_a_casci_the_run_plans_casci_and_nevpt2_and_casci_keeps_its_vectors() {
    use fb_steps::{CasciStep, KeepReference};
    for keys in ["", "contraction = \"sc\"\nfrozen_core = true\n"] {
        let run = dry("", FITTED, &format!("{CASCI}[nevpt2]\n{keys}")).unwrap();
        for step in ["scf", "eri", "casci", "nevpt2"] {
            assert!(run.table.contains(step), "{step}: {}", run.table);
        }
        assert!(!run.table.contains("casscf"), "{}", run.table);
        assert_eq!(run.plan.request(CasciStep), KeepReference(true));
    }
    let run = dry("", FITTED, CASCI).unwrap();
    assert_eq!(run.plan.request(CasciStep), KeepReference(false));
}

/// `quasi_degenerate` plans and budgets over a `[casscf]` of two roots,
/// its effective Hamiltonian charged; beside `[casci]` it is refused
/// naming both, and over one root naming `nroots`.
#[test]
fn quasi_degenerate_plans_over_two_roots_and_is_refused_beside_casci_or_one() {
    let sa2 = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
    let run = dry(
        "",
        FITTED,
        &format!("{sa2}[nevpt2]\nquasi_degenerate = true\n"),
    )
    .unwrap();
    assert!(run.plan.output(Nevpt2Step).qd_energies().is_some());
    for (tables, names) in [
        (
            format!("{CASCI}[nevpt2]\nquasi_degenerate = true\n"),
            ["quasi_degenerate", "[casci]"],
        ),
        (
            format!("{CASSCF}[nevpt2]\nquasi_degenerate = true\n"),
            ["quasi_degenerate", "nroots = 1"],
        ),
    ] {
        let error = refused(&tables, dry("", FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}

/// `perturbers = "uniform"` plans and budgets over PC-QD, its pairs'
/// RDMs and the solve's scratch charged beyond the state-specific
/// perturbers'; beside `[gradient]` too, the response's uniform tenants
/// charged beyond the state-specific response's; with `contraction =
/// "sc"` or without `quasi_degenerate` it is refused naming both keys;
/// beside `[nac]` it plans, the coupling's tenants charged too; beside
/// `[hessian]` it plans, the Hessian response's uniform product and the
/// eigenvector response's streamed Lagrangian charged beyond the
/// state-specific ones', and with a frozen core it is refused as the
/// state-specific Hessian is, naming `frozen_core`; an unknown value by
/// the parse at its line.
#[test]
fn uniform_perturbers_plan_over_pc_qd_and_are_refused_elsewhere() {
    let sa2 = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
    let qd = "[nevpt2]\nquasi_degenerate = true\n";
    let uniform = format!("{sa2}{qd}perturbers = \"uniform\"\n");
    let config = Config::parse(&text("", FITTED, &uniform), &common::geometry("")).unwrap();
    assert_eq!(
        config.options::<Nevpt2Step>().perturbers,
        Perturbers::Uniform
    );
    // Its row of the device scratch, the first `nevpt2` of the layouts.
    let nevpt2 = |run: &Run| {
        let row = (run.table.lines())
            .find(|l| l.starts_with("  nevpt2 "))
            .unwrap_or_else(|| panic!("{}", run.table))
            .to_owned();
        (row, run.table.clone())
    };
    let (state_specific, _) = nevpt2(&dry("", FITTED, &format!("{sa2}{qd}")).unwrap());
    let run = dry("", FITTED, &uniform).unwrap();
    assert!(run.plan.output(Nevpt2Step).qd_energies().is_some());
    let (row, table) = nevpt2(&run);
    assert_ne!(
        row, state_specific,
        "the uniform tenants are charged: {table}"
    );
    for (tables, names) in [
        (
            format!("{sa2}{qd}perturbers = \"uniform\"\ncontraction = \"sc\"\n"),
            ["perturbers", "contraction"],
        ),
        (
            format!("{sa2}[nevpt2]\nperturbers = \"uniform\"\n"),
            ["perturbers", "quasi_degenerate"],
        ),
    ] {
        let error = refused(&tables, dry("", FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in names {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
    // Beside `[gradient]`: the response's row, the first `nevpt2_response`.
    let response = |run: &Run| {
        (run.table.lines())
            .find(|l| l.starts_with("  nevpt2_response "))
            .unwrap_or_else(|| panic!("{}", run.table))
            .to_owned()
    };
    let gradient = "[gradient]\nroots = [0, 1]\n";
    let state_specific = response(&dry("", FITTED, &format!("{sa2}{qd}{gradient}")).unwrap());
    let run = dry("", FITTED, &format!("{uniform}{gradient}")).unwrap();
    assert_ne!(
        response(&run),
        state_specific,
        "the uniform response's tenants are charged: {}",
        run.table
    );
    // Beside `[nac]`, at pieces and folded: the coupling's walks are charged too.
    for pieces in [true, false] {
        let nac = format!("[nac]\nstates = [0, 1]\npieces = {pieces}\n");
        let state_specific = response(&dry("", FITTED, &format!("{sa2}{qd}{nac}")).unwrap());
        let run = dry("", FITTED, &format!("{uniform}{nac}")).unwrap();
        assert_ne!(
            response(&run),
            state_specific,
            "the uniform coupling's tenants are charged: {}",
            run.table
        );
    }
    // Beside `[hessian]`: the two steps the uniform space changes.
    let row = |run: &Run, step: &str| {
        (run.table.lines())
            .find(|l| l.starts_with(&format!("  {step} ")))
            .unwrap_or_else(|| panic!("{}", run.table))
            .to_owned()
    };
    let hessian = "[hessian]\nroot = 1\n";
    let state_specific = dry("", FITTED, &format!("{sa2}{qd}{hessian}")).unwrap();
    let run = dry("", FITTED, &format!("{uniform}{hessian}")).unwrap();
    for step in ["nevpt2_hessian_response", "nevpt2_eigenvector_response"] {
        assert_ne!(
            row(&run, step),
            row(&state_specific, step),
            "the uniform {step}'s tenants are charged: {}",
            run.table
        );
    }
    let tables = format!("{uniform}frozen_core = true\n{hessian}");
    let error = refused("frozen core", dry("", FITTED, &tables));
    assert!(error.message.contains("frozen_core"), "{error}");
    let tables = format!("{sa2}{qd}perturbers = \"both\"\n");
    let error = refused("perturbers = both", dry("", FITTED, &tables));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("unknown variant `both`"), "{error}");
}

/// `frozen_core` resolves once to a count the run reports, `true` the
/// chemical core (water's 1s), `false` none and a count itself.
#[test]
fn frozen_core_resolves_to_a_count_the_run_reports() {
    for (keys, frozen) in [
        ("", 0),
        ("frozen_core = false\n", 0),
        ("frozen_core = true\n", 1),
        ("frozen_core = 2\n", 2),
        ("frozen_core = 3\n", 3),
    ] {
        let run = dry("", FITTED, &format!("{CASSCF}[nevpt2]\n{keys}")).unwrap();
        assert_eq!(run.plan.output(Nevpt2Step).frozen_core(), frozen, "{keys}");
    }
}

/// A count past the `[casscf]` core, and `true` resolving past it (every
/// orbital of water's ten electrons active, the 1s among them), are
/// refused at setup, `InvalidConfig` naming `[nevpt2] frozen_core`.
#[test]
fn a_frozen_core_past_the_core_is_refused_naming_the_key() {
    let past = "[casscf]\nncas = 6\nnelecas = 10\n";
    for (casscf, keys) in [
        (CASSCF, "frozen_core = 4\n"),
        (past, "frozen_core = true\n"),
        (past, "frozen_core = 1\n"),
    ] {
        let error = refused(keys, dry("", FITTED, &format!("{casscf}[nevpt2]\n{keys}")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(error.message.contains("[nevpt2] frozen_core"), "{error}");
        assert!(error.message.contains("config:"), "at its line: {error}");
    }
}

/// A doublet, the water cation's CAS(3,4), plans the chain to the CASSCF
/// and `nevpt2` and budgets dry at either contraction, state-specific and
/// QD over two roots; over a `[casci]` it plans `casci` and `nevpt2`.
#[test]
fn a_doublet_plans_and_budgets_at_either_contraction() {
    let cation = "charge = 1\nmultiplicity = 2\n";
    for (reference, keys) in [
        (
            "[casscf]\nncas = 4\nnelecas = 3\n",
            "contraction = \"pc\"\n",
        ),
        (
            "[casscf]\nncas = 4\nnelecas = 3\n",
            "contraction = \"sc\"\n",
        ),
        (
            "[casscf]\nncas = 4\nnelecas = 3\nnroots = 2\n",
            "quasi_degenerate = true\n",
        ),
        ("[casci]\nncas = 4\nnelecas = 3\n", ""),
    ] {
        let run = dry(cation, FITTED, &format!("{reference}[nevpt2]\n{keys}")).unwrap();
        let method = match reference.starts_with("[casci]") {
            true => "casci",
            false => "casscf",
        };
        for step in ["scf", "eri", method, "nevpt2"] {
            assert!(run.table.contains(step), "{step}: {}", run.table);
        }
        assert_eq!(
            run.plan.output(Nevpt2Step).correlation_energies(),
            [] as [f64; 0]
        );
    }
}

/// `naf_threshold` charges its projection to the step's device and pinned
/// scratch, the same at 0 as at 1e-3, state-specific and QD.
#[test]
fn naf_threshold_charges_the_projection_whatever_it_keeps() {
    let sa2 = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
    for qd in [false, true] {
        // The step's rows of the scratch's packing, the device's then the
        // host's.
        let scratch = |key: &str| {
            let keys = format!("{sa2}[nevpt2]\nquasi_degenerate = {qd}\n{key}");
            let table = dry("", FITTED, &keys).unwrap().table;
            let rows: Vec<String> = (table.lines())
                .filter(|l| l.starts_with("  nevpt2 "))
                .map(str::to_owned)
                .collect();
            assert_eq!(rows.len(), 2, "{table}");
            rows
        };
        let (absent, every, some) = (
            scratch(""),
            scratch("naf_threshold = 0.0\n"),
            scratch("naf_threshold = 1e-3\n"),
        );
        assert_ne!(absent[0], every[0], "W and its work are charged");
        assert_ne!(absent[1], every[1], "its eigenvalues' host end is");
        assert_eq!(every, some, "the count kept is not known at planning");
    }
}

/// `naf_threshold` is refused at the table's line beside each derivative
/// and `load = true`, naming both, and where it is no threshold: negative,
/// NaN or infinite.
#[test]
fn naf_threshold_is_refused_beside_a_derivative_or_a_load() {
    let at = |t: &str| {
        format!(
            "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n\
             [nevpt2]\nquasi_degenerate = true\nnaf_threshold = {t}\n"
        )
    };
    for (t, beside, names) in [
        ("1e-3", "[gradient]\nroot = 0\n", "[gradient]"),
        ("0.0", "[gradient]\nroot = 0\n", "[gradient]"),
        ("1e-3", "[hessian]\nroot = 0\n", "[hessian]"),
        ("1e-3", "[cubic]\nroot = 0\n", "[cubic]"),
        ("1e-3", "[nac]\nstates = [0, 1]\n", "[nac]"),
        ("1e-3", "load = true\n", "load = true"),
        ("-1e-3", "", "0 or more"),
        ("nan", "", "0 or more"),
        ("inf", "", "0 or more"),
    ] {
        let tables = format!("{}{beside}", at(t));
        let error = refused(&tables, dry("", FITTED, &tables));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in ["[nevpt2] naf_threshold", names, "config:"] {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}
