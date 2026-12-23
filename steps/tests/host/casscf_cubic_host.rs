//! `[cubic]` beside `[casscf]` with no device (tier 3,
//! `docs/casscf_cubic.md`, "Steps", "Config"): the plan and each refusal,
//! an `Error` value from setup or a dry budget.
//!
//! - Water's CAS(4,4) with `[cubic]` plans the Hessian's steps, then
//!   `df_cubic`, `casscf_cubic_response` and `cubic`, `Cubic<Casscf>`
//!   reading the three, and no `casscf_response`; `[casscf]
//!   response_tolerance` unset is the cubic's ceiling, 1e-10, and a set one
//!   is kept. At two roots of weights that differ, `casscf_response` too,
//!   whose z `df_cubic` and `casscf_cubic_response` read.
//! - Refused, each by its message: a `root` past the last, other than a
//!   `[hessian]` or `[gradient] root` beside it, or beside `[scf]`,
//!   `InvalidConfig` at `[cubic]`'s line; a state average with two weights
//!   alike, its default equal weights among them, and dynamic weights,
//!   until their cubic is built, and a multiplicity above 1,
//!   `Unsupported` in the one shape; `[rasscf]` and `[nevpt2]`, which
//!   implement no cubic, `InvalidConfig` in the one shape.

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Run, run};

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, `molecule` appended to
/// `[molecule]` and `tables` after `[eri]`.
fn text(molecule: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{molecule}[basis]\nname = \"cc-pvdz\"\n[eri]\n\
         aux_basis = \"cc-pvdz-jkfit\"\n{tables}"
    )
}

/// `text`'s run on a dry budget.
fn dry(molecule: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(molecule, tables), &common::geometry(""))?;
    config.output = None;
    run(config, Backing::Dry)
}

/// The error of `tables`' dry run, which is refused.
fn refused(molecule: &str, tables: &str) -> Error {
    let Err(error) = dry(molecule, tables) else {
        panic!("{tables} is refused");
    };
    println!("{tables}: {error}");
    error
}

const CASSCF: &str = "[casscf]\nncas = 4\nnelecas = 4\n";

/// The plan, its reads and the response tolerance (the module's first
/// item).
#[test]
fn the_casscf_cubic_plans_its_three_steps_after_the_hessians() {
    let run = dry("", &format!("{CASSCF}[cubic]\n")).unwrap();
    let edges = run.plan.edges();
    let steps: Vec<&str> = edges.iter().map(|(n, _)| *n).collect();
    for step in [
        "casscf",
        "df_hessian",
        "casscf_hessian_response",
        "hessian",
        "df_cubic",
        "casscf_cubic_response",
        "cubic",
    ] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    assert!(!steps.contains(&"casscf_response"), "{steps:?}");
    let (_, reads) = (edges.iter().find(|(n, _)| *n == "cubic")).expect("the cubic");
    assert_eq!(
        reads,
        &[
            "casscf",
            "casscf_hessian_response",
            "hessian",
            "df_cubic",
            "casscf_cubic_response"
        ]
    );
    let shared = fb_core_gpu::flow::Bus::shared(&**run.plan.bus());
    let tolerance = shared.config.options::<CasscfStep>().response_tolerance;
    assert_eq!(tolerance, 1e-10, "unset: the cubic's ceiling");
    let tables = format!("{CASSCF}response_tolerance = 1e-8\n[cubic]\n");
    let config = Config::parse(&text("", &tables), &common::geometry("")).unwrap();
    let tolerance = config.options::<CasscfStep>().response_tolerance;
    assert_eq!(tolerance, 1e-8, "set: as given");
}

/// A state average at weights that differ plans `casscf_response`, and
/// the cubic's two part steps read its z, at `[cubic] root = 1` with no
/// `[hessian]` table written.
#[test]
fn a_state_averages_cubic_plans_the_gradients_z_for_its_two_part_steps() {
    let tables = format!(
        "{CASSCF}nroots = 2
weights = [0.7, 0.3]
[cubic]
root = 1
"
    );
    let run = dry("", &tables).unwrap();
    let edges = run.plan.edges();
    let reads = |step: &str| {
        let (_, reads) = (edges.iter().find(|(n, _)| *n == step)).expect(step);
        reads.clone()
    };
    for step in ["df_cubic", "casscf_cubic_response"] {
        assert!(
            reads(step).contains(&"casscf_response"),
            "{step}: {:?}",
            reads(step)
        );
    }
    assert!(
        reads("casscf_cubic_response").contains(&"df_hessian"),
        "z^x's solve reads the Hessian's stacks"
    );
}

/// The refusals of `[cubic] root`, each `InvalidConfig` at `[cubic]`'s
/// line.
#[test]
fn a_root_past_the_last_or_another_than_the_hessians_is_refused() {
    let cases = [
        (
            format!("{CASSCF}[cubic]\nroot = 1\n"),
            "config:10: [cubic] root = 1: past the last of [casscf]'s 1 roots, 0-based",
        ),
        (
            format!("{CASSCF}[hessian]\nroot = 1\n[cubic]\n"),
            "config:12: [cubic] root = 0 beside [hessian] root = 1: the cubic is of the \
             Hessian's root, so the two are one root",
        ),
        (
            format!("{CASSCF}[gradient]\nroot = 1\n[cubic]\n"),
            "config:12: [cubic] root = 0 beside [gradient] root = 1: the cubic is of the \
             Hessian's root, so the two are one root",
        ),
        (
            "[scf]\n[cubic]\nroot = 0\n".to_owned(),
            "config:8: [cubic] root = 0: a root is the CASSCF's, and the run's method is not \
             [casscf]; remove the key",
        ),
    ];
    for (tables, want) in cases {
        let error = refused("", &tables);
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert_eq!(error.message, want);
    }
}

/// A state average with two weights alike (its default equal weights
/// among them), dynamic weights and an open shell, `Unsupported` in the
/// one shape (`docs/derivatives.md`, "The refusal"); a method with no
/// cubic, `InvalidConfig` in the one shape.
#[test]
fn what_the_casscf_cubic_does_not_take_is_refused_in_the_one_shape() {
    let implemented = "(implemented by: casscf at nroots = 1, casscf at weights that all differ)";
    let cases = [
        (
            format!("{CASSCF}nroots = 2\n[cubic]\n"),
            "nroots = 2 with equal weights".to_owned(),
        ),
        (
            format!("{CASSCF}nroots = 3\nweights = [0.4, 0.4, 0.2]\n[cubic]\n"),
            "weights = [0.4, 0.4, 0.2]".to_owned(),
        ),
        (
            format!("{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[cubic]\n"),
            "dynamic_weights_beta = 3".to_owned(),
        ),
    ];
    for (tables, average) in cases {
        let error = refused("", &tables);
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert_eq!(
            error.message,
            format!("config:7: [cubic]: casscf at {average} has no third derivative {implemented}")
        );
    }
    let error = refused("multiplicity = 3\n", &format!("{CASSCF}[cubic]\n"));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert!(
        error.message.ends_with(
            "[cubic]: casscf at multiplicity = 3 has no third derivative (implemented by: \
             casscf at multiplicity = 1)"
        ),
        "{error}"
    );
    let methods = [
        (
            "[rasscf]\nras = [1, 2, 1]\nnelecas = 4\nmax_holes = 1\nmax_electrons = 1\n",
            "rasscf",
        ),
        ("[casscf]\nncas = 4\nnelecas = 4\n[nevpt2]\n", "nevpt2"),
    ];
    for (tables, method) in methods {
        let error = refused("", &format!("{tables}[cubic]\n"));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        assert!(
            error.message.ends_with(&format!(
                "[cubic]: {method} has no third derivative (implemented by: scf, casscf)"
            )),
            "{error}"
        );
    }
}
