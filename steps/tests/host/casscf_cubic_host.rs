//! `[cubic]` beside `[casscf]` with no device (tier 3,
//! `docs/casscf_cubic.md`, "Steps", "Config"): the plan and each refusal,
//! an `Error` value from setup or a dry budget.
//!
//! - Water's CAS(4,4) with `[cubic]` plans the Hessian's steps, then
//!   `df_cubic`, `casscf_cubic_response` and `cubic`, `Cubic<Casscf>`
//!   reading the three, and no `casscf_response`; `[casscf]
//!   response_tolerance` unset is the cubic's ceiling, 1e-10, and a set one
//!   is kept. At two roots of weights that differ, equal or with an
//!   equal-weight block, `casscf_response` too, whose z `df_cubic` and
//!   `casscf_cubic_response` read. At dynamic weights, with `[cubic]`'s
//!   refusal lifted (`fb_steps::DYNAMIC_CUBIC_TERM`), the two part steps
//!   budget root I's term: `casscf_response` and `df_hessian` planned for
//!   them, no refusal of their own; and `casscf_cubic_roots`, after
//!   `casscf_hessian_response` and so after `df_hessian`, which `cubic`
//!   reads, its heap each root's `(3 n_atom)³` and its scratch on gpu0's
//!   rows. At fixed weights it is not planned.
//! - Refused, each by its message: a `root` past the last, other than a
//!   `[hessian]` or `[gradient] root` beside it, or beside `[scf]`,
//!   `InvalidConfig` at `[cubic]`'s line; dynamic weights, until their
//!   cubic is built, and a multiplicity above 1,
//!   `Unsupported` in the one shape; `[rasscf]` and `[nevpt2]`, which
//!   implement no cubic, `InvalidConfig` in the one shape.

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use fb_steps::{CasscfStep, Config, DYNAMIC_CUBIC_TERM, Run, run};

/// Held by every case that reads or sets [`DYNAMIC_CUBIC_TERM`], a
/// process-wide switch the cases share.
static TERM: Mutex<()> = Mutex::new(());

/// [`DYNAMIC_CUBIC_TERM`] set while it lives, under [`TERM`].
struct Term(#[allow(dead_code, reason = "held for its drop")] std::sync::MutexGuard<'static, ()>);

impl Term {
    fn set() -> Term {
        let held = TERM
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        DYNAMIC_CUBIC_TERM.store(true, Ordering::Relaxed);
        Term(held)
    }
}

impl Drop for Term {
    fn drop(&mut self) {
        DYNAMIC_CUBIC_TERM.store(false, Ordering::Relaxed);
    }
}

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

/// A state average at fixed weights plans `casscf_response`, and the
/// cubic's two part steps read its z, at `[cubic] root = 1` with no
/// `[hessian]` table written: weights that differ, the default equal
/// ones, and an equal-weight block beside a rotating root.
#[test]
fn a_state_averages_cubic_plans_the_gradients_z_for_its_two_part_steps() {
    let averages = [
        "nroots = 2\nweights = [0.7, 0.3]\n",
        "nroots = 2\n",
        "nroots = 3\nweights = [0.4, 0.4, 0.2]\n",
    ];
    for average in averages {
        let run = dry("", &format!("{CASSCF}{average}[cubic]\nroot = 1\n")).unwrap();
        let edges = run.plan.edges();
        let reads = |step: &str| {
            let (_, reads) = (edges.iter().find(|(n, _)| *n == step)).expect(step);
            reads.clone()
        };
        for step in ["df_cubic", "casscf_cubic_response"] {
            assert!(
                reads(step).contains(&"casscf_response"),
                "{average}{step}: {:?}",
                reads(step)
            );
        }
        assert!(
            reads("casscf_cubic_response").contains(&"df_hessian"),
            "{average}: z^x's solve reads the Hessian's stacks"
        );
    }
}

/// At dynamic weights, `[cubic]`'s refusal lifted, the plan budgets: the
/// two part steps take the dynamic weights, reading `casscf_response`'s z
/// of the mix and `df_hessian`'s stacks.
#[test]
fn at_dynamic_weights_the_two_part_steps_budget_root_is_term() {
    let _term = Term::set();
    let tables = format!("{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[cubic]\n");
    let run = dry("", &tables).unwrap();
    let edges = run.plan.edges();
    let reads = |step: &str| {
        let (_, reads) = (edges.iter().find(|(n, _)| *n == step)).expect(step);
        reads.clone()
    };
    for step in ["df_cubic", "casscf_cubic_response"] {
        for read in ["casscf_response", "df_hessian"] {
            assert!(reads(step).contains(&read), "{step}: {:?}", reads(step));
        }
    }
}

/// At dynamic weights `cubic` reads `casscf_cubic_roots`, planned past
/// `casscf_hessian_response` (and so `df_hessian`), its heap
/// `nroots (3 n_atom)³` doubles and the scalars, and its scratch on gpu0's
/// rows; at fixed
/// weights, of two roots or one, it is not planned.
#[test]
fn at_dynamic_weights_alone_cubic_reads_each_roots_third() {
    let _term = Term::set();
    let tables = format!("{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[cubic]\n");
    let run = dry("", &tables).unwrap();
    let edges = run.plan.edges();
    let at = |step: &str| edges.iter().position(|(n, _)| *n == step).expect(step);
    let (_, reads) = &edges[at("casscf_cubic_roots")];
    assert!(reads.contains(&"casscf_hessian_response"), "{reads:?}");
    assert!(at("df_hessian") < at("casscf_cubic_roots"));
    assert!(edges[at("cubic")].1.contains(&"casscf_cubic_roots"));
    // Two roots of water's (3 · 3)³ doubles, then D_x E_s, D_xy E_s, a_s,
    // a_{s,x} and a_{s,xy}: 2 (729 + 9 + 81 + 1 + 9 + 81) doubles, 14.22 KiB.
    let rows: Vec<&str> = (run.table.lines())
        .filter(|l| l.trim_start().starts_with("casscf_cubic_roots"))
        .collect();
    println!("{}", rows.join("\n"));
    assert!(rows[0].ends_with("14.22 KiB"), "{rows:?}");
    assert!(
        rows.iter().any(|l| l.contains("at offset")),
        "its scratch on gpu0: {rows:?}"
    );
    drop(_term);
    for fixed in ["nroots = 2\n", ""] {
        let run = dry("", &format!("{CASSCF}{fixed}[cubic]\n")).unwrap();
        let edges = run.plan.edges();
        assert!(
            edges.iter().all(|(n, _)| *n != "casscf_cubic_roots"),
            "{fixed}"
        );
    }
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

/// Dynamic weights and an open shell, `Unsupported` in the one shape
/// (`docs/derivatives.md`, "The refusal"); a method with no cubic,
/// `InvalidConfig` in the one shape.
#[test]
fn what_the_casscf_cubic_does_not_take_is_refused_in_the_one_shape() {
    let _unset = TERM
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let error = refused(
        "",
        &format!("{CASSCF}nroots = 2\ndynamic_weights_beta = 3.0\n[cubic]\n"),
    );
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    assert_eq!(
        error.message,
        "config:7: [cubic]: casscf at dynamic_weights_beta = 3 has no third derivative \
         (implemented by: casscf at nroots = 1, casscf at fixed weights)"
    );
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
