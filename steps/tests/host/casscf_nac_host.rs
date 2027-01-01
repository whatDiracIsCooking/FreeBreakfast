//! `[casscf]` with `[nac]` with no device (tier 3,
//! `docs/casscf_gradient.md`, "Steps", "Config"): the plan and its
//! refusals, each an `Error` value from setup.
//!
//! - Water's CAS(4,4) over two roots with `[nac] states = [0, 1]` plans
//!   `casscf_response`, the CASSCF's `df_gradient` and `nac` after
//!   `casscf`, `Nac<Casscf>`, and no other gradient step,
//!   and budgets dry, at fixed weights and with `[casscf]
//!   dynamic_weights_beta`.
//! - `[nac] states` equal, past the last root, or missing, and `[casscf]
//!   nroots = 1`, each `InvalidConfig` naming the key; `[nac]` beside
//!   `[gradient]`, `InvalidConfig` at `[nac]`'s line; `[nac]` under the
//!   SCF, `InvalidConfig` naming the property the method has none of.

use std::marker::PhantomData;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_steps::{Casscf, Config, Nac, Run, run};

use crate::common;

/// Water in cc-pVDZ over cc-pVDZ-JKFIT, its CAS(4,4) with `casscf`
/// further keys, then `tables`.
fn text(casscf: &str, tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
         [casscf]\nncas = 4\nnelecas = 4\n{casscf}{tables}"
    )
}

/// `text`'s run on a dry budget.
fn dry(casscf: &str, tables: &str) -> Result<Run> {
    let mut config = Config::parse(&text(casscf, tables), &common::geometry(""))?;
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

/// The coupling's three steps after the CASSCF, and no gradient's sum, at
/// fixed weights and dynamic ones.
#[test]
fn the_coupling_plans_its_three_steps() {
    for casscf in ["nroots = 2\n", "nroots = 2\ndynamic_weights_beta = 3.0\n"] {
        let run = dry(casscf, "[nac]\nstates = [0, 1]\n").unwrap();
        println!("{}", run.table);
        let steps: Vec<_> = (run.plan.edges().into_iter())
            .map(|(name, _)| name)
            .collect();
        for step in [
            "scf",
            "eri",
            "casscf",
            "casscf_response",
            "df_gradient",
            "nac",
        ] {
            assert!(steps.contains(&step), "{casscf}{step}: {steps:?}");
        }
        for step in ["densities", "one_electron_gradient", "gradient"] {
            assert!(!steps.contains(&step), "{casscf}{step}: {steps:?}");
        }
        let nac = run.plan.output(Nac::<Casscf>(PhantomData));
        assert!(
            nac.casscf().is_some() && nac.nevpt2().is_none(),
            "{casscf}Nac<Casscf>"
        );
    }
}

/// `[nac] states` equal, past the last root or missing, and one root,
/// each `InvalidConfig` naming the key.
#[test]
fn the_states_are_refused_naming_the_key() {
    for (what, casscf, nac, key) in [
        (
            "equal",
            "nroots = 2\n",
            "states = [1, 1]\n",
            "[nac] states = [1, 1]",
        ),
        (
            "past the last",
            "nroots = 2\n",
            "states = [0, 2]\n",
            "[nac] states = [0, 2]",
        ),
        (
            "missing",
            "nroots = 2\n",
            "use_etfs = true\n",
            "[nac] states",
        ),
        ("one root", "", "states = [0, 1]\n", "[casscf] nroots = 1"),
    ] {
        let error = refused(what, dry(casscf, &format!("[nac]\n{nac}")));
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{what}: {error}");
        assert!(error.message.contains(key), "{what}: {error}");
    }
}

/// `[nac]` beside `[gradient]`, at `[nac]`'s line; `[nac]` under the SCF,
/// which has no coupling.
#[test]
fn the_other_plans_are_refused() {
    let error = refused(
        "beside [gradient]",
        dry("nroots = 2\n", "[gradient]\n[nac]\nstates = [0, 1]\n"),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[nac] beside [gradient]"), "{error}");
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[nac]\nstates = [0, 1]\n";
    let mut config = Config::parse(text, &common::geometry("")).unwrap();
    config.output = None;
    let error = refused("under the SCF", run(config, Backing::Dry));
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.contains(
            "[nac]: scf has no nonadiabatic coupling (implemented by: casscf, nevpt2, caspt2)"
        ),
        "{error}"
    );
}
