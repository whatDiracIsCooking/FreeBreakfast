//! `[ccsd]` with `[hessian]` with no device (tier 3,
//! `docs/ccsd_hessian.md`, "Steps", "Config"): the chain planned and
//! budgeted dry, and its refusals, each an `Error` value.
//!
//! - Water with its core frozen: the plan is the gradient's chain,
//!   `hessian_shell`, `mo_store`, `hessian_response`, `one_electron_hessian`
//!   and `df_hessian` over CCSD, `ccsd_hessian_amplitudes`,
//!   `ccsd_hessian_response` and `hessian`, and no `response_hessian`;
//!   `[scf.response] tolerance` is 1e-10 unless the table sets it, and a
//!   set one is kept.
//! - Setup refuses the folded `[ccsd_hessian]` naming `[hessian]`, and a
//!   `[scf.response] moment_derivatives` other than 1, `Unsupported`.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Executor, Plan};
use fb_steps::{Config, HessianResponseStep, MainBus, plan};

/// Water's `[ccsd]` with `[hessian]` in cc-pVDZ / cc-pVDZ-JKFIT, oxygen's
/// 1s frozen, `tables` after it.
fn text(tables: &str) -> String {
    format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[ccsd]\nfrozen_core = 1\n[hessian]\n{tables}"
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

/// Water's chain planned and budgeted dry, its steps and the CPHF's
/// tolerance, the request's and a set one.
#[test]
fn ccsd_hessian_plans_its_chain_and_requests_the_cphf_at_1e_10() {
    let water = config(&text("")).unwrap();
    assert!(water.writes("hessian") && water.writes("gradient"));
    let set = water.options::<HessianResponseStep>().tolerance;
    let plan = dry(water).expect("water's plan budgets");
    let request = plan.request(HessianResponseStep);
    assert!(request.stacks && !request.first_order, "{request:?}");
    assert_eq!(request.tolerance(set), 1e-10, "the readers' ceiling");
    let steps: Vec<&str> = plan.edges().into_iter().map(|(name, _)| name).collect();
    for step in [
        "ccsd",
        "ccsd_lambda",
        "ccsd_density",
        "ccsd_response",
        "df_gradient",
        "gradient",
        "hessian_shell",
        "mo_store",
        "hessian_response",
        "one_electron_hessian",
        "df_hessian",
        "ccsd_hessian_amplitudes",
        "ccsd_hessian_response",
        "hessian",
    ] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    assert!(!steps.contains(&"response_hessian"), "{steps:?}");

    let tight = config(&text("[scf.response]\ntolerance = 1e-12\n")).unwrap();
    let set = tight.options::<HessianResponseStep>().tolerance;
    let request = dry(tight).unwrap().request(HessianResponseStep);
    assert_eq!(request.tolerance(set), 1e-12, "a set tolerance is kept");
}

/// The error of `result`, which is refused.
fn refused<T>(what: &str, result: Result<T>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

/// Setup refuses the folded `[ccsd_hessian]`, naming `[hessian]`, and a
/// moment's derivative past the dipole, `Unsupported`.
#[test]
fn ccsd_hessian_refuses_its_folded_table_and_a_moments_derivative() {
    let error = refused(
        "[ccsd_hessian]",
        config(&text("[ccsd_hessian]\nwrite = true\n")).and_then(dry),
    );
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(
        error.message.ends_with("[ccsd_hessian] is now [hessian]"),
        "{error}"
    );
    for order in [2, 3] {
        let spelled = text(&format!("[scf.response]\nmoment_derivatives = {order}\n"));
        let error = refused("moment_derivatives", config(&spelled).and_then(dry));
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
        assert!(
            error
                .message
                .contains(&format!("moment_derivatives = {order} under [ccsd]")),
            "{error}"
        );
    }
}
