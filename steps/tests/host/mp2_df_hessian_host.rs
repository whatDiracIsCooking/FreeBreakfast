//! `df_hessian` over MP2 with no device (tier 3, `docs/mp2_hessian.md`,
//! "Steps", "What it holds"): `DfHessian<Mp2>` and
//! `OneElectronHessian<Mp2>` planned and budgeted dry in the calculation's
//! own plan, and its refusals, each an `Error` value.
//!
//! - Water with its core frozen under `[mp2]` with `[hessian]`: the two
//!   steps planned by MP2's sum, `df_hessian` with its two Coulomb pairs and
//!   no tenants of its own, and the budget charges MP2's `df_gradient`'s
//!   store and partner with the sides kept for the sum, `2 n_aux n_occ n_mo
//!   + n_aux n_act n_vir` doubles each, and the explicit part's seven
//!   terms, `df_hessian`'s three and `one_electron_hessian`'s four.
//! - The budget refuses gly10's store and partner with the kept sides past
//!   a 16 GiB host cap, which holds them without, naming the cross sides
//!   and the bytes.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;
use std::marker::PhantomData;

use fb_core::error_handling::{Error, ErrorKind, Result};
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Executor, Plan};
use fb_steps::{Config, DfHessian, MainBus, Mp2, OneElectronHessian, plan};

/// `xyz`'s `[mp2]` with `[hessian]` in cc-pVDZ / cc-pVDZ-JKFIT with
/// its 1s cores frozen, `tables` after `[eri]`.
fn text(xyz: &str, tables: &str) -> String {
    format!(
        "[mp2]\n[hessian]\n[molecule]\nxyz = \"{xyz}\"\n[basis]\nname = \
         \"cc-pvdz\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n{tables}"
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

/// The error of `result`, which is refused.
fn refused<T>(what: &str, result: Result<T>) -> Error {
    let Err(error) = result else {
        panic!("{what} is refused");
    };
    println!("{what}: {error}");
    error
}

/// Water's `df_hessian` and `one_electron_hessian` over MP2 planned and
/// budgeted dry, and the kept sides charged.
#[test]
fn waters_explicit_part_is_planned_and_budgeted() {
    let config = config(&text("h2o.xyz", "[df_hessian]\n")).unwrap();
    assert!(!config.writes("df_hessian"));
    let plan = dry(config).expect("water's plan budgets");
    let steps: Vec<&str> = plan.edges().into_iter().map(|(name, _)| name).collect();
    for step in ["one_electron_hessian", "df_hessian"] {
        assert!(steps.contains(&step), "{step} in {steps:?}");
    }
    let dims = &plan.bus().shared().dims;
    let (q, o, n) = (dims.eri.n_aux, dims.n_beta, dims.n_ao);
    let (a, v) = (o - 1, n - o);
    assert_eq!((q, o, n), (116, 5, 24));
    // A dry budget allocates nothing: the slabs are charged, not made.
    assert!(
        plan.output(DfHessian::<Mp2>(PhantomData))
            .three_center()
            .is_empty()
    );
    assert!(
        plan.output(OneElectronHessian::<Mp2>(PhantomData))
            .kinetic()
            .is_empty()
    );
    let kept = 8 * (2 * q * o * n + q * a * v) as u64;
    let terms = 8 * 7 * (9 * 9) as u64;
    assert!(plan.bus().ledger().heap_total() >= 2 * kept + terms);
}

/// gly10's store and partner with the kept sides past a 16 GiB host cap,
/// which holds them without (`mp2_gradient_steps_host.rs` holds the
/// gradient's at 9 GiB): `Unsupported`, naming the cross sides, the
/// slabs' bytes and the cap's. The refusal is MP2's `df_gradient`'s.
#[test]
fn the_kept_sides_past_the_host_heap_are_refused() {
    let mut config = config(&text("gly10.xyz", "[df_hessian]\n")).unwrap();
    config.resources.host_cap_mib = Some(16 << 10);
    let error = refused("gly10's kept sides", dry(config));
    assert_eq!(error.kind, ErrorKind::Unsupported, "{error}");
    let (q, o, n, a, v) = (3606u64, 155, 734, 114, 579);
    let bytes = 8 * (2 * (2 * q * o * n + q * a * v) + 3 * q * a * v);
    assert!(
        error.message.contains(&format!(
            "the gradient's store and its partner, with c and L⁻ᵀ T D̄ kept for the \
             Hessian's cross sides, {q} aux functions × {o} occupied × {n} orbitals each, take \
             {bytes} bytes of the host heap with B_ia, Γ_ia and its transposed copy, past the \
             host cap's {}",
            16u64 << 30
        )),
        "{error}"
    );
}
