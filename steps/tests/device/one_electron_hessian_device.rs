//! The `one_electron_hessian` step on a card (tier 4): the skew water in
//! cc-pVDZ over cc-pVDZ-JKFIT, the DF-RHF converged to 1e-12 Eh and a
//! commutator of 1e-10 with no Schwarz screen, loaded from the case's run
//! directory under `tests/data/runs` (`common::loaded`), then the step's one-electron
//! term (its kinetic, potential and overlap terms summed) and its nuclear
//! term against PySCF's `df.hessian.rhf` over the same documents and
//! geometry: `_partial_hess_ejk`'s `e1` and `hess_nuc`, in
//! `tests/data/one_electron_hessian.json`, written by
//! `tests/data/one_electron_hessian_reference.py`. The test builds its own
//! plan, the chain to the SCF and the step after it, which
//! `[scf]` with `[hessian]` runs beside the gradient and the rest of the
//! Hessian.
//!
//! **The bar, one run.** Every element of each term within 1e-8
//! hartree/bohr², set by the SCF's convergence through the density: the
//! one-electron term is not stationary in the orbitals, so it moves at
//! first order in their residual, a commutator of 1e-10 through second
//! derivative integrals of a few to ten hartree/bohr² (the reference's
//! largest element is 9.5), about 1e-9; the agreement of the two integral
//! codes is about 1e-12. The nuclear term is geometry alone, so its
//! agreement is rounding's. Measured (gfx1200): 3.3e-11 and 1.3e-15. The
//! reference's orbitals are converged to PySCF's `conv_tol_grad` 1e-10:
//! at its default, 1e-6, they moved the reference's term by 3.3e-8.
//! Beside it, the rule the step's placement states (`docs/hessian.md`,
//! "Steps"): it took no lock.
//!
//! NaN-filled, and under the allocation record every test binary of the
//! steps installs (`tests/common`), so a body that reads W's scratch
//! before writing it, or allocates on the plain heap, fails here.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor, Plan, StepTime};
use fb_steps::{
    CoreHamiltonianStep, Densities, EriStep, GuessStep, HessianShellStep, MainBus, MetricStep,
    OneElectronHessian, OrthogonalizerStep, OverlapStep, Scf, ScfStep,
};
use serde_json::Value;

use common::max_abs_difference;
use fb_core::primitives::max_abs;

/// The bar on each element of a term, hartree/bohr².
const TERM_BAR: f64 = 1e-8;

/// The chain to the SCF, loaded from the case's run directory, and the
/// step, at `[hessian_shell] one_electron_bytes`, executed, with its times.
fn executed(one_electron_bytes: Option<u64>) -> (Plan<MainBus>, Vec<StepTime>) {
    let mut config = common::loaded("h2o_skew_ccpvdz", "[hessian]\n");
    config
        .options_mut::<fb_steps::HessianShellStep>()
        .one_electron_bytes = one_electron_bytes;
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(HessianShellStep)
        .add(Densities::<Scf>(PhantomData))
        .add(OneElectronHessian::<Scf>(PhantomData));
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    let times = plan.execute(&executor).expect("the chain and the step run");
    (plan, times)
}

/// A `3 n_atom × 3 n_atom` reference, its rows in turn.
fn rows(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The skew water's one-electron and nuclear terms against PySCF's, each
/// within [`TERM_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_waters_one_electron_hessian_matches_pyscfs() {
    let case: Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("one_electron_hessian.json")).unwrap(),
    )
    .unwrap();
    let (plan, times) = executed(None);

    let scf = plan.output(ScfStep);
    assert!(scf.converged());
    let de = scf.energy() - case["energy"].as_f64().unwrap();
    let step = times
        .iter()
        .find(|t| t.name == "one_electron_hessian")
        .expect("the step ran");
    assert!(step.locks.is_empty(), "it took {:?}", step.locks);

    let out = plan.output(OneElectronHessian::<Scf>(PhantomData));
    let one_electron: Vec<f64> = out
        .kinetic()
        .iter()
        .zip(out.potential())
        .zip(out.overlap())
        .map(|((t, v), s)| t + v + s)
        .collect();
    let mut report = format!("h2o: E - E_pyscf = {de:.1e}");
    let mut worst_all = 0.0_f64;
    for (key, got) in [
        ("one_electron", one_electron.as_slice()),
        ("nuclear_repulsion", out.nuclear_repulsion()),
    ] {
        let want = rows(&case[key]);
        assert_eq!(got.len(), want.len(), "{key}: (3 n_atom)²");
        assert!(got.iter().all(|g| g.is_finite()), "{key}: {got:?}");
        let worst = max_abs_difference(got, &want);
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    report += &format!("; the step {:.3} ms", step.run.as_secs_f64() * 1e3);
    println!("{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
}

/// The path past the host cap (`docs/hessian.md`, "The one-electron
/// store"), forced on the skew water by `[hessian_shell] one_electron_bytes =
/// 0`: `hessian_shell` holds no second derivative and the step builds and
/// contracts them an atom at a time, against the whole store's plan, each
/// term within 1e-10 of its largest element, the forced-batches bar; the
/// layout's fold makes them the same bits (`hessian_store`'s "A run at a
/// time"), which the bar does not ask.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_run_at_a_time_past_the_cap_gives_the_whole_stores_terms() {
    let (whole, _) = executed(None);
    let (runs, _) = executed(Some(0));
    assert!(runs.output(HessianShellStep).potential().is_empty());
    assert!(!whole.output(HessianShellStep).potential().is_empty());
    let (want, got) = (
        whole.output(OneElectronHessian::<Scf>(PhantomData)),
        runs.output(OneElectronHessian::<Scf>(PhantomData)),
    );
    let mut report = String::from("h2o, an atom a run against the whole store:");
    let mut fails = false;
    for (key, got, want) in [
        ("kinetic", got.kinetic(), want.kinetic()),
        ("potential", got.potential(), want.potential()),
        ("overlap", got.overlap(), want.overlap()),
    ] {
        let worst = max_abs_difference(got, want);
        let bar = 1e-10 * max_abs(want);
        report += &format!(" {key} {worst:.1e} (bar {bar:.1e})");
        fails |= worst.is_nan() || worst > bar;
    }
    println!("{report}");
    assert!(!fails, "{report}");
}
