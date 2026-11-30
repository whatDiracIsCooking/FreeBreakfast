//! The `one_electron_gradient` step on a card (tier 4): water in cc-pVDZ
//! over cc-pVDZ-JKFIT, the DF-RHF converged to 1e-12 Eh and a commutator
//! of 1e-10 with no Schwarz screen, then the step's kinetic, potential,
//! overlap and nuclear-repulsion terms against PySCF's `df.grad.rhf` over
//! the same documents and geometry: the `df_rhf` section of
//! `tests/data/gradient.json`, copied from
//! `experimental/rhf_gradient/tests/data/gradient.json`, the C++ tree's
//! reference (`cpp-final:test/gtest/data/gradient/gradient.json`), its
//! provenance inside, written by `tools/emit/gradient_reference.py`. No
//! calculation adds the step yet, so the test builds the plan: the chain
//! to the SCF and the step after it.
//!
//! **The bar, one run.** Every component of each term within 1e-8
//! hartree/bohr of PySCF's, the bar the C++ `df_rhf` test held, set by the
//! SCF's tolerance: a term is not stationary in the orbitals, so it moves
//! at first order in their residual, a commutator of 1e-10 through
//! derivative integrals of a few hartree/bohr, and the agreement of the
//! two integral codes is about 1e-12. Beside it, the rule the step's
//! placement states (`docs/gradient.md`, "Steps"): it took no lock.
//!
//! NaN-filled, and under the allocation record every test binary of the
//! steps installs (`tests/common`), so a `run` that reads W's scratch
//! before writing it, or allocates on the plain heap, fails here. Well
//! under a second of the step on an RTX A6000.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor};
use fb_steps::{
    CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep, OneElectronGradientStep,
    OrthogonalizerStep, OverlapStep, ScfStep,
};
use serde_json::Value;

use common::max_abs_difference;

/// The bar on each component of a term, hartree/bohr.
const TERM_BAR: f64 = 1e-8;

/// The case `name` of `tests/data/gradient.json`'s `df_rhf`.
fn case(name: &str) -> Value {
    let json: Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("gradient.json")).unwrap())
            .unwrap();
    json["df_rhf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// An `n_atom × 3` reference, its rows in turn.
fn rows(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// Water's four one-electron terms against PySCF's, each within
/// [`TERM_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_one_electron_terms_match_pyscfs() {
    let mut case = case("h2o_ccpvdz");
    // The closed shell the reference does not write.
    case["multiplicity"] = 1.into();
    let mut config = common::reference_config(&case, "one_electron_gradient_");
    config.eri.as_mut().unwrap().schwarz_threshold = 0.0;
    let scf = config.scf.as_mut().unwrap();
    scf.max_iterations = 200;
    scf.energy_tolerance = 1e-12;
    scf.commutator_tolerance = 1e-10;

    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(OneElectronGradientStep);
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    let times = plan.execute(&executor).expect("the chain and the step run");

    let scf = plan.output(ScfStep);
    assert!(scf.converged());
    let de = scf.energy() - case["energy"].as_f64().unwrap();
    let step = times
        .iter()
        .find(|t| t.name == "one_electron_gradient")
        .expect("the step ran");
    assert!(step.locks.is_empty(), "it took {:?}", step.locks);

    let out = plan.output(OneElectronGradientStep);
    let terms = &case["terms"];
    let mut report = format!("h2o_ccpvdz: E - E_pyscf = {de:.1e}");
    let mut worst_all = 0.0_f64;
    for (key, got) in [
        ("kinetic", out.kinetic()),
        ("potential", out.potential()),
        ("overlap", out.overlap()),
        ("nuclear_repulsion", out.nuclear_repulsion()),
    ] {
        let want = rows(&terms[key]);
        assert_eq!(got.len(), want.len(), "{key}: n_atom × 3");
        let worst = max_abs_difference(got, &want);
        assert!(got.iter().all(|g| g.is_finite()), "{key}: {got:?}");
        report += &format!(", {key} {worst:.1e}");
        worst_all = worst_all.max(worst);
    }
    report += &format!("; the step {:.3} ms", step.run.as_secs_f64() * 1e3);
    println!("{report}");
    assert!(worst_all <= TERM_BAR, "{report}");
}
