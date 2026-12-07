//! The `cubic_response` step on a card (tier 4): the skew water in
//! cc-pVDZ over cc-pVDZ-JKFIT, the SCF loaded from the case's run
//! directory (`common::loaded`), then `hessian_shell`, `hessian_response`
//! under `[hessian] first_order_fock` at the CPHF tolerance of the
//! reference cases (`common::TIGHT_CPHF`, 1e-10), and the step.
//!
//! **The bars, one run, by analysis.**
//!
//! - **E0 within 1e-8 of its largest element** against
//!   `tests/pytest/test_cubic_formula.py`'s `group_e0`, the page's
//!   reference implementation, evaluated by
//!   `tools/emit/cubic_response_reference.py` on PySCF's converged
//!   quantities over the same sets (`cubic_response.json`): C, ε, U^x
//!   solved dense, S^x, F^[x] and the fitted tensor with its first
//!   derivatives. Both sides' U^x are off the exact CPHF solution by their
//!   residuals over M, the step's at 1e-10 and the reference's dense
//!   solve's at rounding, and both orbitals by their SCF's stopping
//!   commutator, 1e-10; E0 is first order in each, carried by O(1)
//!   contractions of first-order stacks of order ten, so a few 1e-9 of
//!   an element of order one. A dropped or mis-signed term is an O(1e-2)
//!   part of an element.
//! - **The widths**: the run at the least `[eri] mem_per_gpu` the plan
//!   takes, its runs and blocks the narrowest, against the run with the
//!   key unset, every atom a run: each group within 1e-10 of its largest
//!   element, the same sums in another order (`n ε` of terms of order
//!   ten). The least's run of one atom splits the MO stacks S^x and κ^x
//!   into three runs on the device, the widest's holds them in one.
//!
//! Beside them, the step's placement (`docs/cubic.md`, "Steps"): the
//! manager's lock and every GPU's. NaN-filled, under the allocation record
//! (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's run"
)]

mod common;

use fb_core_gpu::budget::{Backing, LockId, ManagerId};
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_integrals::df_eri::EriManager;
use fb_steps::{
    Calculation, CoreHamiltonianStep, CubicResponseStep, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep, ScfStep,
};
use serde_json::Value;

use common::{max_abs, max_abs_difference};

/// E0 against the reference implementation, of its largest element.
const REFERENCE_BAR: f64 = 1e-8;
/// The narrowest widths against the widest, of each group's largest.
const WIDTHS_BAR: f64 = 1e-10;

/// The chain to the SCF, loaded, then `hessian_shell`,
/// `hessian_response` under `[hessian] first_order_fock` and the step, at
/// `[eri] mem_per_gpu` `mem`, executed.
fn executed(mem: Option<u64>) -> Plan<MainBus> {
    let mut config = common::loaded("h2o_skew_ccpvdz", Calculation::Hessian);
    config.hessian.as_mut().expect("[hessian]").first_order_fock = true;
    config.eri.as_mut().expect("[eri]").mem_per_gpu = mem;
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(MoStoreStep)
        .add(HessianShellStep)
        .add(HessianResponseStep)
        .add(CubicResponseStep);
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).unwrap())
        .unwrap();
    plan.budget(&executor).unwrap();
    let times = plan.execute(&executor).expect("the chain and the step run");
    assert!(plan.output(ScfStep).converged());
    let step = times
        .iter()
        .find(|t| t.name == "cubic_response")
        .expect("the step ran");
    assert!(
        step.locks.contains(&LockId::Manager(ManagerId::Eri)),
        "it took {:?}",
        step.locks
    );
    plan
}

/// The least `[eri] mem_per_gpu` that holds the plan's calls at a run of
/// one atom: the ERI's build, `hessian_response`'s derivative J/K run and
/// pass of its six response densities (three coordinates, the dipole's
/// three), and the step's derivative transform and transforms.
fn least_mem_per_gpu(plan: &Plan<MainBus>) -> u64 {
    let shared = plan.bus().shared();
    let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let (n, o) = (dims.n_ao, dims.n_beta);
    [
        EriStep::least_mem_per_gpu(dims, 2) as usize,
        EriManager::jk_derivative_least(&dims.eri, aux, o, 1).0,
        EriManager::jk_least(&dims.eri, (Some(o), 1), (6, 2)).0,
        EriManager::transform_derivative_least(&dims.eri, aux, (o, o)).0,
        EriManager::transform_least(&dims.eri, (o, n)).0,
    ]
    .into_iter()
    .max()
    .unwrap() as u64
}

/// E0 against the reference implementation; both groups at the least
/// widths against the widest; the manager's lock.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_waters_response_groups_match_the_reference_and_their_widths() {
    let wide = executed(None);
    let out = wide.output(CubicResponseStep);
    let x = 3 * wide.bus().shared().dims.n_atom;
    assert_eq!(out.e0().len(), x * x * x);

    let reference: Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("cubic_response.json")).unwrap(),
    )
    .unwrap();
    let e0 = fb_io::npy::read_npy(&common::data(reference["e0"].as_str().unwrap()))
        .unwrap()
        .data;
    let (largest, off) = (max_abs(&e0), max_abs_difference(out.e0(), &e0));
    println!(
        "E0 against the reference: max |E0| {largest:.6e}, off {off:.2e}; max |E1| {:.6e}; {} \
         atoms a run, {} left factors a block, {} passes",
        max_abs(out.e1()),
        out.atoms(),
        out.block(),
        out.passes()
    );
    assert!(out.e0().iter().chain(out.e1()).all(|v| v.is_finite()));
    assert!(largest > 1e-2, "the reference is not empty");
    assert!(
        off <= REFERENCE_BAR * largest,
        "E0 is {off:e} off the reference, of {largest:e}"
    );

    let narrow = executed(Some(least_mem_per_gpu(&wide)));
    let tight = narrow.output(CubicResponseStep);
    println!(
        "at the least: {} atoms a run, {} left factors a block",
        tight.atoms(),
        tight.block()
    );
    let n_atom = wide.bus().shared().dims.n_atom;
    assert!(
        tight.atoms() < out.atoms() && tight.block() < out.block(),
        "the least widths are narrower"
    );
    assert!(
        out.atoms() == n_atom && tight.atoms() < n_atom,
        "the widest holds the stacks whole, the least splits them"
    );
    for (name, a, b) in [("E1", tight.e1(), out.e1()), ("E0", tight.e0(), out.e0())] {
        let (largest, off) = (max_abs(b), max_abs_difference(a, b));
        println!("{name} at the least widths: {off:.2e} of {largest:.3e}");
        assert!(largest > 1e-2, "{name} is not empty");
        assert!(
            off <= WIDTHS_BAR * largest,
            "{name}: {off:e} of {largest:e}"
        );
    }
}
