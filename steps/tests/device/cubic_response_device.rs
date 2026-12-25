//! The `cubic_response` step on a card (tier 4): the skew water in
//! cc-pVDZ over cc-pVDZ-JKFIT, the SCF loaded from the case's run
//! directory (`common::loaded`), then `hessian_shell`, `hessian_response`
//! with the first-order stacks the step requests, at the CPHF tolerance of
//! the reference cases (`common::TIGHT_CPHF`, 1e-10), and the step.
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
//! - **The widths**: the run at the least `[eri] mem_per_gpu` at which
//!   the plan is accepted and `hessian_response` takes every atom a batch,
//!   the step's own runs and blocks there narrower (`docs/cubic.md`, "What
//!   it holds"), against the run with the key unset, every atom a run:
//!   each group within 1e-10 of its largest element, the same sums in
//!   another order (`n ε` of terms of order ten). The narrow run of one
//!   atom splits the MO stacks S^x and κ^x into three runs on the device,
//!   the widest's holds them in one.
//!
//! Beside them, the step's placement (`docs/cubic.md`, "Steps"): the
//! manager's lock and every GPU's. NaN-filled, under the allocation record
//! (`tests/common`). And, with no device (dry), gly5's run in cc-pVDZ /
//! cc-pVDZ-JKFIT sized within a set key, its own device scratch past the
//! run's calls' least within it, and the run's width with the key unset.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::{Backing, Kind, LockId, ManagerId};
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_integrals::df_eri::EriManager;
use fb_steps::{
    Config, CoreHamiltonianStep, CubicResponseStep, EriStep, GuessStep, HessianResponseStep,
    HessianShellStep, MainBus, MetricStep, MoStoreStep, OrthogonalizerStep, OverlapStep, ScfStep,
};
use serde_json::Value;

use common::max_abs_difference;
use fb_core::primitives::max_abs;

/// E0 against the reference implementation, of its largest element.
const REFERENCE_BAR: f64 = 1e-8;
/// The narrowest widths against the widest, of each group's largest.
const WIDTHS_BAR: f64 = 1e-10;

/// The skew water's config: its SCF loaded, `[eri] mem_per_gpu` `mem`.
fn water(mem: Option<u64>) -> Config {
    let mut config = common::loaded("h2o_skew_ccpvdz", "[hessian]\n");
    config.options_mut::<EriStep>().mem_per_gpu = mem;
    config
}

/// The chain to the SCF, then `hessian_shell`, `hessian_response` and the
/// step, over `config` and `backing`, budgeted: the plan, or the refusal.
// FULL CHAIN: the step reads the Hessian's response, which reads the SCF.
fn budgeted(config: Config, backing: Backing) -> fb_core::error_handling::Result<Plan<MainBus>> {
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
    let plan = dag.build(MainBus::setup(config, backing)?)?;
    plan.budget(&executor)?;
    Ok(plan)
}

/// The skew water's chain and the step at `[eri] mem_per_gpu` `mem`,
/// executed.
fn executed(mem: Option<u64>) -> Plan<MainBus> {
    let plan = budgeted(water(mem), Backing::Real).unwrap();
    let executor = Executor::new(plan.bus().shared().config.resources.host_task_threads);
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
/// three), and the step's derivative transform, transform and pass of a
/// block of one left factor.
fn least_calls(plan: &Plan<MainBus>) -> u64 {
    let shared = plan.bus().shared();
    let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let o = dims.n_beta;
    [
        EriStep::least_mem_per_gpu(dims, 2) as usize,
        EriManager::jk_derivative_least(&dims.eri, aux, o, 1).0,
        EriManager::jk_least(&dims.eri, (Some(o), 1), (6, 2)).0,
        EriManager::transform_derivative_least(&dims.eri, aux, (o, o)).0,
        EriManager::transform_least(&dims.eri, (o, o)).0,
        EriManager::lambda_stack_least(&dims.eri, (o, 3 * o), 1).0,
    ]
    .into_iter()
    .max()
    .unwrap() as u64
}

/// E0 against the reference implementation; both groups at the least
/// widths against the widest; the manager's lock.
///
/// Slow: `cubic_device.rs`' `the_skew_water_matches_the_hessians_difference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_waters_response_groups_match_the_reference_and_their_widths() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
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

    let n_atom = wide.bus().shared().dims.n_atom;
    let mem = narrow_mem_per_gpu(least_calls(&wide), n_atom);
    let narrow = executed(Some(mem));
    let tight = narrow.output(CubicResponseStep);
    let batch = narrow.output(HessianResponseStep).atoms();
    println!(
        "at {mem} bytes: {} atoms a run, {} left factors a block; hessian_response's batch {batch}",
        tight.atoms(),
        tight.block()
    );
    assert!(
        tight.atoms() < batch,
        "the step's run is its own, narrower than the Hessian's batch"
    );
    assert!(
        tight.atoms() < out.atoms() && tight.block() < out.block(),
        "the narrow widths are narrower"
    );
    assert!(
        out.atoms() == n_atom && tight.atoms() < n_atom,
        "the widest holds the stacks whole, the narrow splits them"
    );
    for (name, a, b) in [("E1", tight.e1(), out.e1()), ("E0", tight.e0(), out.e0())] {
        let (largest, off) = (max_abs(b), max_abs_difference(a, b));
        println!("{name} at the narrow widths: {off:.2e} of {largest:.3e}");
        assert!(largest > 1e-2, "{name} is not empty");
        assert!(
            off <= WIDTHS_BAR * largest,
            "{name}: {off:e} of {largest:e}"
        );
    }
}

/// The least `[eri] mem_per_gpu`, from `least` up, at which the skew
/// water's plan is accepted (dry) and `hessian_response` takes all
/// `n_atom` atoms a batch: the larger of the least the step's run of one
/// atom fits at and the least the Hessian's whole batch does, each found
/// by bisection over dry plans, both monotone in the key.
fn narrow_mem_per_gpu(least: u64, n_atom: usize) -> u64 {
    let lowest = |accepts: &dyn Fn(u64) -> bool| {
        let (mut lo, mut hi) = (least, least);
        while !accepts(hi) {
            (lo, hi) = (hi, 2 * hi);
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if accepts(mid) { hi = mid } else { lo = mid }
        }
        hi
    };
    let step = lowest(&|mem| budgeted(water(Some(mem)), Backing::Dry).is_ok());
    let whole = lowest(&|mem| {
        budgeted(water(Some(mem)), Backing::Dry)
            .is_ok_and(|plan| plan.output(HessianResponseStep).atoms() == n_atom)
    });
    step.max(whole)
}

/// gly5's run in cc-pVDZ / cc-pVDZ-JKFIT, budgeted with no device: at a
/// set key of 4 GiB its own device scratch beside the run's calls' least
/// is within the key, a run narrower than every atom; with the key unset
/// it is planned at the run its line names (`docs/cubic.md`, "What it
/// holds"). Each line names the transforms of B the widths make.
#[test]
// FULL CHAIN: gly5's plan sized on the card, which no run directory holds.
fn gly5s_run_is_sized_within_the_key() {
    let config = |mem: Option<u64>| {
        let text = "[molecule]\nxyz = \"gly5.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[eri]\n\
                    aux_basis = \"cc-pvdz-jkfit\"\n[scf]\n[hessian]\n";
        let mut config = Config::parse(text, &common::geometry("")).unwrap();
        config.output = None;
        config.options_mut::<EriStep>().mem_per_gpu = mem;
        config
    };
    for mem in [Some(4u64 << 30), None] {
        let plan = budgeted(config(mem), Backing::Dry).unwrap();
        let shared = plan.bus().shared();
        let (dims, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
        let out = plan.output(CubicResponseStep);
        let scratch = plan
            .bus()
            .ledger()
            .regions()
            .into_iter()
            .filter(|r| r.step == "cubic_response" && r.gpu == 0 && r.kind == Kind::Device)
            .map(|r| r.bytes)
            .sum::<u64>();
        // The step's passes over B: c's transform, then a run's `(L_z | B
        // | C_o)` a block of its coordinates, at most n_ao / n_occ, and one
        // `lambda_stack` a block of every x.
        let (s, b, x) = (out.atoms(), out.block(), 3 * dims.n_atom);
        let zb = b.min(3 * s).min(dims.n_ao / dims.n_beta).max(1);
        let passes = 1
            + (0..dims.n_atom)
                .step_by(s)
                .map(|a| (3 * (a + s).min(dims.n_atom) - 3 * a).div_ceil(zb) + x.div_ceil(b))
                .sum::<usize>();
        println!(
            "gly5 (n_ao {}, n_aux {}, n_occ {}), [eri] mem_per_gpu {mem:?}: {s} of {} atoms a \
             run, {b} left factors a block, {passes} passes over B, {scratch} bytes of \
             device scratch; hessian_response's batch {}",
            dims.n_ao,
            dims.eri.n_aux,
            dims.n_beta,
            dims.n_atom,
            plan.output(HessianResponseStep).atoms()
        );
        assert!(out.atoms() >= 1 && out.atoms() < dims.n_atom);
        if let Some(mem) = mem {
            let o = dims.n_beta;
            let records = EriManager::gradient_scratch(&dims.eri, dims.n_atom);
            let records = EriManager::transform_derivative_scratch(&dims.eri, records).0 as u64;
            let least = [
                EriManager::jk_derivative_least(&dims.eri, aux, o, 1).0,
                EriManager::transform_derivative_least(&dims.eri, aux, (o, o)).0,
                EriManager::transform_least(&dims.eri, (zb * o, o)).0,
                EriManager::lambda_stack_least(&dims.eri, (o, 3 * s * o), b).0,
            ]
            .into_iter()
            .max()
            .unwrap() as u64;
            let own = scratch - records;
            assert!(least + own <= mem, "{least} + {own} past {mem}");
        }
    }
}
