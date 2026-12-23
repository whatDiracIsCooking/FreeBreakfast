//! The screen at its default threshold (tier 4): a build where `[eri]
//! schwarz_threshold`'s default, 1e-12, drops tasks, held to the
//! unscreened build within the bound it reports (`docs/conventional_eri.md`,
//! "The build"; "The screen", on [`ConventionalManager`]).
//!
//! Water in cc-pVDZ drops nothing at the default, every pair's bound
//! being near 0.09 or more (`build_tests.rs`). Two waters 15 Å apart do:
//! a pair of shells on different waters decays as the Gaussian product's
//! `exp(-ab/(a+b) R²)`, near `exp(-49)` at `R` = 28 bohr in cc-pVDZ for
//! even the most diffuse, hydrogen's s of exponent 0.122 with itself, and
//! near `exp(-66)` in STO-3G, whose most diffuse is hydrogen's 0.169, so
//! every task with such a pair is under the threshold. The gate runs the
//! dimer in STO-3G; cc-pVDZ's, its d shells among the tasks, is slow
//! (`docs/testing.md`, "Slow cases").
//! The plan is one all-GPU step whose `Output` is the
//! [`ConventionalManager`], at the least `[eri] mem_per_gpu`, on one GPU
//! and on two logical GPUs sharing device 0's card.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![allow(
    clippy::disallowed_macros,
    reason = "a test's small host arrays, outside any step's body"
)]

use std::path::Path;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Cap, Caps, Lease, Ledger, LockId, ManagerId};
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};

use super::{ConventionalManager, Slab};
use crate::df_eri::EriDims;

/// `[eri] schwarz_threshold`'s default.
const DEFAULT_THRESHOLD: f64 = 1e-12;

/// Two waters 15 Å apart in the carried set `name`, spherical, as the
/// pipeline places them.
fn dimer(name: &str) -> BasisSet {
    let xyz = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/h2o_dimer_15a.xyz");
    let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
    fb_io::basis::resolve_basis(name)
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap()
}

struct Shared {
    basis: BasisSet,
    dims: EriDims,
    mem_per_gpu: u64,
    threshold: f64,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<ConventionalManager>,
}

impl Bus for Run {
    type Shared = Shared;
    fn shared(&self) -> &Shared {
        &self.shared
    }
    fn ledger(&self) -> &Ledger {
        &self.ledger
    }
    fn locks(&self) -> &Locks {
        &self.locks
    }
}

/// An open shell's widest product, `G` and `X` held: two Fock matrices.
const PRODUCTS: (bool, usize) = (true, 2);

/// The step: all-GPU, a ring of two, the manager its `Output`.
#[derive(Clone, Copy)]
struct Eri;

impl Step<Run> for Eri {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = ConventionalManager;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ConventionalManager> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ConventionalManager> {
        let manager = ConventionalManager::new(
            &s.dims,
            &s.basis,
            2,
            Some(s.mem_per_gpu),
            (s.threshold, false, false),
            PRODUCTS,
            budget,
        )?;
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        Ok(manager)
    }

    fn compute(
        out: &mut ConventionalManager,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        out.build(&s.dims, &s.basis, held, streams, scratch)
    }
    fn load(
        _: &mut Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Self::Output,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A slab built: which, its packed rows whole, and each pass's dropped
/// tasks and their bound.
type Built = (Slab, Vec<f64>, Vec<(usize, f64)>);

/// `G` and `X` of `basis` built on `devices` at `mem_per_gpu` and
/// `threshold`, each read back whole with what the screen dropped, and
/// the budget's table.
///
/// The caps are fixed, 8 GiB a GPU and 64 GiB of host, resolved against
/// no reading: a cap read from the card is clamped to its free memory,
/// which moves with every other tenant between two builds, and its
/// `cap used` line with it, so two tables compared text for text must
/// read nothing. The charges are what they would be under a read cap;
/// only the cap the plan is held to is no longer the card's.
fn built(
    basis: &BasisSet,
    devices: &[i32],
    mem_per_gpu: u64,
    threshold: f64,
) -> (Vec<Built>, String) {
    let basis = basis.clone();
    let dims = EriDims::count(&basis, None);
    let caps = Caps {
        device: vec![Cap::resolve(Some(8 << 30), None, 0); devices.len()],
        host: Cap::resolve(Some(64 << 30), None, 0),
    };
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            dims,
            mem_per_gpu,
            threshold,
        },
        eri: Slot::new(),
    });
    let executor = Executor::new(2);
    let mut dag = Dag::new();
    dag.add(Eri);
    let plan = dag.build(bus).unwrap();
    plan.budget(&executor).unwrap();
    let table = plan.bus().ledger().table();
    plan.execute(&executor).unwrap();
    let reader = Ledger::new(
        Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap(),
        Backing::Real,
        devices.to_vec(),
        false,
    );
    let read = reader.budget("read");
    let manager = plan.output(Eri);
    let slabs = [Slab::G, Slab::X]
        .into_iter()
        .map(|slab| {
            let (whole, _) = manager.whole(slab, devices, &read);
            (slab, whole, manager.dropped(slab).to_vec())
        })
        .collect();
    (slabs, table)
}

/// At the default `[eri] schwarz_threshold`, the dimer's `G` and `X` on
/// one GPU and two drop at least one task of each slab, and are the
/// unscreened slabs within what the build reports dropped.
///
/// The analysis is `build_tests.rs`'s
/// (`the_screened_slabs_are_within_the_reported_bound_of_the_unscreened`),
/// which does not depend on the threshold or the molecule: every integral
/// of a dropped block is at most its task's product, under the threshold,
/// and an element takes one term from each pass, so it moves at most the
/// threshold times the sum of its slab's passes' scales' magnitudes, 1.5
/// for `G` and 1 for `X`; summed over the triangle the elements move at
/// most the sum of the passes' reported bounds. Both bars carry the
/// summation's rounding on each element the screen changed, four
/// roundings of at most `2ε` of the slab's largest element.
fn drops_within_the_reported_bound(name: &str) {
    let basis = dimer(name);
    let dims = EriDims::count(&basis, None);
    let least = ConventionalManager::least_mem_per_gpu(&dims, &basis, 2, PRODUCTS, false);
    for devices in [&[0][..], &[0, 0][..]] {
        let (exact, exact_table) = built(&basis, devices, least, 0.0);
        let (screened, table) = built(&basis, devices, least, DEFAULT_THRESHOLD);
        assert_eq!(table, exact_table, "the threshold moves no budget");
        for ((slab, got, dropped), (_, want, nothing)) in screened.iter().zip(&exact) {
            let what = format!(
                "{slab:?} of the dimer in {name} on {} GPU(s) at schwarz_threshold = {DEFAULT_THRESHOLD:e}",
                devices.len()
            );
            assert!(
                nothing.iter().all(|&d| d == (0, 0.0)),
                "{what}: nothing dropped unscreened, {nothing:?}"
            );
            assert_eq!(got.len(), want.len(), "{what}: the packed rows' length");
            let scales: f64 = slab.passes().iter().map(|p| p.scale.abs()).sum();
            let tasks: usize = dropped.iter().map(|d| d.0).sum();
            let bound: f64 = dropped.iter().map(|d| d.1).sum();
            let max = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let rounding = 8.0 * f64::EPSILON * max;
            let (mut worst, mut sum, mut changed) = (0.0f64, 0.0, 0usize);
            for (k, (g, w)) in got.iter().zip(want).enumerate() {
                let err = (g - w).abs();
                assert!(err.is_finite(), "{what}: element {k} is {g}");
                worst = worst.max(err);
                sum += err;
                changed += usize::from(err > 0.0);
            }
            println!(
                "{what}: {tasks} tasks dropped, per pass {dropped:?}, bound {bound:e}; \
                 {changed} elements changed, largest {worst:e}, summed {sum:e}"
            );
            assert!(max > 0.5, "{what}: the unscreened slab is not empty");
            assert!(tasks > 0, "{what}: the default threshold drops a task");
            assert!(
                worst <= scales * DEFAULT_THRESHOLD + rounding,
                "{what}: an element moved {worst:e}, over {scales} times the threshold"
            );
            assert!(
                sum <= bound + changed as f64 * rounding,
                "{what}: the elements moved {sum:e} in all, over the reported bound {bound:e}"
            );
        }
    }
}

/// The dimer in STO-3G: the family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_threshold_drops_tasks_within_the_reported_bound() {
    drops_within_the_reported_bound("sto-3g");
}

/// The dimer in cc-pVDZ, slow ("Slow cases"): the gate runs STO-3G's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_default_threshold_drops_tasks_within_the_reported_bound_in_cc_pvdz() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    drops_within_the_reported_bound("cc-pvdz");
}
