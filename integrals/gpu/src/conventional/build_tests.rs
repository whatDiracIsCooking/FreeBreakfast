//! The slab's build by the `A` pass against PySCF (tier 4), and its
//! budget (`docs/conventional_eri.md`, "The build", "Every GPU", "What it
//! holds").
//!
//! Water in cc-pVDZ, through d, built by a plan of one step whose
//! `Output` is the [`ConventionalManager`], on one GPU and on two logical
//! GPUs sharing device 0's card, each at the least `[eri] mem_per_gpu`
//! (several row batches a GPU, none resident) and at 1 GiB (every row
//! resident). The whole slab, the host's packed rows with each GPU's
//! resident rectangles read back into their places, is held to PySCF's
//! `int2e_sph` packed the same way (`integrals/sys/tests/data/README.md`,
//! "The conventional ERI") at the path bar, 1e-10 of the largest element
//! (`docs/testing.md`, "Acceptance criteria"): the build stores each
//! element once, as the kernel writes it, so its error is the kernels'
//! own, which the binding's test holds to the same bar.
//!
//! Each plan is also budgeted dry on the card (`Backing::Cards`), whose
//! table must be the run's, text for text, and the run's host heap and
//! given-back bytes are the slab's packed rows past or less the resident
//! ones. The screened slabs are within the bound the build reports of the
//! unscreened ones. A limit a byte under the least is refused, naming the key, its
//! value and the least (tier 3: a dry budget, no device).
//!
//! On every unscreened plan holding both slabs, the triangle pass's J of a random
//! density, `(G + ½ X) Dp`, is held to PySCF's exact one (`pass_tests.rs`,
//! `product_is_pyscfs_j`).

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![allow(
    clippy::disallowed_macros,
    reason = "a test's small host arrays, outside any step's run"
)]

use std::path::Path;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, Lease, Ledger, LockId, ManagerId};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};

use super::{ConventionalManager, Slab, pidx};
use crate::df_eri::EriDims;

/// The bar, relative to the slab's largest element.
const BAR: f64 = 1e-10;

/// Water in cc-pVDZ, spherical, as the pipeline places it.
fn water() -> BasisSet {
    let xyz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/h2o.xyz");
    let molecule = fb_io::xyz::read_xyz(&xyz, 0, 1).unwrap();
    fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap()
}

struct Shared {
    basis: BasisSet,
    dims: EriDims,
    mem_per_gpu: Option<u64>,
    threshold: f64,
    with_x: bool,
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

/// The step: all-GPU, a ring of two, the manager its `Output`.
#[derive(Clone, Copy)]
struct Eri;

impl Step<Run> for Eri {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = ConventionalManager;
    type Reads = ();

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
            s.mem_per_gpu,
            s.threshold,
            s.with_x,
            budget,
        )?;
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        Ok(manager)
    }

    fn run(
        out: &mut ConventionalManager,
        view: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        out.build(&s.dims, &s.basis, streams, scratch)
    }
}

/// A slab built: which, its packed rows whole, and each pass's dropped
/// tasks and their bound.
type Built = (Slab, Vec<f64>, Vec<(usize, f64)>);

/// What a plan left: each slab it holds whole, `G` first, and what the
/// screen dropped from each, each GPU's batches and resident rows, the
/// budget table, the host heap and the bytes given back; and the table of
/// the same plan budgeted dry on the cards.
struct Found {
    slabs: Vec<Built>,
    batches: Vec<usize>,
    resident: Vec<usize>,
    table: String,
    heap: u64,
    given: u64,
    dry_table: String,
}

/// What a plan builds: on which devices, at which limit and threshold,
/// and whether it holds `X`.
#[derive(Clone, Copy)]
struct Plan<'a> {
    devices: &'a [i32],
    mem_per_gpu: Option<u64>,
    threshold: f64,
    with_x: bool,
}

/// The plan's bus at `backing`.
fn bus(p: Plan<'_>, backing: Backing) -> Arc<Run> {
    let devices = p.devices;
    let basis = water();
    let dims = EriDims::count(&basis, None);
    // Written caps, so the dry table and the run's read the same.
    let written = vec![Some(8 << 30); devices.len()];
    let caps = Caps::read(devices, &written, Some(64 << 30), backing).unwrap();
    Arc::new(Run {
        ledger: Ledger::new(caps, backing, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            dims,
            mem_per_gpu: p.mem_per_gpu,
            threshold: p.threshold,
            with_x: p.with_x,
        },
        eri: Slot::new(),
    })
}

/// The plan of one step, built and read back, and the same budgeted dry
/// on the cards.
fn run_on(p: Plan<'_>) -> Found {
    let devices = p.devices;
    let executor = Executor::new(2);
    let dry = {
        let mut dag = Dag::new();
        dag.add(Eri);
        let plan = dag.build(bus(p, Backing::Cards)).unwrap();
        plan.budget(&executor).unwrap();
        plan.bus().ledger().table()
    };
    let mut dag = Dag::new();
    dag.add(Eri);
    let plan = dag.build(bus(p, Backing::Real)).unwrap();
    plan.budget(&executor).unwrap();
    let table = plan.bus().ledger().table();
    plan.execute(&executor).unwrap();
    let ledger = plan.bus().ledger();
    let reader = Ledger::new(
        Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap(),
        Backing::Real,
        devices.to_vec(),
        false,
    );
    let manager = plan.output(Eri);
    let read = reader.budget("read");
    let held = if p.with_x {
        &[Slab::G, Slab::X][..]
    } else {
        &[Slab::G][..]
    };
    assert!(manager.holds(Slab::G) && manager.holds(Slab::X) == p.with_x);
    // The triangle pass over the slabs just built unscreened, J = (G + ½
    // X) Dp against PySCF's.
    if p.with_x && p.threshold == 0.0 {
        let what = format!(
            "{} GPU(s) at mem_per_gpu = {:?}",
            devices.len(),
            p.mem_per_gpu
        );
        super::pass_tests::product_is_pyscfs_j(&what, &manager, devices, &reader.budget("pass"));
    }
    Found {
        slabs: (held.iter())
            .map(|&slab| {
                let whole = manager.whole(slab, devices, &read);
                (slab, whole, manager.dropped(slab).to_vec())
            })
            .collect(),
        batches: manager.batches(),
        resident: manager.resident_rows(),
        table,
        heap: ledger.heap_total(),
        given: ledger.given_back("eri"),
        dry_table: dry,
    }
}

/// `G` and `X` of water in cc-pVDZ in packed rows, formed on the host
/// from PySCF's packed `int2e_sph`, `A[pidx(m, n), pidx(l, s)] = (mn|ls)`.
fn reference(slab: Slab) -> Vec<f64> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sys/tests/data/h2o_cc-pvdz_eri.npy");
    let a = fb_io::npy::read_npy(&path).unwrap().data;
    let p = |m: usize, n: usize| pidx(m.max(n), m.min(n));
    let eri = |m, n, l, s| {
        let (r, c) = (p(m, n), p(l, s));
        a[pidx(r.max(c), r.min(c))]
    };
    let unpair = |r: usize| {
        let m = (((8 * r + 1) as f64).sqrt() as usize - 1) / 2;
        let m = (m.saturating_sub(1)..=m + 1)
            .rev()
            .find(|&m| pidx(m, 0) <= r)
            .unwrap();
        (m, r - pidx(m, 0))
    };
    let n_pp = unpair(a.len() - 1).0 + 1;
    let mut out = Vec::with_capacity(a.len());
    for r in 0..n_pp {
        let (m, n) = unpair(r);
        for c in 0..=r {
            let (l, s) = unpair(c);
            let x = 0.5 * (eri(m, l, n, s) + eri(m, s, n, l));
            out.push(match slab {
                Slab::G => eri(m, n, l, s) - 0.5 * x,
                Slab::X => x,
            });
        }
    }
    assert_eq!(out.len(), a.len());
    out
}

/// `got` against `want`, within [`BAR`] of its largest element.
fn check(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: the packed rows' length");
    let max = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let (mut worst, mut at) = (0.0f64, 0);
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs();
        assert!(err.is_finite(), "{what}: element {k} is {g}");
        if err > worst {
            (worst, at) = (err, k);
        }
    }
    println!("{what}: largest difference {worst:e} (element {at}), largest element {max:e}");
    assert!(max > 0.5, "{what}: the reference is not empty");
    assert!(
        worst <= BAR * max,
        "{what}: largest difference {worst:e} at element {at} over {BAR:e} of {max:e}"
    );
}

/// On one GPU and two logical GPUs of one card, `G` alone and `G` with
/// `X`, streamed in several batches a GPU and every row resident, each
/// slab is PySCF's combination within the bar, the dry budget's table is
/// the run's, and the host holds each slab's packed rows past the resident
/// ones (one GPU) or gives the resident ones back (two).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_g_and_x_are_pyscfs_on_one_gpu_and_two_streamed_and_resident() {
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let least = ConventionalManager::least_mem_per_gpu(&dims, &basis, 2);
    let n_pp = pidx(dims.n_ao, 0);
    let len = pidx(n_pp, 0) as u64;
    let want = [reference(Slab::G), reference(Slab::X)];
    for devices in [&[0][..], &[0, 0][..]] {
        let n_gpus = devices.len();
        for with_x in [false, true] {
            let n_slabs = if with_x { 2 } else { 1 };
            for (limit, resident) in [(least, false), (1 << 30, true)] {
                let what = format!(
                    "water on {n_gpus} GPU(s), {n_slabs} slab(s), at mem_per_gpu = {limit}"
                );
                let found = run_on(Plan {
                    devices,
                    mem_per_gpu: Some(limit),
                    threshold: 0.0,
                    with_x,
                });
                println!(
                    "{what}: batches {:?}, resident rows {:?}, heap {} B, given back {} B",
                    found.batches, found.resident, found.heap, found.given
                );
                assert_eq!(found.slabs.len(), n_slabs, "{what}: the slabs held");
                for (slab, got, dropped) in &found.slabs {
                    check(&format!("{what}, {slab:?}"), got, &want[*slab as usize]);
                    assert!(
                        dropped.iter().all(|&d| d == (0, 0.0)),
                        "{what}, {slab:?}: nothing dropped unscreened, {dropped:?}"
                    );
                }
                assert_eq!(
                    found.table, found.dry_table,
                    "{what}: the dry table is the run's"
                );
                let rows: usize = found.resident.iter().sum();
                if resident {
                    assert_eq!(rows, n_pp, "{what}: every row resident");
                } else {
                    assert_eq!(rows, 0, "{what}: no row resident");
                    assert!(
                        found.batches.iter().all(|&b| b > 1),
                        "{what}: several batches a GPU"
                    );
                }
                // Each slab's packed rows, past the resident ones on one
                // GPU; whole on two, the resident ones given back.
                let held = if n_gpus == 1 {
                    len - pidx(found.resident[0], 0) as u64
                } else {
                    len
                };
                assert_eq!(found.heap, 8 * held * n_slabs as u64, "{what}: the heap");
                // Every row resident on two GPUs is every row given back.
                let given = if n_gpus > 1 && resident { 8 * len } else { 0 };
                assert_eq!(
                    found.given,
                    given * n_slabs as u64,
                    "{what}: the bytes given back"
                );
            }
        }
    }
}

/// With the screen on, at the default `[eri] schwarz_threshold` of 1e-12
/// and at 1e-2 and 1e-1, `G` and `X` on one GPU and two are the
/// unscreened slabs within what the build reports dropped. Water in
/// cc-pVDZ drops nothing at the default, every pair's bound being near
/// 0.09 or more; the larger thresholds drop tens and hundreds of tasks,
/// and the analysis below does not depend on the threshold.
///
/// Each pair's bound is carried from the Cartesian functions the record
/// bound is for to the spherical ones the slabs hold by its class's factor
/// (`build.rs`, `spherical_factors`), so every integral of a dropped block
/// is at most its task's product, under the threshold. An element takes
/// one term from each pass, so its error is at most the threshold times
/// the sum of its slab's passes' scales' magnitudes, 1.5 for `G` and 1
/// for `X`; summed over the triangle it is at most the sum of the passes'
/// reported bounds, each task's product times its block's elements and
/// its pass's scale's magnitude. Both bars carry the summation's rounding
/// on each element the screen changed: the screened and unscreened sums
/// of at most three terms each round twice, at most `2ε` of the slab's
/// largest element a rounding, four in all.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_screened_slabs_are_within_the_reported_bound_of_the_unscreened() {
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let least = ConventionalManager::least_mem_per_gpu(&dims, &basis, 2);
    for devices in [&[0][..], &[0, 0][..]] {
        let plan = |threshold| Plan {
            devices,
            mem_per_gpu: Some(least),
            threshold,
            with_x: true,
        };
        let exact = run_on(plan(0.0));
        for threshold in [1e-12, 1e-2, 1e-1] {
            let screened = run_on(plan(threshold));
            assert_eq!(screened.table, exact.table, "the threshold moves no budget");
            for ((slab, got, dropped), (_, want, _)) in screened.slabs.iter().zip(&exact.slabs) {
                let what = format!(
                    "{slab:?} on {} GPU(s) at schwarz_threshold = {threshold:e}",
                    devices.len()
                );
                let scales: f64 = slab.passes().iter().map(|p| p.scale.abs()).sum();
                let tasks: usize = dropped.iter().map(|d| d.0).sum();
                let bound: f64 = dropped.iter().map(|d| d.1).sum();
                let max = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let rounding = 8.0 * f64::EPSILON * max;
                let (mut worst, mut sum, mut changed) = (0.0f64, 0.0, 0usize);
                for (g, w) in got.iter().zip(want) {
                    let err = (g - w).abs();
                    worst = worst.max(err);
                    sum += err;
                    changed += usize::from(err > 0.0);
                }
                println!(
                    "{what}: {tasks} tasks dropped, per pass {dropped:?}, bound {bound:e}; \
                     {changed} elements changed, largest {worst:e}, summed {sum:e}"
                );
                assert!(
                    worst <= scales * threshold + rounding,
                    "{what}: an element moved {worst:e}, over {scales} times the threshold"
                );
                assert!(
                    sum <= bound + changed as f64 * rounding,
                    "{what}: the elements moved {sum:e} in all, over the reported bound {bound:e}"
                );
                if threshold > 1e-12 {
                    assert!(tasks > 0, "{what}: the screen drops a task");
                }
            }
        }
    }
}

/// A limit a byte under the least is refused, naming `[eri] mem_per_gpu`,
/// its value and the least, before anything is allocated.
#[test]
fn a_limit_under_the_least_is_refused_naming_the_key_its_value_and_the_least() {
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let least = ConventionalManager::least_mem_per_gpu(&dims, &basis, 2);
    let caps = Caps::read(&[0], &[None], None, Backing::Dry).unwrap();
    let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    let budget = ledger.budget("eri");
    let refused = ConventionalManager::new(&dims, &basis, 2, Some(least - 1), 0.0, true, &budget)
        .err()
        .expect("a limit under the least is refused");
    println!("{}", refused.message);
    assert_eq!(
        refused.kind,
        ErrorKind::InvalidConfig,
        "{}",
        refused.message
    );
    for part in [
        "[eri] mem_per_gpu".to_owned(),
        format!("{}", least - 1),
        format!("{least}"),
    ] {
        assert!(refused.message.contains(&part), "{}", refused.message);
    }
    assert!(
        ConventionalManager::new(&dims, &basis, 2, Some(least), 0.0, true, &budget).is_ok(),
        "the least itself is accepted"
    );
}
