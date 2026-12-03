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
//! ones. A limit a byte under the least is refused, naming the key, its
//! value and the least (tier 3: a dry budget, no device).
//!
//! On every slab built, the triangle pass's J of a random density is held
//! to PySCF's exact one (`pass_tests.rs`, `product_is_pyscfs_j`).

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

use super::{ConventionalManager, pidx};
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
        let manager = ConventionalManager::new(&s.dims, &s.basis, 2, s.mem_per_gpu, 0.0, budget)?;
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

/// What a plan on `devices` at `mem_per_gpu` left: the slab whole, each
/// GPU's batches and resident rows, the budget table, the host heap and
/// the bytes given back; and the table of the same plan budgeted dry on
/// the cards.
struct Found {
    slab: Vec<f64>,
    batches: Vec<usize>,
    resident: Vec<usize>,
    table: String,
    heap: u64,
    given: u64,
    dry_table: String,
}

/// The plan's bus over `devices` at `backing`.
fn bus(devices: &[i32], mem_per_gpu: Option<u64>, backing: Backing) -> Arc<Run> {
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
            mem_per_gpu,
        },
        eri: Slot::new(),
    })
}

/// The plan of one step on `devices` at `mem_per_gpu`, built and read
/// back, and the same budgeted dry on the cards.
fn run_on(devices: &[i32], mem_per_gpu: Option<u64>) -> Found {
    let executor = Executor::new(2);
    let dry = {
        let mut dag = Dag::new();
        dag.add(Eri);
        let plan = dag
            .build(bus(devices, mem_per_gpu, Backing::Cards))
            .unwrap();
        plan.budget(&executor).unwrap();
        plan.bus().ledger().table()
    };
    let mut dag = Dag::new();
    dag.add(Eri);
    let plan = dag.build(bus(devices, mem_per_gpu, Backing::Real)).unwrap();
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
    // The triangle pass over the slab just built, J against PySCF's.
    let what = format!("{} GPU(s) at mem_per_gpu = {mem_per_gpu:?}", devices.len());
    super::pass_tests::product_is_pyscfs_j(&what, &manager, devices, &reader.budget("pass"));
    Found {
        slab: manager.whole(devices, &reader.budget("read")),
        batches: manager.batches(),
        resident: manager.resident_rows(),
        table,
        heap: ledger.heap_total(),
        given: ledger.given_back("eri"),
        dry_table: dry,
    }
}

/// `got` against PySCF's packed `int2e_sph`, within [`BAR`] of its
/// largest element.
fn check(what: &str, got: &[f64]) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sys/tests/data/h2o_cc-pvdz_eri.npy");
    let want = fb_io::npy::read_npy(&path).unwrap().data;
    assert_eq!(got.len(), want.len(), "{what}: the packed rows' length");
    let max = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let (mut worst, mut at) = (0.0f64, 0);
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        let err = (g - w).abs();
        assert!(err.is_finite(), "{what}: element {k} is {g}");
        if err > worst {
            (worst, at) = (err, k);
        }
    }
    println!("{what}: largest difference {worst:e} (element {at}), max |(mn|ls)| {max:e}");
    assert!(max > 0.5, "{what}: the reference is not empty");
    assert!(
        worst <= BAR * max,
        "{what}: largest difference {worst:e} at element {at} over {BAR:e} of {max:e}"
    );
}

/// On one GPU and two logical GPUs of one card, streamed in several
/// batches a GPU and every row resident, the slab is PySCF's within the
/// bar, the dry budget's table is the run's, and the host holds the
/// packed rows past the resident ones (one GPU) or gives the resident
/// ones back (two).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_is_pyscfs_on_one_gpu_and_two_streamed_and_resident() {
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let least = ConventionalManager::least_mem_per_gpu(&dims, &basis, 2);
    let n_pp = pidx(dims.n_ao, 0);
    let len = pidx(n_pp, 0) as u64;
    for devices in [&[0][..], &[0, 0][..]] {
        let n_gpus = devices.len();
        for (limit, resident) in [(least, false), (1 << 30, true)] {
            let what = format!("water on {n_gpus} GPU(s) at mem_per_gpu = {limit}");
            let found = run_on(devices, Some(limit));
            println!(
                "{what}: batches {:?}, resident rows {:?}, heap {} B, given back {} B",
                found.batches, found.resident, found.heap, found.given
            );
            check(&what, &found.slab);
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
            // The host slab's packed rows, past the resident ones on one
            // GPU; whole on two, the resident ones given back.
            let held = if n_gpus == 1 {
                len - pidx(found.resident[0], 0) as u64
            } else {
                len
            };
            assert_eq!(found.heap, 8 * held, "{what}: the heap");
            // Every row resident on two GPUs is every row given back.
            let given = if n_gpus > 1 && resident { 8 * len } else { 0 };
            assert_eq!(found.given, given, "{what}: the bytes given back");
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
    let refused = ConventionalManager::new(&dims, &basis, 2, Some(least - 1), 0.0, &budget)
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
        ConventionalManager::new(&dims, &basis, 2, Some(least), 0.0, &budget).is_ok(),
        "the least itself is accepted"
    );
}
