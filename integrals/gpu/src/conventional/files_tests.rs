//! The slabs' disk path on a card (tier 4, `docs/step_files.md`, "The
//! conventional slabs' layout"; "The whole slabs", on
//! [`ConventionalManager::load`]): water's open-shell plan in cc-pVDZ, `G`
//! and `X`, built with its slabs whole and each written as the `eri` step
//! writes it, `g.npy` and `x.npy`, then a second plan loading them from
//! that directory.
//!
//! On one GPU and on two logical GPUs of one card, with no row resident,
//! with the least limit that keeps any (on two GPUs one GPU's rows and
//! not the other's), with every row resident, and with `[eri]
//! mem_per_gpu` unset, the resident rows each GPU's remainder, which a
//! load takes as the build does:
//!
//! - **The build lands every row.** Each slab's host rows are its whole
//!   slab, the resident rows read back from the GPUs into their places
//!   ([`ConventionalManager::whole`]), bitwise: the download copies the
//!   doubles the build wrote.
//! - **The load places them.** The loaded manager's whole slab, its
//!   resident rows read back from the GPUs, is the file's bytes, bitwise.
//! - **The budget.** The heap is every slab's packed rows whole, nothing
//!   given back, on either count.
//! - **J and K.** On one GPU a pass over the loaded manager gives the J
//!   and K of the manager that wrote the files to the last bit: the same
//!   doubles in the same rows, resident and streamed alike, and the same
//!   pass, one process, so nothing sits between the two but copies. On
//!   two GPUs the fragments' host sum is the reduce's, not asked to be
//!   bitwise (`docs/conventional_eri.md`, "The pass"), so it is held to
//!   1e-14 of the largest element, a few roundings of each element's sum.

#![expect(clippy::let_underscore_must_use, reason = "a test module")]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's small host arrays, outside any step's body"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{Result, Status};
use fb_core::primitives::{lower_index as pidx, max_abs};
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part_mut;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View, WriteScratch,
};
use fb_core_gpu::testing;

use super::{ConventionalManager, Slab};
use crate::df_eri::{Density, EriDims, GPU0, JkSum};

/// The ring's depth.
const DEPTH: usize = 2;

/// The plan's widest product: J and K apart, through both slabs.
const PRODUCTS: (bool, usize) = (true, 2);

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

/// A slab's file, as the `eri` step names it.
fn file(slab: Slab) -> &'static str {
    match slab {
        Slab::G => "g.npy",
        Slab::X => "x.npy",
    }
}

struct Shared {
    basis: BasisSet,
    dims: EriDims,
    mem_per_gpu: Option<u64>,
    /// The directory the slabs are loaded from; built when `None`.
    load: Option<PathBuf>,
    /// Whether it keeps the fp32 copies.
    fp32: bool,
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<ConventionalManager>,
    jk: Slot<Products>,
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

/// The step: all-GPU, a ring of two, the manager its `Output`, its slabs
/// whole, built or loaded.
#[derive(Clone, Copy)]
struct Eri;

impl Step<Run> for Eri {
    const NAME: &'static str = "eri";
    const STREAMS: usize = DEPTH;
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
            DEPTH,
            s.mem_per_gpu,
            (0.0, s.fp32, true),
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
        match &s.load {
            Some(dir) => out.load(streams, |slab, host| {
                let len = host.len();
                fb_io::npy::read_npy_c_into(&dir.join(file(slab)), &[len], host)
            }),
            None => out.build(&s.dims, &s.basis, held, streams, scratch),
        }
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What the `jk` step passes and reads back: the reference density `D0`
/// on gpu0 and its pinned upload, J and K and their pinned read-backs.
struct Products {
    d: DeviceBuf<f64>,
    up: Option<PinnedBuf<f64>>,
    into: [DeviceBuf<f64>; 2],
    back: [Option<PinnedBuf<f64>>; 2],
    jk: Vec<Vec<f64>>,
}

/// The step after `eri`: J and K of `D0` apart, through both slabs, by
/// [`ConventionalManager::build_jk`], read back; with the fp32 copies,
/// then again by an fp32 pass.
#[derive(Clone, Copy)]
struct Jk;

impl Step<Run> for Jk {
    const NAME: &'static str = "jk";
    type Output = Products;
    type Reads = (Eri,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Products> {
        &bus.jk
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Products> {
        let n2 = s.dims.n_ao * s.dims.n_ao;
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        Ok(Products {
            d: budget.device(GPU0, n2),
            up: Some(budget.pinned(GPU0, n2)),
            into: [budget.device(GPU0, n2), budget.device(GPU0, n2)],
            back: [Some(budget.pinned(GPU0, n2)), Some(budget.pinned(GPU0, n2))],
            jk: Vec::new(),
        })
    }

    fn compute(
        out: &mut Products,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let eri = view.read(Eri);
        let n2 = s.dims.n_ao * s.dims.n_ao;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
        let dm = fb_io::npy::read_npy(&dir.join("dm_h2o_cc-pvdz.npy"))?.data;
        let mut up = out.up.take().expect("the upload's pinned end is home");
        up.copy_from_slice(&dm[..n2]);
        let stream = held.gpu(GPU0).stream();
        out.up = Some(stream.upload(&mut out.d, up)?.sync()?);
        let Products {
            d, into, back, jk, ..
        } = out;
        let density = [Density::Dense(fb_core_gpu::device::part(d, 0, n2))];
        let precisions: &[bool] = if s.fp32 { &[false, true] } else { &[false] };
        for &fp32 in precisions {
            {
                let [a, b] = into;
                let mut sums = [
                    JkSum {
                        j: &[1.0],
                        k: &[0.0],
                        into: part_mut(a, 0, n2),
                    },
                    JkSum {
                        j: &[0.0],
                        k: &[1.0],
                        into: part_mut(b, 0, n2),
                    },
                ];
                eri.build_jk(&s.dims, &s.basis, held, (&density, fp32), &mut sums)?;
            }
            let stream = held.gpu(GPU0).stream();
            for (m, h) in into.iter().zip(back.iter_mut()) {
                let pinned = h.take().expect("the read-back's pinned end is home");
                let pinned = stream.download(pinned, m)?.sync()?;
                jk.push(pinned.to_vec());
                *h = Some(pinned);
            }
        }
        Ok(())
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What a plan left: each slab's host rows and its whole slab read back
/// with the resident rows from the GPUs, `G` first; each GPU's resident
/// rows; J and K of `D0`, by the fp32 pass too with the copies; each
/// slab's fp32 copy whole, with them; the heap and the bytes given back.
struct Found {
    host: Vec<Vec<f64>>,
    whole: Vec<Vec<f64>>,
    copies: Vec<Option<Vec<f32>>>,
    resident: Vec<usize>,
    jk: Vec<Vec<f64>>,
    heap: u64,
    given: u64,
}

/// The plan of `eri` and `jk` on `devices` at `mem_per_gpu`, its slabs
/// whole, built or loaded from `load`, run and read back.
fn run_on(devices: &[i32], mem_per_gpu: Option<u64>, load: Option<PathBuf>, fp32: bool) -> Found {
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let written = vec![Some(8 << 30); devices.len()];
    let caps = Caps::read(devices, &written, Some(64 << 30), Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            dims,
            mem_per_gpu,
            load,
            fp32,
        },
        eri: Slot::new(),
        jk: Slot::new(),
    });
    let executor = Executor::new(2);
    let mut dag = Dag::new();
    dag.add(Jk).add(Eri);
    let plan = dag.build(bus).unwrap();
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let reader = testing::ledger(devices).unwrap();
    let read = reader.budget("read");
    let manager = plan.output(Eri);
    let slabs = [Slab::G, Slab::X];
    let ledger = plan.bus().ledger();
    let (whole, copies) = (slabs.iter())
        .map(|&s| manager.whole(s, devices, &read))
        .unzip();
    Found {
        host: (slabs.iter())
            .map(|&s| manager.host(s).expect("whole").to_vec())
            .collect(),
        whole,
        copies,
        resident: manager.resident_rows(),
        jk: plan.output(Jk).jk.clone(),
        heap: ledger.heap_total(),
        given: ledger.released("eri"),
    }
}

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The resident rows on each GPU of `devices` at `limit`, from a dry
/// budget of the same manager.
fn resident_at(
    devices: &[i32],
    dims: &EriDims,
    basis: &BasisSet,
    (limit, fp32): (u64, bool),
) -> Vec<usize> {
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Dry).unwrap();
    let ledger = Ledger::new(caps, Backing::Dry, devices.to_vec(), false);
    let budget = ledger.budget("eri");
    let manager = ConventionalManager::new(
        dims,
        basis,
        DEPTH,
        Some(limit),
        (0.0, fp32, true),
        PRODUCTS,
        &budget,
    )
    .expect("a limit at least the least");
    manager.resident_rows()
}

/// The limits the module's cases run at on `devices`: the least, no row
/// resident; the least at which a row is, by bisection over dry budgets,
/// on two GPUs one GPU's rows resident and the other's streamed (water's
/// runs are a batch each, and their rectangles differ); 1 GiB, every row
/// resident; and the key unset, each GPU's resident rows its remainder of
/// an 8 GiB cap, every row; with the fp32 copies (`fp32`), their own.
fn limits(devices: &[i32], dims: &EriDims, basis: &BasisSet, fp32: bool) -> Vec<Option<u64>> {
    let least = ConventionalManager::least_mem_per_gpu(dims, basis, DEPTH, PRODUCTS, fp32);
    let any = |l: u64| {
        resident_at(devices, dims, basis, (l, fp32))
            .iter()
            .sum::<usize>()
            > 0
    };
    let (mut lo, mut hi) = (least, 1u64 << 30);
    assert!(
        !any(lo) && any(hi),
        "none resident at the least, all at 1 GiB"
    );
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if any(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    vec![Some(least), Some(hi), Some(1 << 30), None]
}

/// Water's `G` and `X` written whole and loaded back, on one GPU and two
/// logical GPUs of one card, at each of [`limits`] (the module's cases),
/// without the fp32 copies and with them. With them the heap is both
/// precisions' packed rows whole, 12 bytes an element; each copy, built
/// and loaded, is its slab's `f32` cast bit for bit, the build's whole
/// copy, its resident rows read back from the GPUs, the load's; and the
/// fp32 pass's J and K after the load are the writer's as the fp64
/// pass's are.
///
/// Slow (`docs/testing.md`, "Slow cases"): a write and a load at each of four
/// caps, on one GPU and two, with and without the fp32 copies; `fb-steps`'
/// `the_conventional_slabs_round_trip` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_loaded_manager_gives_the_writers_j_and_k() {
    if fast_tests() {
        return;
    }
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let len = pidx(pidx(dims.n_ao, 0), 0);
    let cases = [&[0][..], &[0, 0][..]].into_iter().flat_map(|d| {
        [false, true].into_iter().flat_map(move |fp32| {
            let dims = EriDims::count(&water(), None);
            limits(d, &dims, &water(), fp32)
                .into_iter()
                .map(move |l| (d, l, fp32))
        })
    });
    for (devices, limit, fp32) in cases {
        let n_gpus = devices.len();
        let dir =
            std::env::temp_dir().join(format!("fb_conventional_files_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let built = run_on(devices, limit, None, fp32);
        let what = format!("{n_gpus} GPU(s) at mem_per_gpu = {limit:?}, fp32 copies {fp32}");
        println!(
            "{what}: resident rows {:?}, heap {} B, given back {} B",
            built.resident, built.heap, built.given
        );
        for (k, slab) in [Slab::G, Slab::X].into_iter().enumerate() {
            assert_eq!(
                built.host[k].len(),
                len,
                "{what}, {slab:?}: the packed rows"
            );
            assert!(
                bitwise(&built.host[k], &built.whole[k]),
                "{what}, {slab:?}: the host rows are the whole slab"
            );
            fb_io::npy::write_npy_c(&dir.join(file(slab)), &[len], &built.host[k]).unwrap();
        }
        let element = if fp32 { 12 } else { 8 };
        assert_eq!(
            built.heap,
            2 * element * len as u64,
            "{what}: both slabs whole"
        );
        assert_eq!(built.given, 0, "{what}: nothing given back");

        let loaded = run_on(devices, limit, Some(dir.clone()), fp32);
        for (k, slab) in [Slab::G, Slab::X].into_iter().enumerate() {
            match (&built.copies[k], &loaded.copies[k]) {
                (Some(b), Some(l)) => {
                    let cast: Vec<f32> = built.host[k].iter().map(|&x| x as f32).collect();
                    let same =
                        |a: &[f32]| a.iter().zip(&cast).all(|(x, y)| x.to_bits() == y.to_bits());
                    assert!(fp32 && b.len() == len && l.len() == len, "{what}, {slab:?}");
                    assert!(same(b), "{what}, {slab:?}: the built copy is the cast");
                    assert!(same(l), "{what}, {slab:?}: the loaded copy is the cast");
                }
                (None, None) => assert!(!fp32, "{what}, {slab:?}: a copy"),
                _ => panic!("{what}, {slab:?}: a copy on one side alone"),
            }
        }
        assert_eq!(loaded.resident, built.resident, "{what}: the same rows");
        assert_eq!(loaded.heap, built.heap, "{what}: the same heap");
        assert_eq!(loaded.given, 0, "{what}: nothing given back");
        for (k, slab) in [Slab::G, Slab::X].into_iter().enumerate() {
            assert!(
                bitwise(&loaded.whole[k], &built.host[k]),
                "{what}, {slab:?}: the loaded slab, resident rows read back, is the file"
            );
        }
        for (i, (got, want)) in loaded.jk.iter().zip(&built.jk).enumerate() {
            let name = ["J", "K", "fp32 J", "fp32 K"][i];
            let largest = max_abs(want);
            let error = (got.iter().zip(want)).fold(0f64, |m, (g, w)| m.max((g - w).abs()));
            println!("{what}: {name} loaded against built, off by {error:e} of {largest:e}");
            assert!(largest > 0.1, "{what}: {name} is not empty");
            if n_gpus == 1 {
                assert!(bitwise(got, want), "{what}: {name} to the last bit");
            } else {
                assert!(error <= 1e-14 * largest, "{what}: {name}");
            }
        }
        let calls = if fp32 { 4 } else { 2 };
        assert_eq!(
            (loaded.jk.len(), built.jk.len()),
            (calls, calls),
            "{what}: J and K"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
