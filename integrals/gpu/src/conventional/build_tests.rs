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
//! Each plan is also budgeted dry on the card (`Backing::DryOnCards`), whose
//! table must be the run's, text for text, and the run's host heap is
//! the slab's packed rows outside the resident ones on any GPU count,
//! none given back. With the key unset, each GPU's resident rows are every shell
//! row block its remainder holds. The screened slabs are within the bound the build reports of the
//! unscreened ones. A limit a byte under the least is refused, naming the key, its
//! value and the least (tier 3: a dry budget, no device).
//!
//! On every unscreened plan, a second step, `jk`, takes its products
//! through [`ConventionalManager::build_jk`], the call the steps make of
//! the density-fitted manager (`docs/conventional_eri.md`, "What a plan
//! holds"), each held to PySCF's exact `get_jk` at the same path bar
//! ([`products_are_pyscfs`]).
//!
//! On two devices (tier 5), a clique whose reduce is the collectives
//! library's, the slabs and products are PySCF's at the same bar, and each
//! product is one GPU's within a bound of the pass's adds
//! ([`tier5_two_devices_build_and_pass_as_one_gpu`]).
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test sizes are literals"
)]
#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test's small host arrays, outside any step's body"
)]

use std::path::Path;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, ErrorKind, Result, Status};
use fb_core::primitives::max_abs;
use fb_core::testing::fast_tests;
use fb_core_gpu::budget::{
    Backing, Budget, Cap, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_core_gpu::testing;

use super::{ConventionalManager, Slab};
use crate::df_eri::{Density, EriDims, GPU0, JkSum};
use fb_core::primitives::lower_index as pidx;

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
            s.mem_per_gpu,
            (s.threshold, s.fp32, false),
            products(s.with_x),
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

/// A plan's widest product: an open shell's two Fock matrices, or J and K
/// apart, with `X`; a closed shell's one Fock matrix without.
fn products(with_x: bool) -> (bool, usize) {
    (with_x, if with_x { 2 } else { 1 })
}

/// A call's name and the matrices it left, or its refusal.
type Call = (&'static str, std::result::Result<Vec<Vec<f64>>, Error>);

/// A call's weights on each density's J and K, a pair a sum.
type Weights<'a> = &'a [(&'a [f64], &'a [f64])];

/// The occupied columns of the factor forms the `jk` step passes.
const OCC: usize = 5;

/// What the `jk` step passes and reads back: on gpu0 the reference
/// densities, `D0`, `D1` and `D2`, a factor `C`, a right factor `R`, and
/// `2 C Cᵀ` and `C Rᵀ + R Cᵀ` formed on the host, back to back, with
/// their pinned upload; two matrices a call fills and their pinned
/// read-back; and what each call left, and with the fp32 copies what
/// each left as an fp32 pass.
struct Products {
    inputs: DeviceBuf<f64>,
    up: Option<PinnedBuf<f64>>,
    into: [DeviceBuf<f64>; 2],
    back: [Option<PinnedBuf<f64>>; 2],
    found: Vec<Call>,
    found32: Vec<Call>,
    /// Whether the run's GPUs are a clique of the collectives library, so
    /// the pass's reduce is its collective ([`GpuResources::in_clique`]).
    ///
    /// [`GpuResources::in_clique`]: fb_core_gpu::device::GpuResources::in_clique
    clique: bool,
}

/// The step after `eri`: every product a plan of its slabs serves through
/// [`ConventionalManager::build_jk`], in one body, each read back.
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
        let len = 5 * n2 + 2 * s.dims.n_ao * OCC;
        budget.locks(
            std::iter::once(LockId::Manager(ManagerId::Eri))
                .chain((0..budget.gpus()).map(LockId::Gpu)),
        );
        Ok(Products {
            inputs: budget.device(GPU0, len),
            up: Some(budget.pinned(GPU0, len)),
            into: [budget.device(GPU0, n2), budget.device(GPU0, n2)],
            back: [Some(budget.pinned(GPU0, n2)), Some(budget.pinned(GPU0, n2))],
            found: Vec::new(),
            found32: Vec::new(),
            clique: false,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the probe's densities, then its calls in both precisions over the same buffers"
    )]
    fn compute(
        out: &mut Products,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let eri = view.read(Eri);
        let n = s.dims.n_ao;
        let n2 = n * n;
        // The densities, a factor of D1's first columns and a right factor
        // of D2's, and the two dense forms they stand for.
        let dms = npy("dm_h2o_cc-pvdz.npy");
        let (c, r) = (&dms[n2..n2 + n * OCC], &dms[2 * n2..2 * n2 + n * OCC]);
        // `a bᵀ`, each `n × OCC`.
        let outer = |a: &[f64], b: &[f64]| -> Vec<f64> {
            (0..n2)
                .map(|e| {
                    let (i, j) = (e % n, e / n);
                    (0..OCC).map(|o| a[i + o * n] * b[j + o * n]).sum::<f64>()
                })
                .collect()
        };
        let occupied: Vec<f64> = outer(c, c).iter().map(|v| 2.0 * v).collect();
        let shared: Vec<f64> = (outer(c, r).iter().zip(outer(r, c)))
            .map(|(a, b)| a + b)
            .collect();
        let mut up = out.up.take().expect("the upload's pinned end is home");
        let host = (dms.iter().chain(c).chain(r).chain(&occupied).chain(&shared)).copied();
        for (to, v) in up.iter_mut().zip(host) {
            *to = v;
        }
        out.clique = held.gpu(GPU0).in_clique();
        let stream = held.gpu(GPU0).stream();
        out.up = Some(stream.upload(&mut out.inputs, up)?.sync()?);

        let Products {
            inputs,
            into,
            back,
            found,
            found32,
            ..
        } = out;
        let at = |i: usize| part(inputs, i * n2, n2);
        let (c, r) = (
            part(inputs, 3 * n2, n * OCC),
            part(inputs, 3 * n2 + n * OCC, n * OCC),
        );
        let factors = 3 * n2 + 2 * n * OCC;
        let (occupied, shared) = (part(inputs, factors, n2), part(inputs, factors + n2, n2));
        let (d0, d1, d2) = (
            Density::Dense(at(0)),
            Density::Dense(at(1)),
            Density::Dense(at(2)),
        );
        let apart: &[(&[f64], &[f64])] = &[(&[1.0], &[0.0]), (&[0.0], &[1.0])];
        let both: &[(&[f64], &[f64])] = &[(&[1.0, 0.0], &[1.0, 0.0]), (&[0.0, 1.0], &[0.0, 1.0])];
        let calls: [(&'static str, Vec<Density<'_>>, Weights<'_>); 7] = [
            ("J and K of D0", vec![d0], apart),
            ("J and K of D1", vec![d1], apart),
            ("J and K of D2", vec![d2], apart),
            (
                "the closed shell's J - K/2 of D0",
                vec![d0],
                &[(&[1.0], &[-0.5])],
            ),
            (
                "the spin Fock terms of D1 and D2",
                vec![d1, d2],
                &[(&[1.0, 1.0], &[-1.0, 0.0]), (&[1.0, 1.0], &[0.0, -1.0])],
            ),
            (
                "J + K from C and from 2 C C^T",
                vec![Density::Occupied(c, OCC), Density::Dense(occupied)],
                both,
            ),
            (
                "J + K from C against R and from C R^T + R C^T",
                vec![Density::Shared(c, r, OCC), Density::Dense(shared)],
                both,
            ),
        ];
        // Each call in fp64, and with the copies in fp32 as well.
        let precisions: &[bool] = if s.fp32 { &[false, true] } else { &[false] };
        let calls = calls
            .iter()
            .flat_map(|call| precisions.iter().map(move |&fp32| (fp32, call)));
        for (fp32, (what, d, weights)) in calls {
            let [a, b] = into;
            let mut sums: Vec<JkSum<'_, '_>> = (weights.iter())
                .zip([part_mut(a, 0, n2), part_mut(b, 0, n2)])
                .map(|(&(j, k), into)| JkSum { j, k, into })
                .collect();
            let result = eri.build_jk(&s.dims, &s.basis, held, (&d[..], fp32), &mut sums);
            let count = sums.len();
            drop(sums);
            let read = match result {
                Err(e) => Err(e),
                Ok(()) => {
                    let stream = held.gpu(GPU0).stream();
                    let mut got = Vec::new();
                    for (m, h) in into.iter().zip(back.iter_mut()).take(count) {
                        let pinned = h.take().expect("the read-back's pinned end is home");
                        let pinned = stream.download(pinned, m)?.sync()?;
                        got.push(pinned.to_vec());
                        *h = Some(pinned);
                    }
                    Ok(got)
                }
            };
            if fp32 {
                found32.push((*what, read));
            } else {
                found.push((*what, read));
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// A file of the test data, Fortran order.
fn npy(name: &str) -> Vec<f64> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    fb_io::npy::read_npy(&dir.join(name)).unwrap().data
}

/// Each product of the `jk` step on the plan `what` against PySCF's exact
/// J and K of water's three random densities (`tests/data`,
/// `conventional_reference.py`), each element within [`BAR`] of the
/// reference's largest: J and K of each apart, `K = X Dp` and `J = (G +
/// ½ X) Dp`; the closed shell's `J − K/2 = G Dp` of `D0`; the open
/// shell's `J(D1 + D2) − K(D1)` and `J(D1 + D2) − K(D2)`, `G Dp(Dt) ∓ ½ X
/// Dp(Ds)`, with `D1` and `D2` the alpha and beta densities. A factor's
/// `J + K` is its dense form's within the same bar, each through both
/// slabs. Without `X` the closed shell's is PySCF's and J and K apart
/// are refused `Unsupported`, naming `X`, and every other call with them.
///
/// Each element is a sum through one slab or two of at most `n_pp = 300`
/// products of O(1) terms, plus the packing's and the combination's
/// roundings, all far under the bar (`pass_tests.rs`); the reference's
/// libcint integrals are good to ~1e-14.
fn products_are_pyscfs(what: &str, with_x: bool, found: &[Call]) {
    let n2 = 24 * 24;
    let (js, ks) = (npy("j_h2o_cc-pvdz.npy"), npy("k_h2o_cc-pvdz.npy"));
    let (j, k) = (
        |i: usize| &js[i * n2..][..n2],
        |i: usize| &ks[i * n2..][..n2],
    );
    let comb = |terms: &[(f64, &[f64])]| -> Vec<f64> {
        (0..n2)
            .map(|e| terms.iter().map(|(w, m)| w * m[e]).sum())
            .collect()
    };
    let close = |call: &str, got: &[f64], want: &[f64]| {
        let largest = max_abs(want);
        let error = (got.iter().zip(want)).fold(0f64, |m, (g, w)| m.max((g - w).abs()));
        println!("{what}, {call}: off by {error:e} of largest {largest:e}");
        assert!(largest > 0.1, "{what}, {call}: the reference is not empty");
        assert!(
            error <= BAR * largest,
            "{what}, {call}: off by {error:e} of largest {largest:e}"
        );
    };
    let wants: [Option<Vec<Vec<f64>>>; 5] = [
        Some(vec![j(0).to_vec(), k(0).to_vec()]),
        Some(vec![j(1).to_vec(), k(1).to_vec()]),
        Some(vec![j(2).to_vec(), k(2).to_vec()]),
        Some(vec![comb(&[(1.0, j(0)), (-0.5, k(0))])]),
        Some(vec![
            comb(&[(1.0, j(1)), (1.0, j(2)), (-1.0, k(1))]),
            comb(&[(1.0, j(1)), (1.0, j(2)), (-1.0, k(2))]),
        ]),
    ];
    assert_eq!(found.len(), 7, "{what}: every call");
    for (i, (call, result)) in found.iter().enumerate() {
        // Without X, only the closed shell's product reads G alone.
        if !with_x && i != 3 {
            let e = result
                .as_ref()
                .err()
                .unwrap_or_else(|| panic!("{what}, {call}: not refused"));
            println!("{what}, {call}: refused, {}", e.message);
            assert_eq!(
                e.kind,
                ErrorKind::Unsupported,
                "{what}, {call}: {}",
                e.message
            );
            assert!(
                e.message.contains("X") && e.message.contains("G alone"),
                "{what}, {call}: {}",
                e.message
            );
            continue;
        }
        let got = result
            .as_ref()
            .unwrap_or_else(|e| panic!("{what}, {call}: {}", e.message));
        match wants.get(i) {
            Some(Some(want)) => {
                assert_eq!(got.len(), want.len(), "{what}, {call}: the matrices");
                for (g, w) in got.iter().zip(want) {
                    close(call, g, w);
                }
            }
            _ => close(call, &got[0], &got[1]),
        }
    }
}

/// A slab built: which, its packed rows whole, and each pass's dropped
/// tasks and their bound.
type Built = (Slab, Vec<f64>, Vec<(usize, f64)>);

/// What a plan left: each slab it holds whole, `G` first, and what the
/// screen dropped from each, each GPU's batches and resident rows, the
/// budget table, the host heap and the bytes given back, the pages of the
/// slabs' host rows the GPUs hold that the system held after the run; and
/// the table of the same plan budgeted dry on the cards.
struct Found {
    slabs: Vec<Built>,
    /// Each slab's fp32 copy whole, in `slabs`' order, with the copies.
    copies: Vec<Option<Vec<f32>>>,
    /// The `jk` step's calls in fp64 and, with the copies, in fp32.
    calls: (Vec<Call>, Vec<Call>),
    /// Whether the pass reduced through the collectives library's clique.
    clique: bool,
    batches: Vec<usize>,
    resident: Vec<usize>,
    table: String,
    heap: u64,
    given: u64,
    /// The whole pages inside every slab's and copy's resident ranges on
    /// the host the system held once the build and the passes were done,
    /// before anything read the slabs back: none, as nothing touches them.
    touched: usize,
    /// Each GPU's device total and the remainder granted in it.
    device: Vec<(u64, u64)>,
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
    /// Whether it keeps the fp32 copies.
    fp32: bool,
    /// Each GPU's written device cap: [`ROOMY`] where `None`.
    caps: Option<&'a [u64]>,
}

/// The device cap a plan writes unless it says another: room for every
/// row.
const ROOMY: u64 = 8 << 30;

/// The plan's bus at `backing`.
///
/// Its caps are the plan's, and 64 GiB of host, resolved from no
/// reading: a cap read from the card is clamped to its free memory, which
/// moves with every other tenant between two plans, and its `cap used`
/// line with it, so the tables compared text for text (the dry one and the
/// run's, the screened and the unscreened) must read nothing.
fn bus(p: Plan<'_>, backing: Backing) -> Arc<Run> {
    let devices = p.devices;
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let fixed = |c| Cap::resolve(Some(c), None, 0);
    let caps = Caps {
        device: match p.caps {
            Some(caps) => caps.iter().map(|&c| fixed(c)).collect(),
            None => vec![fixed(ROOMY); devices.len()],
        },
        host: fixed(64 << 30),
    };
    Arc::new(Run {
        ledger: Ledger::new(caps, backing, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            dims,
            mem_per_gpu: p.mem_per_gpu,
            threshold: p.threshold,
            with_x: p.with_x,
            fp32: p.fp32,
        },
        eri: Slot::new(),
        jk: Slot::new(),
    })
}

/// The plan of one step, built and read back, and the same budgeted dry
/// on the cards.
fn run_on(p: Plan<'_>) -> Found {
    let devices = p.devices;
    let executor = Executor::new(2);
    let dry = {
        let mut dag = Dag::new();
        dag.add(Jk).add(Eri);
        let plan = dag.build(bus(p, Backing::DryOnCards)).unwrap();
        plan.budget(&executor).unwrap();
        plan.bus().ledger().table()
    };
    let mut dag = Dag::new();
    dag.add(Jk).add(Eri);
    let plan = dag.build(bus(p, Backing::Real)).unwrap();
    plan.budget(&executor).unwrap();
    let table = plan.bus().ledger().table();
    plan.execute(&executor).unwrap();
    let ledger = plan.bus().ledger();
    let reader = testing::ledger(devices).unwrap();
    let manager = plan.output(Eri);
    let touched = (manager.slabs.iter())
        .map(|h| {
            let host = h.host.read().unwrap();
            let wide: usize = (host.ranges().iter())
                .map(|r| present(&host[r.clone()]))
                .sum();
            let narrow: usize = h.host32.as_ref().map_or(0, |h| {
                let h = h.read().unwrap();
                (h.ranges().iter()).map(|r| present(&h[r.clone()])).sum()
            });
            wide + narrow
        })
        .sum();
    let read = reader.budget("read");
    let held = if p.with_x {
        &[Slab::G, Slab::X][..]
    } else {
        &[Slab::G][..]
    };
    assert!(manager.holds(Slab::G) && manager.holds(Slab::X) == p.with_x);
    // The products of the slabs just built unscreened, against PySCF's.
    if p.threshold == 0.0 {
        let what = format!(
            "{} GPU(s), X {}, at mem_per_gpu = {:?}",
            devices.len(),
            p.with_x,
            p.mem_per_gpu
        );
        products_are_pyscfs(&what, p.with_x, &plan.output(Jk).found);
    }
    let wholes: Vec<_> = (held.iter())
        .map(|&slab| (slab, manager.whole(slab, devices, &read)))
        .collect();
    let jk = plan.output(Jk);
    Found {
        slabs: (wholes.iter())
            .map(|(slab, (whole, _))| (*slab, whole.clone(), manager.dropped(*slab).to_vec()))
            .collect(),
        copies: wholes.into_iter().map(|(_, (_, copy))| copy).collect(),
        calls: (jk.found.clone(), jk.found32.clone()),
        clique: jk.clique,
        batches: manager.batches(),
        resident: manager.resident_rows(),
        table,
        heap: ledger.heap_total(),
        given: ledger.released("eri"),
        touched,
        device: (0..devices.len())
            .map(|g| (ledger.device_total(g), ledger.remainder(g)))
            .collect(),
        dry_table: dry,
    }
}

/// The whole pages inside `slice` the system holds now, by the present
/// bit of `/proc/self/pagemap`, a page each of the size
/// `/proc/self/smaps` names: none of a range nothing has touched since
/// the budget made it.
fn present<T>(slice: &[T]) -> usize {
    use std::io::{Read, Seek, SeekFrom};
    let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let kib: usize = (smaps.lines())
        .find_map(|l| l.strip_prefix("KernelPageSize:"))
        .and_then(|l| l.trim().strip_suffix("kB")?.trim().parse().ok())
        .expect("a page size");
    let page = 1024 * kib;
    let start = slice.as_ptr().addr();
    let (first, last) = (
        start.next_multiple_of(page),
        (start + size_of_val(slice)) / page * page,
    );
    if last <= first {
        return 0;
    }
    let mut map = std::fs::File::open("/proc/self/pagemap").unwrap();
    map.seek(SeekFrom::Start((first / page * 8) as u64))
        .unwrap();
    let mut entries = vec![0u8; (last - first) / page * 8];
    map.read_exact(&mut entries).unwrap();
    (entries.as_chunks::<8>().0.iter())
        .filter(|&&e| u64::from_le_bytes(e) >> 63 == 1)
        .count()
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
    let max = max_abs(want);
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
/// the run's, and the host holds each slab's packed rows outside the
/// resident ones, on either count, and gives nothing back.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_g_and_x_are_pyscfs_on_one_gpu_and_two_streamed_and_resident() {
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let n_pp = pidx(dims.n_ao, 0);
    let len = pidx(n_pp, 0) as u64;
    let want = [reference(Slab::G), reference(Slab::X)];
    for devices in [&[0][..], &[0, 0][..]] {
        let n_gpus = devices.len();
        for with_x in [false, true] {
            let n_slabs = if with_x { 2 } else { 1 };
            let least =
                ConventionalManager::least_mem_per_gpu(&dims, &basis, 2, products(with_x), false);
            for (limit, resident) in [(least, false), (1 << 30, true)] {
                let what = format!(
                    "water on {n_gpus} GPU(s), {n_slabs} slab(s), at mem_per_gpu = {limit}"
                );
                let found = run_on(Plan {
                    devices,
                    mem_per_gpu: Some(limit),
                    threshold: 0.0,
                    with_x,
                    fp32: false,
                    caps: None,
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
                assert!(
                    found.copies.iter().all(Option::is_none) && found.calls.1.is_empty(),
                    "{what}: no fp32 copy and no fp32 pass without the key"
                );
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
                // Each slab's packed rows outside the resident ones, every
                // row or none, on any GPU count, and nothing given back.
                let held = len - pidx(rows, 0) as u64;
                assert_eq!(found.heap, 8 * held * n_slabs as u64, "{what}: the heap");
                assert_eq!(found.given, 0, "{what}: nothing given back");
                assert_eq!(found.touched, 0, "{what}: the resident rows' host pages");
            }
        }
    }
}

/// A call on the host: its densities and each sum's `(j, k)` weights.
type HostCall = (Vec<Vec<f64>>, Vec<(Vec<f64>, Vec<f64>)>);

/// The `jk` step's calls as dense densities and weights on the host, in
/// [`Jk`]'s order: each call's densities, `n_ao × n_ao` column-major, and
/// each sum's `(j, k)` weights on them.
fn host_calls(n: usize) -> Vec<HostCall> {
    let n2 = n * n;
    let dms = npy("dm_h2o_cc-pvdz.npy");
    let d = |i: usize| dms[i * n2..(i + 1) * n2].to_vec();
    let (c, r) = (&dms[n2..n2 + n * OCC], &dms[2 * n2..2 * n2 + n * OCC]);
    let outer = |a: &[f64], b: &[f64]| -> Vec<f64> {
        (0..n2)
            .map(|e| {
                let (i, j) = (e % n, e / n);
                (0..OCC).map(|o| a[i + o * n] * b[j + o * n]).sum::<f64>()
            })
            .collect()
    };
    let occupied: Vec<f64> = outer(c, c).iter().map(|v| 2.0 * v).collect();
    let shared: Vec<f64> = (outer(c, r).iter().zip(outer(r, c)))
        .map(|(a, b)| a + b)
        .collect();
    let w = |pairs: &[(&[f64], &[f64])]| -> Vec<(Vec<f64>, Vec<f64>)> {
        (pairs.iter())
            .map(|(j, k)| (j.to_vec(), k.to_vec()))
            .collect()
    };
    let apart = w(&[(&[1.0], &[0.0]), (&[0.0], &[1.0])]);
    let both = w(&[(&[1.0, 0.0], &[1.0, 0.0]), (&[0.0, 1.0], &[0.0, 1.0])]);
    Vec::from([
        (vec![d(0)], apart.clone()),
        (vec![d(1)], apart.clone()),
        (vec![d(2)], apart),
        (vec![d(0)], w(&[(&[1.0], &[-0.5])])),
        (
            vec![d(1), d(2)],
            w(&[(&[1.0, 1.0], &[-1.0, 0.0]), (&[1.0, 1.0], &[0.0, -1.0])]),
        ),
        (vec![occupied.clone(), occupied], both.clone()),
        (vec![shared.clone(), shared], both),
    ])
}

/// `γ_m = m u / (1 − m u)` at unit roundoff `u`.
fn gamma(m: usize, u: f64) -> f64 {
    m as f64 * u / (1.0 - m as f64 * u)
}

/// `Σ_s Σ_c |S_s[r, c]| |x_s[c]|` for each packed row `r` of one sum of a
/// call on `n` AOs: `slabs` the slabs held, packed rows, `G` first, and
/// `x_s` each one's packed vector as [`ConventionalManager::build_jk`]
/// combines the call's densities `ds` under the sum's weights `(j, k)`,
/// `G`'s `Dp` of `Σ j_i D_i` and `X`'s of `Σ (½ j_i + k_i) D_i`.
fn magnitudes(
    n: usize,
    slabs: &[&Vec<f64>],
    ds: &[Vec<f64>],
    (j, k): (&[f64], &[f64]),
) -> Vec<f64> {
    let n_pp = pidx(n, 0);
    let packed = |w: &dyn Fn(usize) -> f64| -> Vec<f64> {
        let mut d = vec![0.0; n * n];
        for (i, di) in ds.iter().enumerate() {
            for (to, v) in d.iter_mut().zip(di) {
                *to += w(i) * v;
            }
        }
        (0..n_pp)
            .map(|r| {
                let m = (0..n).rev().find(|&m| pidx(m, 0) <= r).unwrap();
                let c = r - pidx(m, 0);
                if m == c {
                    d[m + m * n]
                } else {
                    d[m + c * n] + d[c + m * n]
                }
            })
            .collect()
    };
    let xs = [packed(&|i| j[i]), packed(&|i| 0.5 * j[i] + k[i])];
    (0..n_pp)
        .map(|r| {
            (slabs.iter().zip(&xs))
                .map(|(s, x)| {
                    (0..n_pp)
                        .map(|c| (s[pidx(r.max(c), r.min(c))] * x[c]).abs())
                        .sum::<f64>()
                })
                .sum()
        })
        .collect()
}

/// With `[eri] fp32_copy`, on one GPU and two logical GPUs of one card,
/// `G` alone and `G` with `X`, streamed in several batches a GPU, every
/// row resident by a limit, and every row resident by the remainder: each
/// slab's fp32 copy is the slab's `f32` cast bit for bit (the build's
/// host cast of the streamed rows and the GPU's of the resident ones,
/// both to nearest, ties to even); the slabs are PySCF's at the path bar;
/// the heap is each slab's packed rows held in both precisions, 12 bytes
/// an element, outside the resident ones on either count, none given
/// back; the dry table is the run's; and every
/// product of the `jk` step as an fp32 pass is within its bound of the
/// same product as an fp64 pass, element by element.
///
/// **The bound, by analysis, one run.** An fp32 pass casts the slab and
/// the packed vectors to `f32`, a relative rounding of at most `u = 2⁻²⁴`
/// each, and forms each batch's product of each slab by one fp32 gemv,
/// symv, gemm or symm at `beta = 0`: for an element `r`, a dot product
/// over at most `n_pp` columns (the rows of a batch sum over `0..end`,
/// gemv's `start` terms and symv's `end − start`; the rows above it over
/// the batch's `end − start`), whose error in any order, with fused
/// multiply-adds or without, is at most `γ_{n_pp}` of the sum of its
/// terms' magnitudes (Higham, *Accuracy and Stability of Numerical
/// Algorithms*, 2nd ed., Eq. 3.5). With the two casts, the batch's
/// `f32` partial is within `γ_{n_pp + 2} Σ_c |S[r, c]| |x[c]|` over its
/// columns, `γ` at `u`. Each partial is widened exactly and added once
/// into the fp64 fragment; an element takes at most one partial from
/// each batch of each slab, at most `2 n_pp`, and the reduce adds one
/// fragment a GPU, so the fp64 sums add at most `γ'_{2 n_pp + n_gpus}`
/// of the sum, `γ'` at `ε = 2⁻⁵³`. The fp64 pass is held to the same
/// fp64 term, its products and its sums each at most that many roundings
/// deep. So
///
/// ```text
/// |y32[r] − y64[r]| <= (γ_{n_pp + 2} + 2 γ'_{2 n_pp + n_gpus}) Σ_s Σ_c |S_s[r, c]| |x_s[c]|
/// ```
///
/// with `S_s` each slab the call weighs and `x_s` its packed vector,
/// formed here from the built slabs and the call's densities and weights
/// (`ConventionalManager::build_jk`'s combination: `G` of `Σ j_i D_i`,
/// `X` of `Σ (½ j_i + k_i) D_i`). For water's `n_pp = 300` the `f32` term
/// is `1.8e-5` and the `f64` one `7e-14`. The unpacking copies `y[r]`
/// into both of its matrix elements. Every product must also differ from
/// the fp64 one somewhere, or the pass did not run in fp32.
///
/// Slow (`docs/testing.md`, "Slow cases"): every product of both slabs on one
/// GPU and two; `fb-steps`' `the_fp32_early_iterations_give_the_fp64_energies`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "every plan of the sweep against the one reference and the one bound"
)]
fn the_fp32_copies_are_the_casts_and_their_products_are_within_the_bound() {
    if fast_tests() {
        return;
    }
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let n = dims.n_ao;
    let n_pp = pidx(n, 0);
    let len = pidx(n_pp, 0) as u64;
    let want = [reference(Slab::G), reference(Slab::X)];
    let calls = host_calls(n);
    let p = |m: usize, k: usize| pidx(m.max(k), m.min(k));
    for devices in [&[0][..], &[0, 0][..]] {
        let n_gpus = devices.len();
        for with_x in [false, true] {
            let n_slabs = if with_x { 2 } else { 1 };
            let least =
                ConventionalManager::least_mem_per_gpu(&dims, &basis, 2, products(with_x), true);
            for limit in [Some(least), Some(1 << 30), None] {
                let what = format!(
                    "water on {n_gpus} GPU(s), {n_slabs} slab(s), fp32 copies, at mem_per_gpu = \
                     {limit:?}"
                );
                let found = run_on(Plan {
                    devices,
                    mem_per_gpu: limit,
                    threshold: 0.0,
                    with_x,
                    fp32: true,
                    caps: None,
                });
                let rows: usize = found.resident.iter().sum();
                println!(
                    "{what}: batches {:?}, resident rows {:?}, heap {} B, given back {} B",
                    found.batches, found.resident, found.heap, found.given
                );
                match limit {
                    Some(l) if l == least => {
                        assert_eq!(rows, 0, "{what}: no row resident");
                        assert!(found.batches.iter().all(|&b| b > 1), "{what}: batches");
                    }
                    _ => assert_eq!(rows, n_pp, "{what}: every row resident"),
                }
                assert_eq!(found.table, found.dry_table, "{what}: the dry table");
                // Both precisions' packed rows outside the resident ones,
                // every row or none, on any GPU count, and nothing given
                // back.
                let held = len - pidx(rows, 0) as u64;
                let slabs = n_slabs as u64;
                assert_eq!(found.heap, 12 * held * slabs, "{what}: the heap");
                assert_eq!(found.given, 0, "{what}: nothing given back");
                assert_eq!(found.touched, 0, "{what}: the resident rows' host pages");
                // Each copy the slab's cast, bit for bit.
                let mut wholes = Vec::new();
                for ((slab, got, _), copy) in found.slabs.iter().zip(&found.copies) {
                    check(&format!("{what}, {slab:?}"), got, &want[*slab as usize]);
                    let copy = copy.as_ref().expect("the fp32 copy");
                    assert_eq!(copy.len(), got.len(), "{what}, {slab:?}: the copy's length");
                    for (k, (c, g)) in copy.iter().zip(got).enumerate() {
                        assert_eq!(
                            c.to_bits(),
                            (*g as f32).to_bits(),
                            "{what}, {slab:?}: element {k} of the copy is {c:e}, the cast of {g:e}"
                        );
                    }
                    wholes.push(got);
                }
                // Each product, fp32 against fp64, within its bound.
                let bar = gamma(n_pp + 2, f64::from(f32::EPSILON) / 2.0)
                    + 2.0 * gamma(2 * n_pp + n_gpus, f64::EPSILON / 2.0);
                let (wide, narrow) = &found.calls;
                assert_eq!(
                    (wide.len(), narrow.len()),
                    (7, 7),
                    "{what}: every call twice"
                );
                for (((name, r64), (_, r32)), (ds, weights)) in wide.iter().zip(narrow).zip(&calls)
                {
                    let (y64, y32) = match (r64, r32) {
                        (Ok(a), Ok(b)) => (a, b),
                        (Err(a), Err(b)) => {
                            assert!(!with_x, "{what}, {name}: refused, {}", a.message);
                            assert_eq!(a.kind, b.kind, "{what}, {name}: refused alike");
                            continue;
                        }
                        _ => panic!("{what}, {name}: one precision refused and not the other"),
                    };
                    let mut worst: f64 = 0.0;
                    for (m, ((y64, y32), (j, k))) in y64.iter().zip(y32).zip(weights).enumerate() {
                        let terms = magnitudes(n, &wholes, ds, (j, k));
                        let mut differs = false;
                        for a in 0..n {
                            for b in 0..n {
                                let (g, w) = (y32[a + b * n], y64[a + b * n]);
                                let bound = bar * terms[p(a, b)];
                                let off = (g - w).abs();
                                differs |= off > 0.0;
                                assert!(
                                    off <= bound,
                                    "{what}, {name}, matrix {m}: ({a}, {b}) is {g:e} in fp32 \
                                     and {w:e} in fp64, off by {off:e} over its bound {bound:e}"
                                );
                                if bound > 0.0 {
                                    worst = worst.max(off / bound);
                                }
                            }
                        }
                        assert!(
                            differs,
                            "{what}, {name}, matrix {m}: the pass did not run in fp32"
                        );
                    }
                    println!("{what}, {name}: at most {worst:.3} of the bound");
                }
            }
        }
    }
}

/// Two devices, a clique, against one GPU (tier 5): `G` alone and `G`
/// with `X`, streamed in several batches a GPU and every row resident.
/// The run's GPUs are a clique, so the pass's reduce is the collectives
/// library's, which two logical GPUs of one card never reach (their sum is
/// the host's).
///
/// The build crosses nothing between GPUs (`docs/conventional_eri.md`,
/// "Every GPU"), so it has no reduce to bound: each slab is PySCF's at the
/// path bar, as on one GPU, and so is every product ([`run_on`]).
/// The host holds each slab's rows outside the resident ones and gives
/// nothing back, and no page of the resident ones is touched.
///
/// **The products' bound against one GPU, by analysis, one run.** Each
/// element `r` of a product is, on either placement, a sum of `S_s[r, c]
/// x_s[c]` over the slabs it weighs: each batch's dot product of at most
/// `n_pp` terms (gemv, symv, gemm or symm, in any order, with fused
/// multiply-adds or without), at most `2 n_pp` partials, one from each
/// batch of each slab, added into a GPU's fragment, and the reduce's one
/// add a GPU, in the library's order. The vectors are formed on gpu0 by
/// the same calls on both placements, at most `OCC + 2` roundings deep (a
/// factor's gemm over its `OCC` columns, the combination's sum and the
/// pack's). So a placement's element is within `γ'_m Σ_s Σ_c |S_s[r, c]|
/// |x_s[c]|` of the exact sum over its own slabs, `m = 3 n_pp + n_gpus +
/// OCC + 2`, `γ'` at `ε = 2⁻⁵³` (Higham, *Accuracy and Stability of
/// Numerical Algorithms*, 2nd ed., Eq. 3.5), and two placements, whose
/// slabs differ by `ΔS_s`, differ by at most
///
/// ```text
/// |y2[r] − y1[r]| <= (γ'_{m1} + γ'_{m2}) Σ_s Σ_c |S1_s[r, c]| |x_s[c]|
///                    + (1 + γ'_{m2}) Σ_s Σ_c |ΔS_s[r, c]| |x_s[c]|
/// ```
///
/// with `x_s` formed on the host from the call's densities and weights,
/// as the fp32 bound's are. For water's `n_pp = 300` the first term's
/// factor is `2.0e-13`. The unpacking copies `y[r]` into both of its
/// matrix elements.
#[test]
#[ignore = "tier 5: needs two GPUs"]
#[expect(
    clippy::too_many_lines,
    reason = "every plan of the sweep on two devices against the one-GPU run of the same case"
)]
fn tier5_two_devices_build_and_pass_as_one_gpu() {
    let count = fb_core_gpu::device::device_count().unwrap();
    assert!(count >= 2, "{count} device(s) visible");
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let n = dims.n_ao;
    let n_pp = pidx(n, 0);
    let want = [reference(Slab::G), reference(Slab::X)];
    let calls = host_calls(n);
    let p = |m: usize, k: usize| pidx(m.max(k), m.min(k));
    let bar = |n_gpus: usize| gamma(3 * n_pp + n_gpus + OCC + 2, f64::EPSILON / 2.0);
    for with_x in [false, true] {
        let n_slabs = if with_x { 2 } else { 1 };
        let least =
            ConventionalManager::least_mem_per_gpu(&dims, &basis, 2, products(with_x), false);
        for (limit, resident) in [(least, false), (1 << 30, true)] {
            let what = format!("water, {n_slabs} slab(s), at mem_per_gpu = {limit}");
            let plan = |devices| Plan {
                devices,
                mem_per_gpu: Some(limit),
                threshold: 0.0,
                with_x,
                fp32: false,
                caps: None,
            };
            let (one, two) = (run_on(plan(&[0])), run_on(plan(&[0, 1])));
            println!(
                "{what}, on devices [0, 1]: batches {:?}, resident rows {:?}",
                two.batches, two.resident
            );
            assert!(!one.clique && two.clique, "{what}: a clique on two devices");
            let rows: usize = two.resident.iter().sum();
            if resident {
                assert_eq!(rows, n_pp, "{what}: every row resident");
            } else {
                assert_eq!(rows, 0, "{what}: no row resident");
                assert!(
                    two.batches.iter().all(|&b| b > 1),
                    "{what}: several batches a GPU"
                );
            }
            assert_eq!(
                two.table, two.dry_table,
                "{what}: the dry table is the run's"
            );
            // Each slab's host rows outside the resident ones, nothing
            // given back, and no page of the resident ones touched.
            let held = pidx(n_pp, 0) - pidx(rows, 0);
            assert_eq!(two.heap, (8 * held * n_slabs) as u64, "{what}: the heap");
            assert_eq!(
                (two.given, two.touched),
                (0, 0),
                "{what}: given back, touched"
            );
            let (mut ones, mut deltas) = (Vec::new(), Vec::new());
            for ((slab, got, _), (_, base, _)) in two.slabs.iter().zip(&one.slabs) {
                check(
                    &format!("{what}, {slab:?} on devices [0, 1]"),
                    got,
                    &want[*slab as usize],
                );
                ones.push(base);
                deltas.push(got.iter().zip(base).map(|(a, b)| a - b).collect::<Vec<_>>());
            }
            let deltas: Vec<&Vec<f64>> = deltas.iter().collect();
            let (bar1, bar2) = (bar(1), bar(2));
            for (((name, r1), (_, r2)), (ds, weights)) in
                one.calls.0.iter().zip(&two.calls.0).zip(&calls)
            {
                let (y1, y2) = match (r1, r2) {
                    (Ok(a), Ok(b)) => (a, b),
                    (Err(a), Err(b)) => {
                        assert!(!with_x, "{what}, {name}: refused, {}", a.message);
                        assert_eq!(a.kind, b.kind, "{what}, {name}: refused alike");
                        continue;
                    }
                    _ => panic!("{what}, {name}: refused on one placement and not the other"),
                };
                let mut worst: f64 = 0.0;
                for (m, ((y1, y2), (j, k))) in y1.iter().zip(y2).zip(weights).enumerate() {
                    let terms = magnitudes(n, &ones, ds, (j, k));
                    let moved = magnitudes(n, &deltas, ds, (j, k));
                    for a in 0..n {
                        for b in 0..n {
                            let r = p(a, b);
                            let bound = (bar1 + bar2) * terms[r] + (1.0 + bar2) * moved[r];
                            let (g, w) = (y2[a + b * n], y1[a + b * n]);
                            let off = (g - w).abs();
                            assert!(
                                off <= bound,
                                "{what}, {name}, matrix {m}: ({a}, {b}) is {g:e} on two \
                                 devices and {w:e} on one, off by {off:e} over its bound \
                                 {bound:e}"
                            );
                            if bound > 0.0 {
                                worst = worst.max(off / bound);
                            }
                        }
                    }
                }
                println!("{what}, {name}: two devices against one at most {worst:.3} of the bound");
            }
        }
    }
}

/// With `[eri] mem_per_gpu` unset, on one GPU and two logical GPUs of
/// one card, `G` alone and `G` with `X`: each GPU's resident rows are
/// every row its remainder holds. The batch widths are 2 GiB's, so each
/// GPU's run of water is one batch, a unit of its claim of `8 · slabs ·
/// (end − start) · end` bytes in all, claimed a shell row block at a
/// time. Under a roomy cap every row is resident; under a cap that leaves
/// a GPU its batch's bytes exactly it holds it, and a byte fewer, every
/// block but its last, the batch cut where they end and its last block's
/// rows streamed. Each plan's slabs are
/// PySCF's within the path bar, its dry table is the run's, text for
/// text, and its heap is the packed rows the grant left on the host,
/// none given back.
///
/// Slow (`docs/testing.md`, "Slow cases"): three caps of each plan;
/// `water_g_and_x_are_pyscfs_on_one_gpu_and_two_streamed_and_resident` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn with_no_key_the_resident_rows_are_every_row_the_remainder_holds() {
    if fast_tests() {
        return;
    }
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let n_pp = pidx(dims.n_ao, 0);
    let len = pidx(n_pp, 0) as u64;
    let cuts = super::rows::shell_rows(&basis);
    let want = [reference(Slab::G), reference(Slab::X)];
    for devices in [&[0][..], &[0, 0][..]] {
        let n_gpus = devices.len();
        for with_x in [false, true] {
            let n_slabs = if with_x { 2 } else { 1 };
            let plan = |caps| Plan {
                devices,
                mem_per_gpu: None,
                threshold: 0.0,
                with_x,
                fp32: false,
                caps,
            };
            let roomy = run_on(plan(None));
            assert!(
                roomy.batches.iter().all(|&b| b == 1),
                "one batch a GPU at 2 GiB's widths, {:?}",
                roomy.batches
            );
            // Each GPU's run, from its rows all resident, its unit's bytes,
            // and what its device holds beside the remainder.
            let mut start = 0;
            let units: Vec<(usize, u64, u64)> = (roomy.resident.iter().zip(&roomy.device))
                .map(|(&rows, &(total, granted))| {
                    let end = start + rows;
                    let unit = (8 * n_slabs * rows * end) as u64;
                    let r = (start, unit, total - granted);
                    start = end;
                    r
                })
                .collect();
            assert_eq!(start, n_pp, "under a roomy cap every row is resident");
            // GPU 0 is left its batch exactly; the last, a byte less.
            let tight: Vec<u64> = (units.iter().enumerate())
                .map(|(g, &(_, unit, base))| {
                    if g + 1 == n_gpus {
                        base + unit - 1
                    } else {
                        base + unit
                    }
                })
                .collect();
            for (caps, found) in [
                (None, roomy),
                (Some(&tight[..]), run_on(plan(Some(&tight)))),
            ] {
                let what = format!(
                    "water on {n_gpus} GPU(s), {n_slabs} slab(s), no mem_per_gpu, caps {caps:?}"
                );
                println!(
                    "{what}: resident rows {:?}, device (total, granted) {:?}, heap {} B, given \
                     back {} B",
                    found.resident, found.device, found.heap, found.given
                );
                for (g, (&(start, unit, base), &(_, granted))) in
                    units.iter().zip(&found.device).enumerate()
                {
                    let fits = caps.is_none_or(|c: &[u64]| c[g] - base >= unit);
                    let end = if g + 1 < n_gpus { units[g + 1].0 } else { n_pp };
                    // A byte short, every block of the run but its last.
                    let kept = if fits {
                        end
                    } else {
                        (cuts.iter().copied())
                            .filter(|&c| start < c && c < end)
                            .max()
                            .unwrap_or(start)
                    };
                    assert_eq!(
                        (found.resident[g], granted),
                        (kept - start, (8 * n_slabs * (kept - start) * kept) as u64),
                        "{what}: GPU {g}'s resident rows and grant"
                    );
                }
                assert_eq!(found.slabs.len(), n_slabs, "{what}: the slabs held");
                for (slab, got, _) in &found.slabs {
                    check(&format!("{what}, {slab:?}"), got, &want[*slab as usize]);
                }
                assert_eq!(
                    found.table, found.dry_table,
                    "{what}: the dry table is the run's"
                );
                // The resident rows' packed elements, each GPU's from its
                // run's start.
                let resident: u64 = (units.iter().zip(&found.resident))
                    .map(|(&(s, _, _), &r)| (pidx(s + r, 0) - pidx(s, 0)) as u64)
                    .sum();
                let heap = len - resident;
                assert_eq!(found.heap, 8 * heap * n_slabs as u64, "{what}: the heap");
                assert_eq!(found.given, 0, "{what}: nothing given back");
                assert_eq!(found.touched, 0, "{what}: the resident rows' host pages");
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
/// (`records.rs`, `spherical_factors`), so every integral of a dropped block
/// is at most its task's product, under the threshold. An element takes
/// one term from each pass, so its error is at most the threshold times
/// the sum of its slab's passes' scales' magnitudes, 1.5 for `G` and 1
/// for `X`; summed over the triangle it is at most the sum of the passes'
/// reported bounds, each task's product times its block's elements and
/// its pass's scale's magnitude. Both bars carry the summation's rounding
/// on each element the screen changed: the screened and unscreened sums
/// of at most three terms each round twice, at most `2ε` of the slab's
/// largest element a rounding, four in all.
///
/// Slow (`docs/testing.md`, "Slow cases"): a screened and an unscreened build
/// on one GPU and two; `screen_tests.rs`'
/// `the_default_threshold_drops_tasks_within_the_reported_bound` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_screened_slabs_are_within_the_reported_bound_of_the_unscreened() {
    if fast_tests() {
        return;
    }
    let basis = water();
    let dims = EriDims::count(&basis, None);
    let least = ConventionalManager::least_mem_per_gpu(&dims, &basis, 2, products(true), false);
    for devices in [&[0][..], &[0, 0][..]] {
        let plan = |threshold| Plan {
            devices,
            mem_per_gpu: Some(least),
            threshold,
            with_x: true,
            fp32: false,
            caps: None,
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
                let max = max_abs(want);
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
    let least = ConventionalManager::least_mem_per_gpu(&dims, &basis, 2, products(true), false);
    let caps = Caps::read(&[0], &[None], None, Backing::Dry).unwrap();
    let ledger = Ledger::new(caps, Backing::Dry, vec![0], false);
    let budget = ledger.budget("eri");
    let refused = ConventionalManager::new(
        &dims,
        &basis,
        2,
        Some(least - 1),
        (0.0, false, false),
        products(true),
        &budget,
    )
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
        ConventionalManager::new(
            &dims,
            &basis,
            2,
            Some(least),
            (0.0, false, false),
            products(true),
            &budget
        )
        .is_ok(),
        "the least itself is accepted"
    );
}

/// A launch's split (`plan_split`, `write_split`), on the host: a table
/// of a 400-record pair (two 20-primitive s shells), a 9-record one and a
/// 1-record one, one pair class on both sides, every task its ket at or
/// before its bra. Each task's sub-tasks cover its bra records times its
/// ket records exactly once, with its roles; the sub-tasks are at most the
/// kernel's target more than the tasks, the sub-pairs at most that many
/// more than the pairs, and the deep task's sub-tasks each do at most
/// `⌈√W⌉²` record pairs, `W = ⌈Σ work / T⌉`.
#[test]
fn a_launchs_split_covers_each_task_once() {
    use super::build::{SubPairs, plan_split, write_split};
    use fb_integrals_sys::FB_CONVENTIONAL_SPLIT_TARGET;

    const PAIR: usize = 4;
    const ROLE: usize = 5;
    let target = FB_CONVENTIONAL_SPLIT_TARGET as usize;
    // rec0, rec1, off_a, off_b of each pair, field-major.
    let table = [0, 400, 409, 400, 409, 410, 0, 1, 2, 0, 1, 2];
    let n = table.len() / PAIR;
    let whole: Vec<(usize, usize)> = (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    let n_raw = whole.len();
    // The raw tasks as `pass_tasks` lays them out: the two index fields,
    // then each task's roles, here its own index in each field.
    let mut raw = vec![0i32; (2 + ROLE) * n_raw];
    for (t, &(i, j)) in whole.iter().enumerate() {
        raw[t] = i as i32;
        raw[n_raw + t] = j as i32;
        raw[2 * n_raw + ROLE * t..2 * n_raw + ROLE * (t + 1)].fill(t as i32);
    }
    let pair = |t: usize| (raw[t] as usize, raw[n_raw + t] as usize);
    let mut sub = SubPairs::new();
    plan_split((&table, &table), true, (0..n_raw).map(pair), &mut sub);
    let (mx, my) = sub.rows();
    let n_sub = sub.tasks((0..n_raw).map(pair));
    assert!(n_sub > n_raw, "the 400-record pair is cut");
    assert!(n_sub <= n_raw + target, "{n_sub} sub-tasks of {n_raw}");
    assert!(
        mx <= n + target && my <= n + target,
        "{mx}, {my} sub-pairs of {n}"
    );
    let mut out = vec![0i32; PAIR * (mx + my) + (2 + ROLE) * n_sub];
    write_split((&table, &table), &sub, (&raw, n_raw), 0..n_raw, &mut out);
    let rec = |base: usize, m: usize, k: usize| (out[base + k], out[base + m + k]);
    let work: usize = whole
        .iter()
        .map(|&(i, j)| ((table[n + i] - table[i]) * (table[n + j] - table[j])) as usize)
        .sum();
    let w = work.div_ceil(target).max(1);
    let cap = (1..).find(|c| c * c >= w).expect("a root") as i32;
    let tasks = PAIR * (mx + my);
    let mut covered = vec![0u32; 410 * 410];
    for u in 0..n_sub {
        let (a, b) = (out[tasks + u] as usize, out[tasks + n_sub + u] as usize);
        let roles = &out[tasks + 2 * n_sub + ROLE * u..tasks + 2 * n_sub + ROLE * (u + 1)];
        let t = roles[0] as usize;
        assert!(roles.iter().all(|&r| r == roles[0]), "the roles are copied");
        let (i, j) = whole[t];
        let ((b0, b1), (k0, k1)) = (rec(0, mx, a), rec(PAIR * mx, my, b));
        assert!(
            table[i] <= b0 && b1 <= table[n + i],
            "sub-pair {a} inside pair {i}"
        );
        assert!(
            table[j] <= k0 && k1 <= table[n + j],
            "sub-pair {b} inside pair {j}"
        );
        assert_eq!(
            (
                out[2 * mx + a],
                out[3 * mx + a],
                out[PAIR * mx + 2 * my + b]
            ),
            (table[2 * n + i], table[3 * n + i], table[2 * n + j]),
            "a sub-pair carries its pair's offsets"
        );
        if (i, j) == (0, 0) {
            assert!(
                (b1 - b0) * (k1 - k0) <= cap * cap,
                "a deep sub-task does at most ⌈√W⌉²"
            );
        }
        for r in b0..b1 {
            for c in k0..k1 {
                covered[r as usize * 410 + c as usize] += 1;
            }
        }
    }
    for &(i, j) in &whole {
        for r in table[i]..table[n + i] {
            for c in table[j]..table[n + j] {
                assert_eq!(
                    covered[r as usize * 410 + c as usize],
                    1,
                    "({r}, {c}) of task ({i}, {j})"
                );
            }
        }
    }
}
