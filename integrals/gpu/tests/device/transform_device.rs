//! `EriManager::transform`, B's rows in an orbital basis (tier 4), on the
//! skew water of `data/jk_derivative.json` (no symmetry to hide a
//! transposed index) in cc-pVDZ / cc-pVDZ-JKFIT, unscreened. Each run is a
//! plan of two steps, as the steps run them: one that builds the manager's
//! B from the host's metric, made at the least its reader demands of it
//! (`Budget::demand`), and a probe, the model reader, that declares the
//! transform's least as its demand (`EriManager::transform_least`), reads
//! the manager and calls the transform into a host slab.
//!
//! The blocks are columns of one orthogonal matrix, the DCT-IV basis of
//! `n_ao` points, cut as a DF-MP2 cuts its orbitals: one frozen column,
//! four active occupied ones on the left, the nineteen virtual ones on the
//! right. They are orthonormal and dense, as orbitals are, and need no SCF.
//!
//! - **Against a host transform of B.** Every element of the slab against
//!   `(C_leftᵀ B_Q C_right)_pq` summed on the host from the same run's B
//!   (`EriManager::b`, where the host copy is whole; the manager's
//!   test-only read-back of the resident rows otherwise), within 1e-12 of
//!   the largest element's magnitude: each element is a double sum over
//!   `n_ao² = 576` terms, whose rounding is at most `576 ε ≈ 1.3e-13` of
//!   the terms' magnitudes summed, with a factor for the two orders the
//!   gemms and the host sum them in.
//! - **At each placement,** one case each, the same bar: batches of a few
//!   aux rows (the least `[eri] mem_per_gpu`); every row streamed, at a
//!   limit a byte under its first resident row's; half the rows resident;
//!   every row resident; and two
//!   logical GPUs of one card, each with half its share resident, so the
//!   blocks cross through the host, the fill runs and each GPU scatters its
//!   own rows of the slab. Each limit is found from a dry budget, and each
//!   run asserts the placement it got.
//!
//! The slab starts as NaN, so an element no GPU wrote fails the case.
//!
//! - **The slab's parts.** In every placement the probe transforms again
//!   with the slab's leading rows on gpu0, a leading run of two of the
//!   four left orbitals and then all four, and the rest on the host, each
//!   part NaN until written. Every element of the two parts, joined,
//!   against the all-host call's slab within 1e-13 of its largest
//!   element, `n_ao ε` at the fixture's 24 AOs: the copies and the
//!   device rows' `geam` (`1·x + 0`) are exact, so only the card's gemm
//!   order may differ between the calls. On two logical GPUs the second
//!   GPU's device rows cross through the host.
//!
//! - **An undeclared demand trips the manager's contract.** The probe
//!   with no demand declared makes the manager at no least, and the
//!   transform's debug contract fails the plan on water, where the
//!   default buffer would hold its batch (`docs/rules/steps.md`, "The step
//!   contract").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;
use std::sync::Arc;

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::{part, part_mut};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, pair_columns};

/// The bar, relative to the slab's largest element.
const BAR: f64 = 1e-12;
/// The bar of the slab's parts against the all-host call, relative to
/// its largest element.
const PARTS_BAR: f64 = 1e-13;
/// The device parts' rows, left orbitals: a leading run, and every one.
const PARTS: [usize; 2] = [2, OCCUPIED - FROZEN];
/// The columns left out on the left, and the occupied ones: the left block
/// is columns `FROZEN..OCCUPIED`, the right one the rest.
const FROZEN: usize = 1;
const OCCUPIED: usize = 5;

/// The skew water of `jk_derivative.json`.
fn water() -> Molecule {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jk_derivative.json");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data).expect("the manifest"))
            .expect("the manifest is JSON");
    let case = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == "h2o")
        .expect("the case");
    let atoms = case["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|a| {
            let at: Vec<f64> = a["coord"]
                .as_array()
                .expect("a coordinate")
                .iter()
                .map(|v| v.as_f64().expect("a number"))
                .collect();
            Atom {
                position: Double3 {
                    x: at[0],
                    y: at[1],
                    z: at[2],
                },
                element: Element::from_symbol(a["symbol"].as_str().expect("a symbol")),
            }
        })
        .collect();
    Molecule::new(atoms, 0, 1)
}

/// What every step of a plan reads.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric (P|Q), square, column-major.
    metric: Vec<f64>,
    /// The orbitals, `n_ao × n_ao` column-major: the DCT-IV basis.
    c: Vec<f64>,
    /// `[eri] mem_per_gpu`, unset the default.
    mem_per_gpu: Option<u64>,
    /// Whether the probe declares its demand on the manager.
    declares: bool,
}

impl Shared {
    /// The left and right blocks' columns.
    fn blocks(&self) -> (usize, usize) {
        (OCCUPIED - FROZEN, self.dims.n_ao - OCCUPIED)
    }
}

struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    probe: Slot<ProbeOutput>,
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

/// The manager and the metric it is built from.
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

/// The manager's lock and every GPU's.
fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

#[derive(Clone, Copy)]
struct EriS;

impl Step<Run> for EriS {
    const NAME: &'static str = "eri";
    const STREAMS: usize = 2;
    type Output = Eri;
    type Reads = ();
    type Request = ();

    fn slot(bus: &Run) -> &Slot<Eri> {
        &bus.eri
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<Eri> {
        let q = s.dims.n_aux;
        // Its reader's demand: room for the transform's batch of one row.
        let demand = budget.demand();
        let least = (demand.device, demand.pinned);
        let manager = EriManager::new(
            &s.dims,
            1,
            2,
            s.mem_per_gpu,
            (0.0, false, false),
            least,
            budget,
        );
        lock_eri_and_every_gpu(budget);
        Ok(Eri {
            manager,
            metric: (0..budget.gpus())
                .map(|g| budget.device(g, q * q))
                .collect(),
            staging: Some(budget.pinned(0, q * q)),
        })
    }

    fn compute(
        out: &mut Eri,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        streams: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let mut staging = out.staging.take().expect("the staging is home");
        staging.copy_from_slice(&s.metric);
        for (g, metric) in out.metric.iter_mut().enumerate() {
            staging = held.gpu(g).stream().upload(metric, staging)?.sync()?;
        }
        out.staging = Some(staging);
        out.manager.build(
            &s.dims,
            (&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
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

/// The probe's orbitals on gpu0 and what it leaves on the host.
struct ProbeOutput {
    c: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    /// The transform's slab, `n_aux × n_left × n_right`, NaN until written.
    slab: Vec<f64>,
    /// The aux batch width the transform ran at.
    width: usize,
    /// The slab's device part, the whole slab's room, and its staging.
    dev: DeviceBuf<f64>,
    h_dev: Option<PinnedBuf<f64>>,
    /// Each of [`PARTS`]' slabs, its device part's rows then its host
    /// part's.
    parts: Vec<Vec<f64>>,
}

#[derive(Clone, Copy)]
struct Probe;

impl Step<Run> for Probe {
    const NAME: &'static str = "probe";
    type Output = ProbeOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<ProbeOutput> {
        &bus.probe
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        if s.declares {
            let (device, pinned) = EriManager::transform_least(&s.dims, s.blocks());
            on.bytes(EriS, device, pinned);
        }
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (o, v) = s.blocks();
        EriManager::transform_fits(&s.dims, (o, v), s.mem_per_gpu)?;
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * n),
            h_c: Some(budget.pinned(0, n * n)),
            slab: vec![f64::NAN; q * o * v],
            width: 0,
            dev: budget.device(0, q * o * v),
            h_dev: Some(budget.pinned(0, q * o * v)),
            parts: Vec::new(),
        })
    }

    fn compute(
        out: &mut ProbeOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let n = s.dims.n_ao;
        let (o, v) = s.blocks();
        let mut h_c = out.h_c.take().expect("C's staging is home");
        h_c.copy_from_slice(&s.c);
        out.h_c = Some(held.gpu(0).stream().upload(&mut out.c, h_c)?.sync()?);
        let eri = view.read(EriS);
        out.width = eri.manager.transform(
            &s.dims,
            &s.basis,
            held,
            (part(&out.c, n * FROZEN, n * o), o),
            (part(&out.c, n * OCCUPIED, n * v), v),
            (None, &mut out.slab),
        )?;
        // The slab's leading rows on gpu0, the rest on the host.
        let len = s.dims.n_aux * o * v;
        for rows in PARTS {
            let at = s.dims.n_aux * v * rows;
            let mut h_dev = out.h_dev.take().expect("the part's staging is home");
            h_dev.fill(f64::NAN);
            let h_dev = held.gpu(0).stream().upload(&mut out.dev, h_dev)?.sync()?;
            let mut host = vec![f64::NAN; len - at];
            eri.manager.transform(
                &s.dims,
                &s.basis,
                held,
                (part(&out.c, n * FROZEN, n * o), o),
                (part(&out.c, n * OCCUPIED, n * v), v),
                (Some(part_mut(&mut out.dev, 0, at)), &mut host),
            )?;
            let h_dev = held.gpu(0).stream().download(h_dev, &out.dev)?.sync()?;
            out.parts.push([&h_dev[..at], &host].concat());
            out.h_dev = Some(h_dev);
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

/// The skew water's bases and dimensions.
fn bases() -> (BasisSet, BasisSet, EriDims) {
    let molecule = water();
    let basis = fb_io::basis::resolve_basis("cc-pvdz")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap();
    let aux = fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")
        .unwrap()
        .primitive_normalized()
        .place(&molecule)
        .unwrap();
    let dims = EriDims::count(&basis, Some(&aux));
    (basis, aux, dims)
}

/// The blocks' columns of `dims`, as [`Shared::blocks`] cuts them.
fn blocks(dims: &EriDims) -> (usize, usize) {
    (OCCUPIED - FROZEN, dims.n_ao - OCCUPIED)
}

/// The least `[eri] mem_per_gpu` of the plan: the SCF's, and the
/// transform's batch of one row.
fn least_limit(dims: &EriDims) -> u64 {
    EriManager::least_mem_per_gpu(dims, 1, 2)
        .max(EriManager::transform_least(dims, blocks(dims)).0 as u64)
}

/// Each GPU's resident rows at `limit` over `n_gpus` GPUs, from a dry
/// budget: the plan's manager, no device.
fn resident_at(dims: &EriDims, n_gpus: usize, limit: u64) -> Vec<usize> {
    let devices = vec![0; n_gpus];
    let caps = Caps::read(&devices, &vec![None; n_gpus], None, Backing::Dry).unwrap();
    let ledger = Ledger::new(caps, Backing::Dry, devices, false);
    EriManager::new(
        dims,
        1,
        2,
        Some(limit),
        (0.0, false, false),
        EriManager::transform_least(dims, blocks(dims)),
        &ledger.budget("eri"),
    )
    .resident_rows()
    .to_vec()
}

/// A limit at which gpu0 holds `rows` resident rows or more over `n_gpus`
/// GPUs, and a byte less fewer, by bisection over dry budgets.
fn limit_holding(dims: &EriDims, n_gpus: usize, rows: usize) -> u64 {
    let holds = |limit| resident_at(dims, n_gpus, limit)[0] >= rows;
    let (mut lo, mut hi) = (least_limit(dims), 1u64 << 36);
    assert!(!holds(lo) && holds(hi), "the least holds none, 64 GiB all");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if holds(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// What a plan left.
struct Found {
    slab: Vec<f64>,
    /// The same run's slab summed on the host from its B.
    host: Vec<f64>,
    width: usize,
    /// The slabs of [`PARTS`].
    parts: Vec<Vec<f64>>,
    /// Each GPU's resident rows, and whether B's host copy is whole.
    resident: Vec<usize>,
    on_host: bool,
    n_aux: usize,
}

/// `(C_leftᵀ B_Q C_right)_pq` on the host from B's packed rows `b`, element
/// `(Q, q, p)` at `Q + n_aux (q + n_right p)`: each row spread into its
/// square by the columns' AO pairs, then the double sum, the right index
/// inside.
fn host_transform(
    dims: &EriDims,
    basis: &BasisSet,
    b: &[f64],
    (left, right): (&[f64], &[f64]),
) -> Vec<f64> {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let (o, v) = (left.len() / n, right.len() / n);
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |c, m, nn, _| {
        pair[c] = (m as usize, nn as usize)
    });
    let mut out = vec![0.0; q * o * v];
    let mut square = vec![f64::NAN; n * n];
    for row in 0..q {
        for (&(m, nn), &x) in pair.iter().zip(&b[row * n_col..][..n_col]) {
            square[m + n * nn] = x;
            square[nn + n * m] = x;
        }
        for p in 0..o {
            for r in 0..v {
                let sum: f64 = (0..n)
                    .map(|m| {
                        let inner: f64 = (0..n)
                            .map(|nn| square[m + n * nn] * right[nn + n * r])
                            .sum();
                        left[m + n * p] * inner
                    })
                    .sum();
                out[row + q * (r + v * p)] = sum;
            }
        }
    }
    out
}

/// The plan on a GPU on each device of `devices` at `[eri] mem_per_gpu`,
/// budgeted, its probe declaring its demand where `declares`.
fn plan_on(devices: &[i32], mem_per_gpu: Option<u64>, declares: bool) -> (Plan<Run>, Executor) {
    let (basis, aux, dims) = bases();
    let (n, q) = (dims.n_ao, dims.n_aux);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    // The DCT-IV basis: orthonormal columns, dense.
    let c: Vec<f64> = (0..n * n)
        .map(|i| {
            let (m, k) = (i % n, i / n);
            let angle = std::f64::consts::PI / n as f64 * (m as f64 + 0.5) * (k as f64 + 0.5);
            (2.0 / n as f64).sqrt() * angle.cos()
        })
        .collect();
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis: basis.clone(),
            aux,
            dims,
            metric,
            c,
            mem_per_gpu,
            declares,
        },
        eri: Slot::new(),
        probe: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    (plan, executor)
}

/// The plan on a GPU on each device of `devices` at `[eri] mem_per_gpu`,
/// its probe declaring its demand, run.
fn run_on(devices: &[i32], mem_per_gpu: Option<u64>) -> Found {
    let (plan, executor) = plan_on(devices, mem_per_gpu, true);
    plan.execute(&executor).unwrap();
    let bus = plan.bus();
    let (basis, c, n, q) = (
        &bus.shared.basis,
        &bus.shared.c,
        bus.shared.dims.n_ao,
        bus.shared.dims.n_aux,
    );
    let probe = plan.output(Probe);
    let eri = plan.output(EriS);
    let dims = &bus.shared.dims;
    let on_host = eri.manager.b().is_some();
    let (b, _) = eri.manager.b_whole().expect("B is read back");
    let left = &c[n * FROZEN..n * OCCUPIED];
    let right = &c[n * OCCUPIED..];
    Found {
        slab: probe.slab.clone(),
        host: host_transform(dims, basis, &b, (left, right)),
        width: probe.width,
        parts: probe.parts.clone(),
        resident: eri.manager.resident_rows().to_vec(),
        on_host,
        n_aux: q,
    }
}

/// The slab of `found` against its host transform, at the bar.
fn check(what: &str, found: &Found) {
    assert!(
        found.slab.iter().all(|v| v.is_finite()),
        "{what}: every element of the slab is written"
    );
    let largest = found.host.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let off = (found.slab.iter().zip(&found.host)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    println!(
        "{what}: batches of {} rows, resident {:?} of {}, max |B_Q,pq| = {largest:.3e}, max \
         |against the host| = {off:.2e}, {:.2e} of it",
        found.width,
        found.resident,
        found.n_aux,
        off / largest
    );
    assert!(largest > 1e-2, "{what}: the slab is not empty");
    assert!(off <= BAR * largest, "{what}: {off:e} of {largest:e}");
    // The slab's parts against the all-host call's slab.
    let top = found.slab.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert_eq!(found.parts.len(), PARTS.len(), "{what}: a slab a part");
    for (rows, slab) in PARTS.iter().zip(&found.parts) {
        assert!(
            slab.iter().all(|v| v.is_finite()),
            "{what}, {rows} device rows: every element of both parts is written"
        );
        let off = (slab.iter().zip(&found.slab)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        println!(
            "{what}, {rows} device rows: {:.2e} of the all-host slab",
            off / top
        );
        assert!(
            off <= PARTS_BAR * top,
            "{what}, {rows} device rows: {off:e} of {top:e}"
        );
    }
}

/// At the least `[eri] mem_per_gpu`: batches of a few aux rows.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn batches_of_a_few_aux_rows_give_the_host_transform() {
    let (_, _, dims) = bases();
    let found = run_on(&[0], Some(least_limit(&dims)));
    check("the least limit", &found);
    assert!(
        4 * found.width <= found.n_aux,
        "batches of a few rows: {} of {}",
        found.width,
        found.n_aux
    );
}

/// Every row streamed from the host copy, at a limit a byte under one
/// that holds a resident row.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_row_streamed_gives_the_host_transform() {
    let (_, _, dims) = bases();
    let found = run_on(&[0], Some(limit_holding(&dims, 1, 1) - 1));
    check("every row streamed", &found);
    assert_eq!(found.resident, [0], "no row is resident");
    assert!(
        found.on_host,
        "the host copy is whole: the reference is b()"
    );
}

/// Half the rows resident, the rest streamed.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn half_the_rows_resident_give_the_host_transform() {
    let (_, _, dims) = bases();
    let half = dims.n_aux / 2;
    let found = run_on(&[0], Some(limit_holding(&dims, 1, half)));
    check("half the rows resident", &found);
    assert_eq!(found.resident, [half], "half the rows are resident");
}

/// Every row resident: the key unset, the rows the card's remainder.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_row_resident_gives_the_host_transform() {
    let found = run_on(&[0], None);
    check("every row resident", &found);
    assert_eq!(found.resident, [found.n_aux], "every row is resident");
    assert!(!found.on_host, "the host holds no resident row");
}

/// Two logical GPUs of one card, each with half its share resident: the
/// blocks cross through the host, the fill runs, and each GPU scatters its
/// own rows of the slab.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_the_host_transform() {
    let (_, _, dims) = bases();
    let half = dims.n_aux / 4;
    let found = run_on(&[0, 0], Some(limit_holding(&dims, 2, half)));
    check("two logical GPUs", &found);
    assert_eq!(found.resident, [half, half], "half of each share");
}

/// The model reader with no demand declared: the manager is made at no
/// least of its call, and the transform's debug contract fails the plan on
/// water, where the default buffer holds the batch. The check of
/// `docs/rules/steps.md`'s row of the step contract that a reader declares its
/// demand; with the demand declared, every case above runs.
#[test]
#[ignore = "tier 4: needs a GPU"]
#[cfg(debug_assertions)]
fn a_reader_with_no_demand_declared_trips_the_managers_contract() {
    let (plan, executor) = plan_on(&[0], None, false);
    let error = plan
        .execute(&executor)
        .expect_err("the transform's contract trips");
    assert!(
        error.to_string().contains("its caller declared its demand"),
        "{error}"
    );
}
