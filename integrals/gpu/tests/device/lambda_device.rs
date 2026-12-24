//! `EriManager::lambda`, a three-index density against AO B (tier 4), on
//! the skew water and the skew formaldehyde of `data/jk_derivative.json`
//! (no symmetry to hide a transposed index) in cc-pVDZ / cc-pVDZ-JKFIT,
//! unscreened. Each run is a plan of two steps, as the steps run them: one
//! that builds the manager's B from the host's metric, with the call's
//! least handed to it (`EriManager::lambda_least`, the larger of its two
//! passes'), and a probe that reads the manager and calls it twice, as the
//! DF-MP2 Lagrangian does (`docs/mp2_gradient.md`, "The Lagrangian"):
//!
//! - **Λ°**, the slab as Γ is laid out, `n_aux × n_vir × n_act`, against
//!   the virtual block, `n_ao × n_act` out;
//! - **Λᵛ**, the blocks exchanged: a transposed host copy of the slab,
//!   `n_aux × n_act × n_vir`, against the active block, `n_ao × n_vir` out.
//!
//! and once more, `EriManager::lambda_stack`, as the cubic's E0 does
//! (`docs/cubic.md`, "The manager's calls"): the transposed copy against a
//! stack of two factors, the active block and the next `n_act` columns,
//! B half-transformed by both in one pass, `Λ^x = Σ_Q (B_Q F_x) G_Q`, the
//! first of which is Λᵛ by the other association.
//!
//! The blocks are columns of one orthogonal matrix, the DCT-IV basis of
//! `n_ao` points, cut as a DF-MP2 cuts its orbitals: one frozen column,
//! four active occupied ones, the rest virtual. They are orthonormal and
//! dense, as orbitals are, and need no SCF. The slab is seeded: element i
//! is the fractional part of `i` times an irrational, less a half, dense
//! and with no symmetry.
//!
//! - **Against the host's sum.** Every element of both Λ, and of the
//!   stack's two, against `Σ_Q Σ_n B_Q,mn (Σ_r G_Q,rl F_nr)` summed on the
//!   host from the same run's B (`EriManager::b`, where the host copy is
//!   whole; the manager's test-only read-back of the resident rows
//!   otherwise), within `n_aux n_ao ε` of the largest element's magnitude,
//!   the two gemms' rounding over the aux sum (`docs/mp2_gradient.md`, "The
//!   bars"); the stack's sums, `n_ao` terms then `n_aux n_act`, are within
//!   the same bar.
//! - **At each placement,** one case each, the same bar against the host's
//!   sum and against the widest one-GPU run's Λ (the key unset, every row
//!   resident): batches of a few aux rows (the least `[eri] mem_per_gpu`),
//!   on each molecule, a case each; every row streamed, at a limit a byte
//!   under its first resident row's; half the rows resident; every row
//!   resident, on both molecules; and two logical GPUs of one card, each with half its
//!   share resident, so the factor crosses through the host, the fill runs
//!   and the host adds two GPUs' Λ. Each limit is found from a dry budget,
//!   and each run asserts the placement it got.
//!   The widest run's B is its own build's, so that comparison carries
//!   the two builds' rounding too, inside the same bar.
//!
//! - **The slab's parts.** Λ° with none, two and every free orbital of
//!   the slab on gpu0 and the rest on the host, the host part up whole and
//!   by the blocked host loop (`EriManager::cap_lambda_slab`), one plan on
//!   one GPU at one batch width: each the bits of the all-host call by the
//!   host loop, and within the bar of the host's sum; on two logical GPUs
//!   of one card the host part's two ways within the bar and the same
//!   bits, and a device part refused.
//!
//! Both Λ start as NaN, so an element the call did not write fails the
//! case.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use fb_basis::BasisSet;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::error_handling::{ErrorKind, Result, Status};
use fb_core::types::Double3;
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Lease, Ledger, LockId, ManagerId, PinnedBuf,
};
use fb_core_gpu::device::part;
use fb_core_gpu::flow::{
    Bus, Dag, Executor, Held, Locks, Placement, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{EriDims, EriManager, pair_columns};

/// The frozen columns, and the occupied ones: the active block is columns
/// `FROZEN..OCCUPIED`, the virtual one the rest.
const FROZEN: usize = 1;
const OCCUPIED: usize = 5;

/// The factors of the stack: the active block and the `n_act` columns
/// after it, `FROZEN..FROZEN + STACK n_act`.
const STACK: usize = 2;

/// The molecule `name` of `jk_derivative.json`, `h2o` or `h2co`, both skew.
fn molecule(name: &str) -> Molecule {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jk_derivative.json");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data).expect("the manifest"))
            .expect("the manifest is JSON");
    let case = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == name)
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
    /// The seeded slab as Γ is laid out, `n_aux × n_vir × n_act`, and its
    /// transposed copy, `n_aux × n_act × n_vir`.
    slab: [Vec<f64>; 2],
    /// `[eri] mem_per_gpu`, unset the default.
    mem_per_gpu: Option<u64>,
}

impl Shared {
    /// The active and virtual blocks' columns.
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
    parts: Slot<PartsOutput>,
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
        // Room for either pass's batch of one row.
        let least = least_of(&s.dims);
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
    /// Λ°, `n_ao × n_act`, and Λᵛ, `n_ao × n_vir`, NaN until written.
    lambda: [Vec<f64>; 2],
    /// The stack's Λ, `n_ao × n_vir` a factor, NaN until written.
    stack: Vec<f64>,
    /// The aux batch width each call ran at, the stack's last.
    widths: [usize; 3],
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

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<ProbeOutput> {
        let n = s.dims.n_ao;
        let (o, v) = s.blocks();
        EriManager::lambda_fits(&s.dims, (v, o), s.mem_per_gpu)?;
        EriManager::lambda_fits(&s.dims, (o, v), s.mem_per_gpu)?;
        lock_eri_and_every_gpu(budget);
        Ok(ProbeOutput {
            c: budget.device(0, n * n),
            h_c: Some(budget.pinned(0, n * n)),
            lambda: [vec![f64::NAN; n * o], vec![f64::NAN; n * v]],
            stack: vec![f64::NAN; n * v * STACK],
            widths: [0; 3],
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
        let (active, virt) = (
            part(&out.c, n * FROZEN, n * o),
            part(&out.c, n * OCCUPIED, n * v),
        );
        // Λ°: the virtual index back-transformed, the active one free.
        out.widths[0] = eri.manager.lambda(
            &s.dims,
            &s.basis,
            held,
            ((None, &s.slab[0]), o),
            (virt, v),
            &mut out.lambda[0],
        )?;
        // Λᵛ: the blocks exchanged, over the transposed copy.
        out.widths[1] = eri.manager.lambda(
            &s.dims,
            &s.basis,
            held,
            ((None, &s.slab[1]), v),
            (active, o),
            &mut out.lambda[1],
        )?;
        // The stack: the active block and the columns after it, B
        // half-transformed by both, over the transposed copy.
        out.widths[2] = eri.manager.lambda_stack(
            &s.dims,
            &s.basis,
            held,
            (&s.slab[1], v),
            (part(&out.c, n * FROZEN, n * o * STACK), o, STACK),
            &mut out.stack,
        )?;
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

/// The parts' run on gpu0: the orbitals and the whole slab as Γ is laid
/// out, from which each call's device part is its first free orbitals.
struct PartsOutput {
    c: DeviceBuf<f64>,
    slab: DeviceBuf<f64>,
    h_c: Option<PinnedBuf<f64>>,
    h_slab: Option<PinnedBuf<f64>>,
    /// Λ° a call of [`PARTS`], NaN until written.
    lambda: Vec<Vec<f64>>,
    /// The aux batch width each call ran at, the GPUs whose host part
    /// went up whole, and whether the call was refused `Unsupported`.
    widths: Vec<usize>,
    up: Vec<usize>,
    refused: Vec<bool>,
}

/// The calls of the parts' run, Λ° each: the free orbitals on gpu0, and
/// the test's cap on the host part's slab on the card, `Some(0)` the
/// blocked host loop. The first is the all-host call by the host's loop,
/// the reference.
const PARTS: [(usize, Option<usize>); 5] = [
    (0, Some(0)),
    (0, None),
    (2, None),
    (2, Some(0)),
    (OCCUPIED - FROZEN, None),
];

#[derive(Clone, Copy)]
struct Parts;

impl Step<Run> for Parts {
    const NAME: &'static str = "parts";
    type Output = PartsOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PartsOutput> {
        &bus.parts
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PartsOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (o, v) = s.blocks();
        EriManager::lambda_fits(&s.dims, (v, o), s.mem_per_gpu)?;
        lock_eri_and_every_gpu(budget);
        Ok(PartsOutput {
            c: budget.device(0, n * n),
            slab: budget.device(0, q * v * o),
            h_c: Some(budget.pinned(0, n * n)),
            h_slab: Some(budget.pinned(0, q * v * o)),
            lambda: vec![vec![f64::NAN; n * o]; PARTS.len()],
            widths: vec![0; PARTS.len()],
            up: vec![0; PARTS.len()],
            refused: vec![false; PARTS.len()],
        })
    }

    fn compute(
        out: &mut PartsOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (o, v) = s.blocks();
        let stream = held.gpu(0).stream();
        let mut h_c = out.h_c.take().expect("C's staging is home");
        h_c.copy_from_slice(&s.c);
        out.h_c = Some(stream.upload(&mut out.c, h_c)?.sync()?);
        let mut h_slab = out.h_slab.take().expect("the slab's staging is home");
        h_slab.copy_from_slice(&s.slab[0]);
        out.h_slab = Some(stream.upload(&mut out.slab, h_slab)?.sync()?);
        let eri = view.read(EriS);
        let column = q * v;
        for (k, &(l_dev, cap)) in PARTS.iter().enumerate() {
            EriManager::cap_lambda_slab(cap);
            let device = (l_dev > 0).then(|| part(&out.slab, 0, column * l_dev));
            match eri.manager.lambda(
                &s.dims,
                &s.basis,
                held,
                ((device, &s.slab[0][column * l_dev..]), o),
                (part(&out.c, n * OCCUPIED, n * v), v),
                &mut out.lambda[k],
            ) {
                Ok(width) => out.widths[k] = width,
                Err(e) if e.kind == ErrorKind::Unsupported => out.refused[k] = true,
                Err(e) => return Err(e),
            }
            out.up[k] = EriManager::cap_lambda_slab(None);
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

/// The molecule's bases and dimensions.
fn bases(name: &str) -> (BasisSet, BasisSet, EriDims) {
    let molecule = molecule(name);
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

/// The `(device, pinned)` least of the three passes, each kind's largest.
fn least_of(dims: &EriDims) -> (usize, usize) {
    let (o, v) = blocks(dims);
    [
        EriManager::lambda_least(dims, (v, o)),
        EriManager::lambda_least(dims, (o, v)),
        EriManager::lambda_stack_least(dims, (o, v), STACK),
    ]
    .into_iter()
    .fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1)))
}

/// The least `[eri] mem_per_gpu` of the plan: the SCF's, and either pass's
/// batch of one row.
fn least_limit(dims: &EriDims) -> u64 {
    EriManager::least_mem_per_gpu(dims, 1, 2).max(least_of(dims).0 as u64)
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
        least_of(dims),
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
    /// Λ° and Λᵛ, and the stack's two.
    lambda: [Vec<f64>; 4],
    /// The same run's four Λ summed on the host from its B.
    host: [Vec<f64>; 4],
    widths: [usize; 3],
    /// Each GPU's resident rows, and whether B's host copy is whole.
    resident: Vec<usize>,
    on_host: bool,
    n_aux: usize,
    n_ao: usize,
}

/// `Λ_ml = Σ_Q Σ_n B_Q,mn (Σ_r G_Q,rl F_nr)` on the host from B's packed
/// rows `b`, `n_ao × n_l` column-major: each row spread into its square by
/// the columns' AO pairs, the slab's row back-transformed by `factor`,
/// `n_ao × n_r`, then the square against it. `slab` holds `(Q, r, l)` at
/// `Q + n_aux (r + n_r l)`.
fn host_lambda(
    dims: &EriDims,
    basis: &BasisSet,
    b: &[f64],
    slab: &[f64],
    factor: &[f64],
) -> Vec<f64> {
    let (n, q, n_col) = (dims.n_ao, dims.n_aux, dims.n_col);
    let n_r = factor.len() / n;
    let n_l = slab.len() / (q * n_r);
    let mut pair = vec![(0, 0); n_col];
    pair_columns(dims, basis, |c, m, nn, _| {
        pair[c] = (m as usize, nn as usize)
    });
    let mut out = vec![0.0; n * n_l];
    let mut square = vec![f64::NAN; n * n];
    let mut half = vec![0.0; n];
    for row in 0..q {
        for (&(m, nn), &x) in pair.iter().zip(&b[row * n_col..][..n_col]) {
            square[m + n * nn] = x;
            square[nn + n * m] = x;
        }
        for l in 0..n_l {
            for (nn, h) in half.iter_mut().enumerate() {
                *h = (0..n_r)
                    .map(|r| slab[row + q * (r + n_r * l)] * factor[nn + n * r])
                    .sum();
            }
            for m in 0..n {
                let sum: f64 = (0..n).map(|nn| square[m + n * nn] * half[nn]).sum();
                out[m + n * l] += sum;
            }
        }
    }
    out
}

/// The bus for molecule `name` on a GPU on each device of `devices` at
/// `[eri] mem_per_gpu`.
fn bus_on(name: &str, devices: &[i32], mem_per_gpu: Option<u64>) -> Arc<Run> {
    let (basis, aux, dims) = bases(name);
    let (n, q) = (dims.n_ao, dims.n_aux);
    let (o, v) = blocks(&dims);
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let x = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = x;
            metric[r + q * p] = x;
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
    // The seeded slab, (Q, a, i) at Q + n_aux (a + n_vir i), and its
    // transposed copy, (Q, i, a) at Q + n_aux (i + n_act a).
    let gamma: Vec<f64> = (0..q * v * o)
        .map(|i| (i as f64 * 0.754_877_666_246_692_7).fract() - 0.5)
        .collect();
    let mut transposed = vec![f64::NAN; q * o * v];
    for i in 0..o {
        for a in 0..v {
            transposed[q * (i + o * a)..][..q].copy_from_slice(&gamma[q * (a + v * i)..][..q]);
        }
    }
    let caps = Caps::read(devices, &vec![None; devices.len()], None, Backing::Real).unwrap();
    Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            c,
            slab: [gamma, transposed],
            mem_per_gpu,
        },
        eri: Slot::new(),
        probe: Slot::new(),
        parts: Slot::new(),
    })
}

/// The plan for molecule `name` on a GPU on each device of `devices` at
/// `[eri] mem_per_gpu`.
fn run_on(name: &str, devices: &[i32], mem_per_gpu: Option<u64>) -> Found {
    let bus = bus_on(name, devices, mem_per_gpu);
    let s = &bus.shared;
    let (basis, c) = (s.basis.clone(), s.c.clone());
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    let (o, v) = s.blocks();
    let mut dag = Dag::new();
    dag.add(EriS).add(Probe);
    let plan = dag.build(bus.clone()).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let probe = plan.output(Probe);
    let eri = plan.output(EriS);
    let on_host = eri.manager.b().is_some();
    let (b, _) = eri.manager.b_whole().expect("B is read back");
    let active = &c[n * FROZEN..n * OCCUPIED];
    let virt = &c[n * OCCUPIED..];
    let next = &c[n * OCCUPIED..n * (OCCUPIED + o)];
    let [first, second] = [0, 1].map(|x| probe.stack[n * v * x..][..n * v].to_vec());
    Found {
        lambda: [
            probe.lambda[0].clone(),
            probe.lambda[1].clone(),
            first,
            second,
        ],
        host: [
            host_lambda(&s.dims, &basis, &b, &s.slab[0], virt),
            host_lambda(&s.dims, &basis, &b, &s.slab[1], active),
            host_lambda(&s.dims, &basis, &b, &s.slab[1], active),
            host_lambda(&s.dims, &basis, &b, &s.slab[1], next),
        ],
        widths: probe.widths,
        resident: eri.manager.resident_rows().to_vec(),
        on_host,
        n_aux: q,
        n_ao: n,
    }
}

/// The widest one-GPU run of molecule `name`: the key unset, every row
/// resident. Run once a molecule.
fn widest(name: &str) -> &'static Found {
    static RUNS: [OnceLock<Found>; 2] = [OnceLock::new(), OnceLock::new()];
    let at = ["h2o", "h2co"]
        .iter()
        .position(|n| *n == name)
        .expect("a molecule of the file");
    RUNS[at].get_or_init(|| run_on(name, &[0], None))
}

/// Both Λ of `found`, and the stack's two, against its host sums and
/// against the widest one-GPU run's of molecule `name`, at the bar:
/// `n_aux n_ao ε` of each Λ's largest element.
fn check(what: &str, name: &str, found: &Found) {
    let bar = (found.n_aux * found.n_ao) as f64 * f64::EPSILON;
    let wide = widest(name);
    let off = |x: &[f64], y: &[f64]| {
        x.iter()
            .zip(y)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    };
    for (k, which) in ["Λ°", "Λᵛ", "the stack's Λᵛ", "the stack's second Λ"]
        .iter()
        .enumerate()
    {
        let (lambda, host) = (&found.lambda[k], &found.host[k]);
        assert!(
            lambda.iter().all(|x| x.is_finite()),
            "{what}, {name}, {which}: every element is written"
        );
        let largest = host.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let (of_host, of_wide) = (off(lambda, host), off(lambda, &wide.lambda[k]));
        println!(
            "{what}, {name}, {which}: batches of {} rows, resident {:?} of {}, max |Λ| = \
             {largest:.3e}, against the host {:.2e} of it, against the widest run {:.2e} of it, \
             bar {bar:.2e}",
            found.widths[k.min(2)],
            found.resident,
            found.n_aux,
            of_host / largest,
            of_wide / largest,
        );
        assert!(largest > 1e-2, "{what}, {name}, {which}: Λ is not empty");
        assert!(
            of_host <= bar * largest,
            "{what}, {name}, {which}: {of_host:e} of {largest:e} against the host"
        );
        assert!(
            of_wide <= bar * largest,
            "{what}, {name}, {which}: {of_wide:e} of {largest:e} against the widest run"
        );
    }
}

/// At the least `[eri] mem_per_gpu`, batches of a few aux rows of the
/// molecule `name`.
fn batches_of_a_few_aux_rows(name: &str) {
    let (_, _, dims) = bases(name);
    let found = run_on(name, &[0], Some(least_limit(&dims)));
    check("the least limit", name, &found);
    for width in found.widths {
        assert!(
            4 * width <= found.n_aux,
            "{name}: batches of a few rows: {width} of {}",
            found.n_aux
        );
    }
}

/// At the least `[eri] mem_per_gpu`: batches of a few aux rows of the
/// water.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn batches_of_a_few_aux_rows_give_the_host_sum() {
    batches_of_a_few_aux_rows("h2o");
}

/// And of the formaldehyde.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehydes_batches_of_a_few_aux_rows_give_the_host_sum() {
    batches_of_a_few_aux_rows("h2co");
}

/// Every row streamed from the host copy, at a limit a byte under one
/// that holds a resident row.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_row_streamed_gives_the_host_sum() {
    let (_, _, dims) = bases("h2o");
    let found = run_on("h2o", &[0], Some(limit_holding(&dims, 1, 1) - 1));
    check("every row streamed", "h2o", &found);
    assert_eq!(found.resident, [0], "no row is resident");
    assert!(
        found.on_host,
        "the host copy is whole: the reference is b()"
    );
}

/// Half the rows resident, the rest streamed.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn half_the_rows_resident_give_the_host_sum() {
    let (_, _, dims) = bases("h2o");
    let half = dims.n_aux / 2;
    let found = run_on("h2o", &[0], Some(limit_holding(&dims, 1, half)));
    check("half the rows resident", "h2o", &found);
    assert_eq!(found.resident, [half], "half the rows are resident");
}

/// Every row resident, the widest one-GPU run itself, on both molecules:
/// the key unset, the rows the card's remainder.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_row_resident_gives_the_host_sum() {
    for name in ["h2o", "h2co"] {
        let found = widest(name);
        check("every row resident", name, found);
        assert_eq!(found.resident, [found.n_aux], "every row is resident");
        assert!(!found.on_host, "the host holds no resident row");
    }
}

/// Two logical GPUs of one card, each with half its share resident: the
/// factor crosses through the host, the fill runs, and the host adds the
/// two GPUs' Λ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_gpus_of_one_card_give_the_host_sum() {
    let (_, _, dims) = bases("h2o");
    let half = dims.n_aux / 4;
    let found = run_on("h2o", &[0, 0], Some(limit_holding(&dims, 2, half)));
    check("two logical GPUs", "h2o", &found);
    assert_eq!(found.resident, [half, half], "half of each share");
}

/// What the parts' run left: Λ° a call of [`PARTS`] and its width and
/// slabs up.
struct PartsFound {
    lambda: Vec<Vec<f64>>,
    widths: Vec<usize>,
    up: Vec<usize>,
    n_aux: usize,
}

/// The parts' run on the water on a GPU on each device of `devices` at
/// `[eri] mem_per_gpu`: every call within the bar of the host's sum,
/// `n_aux n_ao ε` of its largest element, at one width.
fn parts_on(devices: &[i32], mem_per_gpu: u64) -> PartsFound {
    let bus = bus_on("h2o", devices, Some(mem_per_gpu));
    let mut dag = Dag::new();
    dag.add(EriS).add(Parts);
    let plan = dag.build(bus.clone()).unwrap();
    let executor = Executor::new(2);
    plan.budget(&executor).unwrap();
    plan.execute(&executor).unwrap();
    let parts = plan.output(Parts);
    let s = &bus.shared;
    let (n, q) = (s.dims.n_ao, s.dims.n_aux);
    let (b, _) = plan.output(EriS).manager.b_whole().expect("B is read back");
    let host = host_lambda(&s.dims, &s.basis, &b, &s.slab[0], &s.c[n * OCCUPIED..]);
    let largest = host.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let bar = (q * n) as f64 * f64::EPSILON;
    let several = devices.len() > 1;
    for (k, lambda) in parts.lambda.iter().enumerate() {
        assert_eq!(
            parts.refused[k],
            several && PARTS[k].0 > 0,
            "{:?} on {devices:?}: a device part is refused on several GPUs alone",
            PARTS[k]
        );
        if parts.refused[k] {
            continue;
        }
        let off = lambda
            .iter()
            .zip(&host)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        println!(
            "the slab's parts on {devices:?}, {:?}: batches of {} rows of {q}, host parts up \
             whole {}, against the host {:.2e} of max |Λ| = {largest:.3e}, bar {bar:.2e}",
            PARTS[k],
            parts.widths[k],
            parts.up[k],
            off / largest
        );
        assert!(
            lambda.iter().all(|x| x.is_finite()),
            "{:?}: every element is written",
            PARTS[k]
        );
        assert!(
            largest > 1e-2 && off <= bar * largest,
            "{:?}: {off:e} of {largest:e}",
            PARTS[k]
        );
    }
    assert!(
        (parts.widths.iter().zip(&parts.refused)).all(|(w, no)| *no || *w == parts.widths[0]),
        "one width: {:?}",
        parts.widths
    );
    PartsFound {
        lambda: parts.lambda.clone(),
        widths: parts.widths.clone(),
        up: parts.up.clone(),
        n_aux: q,
    }
}

/// The elements of `x` off `y`'s bits.
fn off_bits(x: &[f64], y: &[f64]) -> usize {
    x.iter()
        .zip(y)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// The slab in two parts, on one GPU at batches of several aux rows, every
/// row streamed: Λ° with none, two and every free orbital on gpu0, the
/// host part up whole and by the blocked host loop, each the bits of the
/// all-host call by the host loop, a copy and a permute's `1·x + 0`
/// changing no double of a batch's rows, and within the bar of the host's
/// sum; each call took the way asked of it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_slabs_parts_give_the_all_host_calls_bits() {
    let (_, _, dims) = bases("h2o");
    let found = parts_on(&[0], limit_holding(&dims, 1, 1) - 1);
    assert!(
        2 * found.widths[0] <= found.n_aux,
        "several batches: {:?} of {}",
        found.widths,
        found.n_aux
    );
    assert_eq!(found.up, [0, 1, 1, 0, 0], "each call's way up");
    for (k, lambda) in found.lambda.iter().enumerate() {
        let differ = off_bits(lambda, &found.lambda[0]);
        assert_eq!(
            differ, 0,
            "{:?}: elements off the all-host call's bits",
            PARTS[k]
        );
    }
}

/// And on two logical GPUs of one card, each with half its share
/// resident: the all-host call by either way up within the bar of the
/// host's sum and the same bits, and a device part refused `Unsupported`,
/// since gpu0 reaches none of B's rows resident on the other GPU.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_slabs_parts_on_two_gpus_of_one_card_give_the_host_sum() {
    let (_, _, dims) = bases("h2o");
    let found = parts_on(&[0, 0], limit_holding(&dims, 2, dims.n_aux / 4));
    assert_eq!(found.up, [0, 2, 0, 0, 0], "each call's way up on each GPU");
    let differ = off_bits(&found.lambda[0], &found.lambda[1]);
    assert_eq!(differ, 0, "{:?} against {:?}", PARTS[0], PARTS[1]);
}
