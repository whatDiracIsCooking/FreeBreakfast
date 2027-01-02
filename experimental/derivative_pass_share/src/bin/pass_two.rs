//! The derivative pass's second pass from the device store (#5748),
//! beside today's `EriManager::three_center_run` over the same fitted
//! stores from the host, in one process on GPU 0.
//!
//! The molecule's manager is built as `fit` builds it (cc-pVDZ /
//! cc-pVDZ-JKFIT, `[eri]`'s defaults, its ERI buffer at least the L-RSB
//! gradient pass's calls' least). The inputs are seeded uniform in
//! [-1, 1): three adjoints' fitted widened stores, `n_aux × n_mo²` each,
//! the factor C (`n_ao × n_mo`, left and right, scale −1, as `mcscf`'s
//! `with_adjoints` hands them), and each adjoint's four Coulomb pairs, a
//! fitted d (`n_aux`) against a density D (`n_ao²`).
//!
//! - **Before**: `EriManager::three_center_run` over the host copies of
//!   the stores, one run of the three densities. Its rows are its own
//!   scopes, `pass two` and under it `rows`, `gamma`, `launches` and
//!   `cells`.
//! - **After**, `device pass two`, over the same stores held whole on the
//!   card, at the same aux batches (the manager's `gradient_width` after
//!   its run, whole aux shells as its `aux_batches` cuts them):
//!   - `rows`: each store's rows of the batch into the batch's block by
//!     one geam with lda = n_aux, an exact copy, no host round trip;
//!   - `gamma`: Γᴷ and Γᴶ by today's gemms, density by density;
//!   - `launches`: `fb_integrals_sys::three_center_gradient_class` over
//!     every class and aux momentum of the batch, the three densities in
//!     one launch, its cells (`cells`, the host's write) cut as `split.rs`
//!     cuts them.
//!
//! The run syncs every stage (`sync_stages`), so each row is the device's
//! time. Then the check: ‖Δg‖_∞ ≤ 1e-10 ‖g‖_∞ for each density.
//!
//! ```text
//! bash -c '. devtools/lib.sh && with_gpu_card cuda \
//!     experimental/derivative_pass_share/target/release/pass_two <xyz> [charge]'
//! ```

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "a harness allocates its host arrays on the plain heap and waits on the stream"
)]

use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use fb_basis::BasisSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, LockId, ManagerId, PinnedBuf,
    PinnedTenant,
};
use fb_core_gpu::device::{DeviceSlice, GpuResources, Pending, part, part_mut, wwr_blas_operation};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, ScopeTime, Slot, Step, StepStreams,
    View, WriteScratch,
};
use fb_core_gpu::scope;
use fb_derivative_pass_share::{Aux, Bra, CELL_FIELDS, aux_records, bra_records, cells, seed};
use fb_integrals::df_eri::{
    Bases, Columns, CoulombPair, EriDims, EriManager, PassSize, Past, ResidentScratch, RunDensity,
    Store,
};
use fb_integrals_sys::three_center_gradient_class;

/// The adjoints whose stores share a pass: two states' gradients and
/// their coupling.
const STORES: usize = 3;
/// Each adjoint's Coulomb pairs (`mcscf/gpu/src/gradient.rs`'s
/// `LAGRANGIAN_PAIRS`).
const PAIRS: usize = 4;
/// The exchange term's scale, `with_adjoints`' `Store::new(.., -1.0)`.
const SCALE: f64 = -1.0;
/// `[eri] ring`'s default.
const RING: usize = 2;
/// `[eri] schwarz_threshold`'s default.
const SCHWARZ: f64 = 1e-12;
/// L-RSB's occupied orbitals, 87 core and 12 active, for the pass's least.
const N_OCC: usize = 99;
/// The doubles of the pinned staging the seeds go up through: 512 MiB.
const STAGE: usize = 1 << 26;
/// The seeds: the stores', C's, the densities', the fitted vectors'.
const SEEDS: [u64; 4] = [0x5748_0000, 0x5748_1000, 0x5748_2000, 0x5748_3000];
/// The host threads the seeds are drawn on.
const THREADS: usize = 7;
/// The most rows of a batch the device pass's blocks are sized for; a
/// wider batch is refused.
const ROWS_CAP: usize = 256;
/// The issue's bar: ‖Δg‖_∞ ≤ 1e-10 ‖g‖_∞, from the kernels' order of
/// adds onto each atom's three components.
const BAR: f64 = 1e-10;

const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// What both steps read.
struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    /// The metric, `n_aux²` column-major.
    metric: Vec<f64>,
    locks: Locks,
    /// The bra and aux records on GPU 0, formed before the plan.
    records: OnceLock<(Bra, Aux)>,
}

struct Run {
    ledger: Ledger,
    shared: Shared,
    eri: Slot<Eri>,
    pass: Slot<PassOut>,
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
        &self.shared.locks
    }
    fn sync_stages(&self) -> bool {
        true
    }
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// The ledger hands out empty buffers past its cap: every buffer's length
/// is checked.
fn device<T: fb_core_gpu::budget::Plain>(
    what: &str,
    budget: &Budget<'_>,
    len: usize,
) -> Result<DeviceBuf<T>> {
    let buf = budget.device(0, len);
    if buf.len() < len {
        return Err(Error::allocation(format!("{what}: {len} past the cap")));
    }
    Ok(buf)
}

fn pinned<T: fb_core_gpu::budget::Plain>(
    what: &str,
    budget: &Budget<'_>,
    len: usize,
) -> Result<PinnedBuf<T>> {
    let buf = budget.pinned(0, len);
    if buf.len() < len {
        return Err(Error::allocation(format!("{what}: {len} past the cap")));
    }
    Ok(buf)
}

/// The manager and the metric it is built from (`fit`'s step).
struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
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
        let demand = budget.demand();
        let manager = EriManager::new(
            &s.dims,
            1,
            RING,
            None,
            (SCHWARZ, false, false),
            (demand.device, demand.pinned),
            budget,
        );
        lock_eri_and_every_gpu(budget);
        let metric = (0..budget.gpus())
            .map(|_| device("the metric", budget, q * q))
            .collect::<Result<_>>()?;
        Ok(Eri {
            manager,
            metric,
            staging: Some(pinned("the metric's staging", budget, q * q)?),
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
            Bases::new(&s.basis, &s.aux),
            &out.metric,
            held,
            streams,
            scratch,
        )
    }
    fn load(
        _: &mut Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &Eri,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The pass step's device arrays, its staging and what it found.
struct PassOut {
    /// The three fitted stores, whole.
    stores: DeviceBuf<f64>,
    /// C, the left and right factor.
    c: DeviceBuf<f64>,
    /// Each adjoint's four densities D, then their fitted vectors d.
    dens: DeviceBuf<f64>,
    fitted: DeviceBuf<f64>,
    /// A batch's rows of every store, its Γ of every density, and Y.
    ab: DeviceBuf<f64>,
    squares: DeviceBuf<f64>,
    xy: DeviceBuf<f64>,
    /// The three densities' terms, `n_atom × 3` each.
    acc: DeviceBuf<f64>,
    cells_dev: DeviceBuf<i32>,
    h_cells: PinnedBuf<i32>,
    stage: Option<PinnedBuf<f64>>,
    h_acc: Option<PinnedBuf<f64>>,
    lines: Vec<String>,
    pass: bool,
}

#[derive(Clone, Copy)]
struct PassS;

/// The `(device, pinned)` least of the L-RSB gradient pass's manager
/// calls (`fit`'s): `fb_mcscf::gradient::adjoint_least` at
/// `(n_occ, n_ao)`, spelled from the manager's public leasts.
fn pass_least(s: &Shared) -> (usize, usize) {
    let d = &s.dims;
    let fit = 2 * d.n_aux * size_of::<f64>();
    let calls = [
        EriManager::transform_least(d, (d.n_ao, N_OCC)),
        EriManager::coulomb_vector_least(d),
        (fit, fit),
        EriManager::three_center_least(d, &s.aux, Columns::new(d.n_ao, d.n_ao), PAIRS, 1),
        EriManager::jk_least(d, (Some(N_OCC), 1), PassSize::new(2, RING)),
    ];
    calls
        .into_iter()
        .fold((0, 0), |l, c| (l.0.max(c.0), l.1.max(c.1)))
}

/// The most sub-cells of one launch at batches of at most [`ROWS_CAP`]
/// rows: a class's kept pairs against at most that many aux shells, and
/// the split's `4 T` (`split.rs`).
fn cells_cap(bra: &Bra) -> usize {
    let most = bra.kept.iter().map(Vec::len).max().unwrap_or(0);
    most * ROWS_CAP + 4 * fb_integrals_sys::FB_THREE_CENTER_GRADIENT_CELL_TARGET as usize
}

impl Step<Run> for PassS {
    const NAME: &'static str = "pass_two";
    type Output = PassOut;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PassOut> {
        &bus.pass
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (device, pinned) = pass_least(s);
        on.bytes(EriS, device, pinned);
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PassOut> {
        let (q, n) = (s.dims.n_aux, s.dims.n_ao);
        let (n2, len) = (n * n, q * n * n);
        let n_atom = s.basis.natoms() as usize;
        let Past {
            device: device_bytes,
            pinned: pinned_bytes,
        } = EriManager::three_center_scratch(&s.dims, n_atom, STORES * PAIRS, Past::NONE);
        budget.scratch(0, Kind::Device, device_bytes);
        budget.scratch(0, Kind::Pinned, pinned_bytes);
        lock_eri_and_every_gpu(budget);
        let (bra, _) = s
            .records
            .get()
            .expect("the records are formed before the plan");
        let cap = CELL_FIELDS * cells_cap(bra);
        Ok(PassOut {
            stores: device("the stores", budget, STORES * len)?,
            c: device("C", budget, n2)?,
            dens: device("the densities", budget, STORES * PAIRS * n2)?,
            fitted: device("the fitted vectors", budget, STORES * PAIRS * q)?,
            ab: device("a batch's rows", budget, ROWS_CAP * STORES * n2)?,
            squares: device("a batch's Γ", budget, ROWS_CAP * STORES * n2)?,
            xy: device("Y", budget, ROWS_CAP * n2)?,
            acc: device("the terms", budget, STORES * 3 * n_atom)?,
            cells_dev: device("the cells", budget, cap)?,
            h_cells: pinned("the cells' staging", budget, cap)?,
            stage: Some(pinned("the staging", budget, STAGE)?),
            h_acc: Some(pinned("the terms' host end", budget, STORES * 3 * n_atom)?),
            lines: Vec::new(),
            pass: false,
        })
    }

    #[allow(clippy::too_many_lines, reason = "the harness, step for step")]
    fn compute(
        out: &mut PassOut,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        scratch: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let (q, n) = (s.dims.n_aux, s.dims.n_ao);
        let (n2, len) = (n * n, q * n * n);
        let n_atom = s.basis.natoms() as usize;
        let g_len = 3 * n_atom;
        let mut lines = Vec::new();

        // The seeds, on the host and up whole.
        let t = Instant::now();
        let mut h_stores = vec![0.0; STORES * len];
        let mut h_c = vec![0.0; n2];
        let mut h_dens = vec![0.0; STORES * PAIRS * n2];
        let mut h_fitted = vec![0.0; STORES * PAIRS * q];
        seed(SEEDS[0], &mut h_stores, THREADS);
        seed(SEEDS[1], &mut h_c, THREADS);
        seed(SEEDS[2], &mut h_dens, THREADS);
        seed(SEEDS[3], &mut h_fitted, THREADS);
        lines.push(format!(
            "seeded on the host in {:.3} s",
            t.elapsed().as_secs_f64()
        ));
        let t = Instant::now();
        let mut stage = out.stage.take().expect("the staging is home");
        stage = up(held, stage, &h_stores, &mut out.stores)?;
        stage = up(held, stage, &h_c, &mut out.c)?;
        stage = up(held, stage, &h_dens, &mut out.dens)?;
        stage = up(held, stage, &h_fitted, &mut out.fitted)?;
        out.stage = Some(stage);
        lines.push(format!(
            "seeds up ({:.2} GB) in {:.3} s; not a row",
            (STORES * len * 8) as f64 / 1e9,
            t.elapsed().as_secs_f64()
        ));

        // Before: today's pass two over the host copies.
        let eri = view.read(EriS);
        let mut g_prod = vec![0.0; STORES * g_len];
        {
            let pairs: Vec<Vec<CoulombPair<'_>>> = (0..STORES)
                .map(|z| {
                    (0..PAIRS)
                        .map(|j| {
                            let at = z * PAIRS + j;
                            (&h_fitted[at * q..][..q], part(&out.dens, at * n2, n2))
                        })
                        .collect()
                })
                .collect();
            let run: Vec<_> = (0..STORES)
                .map(|z| {
                    let c = part(&out.c, 0, n2);
                    RunDensity {
                        store: Store::new((None, &h_stores[z * len..][..len]), c, c, SCALE),
                        coulomb: &pairs[z][..],
                    }
                })
                .collect();
            eri.manager.three_center_run(
                &s.dims,
                Bases::new(&s.basis, &s.aux),
                held,
                &mut ResidentScratch::new(scratch, Past::NONE),
                &run,
                &mut g_prod,
            )?;
        }
        drop(h_stores);
        let width = eri.manager.gradient_width();
        let batches = aux_batches(&s.aux, width);
        let rows_most = (batches.iter())
            .map(|b| aux_funcs(&s.aux, b).len())
            .max()
            .unwrap_or(0);
        lines.push(format!(
            "pass two's width {width} rows: {} batches, the widest {rows_most} rows",
            batches.len()
        ));
        if rows_most > ROWS_CAP {
            return Err(Error::config(format!(
                "a batch of {rows_most} rows is past the device pass's {ROWS_CAP}"
            )));
        }

        // After: from the device store.
        let (bra, ax) = s
            .records
            .get()
            .expect("the records are formed before the plan");
        let gpu = held.gpu(0);
        let g = device_pass(gpu, s, (bra, ax), &batches, out)?;

        // The check, density by density.
        let mut pass = true;
        for z in 0..STORES {
            let (got, want) = (&g[z * g_len..][..g_len], &g_prod[z * g_len..][..g_len]);
            let top = want.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let off = (got.iter().zip(want)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            let ok = off <= BAR * top;
            pass &= ok;
            lines.push(format!(
                "density {z}: ‖Δg‖_∞ = {off:.3e} against the bar {:.3e} (‖g‖_∞ = {top:.4e}, \
                 ‖Δg‖_∞ / ‖g‖_∞ = {:.3e}): {}",
                BAR * top,
                off / top,
                if ok { "ok" } else { "FAIL" }
            ));
        }
        out.lines = lines;
        out.pass = pass;
        Ok(())
    }
    fn load(
        _: &mut PassOut,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &PassOut,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

/// Pass two from the device store over `batches`: per batch each store's
/// rows by a geam, Γ by today's gemms, then every class's launch of the
/// three densities. Returns the terms, `n_atom × 3` a density.
#[allow(clippy::too_many_lines, reason = "the pass, step for step")]
fn device_pass(
    gpu: &GpuResources,
    s: &Shared,
    (bra, ax): (&Bra, &Aux),
    batches: &[Range<usize>],
    out: &mut PassOut,
) -> Result<Vec<f64>> {
    let (d, aux) = (&s.dims, &s.aux);
    let (q, n) = (d.n_aux, d.n_ao);
    let n2 = n * n;
    let n_atom = s.basis.natoms() as usize;
    let g_len = 3 * n_atom;
    let (qi, ni, n2i) = (q as i32, n as i32, n2 as i32);
    let kept: Vec<usize> = bra.kept.iter().map(Vec::len).collect();
    let stream = gpu.stream();
    let whole = scope!("device pass two");
    stream.zero(&mut out.acc)?;
    for b in batches {
        let rows_of = aux_funcs(aux, b);
        let (p0, rows) = (rows_of.start, rows_of.len());
        let r = rows as i32;

        // The rows: each store's rows p0.. of every (i, p) column into the
        // batch's block, `rows` a column, an exact copy.
        let stage = scope!(trace, "rows");
        for z in 0..STORES {
            let src = part(&out.stores, z * q * n2 + p0, q * (n2 - 1) + rows);
            gpu.geam(
                OP_N,
                OP_N,
                r,
                n2i,
                1.0,
                &src,
                qi,
                0.0,
                &src,
                qi,
                &mut part_mut(&mut out.ab, z * rows * n2, rows * n2),
                r,
            )?;
        }
        stage.end([stream])?;

        // Γ, density by density, as today's pass forms it: Γᴷ = 2 s Y C
        // with Y = S Cᵀ, then each pair's Γᴶ += d ⊗ vec D.
        let stage = scope!(trace, "gamma");
        let c = part(&out.c, 0, n2);
        for z in 0..STORES {
            let mut gamma = part_mut(&mut out.squares, z * rows * n2, rows * n2);
            let rl = r * ni;
            gpu.gemm(
                OP_N,
                OP_T,
                rl,
                ni,
                ni,
                1.0,
                &part(&out.ab, z * rows * n2, rows * n2),
                rl,
                &c,
                ni,
                0.0,
                &mut part_mut(&mut out.xy, 0, rows * n2),
                rl,
            )?;
            gpu.gemm_strided_batched(
                OP_N,
                OP_T,
                r,
                ni,
                ni,
                2.0 * SCALE,
                &part(&out.xy, 0, rows * n2),
                r,
                i64::from(rl),
                &c,
                ni,
                0,
                0.0,
                &mut gamma,
                r,
                i64::from(r) * i64::from(ni),
                ni,
            )?;
            for j in 0..PAIRS {
                let at = z * PAIRS + j;
                gpu.gemm(
                    OP_N,
                    OP_N,
                    r,
                    n2i,
                    1,
                    1.0,
                    &part(&out.fitted, at * q + p0, rows),
                    r,
                    &part(&out.dens, at * n2, n2),
                    1,
                    1.0,
                    &mut gamma,
                    r,
                )?;
            }
        }
        stage.end([stream])?;

        // The launches: each class's kept pairs against the batch's aux
        // shells of each momentum, the three densities at once.
        let stage = scope!(trace, "launches");
        let gamma = part(&out.squares, 0, STORES * rows * n2);
        let mut flight: Option<Pending<'_, PinnedTenant<i32>>> = None;
        for (c, lp) in launches(aux, &kept, b) {
            let class = &d.classes[c];
            let of_l: Vec<usize> = (b.clone())
                .filter(|&sh| aux.shells()[sh].angular_momentum() == lp)
                .collect();
            let cells_scope = scope!(trace, "cells");
            let (n_cell, cl) = cells(&bra.kept[c], ax, &of_l, p0 as i32);
            // The staging is written once its last upload has run.
            if let Some(up) = flight.take() {
                drop(up.sync()?);
            }
            let mut h = out.h_cells.tenant(&Layout::new().span::<i32>(cl.len()));
            h.copy_from_slice(&cl);
            drop(cells_scope);
            flight = Some(three_center_gradient_class(
                stream,
                (class.la, class.lb, lp),
                class.n_rec,
                &bra.rec_f[c],
                d.n_aux_prim,
                &ax.dev,
                n_cell,
                h,
                &mut out.cells_dev,
                (n, rows, n_atom, STORES),
                &gamma,
                &mut out.acc,
            )?);
        }
        if let Some(up) = flight.take() {
            drop(up.sync()?);
        }
        stage.end([stream])?;
    }
    let h = stream
        .download(out.h_acc.take().expect("home"), &out.acc)?
        .sync()?;
    let g = h[..STORES * g_len].to_vec();
    out.h_acc = Some(h);
    whole.end([stream])?;
    Ok(g)
}

/// The aux functions of the aux shells `shells` (`gradient.rs`'
/// `aux_funcs`).
fn aux_funcs(aux: &BasisSet, shells: &Range<usize>) -> Range<usize> {
    let off = |s: usize| {
        if s == aux.nshells() as usize {
            aux.nao_sphe() as usize
        } else {
            aux.ao_offset_sphe(s as u32) as usize
        }
    };
    off(shells.start)..off(shells.end)
}

/// The aux shells in runs of at most `width` functions, a shell wider
/// than `width` on its own (`gradient.rs`' `aux_batches`).
fn aux_batches(aux: &BasisSet, width: usize) -> Vec<Range<usize>> {
    let n_shell = aux.nshells() as usize;
    let off = |s: usize| aux_funcs(aux, &(s..n_shell)).start;
    let mut out = Vec::new();
    let mut first = 0;
    while first < n_shell {
        let mut last = first + 1;
        while last < n_shell && off(last + 1) - off(first) <= width {
            last += 1;
        }
        out.push(first..last);
        first = last;
    }
    out
}

/// A batch's launches, `(class, lp)`: each class with kept pairs against
/// each momentum of the batch's shells (`gradient.rs`' `launches`).
fn launches(aux: &BasisSet, kept: &[usize], shells: &Range<usize>) -> Vec<(usize, i32)> {
    let mut of_l = [0usize; 16];
    for s in shells.clone() {
        of_l[aux.shells()[s].angular_momentum().unsigned_abs() as usize] += 1;
    }
    let mut out = Vec::new();
    for (c, &pairs) in kept.iter().enumerate() {
        for (lp, &k) in of_l.iter().enumerate() {
            if k > 0 && pairs > 0 {
                out.push((c, lp as i32));
            }
        }
    }
    out
}

/// `host` up into `dev` through the pinned `stage`, a chunk at a time.
fn up(
    held: &mut Held<'_>,
    mut stage: PinnedBuf<f64>,
    host: &[f64],
    dev: &mut DeviceBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    let s = held.gpu(0).stream();
    for off in (0..host.len()).step_by(STAGE) {
        let count = STAGE.min(host.len() - off);
        stage[..count].copy_from_slice(&host[off..][..count]);
        stage = s.upload(&mut part_mut(dev, off, count), stage)?.sync()?;
    }
    Ok(stage)
}

/// The rows of a step's scopes, each indented under its parent.
fn rows(scopes: &[ScopeTime]) {
    for row in scopes {
        let mut depth = 0;
        let mut at = row.parent;
        while let Some(p) = at {
            depth += 1;
            at = scopes[p].parent;
        }
        println!(
            "{:indent$}{:<16} {:>6} calls {:>9.3} s",
            "",
            row.name,
            row.count,
            row.total.as_secs_f64(),
            indent = 2 * depth
        );
    }
}

fn main() -> Result<()> {
    fb_integrals_sys::check_library().map_err(Error::config)?;
    fb_core_gpu::check_library().map_err(Error::config)?;
    let mut args = std::env::args().skip(1);
    let xyz = PathBuf::from(
        args.next()
            .ok_or_else(|| Error::config("usage: pass_two <xyz> [charge]"))?,
    );
    let charge: i32 = (args.next().map_or(Ok(1), |c| c.parse()))
        .map_err(|e| Error::config(format!("the charge: {e}")))?;
    let mol = fb_io::xyz::read_xyz(&xyz, charge, 1)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&mol);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
    let (n, q) = (dims.n_ao, dims.n_aux);
    println!(
        "molecule {}: {} atoms, {n} AOs, {q} aux functions; {STORES} stores n_aux × n_ao² \
         ({:.2} GB), {PAIRS} Coulomb pairs a store",
        xyz.display(),
        basis.natoms(),
        (STORES * q * n * n * 8) as f64 / 1e9
    );
    let packed = fb_integrals_host::df_metric::metric(&aux);
    let mut metric = vec![0.0; q * q];
    for p in 0..q {
        for r in 0..=p {
            let v = packed[p * (p + 1) / 2 + r];
            metric[p + q * r] = v;
            metric[r + q * p] = v;
        }
    }
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            locks: Locks::new(&devices),
            records: OnceLock::new(),
        },
        eri: Slot::new(),
        pass: Slot::new(),
    });
    // The records on GPU 0, `share`'s, before the plan takes the GPU; their
    // budget lives as long as the run.
    let b = bus.ledger.budget("records");
    {
        let s = &bus.shared;
        let gpu = GpuResources::new(0, 0);
        let gpu = gpu.lock().expect("GPU 0");
        let bra = bra_records(&gpu, &b, &s.basis, &s.dims)?;
        let ax = aux_records(&gpu, &b, &s.aux, &s.dims)?;
        println!(
            "kept pairs {} over {} classes; a launch's cells at most {}",
            bra.kept.iter().map(Vec::len).sum::<usize>(),
            bra.kept.len(),
            cells_cap(&bra)
        );
        if s.records.set((bra, ax)).is_err() {
            unreachable!("the records are set once");
        }
    }
    let mut dag = Dag::new();
    dag.add(EriS).add(PassS);
    let plan: Plan<Run> = dag.build(Arc::clone(&bus))?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    let times = plan.execute(&executor)?;
    for t in &times {
        println!("step '{}': {:.3} s", t.name, t.run.as_secs_f64());
        if t.name == PassS::NAME {
            rows(&t.scopes);
        }
    }
    let out = plan.output(PassS);
    for line in &out.lines {
        println!("{line}");
    }
    println!("check: {}", if out.pass { "pass" } else { "FAIL" });
    if out.pass {
        Ok(())
    } else {
        Err(Error::numerical("a compare is past its bar"))
    }
}
