//! The coupled orbital–CI PCG (#4799): one column's multipliers by one
//! `fb_recipes::pcg` over the unreduced system in (x, δ_1 … δ_R), its
//! product `RelaxedHessian::apply_coupled` (a J/K pass and two sigmas a
//! root, no inner solve), beside today's PCG on H̃ with a CI solve inside
//! every product.
//!
//! - **The rows** are the energy's: the orbital rows as they are, root r's
//!   CI rows at `2 w_r`, so the operator `A = D A_s` is symmetric (`A_s`
//!   the solve's coordinates, `D = diag(1, 2 w_r)`) and `A λ = −b` takes
//!   a [`Column`] as it is. Every δ_r is projected off every root before
//!   and after each product: the PCG then runs on the roots' complement
//!   with the projected preconditioner `P M P`, which its directions see
//!   (`r` stays in the complement; `M r` does not, and its part along the
//!   roots only rides in x, projected off at the end).
//! - **The preconditioner** is block diagonal: `1 / diag(H)` over the
//!   pairs (a pair under 1e-8 left unscaled), the production solve's, and
//!   `1 / (2 w_r max(|diag(H₀) − E_r|, 1e-3))` over root r's CI rows, the
//!   response's own.
//! - **The rotation rows**: at equal weights there are none, and the
//!   solve refuses weights with a rotating pair.
//! - **The stop**: the PCG's true residual, in the energy's rows, at or
//!   under the column's tolerance times `min(1, min_r 2 w_r)`, so the
//!   unreduced residual in the solve's coordinates, whose CI rows are the
//!   energy's over `2 w_r`, is at or under the tolerance. No inner
//!   tolerance: the product solves nothing.
//! - **A block of columns** (#4801): one `apply_coupled` at k an
//!   iteration over the columns still above their stops, each column its
//!   own recurrence (no shared Krylov space, no deflation), a converged
//!   one leaving the products. `fb_recipes::pcg` stops every column at
//!   one tolerance, so each column's −b is scaled by the tightest stop
//!   over its own: the system is linear and the PCG starts from zero, so
//!   the scaled column's iterates are its own scaled, and its λ and
//!   residual are scaled back.
//! - **The probe** is the baseline's (`zvector::Tenants::probe`), taken
//!   once a point before the coupled solves.
//!
//! The bus is a copy of the harness's (`src/lib.rs`), which keeps its own
//! private, with the probe, the coupled solve's tenants and its own
//! logger, which also takes `fb_recipes::pcg`'s Ritz values at debug.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a harness's own plans and host arrays; it reads its results back"
)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_basis::BasisSet;
use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, DeviceScratch, Kind, Layout, Lease, Ledger, LockId,
    ManagerId, PinnedBuf, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, GpuResources, Part, PartMut, part, part_mut, wwr_blas_operation,
};
use fb_core_gpu::flow::{
    Bus, Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{Hessian, host_len, store_len};
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response, ResponseCounts};
use fb_mcscf::zvector::{
    self, BlockSpans, BlockTenants, Lambda, response_tolerance_for, rotating_pairs,
};
use fb_recipes::pcg::{Pcg, Solver};

use crate::{Column, Point, Residual, Solved, TOLERANCE, unreduced};

/// The ring of the manager's passes.
const RING: usize = 2;
/// The seeds of the random rows: column 1's CI rows, column 3's orbital
/// and CI rows (the harness's, so the columns are its).
const SEEDS: [u64; 3] = [4797, 4798, 4799];
/// The columns one coupled solve takes at most, the layout's k: a
/// point's three.
pub const BLOCK: usize = 3;
/// The coupled PCG's sweeps at most: its product is about a J/K pass, and
/// it takes more of them than the PCG on H̃.
const MAX_SWEEPS: usize = 1000;
/// The coupled PCG's step name, which its Ritz values' debug line opens
/// with.
const STEP: &str = "the coupled PCG";
/// H's diagonal under which a pair is left unscaled, the production
/// solve's.
const DIAGONAL_FLOOR: f64 = 1e-8;
/// The response's floor on `|diag(H₀) − E_r|`.
const DENOMINATOR_FLOOR: f64 = 1e-3;
/// BLAS's untransposed and transposed operands.
const OP_N: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_N;
const OP_T: wwr_blas_operation = wwr_blas_operation::WWR_BLAS_OP_T;

/// What one coupled solve of a block of columns cost, and each column's λ.
#[derive(Clone, Debug, Default)]
pub struct Coupled {
    /// λ_o over the pairs and λ_c a root's full layout a root, off every
    /// root, a column.
    pub lambda: Vec<(Vec<f64>, Vec<f64>)>,
    /// The PCG's true residual a column, in the energy's rows, and the
    /// tightest column's stop, the PCG's.
    pub residuals: Vec<f64>,
    pub stop: f64,
    /// Each column's stop.
    pub stops: Vec<f64>,
    /// The PCG's sweeps, and the columns of the coupled product applied,
    /// its closing product's among them, in all and a column.
    pub sweeps: usize,
    pub products: usize,
    pub column_products: Vec<usize>,
    /// The sigmas: two a root a column of the product (H₀ − E_r on δ_r and
    /// H′(x) on c_r), counted by the product's structure.
    pub sigmas: usize,
    /// The J/K passes, host waits and seconds of the solve.
    pub passes: usize,
    pub waits: u64,
    pub seconds: f64,
    /// `fb_recipes::pcg`'s Ritz values of `M A`, its debug line a column.
    pub ritz: Vec<String>,
}

/// The probe column's cost, taken once a point.
#[derive(Clone, Debug, Default)]
pub struct Probe {
    pub rho: f64,
    pub products: usize,
    pub counts: ResponseCounts,
    pub passes: usize,
    pub waits: u64,
    pub seconds: f64,
}

/// A point's results: the baseline's three solves and the coupled
/// ones, each column's unreduced residual by the harness for both.
pub struct Results {
    pub n_pairs: usize,
    pub dim: usize,
    /// H̃'s build: the J/K passes and seconds from the manager's B to H̃.
    pub build: (usize, f64),
    pub columns: Vec<Column>,
    pub baseline: Vec<Solved>,
    pub probe: Probe,
    pub coupled: Vec<Coupled>,
    /// The harness's unreduced residual a column: the baseline's λ, then
    /// the coupled solve's.
    pub residuals: (Vec<Residual>, Vec<Residual>),
}

// The logger: the probe column's lines, and the coupled PCG's Ritz values.

static PROBE_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
static RITZ_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// On during a coupled solve alone: `fb_recipes::pcg` computes its Ritz
/// values only when its debug level is enabled, and every inner CI solve
/// of the baseline would.
static RITZ: AtomicBool = AtomicBool::new(false);

/// Warnings and up to stderr, `fb_mcscf::zvector`'s probe lines into
/// [`PROBE_LINES`], and the coupled PCG's Ritz lines into [`RITZ_LINES`].
struct Capture;

impl log::Log for Capture {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::Level::Warn
            || m.target() == "fb_mcscf::zvector"
            || (m.target() == "fb_recipes::pcg" && RITZ.load(Ordering::Relaxed))
    }
    fn log(&self, record: &log::Record<'_>) {
        let line = || record.args().to_string();
        if record.target() == "fb_mcscf::zvector" {
            let line = line();
            if line.starts_with("H̃'s probe column") {
                PROBE_LINES.lock().unwrap().push(line);
            }
        } else if record.target() == "fb_recipes::pcg" && record.level() == log::Level::Debug {
            let line = line();
            if let Some(rest) = line.strip_prefix(STEP) {
                RITZ_LINES
                    .lock()
                    .unwrap()
                    .push(rest.trim_start_matches(": ").to_owned());
            }
        } else if record.level() <= log::Level::Warn {
            eprintln!("{}: {}", record.level(), record.args());
        }
    }
    fn flush(&self) {}
}

/// Install this module's logger, once, first thing, in place of the
/// harness's.
///
/// # Panics
/// If another logger is installed.
pub fn install_logger() {
    log::set_boxed_logger(Box::new(Capture)).expect("one logger");
    log::set_max_level(log::LevelFilter::Debug);
}

/// The products of the last probe column said since the last call.
fn probe_products() -> Result<usize> {
    let lines = std::mem::take(&mut *PROBE_LINES.lock().unwrap());
    let line = lines
        .last()
        .ok_or_else(|| Error::numerical("no probe column's line"))?;
    let after = line
        .split("after ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|n| n.parse().ok());
    after.ok_or_else(|| Error::numerical(format!("no products in '{line}'")))
}

/// splitmix64's numbers in [−1, 1) into `into`, from `seed`.
fn random(seed: u64, into: &mut [f64]) {
    let mut state = seed;
    for v in into.iter_mut() {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        *v = 2.0 * ((z >> 11) as f64 / (1_u64 << 53) as f64) - 1.0;
    }
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Seeded CI rows a root, each root's block symmetrized under the swap
/// of its α and β strings when `swap` holds their count (N_α = N_β: the
/// response is over that symmetric space, as `2 w_r Q H^x c_r` of
/// singlet roots is), then projected off every root, the whole scaled to
/// `size`.
fn ci_rows(seed: u64, roots: &[f64], (dim, swap): (usize, Option<usize>), size: f64) -> Vec<f64> {
    let r = roots.len() / dim;
    let mut rows = vec![0.0; r * dim];
    random(seed, &mut rows);
    for block in rows.chunks_mut(dim) {
        if let Some(ns) = swap {
            for ia in 0..ns {
                for ib in 0..ia {
                    let mean = 0.5 * (block[ia * ns + ib] + block[ib * ns + ia]);
                    block[ia * ns + ib] = mean;
                    block[ib * ns + ia] = mean;
                }
            }
        }
        for c in roots.chunks(dim) {
            let along: f64 = block.iter().zip(c).map(|(x, y)| x * y).sum();
            for (x, y) in block.iter_mut().zip(c) {
                *x -= along * y;
            }
        }
    }
    let scale = size / norm(&rows);
    rows.iter_mut().for_each(|v| *v *= scale);
    rows
}
// The bus.

/// What both steps read.
pub struct Shared {
    basis: BasisSet,
    aux: BasisSet,
    dims: EriDims,
    metric: Vec<f64>,
    h: Vec<f64>,
    e_nuc: f64,
    point: Point,
    /// The coupled solves' block sizes, a pass over the three columns
    /// each.
    blocks: Vec<usize>,
    alpha: StringSet,
    beta: StringSet,
}

/// The harness's bus: the manager, and the point's results.
pub struct Run {
    ledger: Ledger,
    locks: Locks,
    shared: Shared,
    eri: Slot<Eri>,
    point: Slot<PointOutput>,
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
pub struct Eri {
    manager: EriManager,
    metric: Vec<DeviceBuf<f64>>,
    staging: Option<PinnedBuf<f64>>,
}

fn lock_eri_and_every_gpu(budget: &Budget<'_>) {
    budget.locks(
        std::iter::once(LockId::Manager(ManagerId::Eri)).chain((0..budget.gpus()).map(LockId::Gpu)),
    );
}

/// The Ledger hands out empty buffers past its cap: every buffer's length
/// is checked.
fn checked<B: DeviceSlice<f64>>(what: &str, buf: B, len: usize) -> Result<B> {
    if buf.len() < len {
        return Err(Error::allocation(format!(
            "{what}: {} doubles of {len}: past the ledger's cap",
            buf.len()
        )));
    }
    Ok(buf)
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
            (0.0, false, false),
            (demand.device, demand.pinned),
            budget,
        );
        lock_eri_and_every_gpu(budget);
        let metric = (0..budget.gpus())
            .map(|g| checked("the metric", budget.device(g, q * q), q * q))
            .collect::<Result<_>>()?;
        let staging = budget.pinned(0, q * q);
        if staging.len() < q * q {
            return Err(Error::allocation("the metric's staging: past the cap"));
        }
        Ok(Eri {
            manager,
            metric,
            staging: Some(staging),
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
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// The point step's device tables on gpu0, laid out in its scratch:
/// the two sets' copies, H₀'s and the response's sigma tables, and
/// `EriManager::active_space`'s scratch (`fb-mcscf`'s tests' `Tables`).
struct Tables {
    sets: (Span<u64>, Span<u64>),
    sigmas: (SigmaSpans, SigmaSpans),
    work: ActiveSpaceScratch<Span<f64>>,
}

struct Carved<'a> {
    sets: (DeviceStringSet<'a>, DeviceStringSet<'a>),
    sigma: Sigma<'a>,
    response: Sigma<'a>,
    work: ActiveSpaceScratch<DeviceScratch<'a, f64>>,
}

impl Tables {
    fn new(device: &mut Layout, s: &Shared) -> Result<Tables> {
        let (m, _, a) = s.point.space;
        Ok(Tables {
            sets: (
                device.span(DeviceStringSet::staging_len(&s.alpha)),
                device.span(DeviceStringSet::staging_len(&s.beta)),
            ),
            sigmas: (
                SigmaSpans::new(device, &s.alpha, &s.beta)?,
                SigmaSpans::new(device, &s.alpha, &s.beta)?,
            ),
            work: EriManager::active_space_scratch(device, &s.dims, (m, a)),
        })
    }

    fn carve<'a>(self, lease: &'a Lease<'_>, s: &Shared) -> Carved<'a> {
        Carved {
            sets: (
                DeviceStringSet::new(lease.device(0, self.sets.0), &s.alpha),
                DeviceStringSet::new(lease.device(0, self.sets.1), &s.beta),
            ),
            sigma: self.sigmas.0.carve(lease, 0),
            response: self.sigmas.1.carve(lease, 0),
            work: self.work.carve(lease),
        }
    }
}

/// The point step's layouts and buffers, and its results.
pub struct PointOutput {
    c: DeviceBuf<f64>,
    h: DeviceBuf<f64>,
    gamma: DeviceBuf<f64>,
    gamma2: DeviceBuf<f64>,
    h_eff: DeviceBuf<f64>,
    eri: DeviceBuf<f64>,
    ppaa: DeviceBuf<f64>,
    papa: DeviceBuf<f64>,
    matrices: [DeviceBuf<f64>; 4],
    /// g_1 and g^(01), side by side.
    gradients: DeviceBuf<f64>,
    /// λ_o, λ_c and the coupled product's rows, for the check and the
    /// coupled solve's product, `BLOCK` columns.
    check: [DeviceBuf<f64>; 4],
    /// The coupled solve's −b and x (`BLOCK` columns of pairs and CI
    /// rows), its preconditioner and the projection's overlaps.
    system: [DeviceBuf<f64>; 4],
    fock_scratch: DeviceBuf<f64>,
    store: DeviceBuf<f64>,
    roots: DeviceBuf<f64>,
    rdm_scratch: DeviceBuf<f64>,
    layouts: Option<(Tables, Response, BlockSpans, zvector::Spans, Pcg)>,
    staging: Option<PinnedBuf<f64>>,
    strings_staging: Option<PinnedBuf<u64>>,
    slab: Vec<f64>,
    /// H̃'s build's J/K passes and seconds.
    pub build: (usize, f64),
    pub columns: Vec<Column>,
    pub solved: Vec<Solved>,
    pub probe: Probe,
    pub coupled: Vec<Coupled>,
    pub residuals: (Vec<Residual>, Vec<Residual>),
}

#[derive(Clone, Copy)]
struct PointS;

fn upload(
    held: &mut Held<'_>,
    host: &[f64],
    device: &mut DeviceBuf<f64>,
    mut staging: PinnedBuf<f64>,
) -> Result<PinnedBuf<f64>> {
    staging[..host.len()].copy_from_slice(host);
    held.gpu(0)
        .stream()
        .upload(&mut part_mut(device, 0, host.len()), staging)?
        .sync()
}

fn download(
    held: &mut Held<'_>,
    device: &impl DeviceSlice<f64>,
    len: usize,
    staging: PinnedBuf<f64>,
) -> Result<(Vec<f64>, PinnedBuf<f64>)> {
    let staging = held
        .gpu(0)
        .stream()
        .download(staging, &part(device, 0, len))?
        .sync()?;
    Ok((staging[..len].to_vec(), staging))
}

impl Step<Run> for PointS {
    const NAME: &'static str = "point";
    type Output = PointOutput;
    type Reads = (EriS,);
    type Request = ();

    fn slot(bus: &Run) -> &Slot<PointOutput> {
        &bus.point
    }

    fn placement(_: &Shared) -> Placement {
        Placement::AllGpus
    }

    fn demands(s: &Shared, _: usize, on: &mut Demands<'_, Run, Self>) {
        let (m, nc, a) = s.point.space;
        let integrals = EriManager::active_space_least(&s.dims, (m, a), RING);
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), (2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let (n, q) = (s.dims.n_ao, s.dims.n_aux);
        let (m, nc, a) = s.point.space;
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = s.point.weights.len();
        let (mut device, mut pinned) = (Layout::new(), Layout::new());
        let tables = Tables::new(&mut device, s)?;
        let response = Response::new(
            &mut device,
            &mut pinned,
            &tables.sigmas.0,
            (&s.alpha, &s.beta),
            (m, nc, a),
            (roots, BLOCK),
        )
        .deflating(&mut device, &mut pinned);
        let block = BlockSpans::new(&mut device, &mut pinned, (count, roots, dim), 1);
        let probe = zvector::Spans::new(&mut device, &mut pinned, count, roots);
        let order = count + dim * roots;
        let pcg = Pcg::new(&mut device, &mut pinned, order, BLOCK);
        budget.scratch(0, Kind::Device, device.bytes());
        budget.scratch(0, Kind::Pinned, pinned.bytes());
        let strings =
            DeviceStringSet::staging_len(&s.alpha).max(DeviceStringSet::staging_len(&s.beta));
        lock_eri_and_every_gpu(budget);
        let dev = |what: &str, len: usize| checked(what, budget.device(0, len), len);
        let staging_len = [
            n * m,
            n * n,
            host_len(m, nc, a),
            tables.sigmas.0.staging_len(),
            dim * roots,
            2 * count,
            a.pow(4),
            order * BLOCK,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let staging = budget.pinned(0, staging_len);
        let strings_staging = budget.pinned(0, strings);
        if staging.len() < staging_len || strings_staging.len() < strings {
            return Err(Error::allocation("the point's staging: past the cap"));
        }
        let rows = dim * roots;
        Ok(PointOutput {
            c: dev("C", n * m)?,
            h: dev("h", n * n)?,
            gamma: dev("γ", a * a)?,
            gamma2: dev("Γ", a.pow(4))?,
            h_eff: dev("h_eff", a * a)?,
            eri: dev("(tu|vw)", a.pow(4))?,
            ppaa: dev("ppaa", m * m * a * a)?,
            papa: dev("papa", m * m * a * a)?,
            matrices: [
                dev("F^I", m * m)?,
                dev("F^A", m * m)?,
                dev("F", m * m)?,
                dev("g", count)?,
            ],
            gradients: dev("g_1, g^(01)", 2 * count)?,
            check: [
                dev("λ_o", count * BLOCK)?,
                dev("λ_c", rows * BLOCK)?,
                dev("y_o", count * BLOCK)?,
                dev("y_c", rows * BLOCK)?,
            ],
            system: [
                dev("−b", order * BLOCK)?,
                dev("x", order * BLOCK)?,
                dev("M", order)?,
                dev("Cᵀ δ", roots * roots * BLOCK)?,
            ],
            fock_scratch: dev("the Fock's scratch", fock::scratch_len(n, m, a))?,
            store: dev("H's store", store_len(n, m, nc, a))?,
            roots: dev("the roots", rows)?,
            rdm_scratch: dev("the RDMs' scratch", rdm::scratch_len(a, dim))?,
            layouts: Some((tables, response, block, probe, pcg)),
            staging: Some(staging),
            strings_staging: Some(strings_staging),
            slab: vec![f64::NAN; q * a * m],
            build: (0, 0.0),
            columns: Vec::new(),
            solved: Vec::new(),
            probe: Probe::default(),
            coupled: Vec::new(),
            residuals: (Vec::new(), Vec::new()),
        })
    }

    #[allow(clippy::too_many_lines, reason = "the point, step by step")]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        let s = view.shared();
        let p = &s.point;
        let (tables, response, block, probe, pcg) = out.layouts.take().expect("laid out once");
        if rotating_pairs(&p.weights).any(|r| r) {
            return Err(Error::config(format!(
                "{}: the coupled solve takes no rotation rows, and weights {:?} rotate",
                p.name, p.weights
            )));
        }
        let mut t = tables.carve(lease, s);
        let (n, (m, nc, a)) = (s.dims.n_ao, p.space);
        let count = Pairs::new(m, nc, a)?.count();
        let dim = s.alpha.count() * s.beta.count();
        let roots = p.weights.len();
        let rows = dim * roots;
        let manager = &view.read(EriS).manager;
        let (passes0, start) = (manager.passes(), Instant::now());
        let mut strings = out.strings_staging.take().expect("the staging is home");
        for (device, set) in [(&mut t.sets.0, &s.alpha), (&mut t.sets.1, &s.beta)] {
            strings = device.upload(held.gpu(0).stream(), set, strings)?.sync()?;
        }
        out.strings_staging = Some(strings);
        let mut staging = out.staging.take().expect("the staging is home");
        staging = upload(held, &s.h, &mut out.h, staging)?;
        staging = upload(held, &p.c, &mut out.c, staging)?;
        staging = upload(held, &p.ci, &mut out.roots, staging)?;

        // H₀ at the point's orbitals.
        let mut into = ActiveSpaceInto {
            h_eff: part_mut(&mut out.h_eff, 0, a * a),
            eri: part_mut(&mut out.eri, 0, a.pow(4)),
            ppaa: part_mut(&mut out.ppaa, 0, m * m * a * a),
            papa: part_mut(&mut out.papa, 0, m * m * a * a),
        };
        let e_core = manager.active_space(
            &s.dims,
            &s.basis,
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            s.e_nuc,
            (&mut t.work, &mut out.slab),
            &mut into,
        )?;
        let (h_eff, back) = download(held, &into.h_eff, a * a, staging)?;
        let (eri, back) = download(held, &into.eri, a.pow(4), back)?;
        staging = t
            .sigma
            .set_integrals(held.gpu(0).stream(), e_core, &h_eff, &eri, back)?
            .sync()?;

        // g_1 at root 1's RDMs, g^(01) at the pair's symmetrized transition
        // RDMs, then the Fock at the weighted RDMs, H's.
        let mut one_hot = vec![0.0; roots];
        one_hot[1] = 1.0;
        let len = out.rdm_scratch.len();
        for what in 0..3 {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let scratch = &mut part_mut(&mut out.rdm_scratch, 0, len);
            let vectors = part(&out.roots, 0, rows);
            match what {
                0 => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &one_hot,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
                1 => rdm::trans_rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &part(&out.roots, 0, dim),
                    &part(&out.roots, dim, dim),
                    gamma,
                    gamma2,
                    scratch,
                ),
                _ => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    &p.weights,
                    &vectors,
                    gamma,
                    gamma2,
                    scratch,
                ),
            }?;
            let [inactive, active, generalized, gradient] = &mut out.matrices;
            let mut matrices = Matrices {
                inactive: part_mut(inactive, 0, m * m),
                active: part_mut(active, 0, m * m),
                generalized: part_mut(generalized, 0, m * m),
                gradient: part_mut(gradient, 0, count),
            };
            (_, staging) = fock::build(
                manager,
                (&s.dims, &s.basis),
                held,
                (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
                (nc, a),
                (e_core, &into),
                (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
                (&mut out.fock_scratch, staging),
                &mut matrices,
            )?;
            let gpu = held.gpu(0);
            match what {
                0 => gpu.stream().copy_device(
                    &mut part_mut(&mut out.gradients, 0, count),
                    &matrices.gradient,
                )?,
                1 => nac::transition_gradient(
                    gpu,
                    (m, nc),
                    &part(&matrices.inactive, 0, m * m),
                    &part(&matrices.gradient, 0, count),
                    &mut part_mut(&mut out.gradients, count, count),
                )?,
                _ => (),
            }
        }
        let (gradients, back) = download(held, &out.gradients, 2 * count, staging)?;
        staging = back;

        // The three columns, in the energy's rows.
        let (g1, g01) = gradients.split_at(count);
        let size = norm(g1);
        let mut random_orbital = vec![0.0; count];
        random(SEEDS[1], &mut random_orbital);
        let scale = size / norm(&random_orbital);
        random_orbital.iter_mut().for_each(|v| *v *= scale);
        let gap = p.energies[1] - p.energies[0];
        let swap = (p.electrons.0 == p.electrons.1).then(|| s.alpha.count());
        out.columns = vec![
            Column {
                name: "g_1 + random CI rows",
                orbital: g1.to_vec(),
                ci: ci_rows(SEEDS[0], &p.ci, (dim, swap), size),
                tolerance: TOLERANCE,
            },
            Column {
                name: "coupling g^(01)",
                orbital: g01.to_vec(),
                ci: vec![0.0; rows],
                tolerance: nac::tolerance(TOLERANCE, gap),
            },
            Column {
                name: "random, both kinds",
                orbital: random_orbital,
                ci: ci_rows(SEEDS[2], &p.ci, (dim, swap), size),
                tolerance: TOLERANCE,
            },
        ];
        let tightest = out.columns.iter().map(|c| c.tolerance).fold(1.0, f64::min);

        // H, H̃ and H's diagonal.
        let [inactive, active, generalized, gradient] = &mut out.matrices;
        let matrices = Matrices {
            inactive: part_mut(inactive, 0, m * m),
            active: part_mut(active, 0, m * m),
            generalized: part_mut(generalized, 0, m * m),
            gradient: part_mut(gradient, 0, count),
        };
        let (hessian, host) = Hessian::new(
            manager,
            (&s.dims, &s.basis),
            held,
            (part(&out.h, 0, n * n), part(&out.c, 0, n * m), m),
            (nc, a),
            &into,
            (part(&out.gamma, 0, a * a), part(&out.gamma2, 0, a.pow(4))),
            &matrices,
            (&mut out.store, staging),
        )?;
        let diagonal = host[..count].to_vec();
        staging = host;

        // The coupled solve's preconditioner: 1 / diag(H) over the pairs,
        // 1 / (2 w_r max(|diag(H₀) − E_r|, 1e-3)) over root r's CI rows.
        let [_, _, _, h0] = &mut out.check;
        t.sigma
            .diagonal(held.gpu(0), &t.sets.0, &t.sets.1, &mut part_mut(h0, 0, dim))?;
        let (h0, back) = download(held, &out.check[3], dim, staging)?;
        let mut inverse: Vec<f64> = (diagonal.iter())
            .map(|d| if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 })
            .collect();
        for (e, w) in p.energies.iter().zip(&p.weights) {
            inverse.extend(
                (h0.iter()).map(|d| 1.0 / (2.0 * w * (d - e).abs().max(DENOMINATOR_FLOOR))),
            );
        }
        staging = upload(held, &inverse, &mut out.system[2], back)?;
        let mut responding = response.carve(lease);
        let mut relaxed = RelaxedHessian::new(
            hessian,
            held,
            (&t.sigma, &mut t.response),
            (&t.sets.0, &t.sets.1),
            (&p.energies, &p.weights, part(&out.roots, 0, rows)),
            (
                part(&matrices.inactive, 0, m * m),
                part(&into.ppaa, 0, m * m * a * a),
                part(&into.papa, 0, m * m * a * a),
            ),
            &mut responding,
        )?
        .response_tolerance(response_tolerance_for(tightest));
        out.build = (manager.passes() - passes0, start.elapsed().as_secs_f64());

        let mut block = block.carve(lease);
        for column in &out.columns {
            let solved = baseline(&mut block, held, &mut relaxed, manager, column, &diagonal)?;
            out.solved.push(solved);
        }

        // The probe once, then the coupled solves: a pass over the three
        // columns a block size, in blocks of it.
        let mut probe = probe.carve(lease);
        let before = (relaxed.counts(), manager.passes());
        let waits = fb_core_gpu::device::sync_meter().0;
        PROBE_LINES.lock().unwrap().clear();
        let clock = Instant::now();
        let rho = probe.probe(held, &mut relaxed, &diagonal, TOLERANCE)?;
        out.probe = Probe {
            rho,
            products: probe_products()?,
            counts: difference(relaxed.counts(), before.0),
            passes: manager.passes() - before.1,
            waits: fb_core_gpu::device::sync_meter().0 - waits,
            seconds: clock.elapsed().as_secs_f64(),
        };
        let mut solver = pcg.carve(lease);
        let [x_o, x_c, y_o, y_c] = &mut out.check;
        let [b, x, inverse, overlap] = &mut out.system;
        for columns in (s.blocks.iter()).flat_map(|&k| out.columns.chunks(k)) {
            let coupled;
            (coupled, staging) = solve(
                &mut solver,
                held,
                (&mut relaxed, manager),
                (&out.roots, &p.ci, &p.weights, &*inverse),
                columns,
                [
                    &mut *b,
                    &mut *x,
                    &mut *x_o,
                    &mut *x_c,
                    &mut *y_o,
                    &mut *y_c,
                    &mut *overlap,
                ],
                staging,
            )?;
            out.coupled.push(coupled);
        }

        let lambdas = (out.solved.iter())
            .map(|s| (s.orbital.as_slice(), s.ci.as_slice()))
            .chain(
                (out.coupled.iter())
                    .flat_map(|c| c.lambda.iter().map(|(o, c)| (o.as_slice(), c.as_slice()))),
            );
        for (at, lambda) in lambdas.enumerate() {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (&out.columns[at % out.columns.len()], &p.weights),
                lambda,
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            if at < out.columns.len() {
                out.residuals.0.push(residual);
            } else {
                out.residuals.1.push(residual);
            }
        }
        out.staging = Some(staging);
        Ok(())
    }
    fn load(
        _: &mut PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        unreachable!("the bus never loads {}", Self::NAME)
    }
    fn write(
        _: &PointOutput,
        _: &View<'_, Run, Self>,
        _: &mut Held<'_>,
        _: &StepStreams,
        _: &Lease<'_>,
    ) -> Status {
        Ok(())
    }
}

/// What the CI response cost between two reads of its counts
/// (`most_sweeps` the later one's).
fn difference(now: ResponseCounts, was: ResponseCounts) -> ResponseCounts {
    ResponseCounts {
        columns: now.columns - was.columns,
        solves: now.solves - was.solves,
        sweeps: now.sweeps - was.sweeps,
        most_sweeps: now.most_sweeps,
        solve_sigmas: now.solve_sigmas - was.solve_sigmas,
        derivative_sigmas: now.derivative_sigmas - was.derivative_sigmas,
    }
}

/// `x ← x − C (Cᵀ x)`: each of `x`'s `vectors` CI vectors of the full
/// layout's `l` off every root of C (`l × r`), the overlaps through
/// `overlap`.
fn project(
    gpu: &GpuResources,
    c: &DeviceBuf<f64>,
    (l, r, vectors): (usize, usize, usize),
    x: &mut PartMut<'_, f64>,
    overlap: &mut DeviceBuf<f64>,
) -> Status {
    let (li, ri, vi) = (l as i32, r as i32, vectors as i32);
    let c = part(c, 0, l * r);
    let mut o = part_mut(overlap, 0, r * vectors);
    gpu.gemm(
        OP_T, OP_N, ri, vi, li, 1.0, &c, li, &*x, li, 0.0, &mut o, ri,
    )?;
    gpu.gemm(OP_N, OP_N, li, vi, ri, -1.0, &c, li, &o, ri, 1.0, x, li)
}

/// The coupled solve of a block of at most [`BLOCK`] columns (the
/// module's doc): `A λ = −b` over (x, δ) in the energy's rows by one
/// `fb_recipes::pcg` from zero, each column's −b scaled by the tightest
/// stop over its own, its product `apply_coupled` with every δ_r
/// projected off every root before and after it and root r's CI rows
/// scaled by `2 w_r`, preconditioned by `inverse` (`count + R L`), to the
/// module's stop. C is `roots`, on the device and on the host, at
/// `weights`, which rotate no pair. The tenants are −b and x (`order`
/// a column), x_o, x_c, y_o and y_c (a column's pairs and CI rows) and
/// the overlaps (`R²` a column). It returns each column's λ, off every
/// root, and the block's cost, and the staging back.
///
/// # Errors
/// The PCG's (`MaxIterationsExceeded` past 1000 sweeps, `Divergence` on
/// a direction the coupled operator is not positive along), a product's,
/// an upload's or a download's.
#[allow(clippy::too_many_lines, reason = "the block, its operator and its λ")]
pub fn solve(
    solver: &mut Solver<'_>,
    held: &mut Held<'_>,
    (relaxed, manager): (&mut RelaxedHessian<'_, '_>, &EriManager),
    (roots, host_roots, weights, inverse): (&DeviceBuf<f64>, &[f64], &[f64], &DeviceBuf<f64>),
    columns: &[Column],
    [b, x, x_o, x_c, y_o, y_c, overlap]: [&mut DeviceBuf<f64>; 7],
    mut staging: PinnedBuf<f64>,
) -> Result<(Coupled, PinnedBuf<f64>)> {
    let k = columns.len();
    if k == 0 || k > BLOCK {
        return Err(Error::config(format!(
            "the coupled solve takes 1 to {BLOCK} columns, not {k}"
        )));
    }
    let (count, rows) = (columns[0].orbital.len(), columns[0].ci.len());
    let r = weights.len();
    let (l, order) = (rows / r, count + rows);
    let rows_scale = weights.iter().fold(1.0_f64, |s, w| s.min(2.0 * w));
    let stops: Vec<f64> = columns.iter().map(|c| c.tolerance * rows_scale).collect();
    let stop = stops.iter().copied().fold(f64::INFINITY, f64::min);
    // Column j's −b at stop / stop_j: the PCG's one tolerance is then
    // column j's stop in its own scale (1 at k = 1).
    let scales: Vec<f64> = stops.iter().map(|s| stop / s).collect();
    let minus: Vec<f64> = (columns.iter().zip(&scales))
        .flat_map(|(c, f)| c.orbital.iter().chain(&c.ci).map(move |v| -v * f))
        .collect();
    staging = upload(held, &minus, b, staging)?;

    let mut products = 0;
    let mut column_products = vec![0; k];
    let before = manager.passes();
    let waits = fb_core_gpu::device::sync_meter().0;
    RITZ_LINES.lock().unwrap().clear();
    let start = Instant::now();
    let mut op = |held: &mut Held<'_>,
                  active: &[usize],
                  input: &Part<'_, f64>,
                  output: &mut PartMut<'_, f64>,
                  _fp32: bool|
     -> Status {
        let k = active.len();
        products += k;
        active.iter().for_each(|&j| column_products[j] += 1);
        let (ni, ci, ri, ki) = (order as i32, count as i32, rows as i32, k as i32);
        let gpu = held.gpu(0);
        // The block's x_o and δ out of the gathered columns, δ off the roots.
        let x_ci = part(input, count, k * order - count);
        let mut xo = part_mut(x_o, 0, count * k);
        gpu.geam(
            OP_N, OP_N, ci, ki, 1.0, input, ni, 0.0, input, ni, &mut xo, ci,
        )?;
        let mut xc = part_mut(x_c, 0, rows * k);
        gpu.geam(
            OP_N, OP_N, ri, ki, 1.0, &x_ci, ni, 0.0, &x_ci, ni, &mut xc, ri,
        )?;
        project(gpu, roots, (l, r, r * k), &mut xc, overlap)?;
        relaxed.apply_coupled(
            held,
            k,
            (&part(x_o, 0, count * k), &part(x_c, 0, rows * k), &[]),
            (
                &mut part_mut(y_o, 0, count * k),
                &mut part_mut(y_c, 0, rows * k),
                &mut [],
            ),
        )?;
        // The rows back, δ's off the roots and root r's at 2 w_r.
        let gpu = held.gpu(0);
        let mut yc = part_mut(y_c, 0, rows * k);
        project(gpu, roots, (l, r, r * k), &mut yc, overlap)?;
        let yo = part(y_o, 0, count * k);
        gpu.geam(OP_N, OP_N, ci, ki, 1.0, &yo, ci, 0.0, &yo, ci, output, ni)?;
        for (root, w) in weights.iter().enumerate() {
            let from = part(y_c, root * l, k * rows - root * l);
            let mut to = part_mut(output, count + root * l, k * order - count - root * l);
            gpu.geam(
                OP_N,
                OP_N,
                l as i32,
                ki,
                2.0 * w,
                &from,
                ri,
                0.0,
                &from,
                ri,
                &mut to,
                ni,
            )?;
        }
        Ok(())
    };
    let mut residuals = vec![0.0; k];
    RITZ.store(true, Ordering::Relaxed);
    let sweeps = solver.solve_grouped(
        held,
        STEP,
        (&part(b, 0, order * k), inverse, &|_| 0),
        &mut part_mut(x, 0, order * k),
        (stop, MAX_SWEEPS),
        (&mut residuals, None),
        &mut op,
    );
    RITZ.store(false, Ordering::Relaxed);
    let sweeps = sweeps?;
    let (solution, back) = download(held, x, order * k, staging)?;
    let seconds = start.elapsed().as_secs_f64();
    let lambda = (solution.chunks(order).zip(&scales))
        .map(|(column, f)| {
            let column: Vec<f64> = column.iter().map(|v| v / f).collect();
            let (o, c) = column.split_at(count);
            let mut c = c.to_vec();
            for block in c.chunks_mut(l) {
                for root in host_roots.chunks(l) {
                    let along: f64 = block.iter().zip(root).map(|(x, y)| x * y).sum();
                    for (x, y) in block.iter_mut().zip(root) {
                        *x -= along * y;
                    }
                }
            }
            (o.to_vec(), c)
        })
        .collect();
    residuals.iter_mut().zip(&scales).for_each(|(r, f)| *r /= f);
    let coupled = Coupled {
        lambda,
        residuals,
        stop,
        stops,
        sweeps,
        products,
        column_products,
        sigmas: 2 * r * products,
        passes: manager.passes() - before,
        waits: fb_core_gpu::device::sync_meter().0 - waits,
        seconds,
        ritz: std::mem::take(&mut *RITZ_LINES.lock().unwrap()),
    };
    Ok((coupled, back))
}

/// Today's solve of one column: one `BlockTenants::solve` call at the
/// column's tolerance, and what it cost.
///
/// # Errors
/// The solve's, and a probe column with no debug line.
pub fn baseline(
    block: &mut BlockTenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    column: &Column,
    diagonal: &[f64],
) -> Result<Solved> {
    let mut solved = Solved {
        orbital: vec![0.0; column.orbital.len()],
        ci: vec![0.0; column.ci.len()],
        ..Solved::default()
    };
    let (mut products, mut reported) = ([0], [0.0]);
    let before = (relaxed.counts(), manager.passes());
    let waits = fb_core_gpu::device::sync_meter().0;
    PROBE_LINES.lock().unwrap().clear();
    let start = Instant::now();
    solved.rho = block.solve(
        held,
        relaxed,
        (&column.orbital, &column.ci, &[]),
        diagonal,
        column.tolerance,
        None,
        &mut Lambda {
            orbital: &mut solved.orbital,
            ci: &mut solved.ci,
            theta: &mut [],
            products: &mut products,
            residuals: &mut reported,
        },
    )?;
    solved.seconds = start.elapsed().as_secs_f64();
    solved.waits = fb_core_gpu::device::sync_meter().0 - waits;
    solved.passes = manager.passes() - before.1;
    solved.counts = difference(relaxed.counts(), before.0);
    solved.probe = probe_products()?;
    solved.products = products[0];
    solved.reported = reported[0];
    Ok(solved)
}

/// `point`'s H̃ built on gpu0, its three columns solved by the baseline,
/// the probe taken once and the three solved again by the coupled PCG,
/// one call a column, and every λ checked, in one plan (the module's).
///
/// # Errors
/// [`run_blocks`]'.
///
/// # Panics
/// [`run_blocks`]'.
pub fn run(point: &Point) -> Result<Results> {
    run_blocks(point, &[1])
}

/// [`run`] with a pass of the coupled solves over the three columns for
/// each of `blocks`, in calls of that many columns (the last call takes
/// what is left): `Results::coupled` holds the calls in order, and
/// `Results::residuals.1` three residuals a pass.
///
/// # Errors
/// A block size outside 1 to [`BLOCK`], the bases', the caps', the plan's
/// budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run_blocks(point: &Point, blocks: &[usize]) -> Result<Results> {
    if let Some(k) = blocks.iter().find(|&&k| k == 0 || k > BLOCK) {
        return Err(Error::config(format!(
            "a coupled block takes 1 to {BLOCK} columns, not {k}"
        )));
    }
    fb_core_gpu::check_library().map_err(Error::config)?;
    let place = |stamp: fb_basis::BasisStamp| stamp.primitive_normalized().place(&point.molecule);
    let basis = place(fb_io::basis::resolve_basis("cc-pvdz")?)?;
    let aux = place(fb_io::basis::resolve_aux_basis("cc-pvdz-jkfit")?)?;
    let dims = EriDims::count(&basis, Some(&aux));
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
    let kinetic = fb_integrals_host::t_kinetic::kinetic(&basis);
    let charges = fb_integrals_host::v_potential_en::point_charges(&point.molecule);
    let potential = fb_integrals_host::v_potential_en::potential_en(&basis, &charges);
    let mut h = vec![0.0; n * n];
    for p in 0..n {
        for r in 0..=p {
            let v = kinetic[p * (p + 1) / 2 + r] + potential[p * (p + 1) / 2 + r];
            h[p + n * r] = v;
            h[r + n * p] = v;
        }
    }
    let e_nuc = nuclear_repulsion_energy(&point.molecule);
    let alpha = StringSet::new(point.space.2, point.electrons.0)?;
    let beta = StringSet::new(point.space.2, point.electrons.1)?;
    let devices = [0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real)?;
    let bus = Arc::new(Run {
        ledger: Ledger::new(caps, Backing::Real, devices.to_vec(), false),
        locks: Locks::new(&devices),
        shared: Shared {
            basis,
            aux,
            dims,
            metric,
            h,
            e_nuc,
            point: point.clone(),
            blocks: blocks.to_vec(),
            alpha,
            beta,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(PointS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    let s = &plan.bus().shared;
    let (m, nc, a) = s.point.space;
    let (n_pairs, dim) = (
        Pairs::new(m, nc, a)?.count(),
        s.alpha.count() * s.beta.count(),
    );
    let o = plan.output(PointS);
    Ok(Results {
        n_pairs,
        dim,
        build: o.build,
        columns: o.columns.clone(),
        baseline: o.solved.clone(),
        probe: o.probe.clone(),
        coupled: o.coupled.clone(),
        residuals: o.residuals.clone(),
    })
}
