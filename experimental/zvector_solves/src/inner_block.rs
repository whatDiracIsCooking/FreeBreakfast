//! The CI response's inner solves over a block of k columns, a stop a
//! column (#4854).
//!
//! Each product of H̃ solves `P (H₀ − E_r) P δ_r = P b_r` for every root
//! of weight of each column it holds (`fb_mcscf::relaxed_hessian`, the
//! module's step 3). This module rebuilds that inner solve from the public
//! pieces, as `crate::shared_probe` rebuilds the outer one: `Sigma::
//! apply_shifted` with E_r in the sigma's constant, the roots projected
//! off the input and the output, the preconditioner `1 / max(|diag(H₀) −
//! E_r|, 1e-3)` a root, and `fb_recipes::pcg`'s grouped solve, one group
//! a root. Over a block of k columns every column's R vectors run in one
//! lockstep `pcg`, each its own recurrence, and **each product is one
//! sigma call over the block's active vectors**, their shifts side by
//! side. `fb-ci`'s sigma takes several vectors in one call, but loops a
//! vector at a time inside it, so one call over k vectors is k sigmas
//! enqueued with no wait between them, and the block's waits are the
//! `pcg`'s two a sweep, not two a sweep a column.
//!
//! **A stop a column.** Column j's vector at root r stops at `τ_j ‖b_jr‖`
//! on its true residual, `τ_j = response_tolerance_for(t_j)` of the
//! column's own tolerance t_j, as a product's response stops relative to
//! its right-hand side. `pcg` takes one tolerance τ, the block's tightest
//! τ_j, so the vector's right-hand side is scaled by `τ / (τ_j ‖b_jr‖)`
//! and its solution scaled back. A converged vector leaves the block's
//! products (`pcg`'s active columns).
//!
//! **The right-hand sides** are the three columns' first products'. Each
//! column's first product of H̃ is #4798's first: w by `respond`, H_oc w by
//! `apply_coupled` at x_o = 0, and the direction `p_0 = −(b + H_oc w) /
//! diag(H)`, the outer `pcg`'s from zero. One `apply` of H̃ to p_0, then
//! `delta` gives its response z_r = ‖p_0‖ δ_r. The product's own
//! right-hand side `P b_r` is not public, so it is recovered as
//! `P (H₀ − E_r) P z_r`, by one sigma a root: the same system's, to the
//! response's tolerance. Each column's is normalized to 1 over its roots.
//!
//! **Not here.** The product's response is deflated after the probe's
//! harvest; its W and AW are crate-private, so these solves, at k = 1 and
//! k = 3 alike, are undeflated, and no probe is taken. Production's
//! products already group a block product's columns' inner solves
//! (`Solve::run` over `R k` vectors), so the k = 3 solve here is what
//! #4800's block products do; what is new is its counts beside k = 1's.
//!
//! In one plan on one H̃: the three first products, the three columns'
//! inner solves one at a time (k = 1), then in one block (k = 3), each
//! column's inner residual by one more sigma, and a sigma's seconds at 1,
//! 2 and 3 vectors alone.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, pack};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceScratch, Kind, Layout, Lease, Ledger, PinnedScratch, Span,
};
use fb_core_gpu::device::{
    DeviceSlice, DeviceSliceMut, GpuResources, Part, PartMut, part, part_mut, sync_meter,
    wwr_blas_operation::{WWR_BLAS_OP_N as OP_N, WWR_BLAS_OP_T as OP_T},
};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::zvector::{BlockSpans, response_tolerance_for};
use fb_recipes::LinearOperator;
use fb_recipes::pcg::{Pcg, Solver};

use crate::{
    Column, EriS, Point, PointOutput, PointS, RING, Run, SEEDS, Shared, TOLERANCE, Tables, ci_rows,
    download, norm, random, upload,
};

/// The block: the harness's three columns.
pub const K: usize = 3;
/// The most sweeps of one inner solve (`fb_mcscf::relaxed_hessian`'s).
const MAX_SWEEPS: usize = 200;
/// The preconditioner's floor on `|diag(H₀) − E_r|`
/// (`fb_mcscf::relaxed_hessian`'s).
const DENOMINATOR_FLOOR: f64 = 1e-3;
/// A pair whose diag(H) is under this is left unscaled by the outer
/// preconditioner (`fb_mcscf::zvector`'s).
const DIAGONAL_FLOOR: f64 = 1e-8;
/// The share of the tolerance w's solve takes (`fb_mcscf::zvector`'s).
const SHARE: f64 = 0.5;
/// The synced sigma calls a vector count is timed over.
const REPEATS: usize = 5;
/// The inner solve's step name, which its Ritz values' debug line opens
/// with.
const STEP: &str = "inner_block's CI solve";

// The logger: `fb_recipes::pcg`'s Ritz lines of this module's solves.

static RITZ_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// On during this module's solves alone: `pcg` computes its Ritz values
/// only when its debug level is enabled, and H̃'s own inner solves would.
static RITZ: AtomicBool = AtomicBool::new(false);
/// The last point's results, as the step made them.
static RESULTS: Mutex<Option<Inner>> = Mutex::new(None);

/// Warnings and up to stderr, and this module's Ritz lines into
/// [`RITZ_LINES`].
struct Capture;

impl log::Log for Capture {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::Level::Warn
            || (m.target() == "fb_recipes::pcg" && RITZ.load(Ordering::Relaxed))
    }
    fn log(&self, record: &log::Record<'_>) {
        if record.target() == "fb_recipes::pcg" && record.level() == log::Level::Debug {
            let line = record.args().to_string();
            if let Some(rest) = line.strip_prefix(STEP) {
                RITZ_LINES.lock().unwrap().push(rest.to_owned());
            }
        } else if record.level() <= log::Level::Warn {
            eprintln!("{}: {}", record.level(), record.args());
        }
    }
    fn flush(&self) {}
}

/// Install this module's logger, once, first thing.
///
/// # Panics
/// If another logger is installed.
pub fn install_logger() {
    log::set_boxed_logger(Box::new(Capture)).expect("one logger");
    log::set_max_level(log::LevelFilter::Debug);
}

/// Each vector's smallest Ritz value of `M A` from the lines said since
/// the last call, by its index in the solve; NaN for one with none.
fn ritz(vectors: usize) -> Vec<f64> {
    let mut least = vec![f64::NAN; vectors];
    for line in std::mem::take(&mut *RITZ_LINES.lock().unwrap()) {
        let at = line
            .split("column ")
            .nth(1)
            .and_then(|rest| rest.split('\'').next())
            .and_then(|i| i.parse::<usize>().ok());
        let value = line
            .split("the smallest [")
            .nth(1)
            .and_then(|rest| rest.split([',', ']']).next())
            .and_then(|v| v.trim().parse::<f64>().ok());
        if let (Some(at), Some(value)) = (at, value)
            && at < vectors
        {
            least[at] = value;
        }
    }
    least
}

/// The CI layout H̃'s response runs in (`Response::new`'s): the symmetric
/// one at N_α = N_β over a CAS.
pub(crate) fn layout_of(s: &Shared) -> CiLayout {
    match s.point.electrons.0 == s.point.electrons.1 {
        true => CiLayout::Symmetric,
        false => CiLayout::Full,
    }
}

/// This module's tenants past the harness's: over the pairs b, −b̃, H_oc
/// w, zeros, the first direction and its product; in the full layout −y,
/// w and H_oc's CI rows (`D R` each, D the full layout's length) and the
/// three responses z (`D R K`); in H̃'s layout (L long) b̂, the solve's
/// right-hand sides, its solutions, the operator's projected input and a
/// product (`L R K` each); the roots (`L R`), the preconditioners (`L R`,
/// at least D, which diag(H₀) passes through), the projections (`R² K`),
/// the sigma's scratch, a `pcg` of order L over `R K` vectors, and a host
/// end.
struct Spans {
    orbital: [Span<f64>; 6],
    full: [Span<f64>; 3],
    z: Span<f64>,
    packed: [Span<f64>; 5],
    roots: Span<f64>,
    precondition: Span<f64>,
    projection: Span<f64>,
    sigma_scratch: Span<f64>,
    pcg: Pcg,
    h_io: Span<f64>,
}

/// [`Spans`] carved, each length checked.
struct Tenants<'a> {
    orbital: [DeviceScratch<'a, f64>; 6],
    full: [DeviceScratch<'a, f64>; 3],
    z: DeviceScratch<'a, f64>,
    packed: [DeviceScratch<'a, f64>; 5],
    roots: DeviceScratch<'a, f64>,
    precondition: DeviceScratch<'a, f64>,
    projection: DeviceScratch<'a, f64>,
    sigma_scratch: DeviceScratch<'a, f64>,
    solver: Solver<'a>,
    h_io: Option<PinnedScratch<'a, f64>>,
}

/// The sizes [`Spans`] are laid at: the pairs, D, L, R and the sigma's
/// scratch.
#[derive(Clone, Copy)]
struct Sizes {
    count: usize,
    full: usize,
    length: usize,
    roots: usize,
    scratch: usize,
}

impl Spans {
    fn carve<'a>(self, lease: &'a Lease<'_>, z: Sizes) -> Result<Tenants<'a>> {
        let dev = |span| lease.device(0, span);
        let t = Tenants {
            orbital: self.orbital.map(dev),
            full: self.full.map(dev),
            z: dev(self.z),
            packed: self.packed.map(dev),
            roots: dev(self.roots),
            precondition: dev(self.precondition),
            projection: dev(self.projection),
            sigma_scratch: dev(self.sigma_scratch),
            solver: self.pcg.carve(lease),
            h_io: Some(lease.pinned(0, self.h_io)),
        };
        let (fr, lr) = (z.full * z.roots, z.length * z.roots);
        let short = t.orbital.iter().any(|b| b.len() < z.count)
            || t.full.iter().any(|b| b.len() < fr)
            || t.z.len() < fr * K
            || t.packed.iter().any(|b| b.len() < lr * K)
            || t.roots.len() < lr
            || t.precondition.len() < lr.max(z.full)
            || t.projection.len() < z.roots * z.roots * K
            || t.sigma_scratch.len() < z.scratch
            || t.h_io.as_ref().is_none_or(|h| h.len() < host_len(z));
        if short {
            return Err(Error::allocation(
                "inner_block: a tenant is short of its span: past the cap",
            ));
        }
        Ok(t)
    }
}

/// The host end's doubles: a column of pairs, the three responses, or
/// diag(H₀).
fn host_len(z: Sizes) -> usize {
    z.count.max(z.full * z.roots * K).max(z.full)
}

/// The point step's scratch: the harness's bytes (device, pinned), as
/// `PointS` lays them, this module's spans after them, the whole's bytes,
/// and the sizes.
#[allow(
    clippy::type_complexity,
    reason = "two byte counts, the spans and the sizes"
)]
fn laid(s: &Shared) -> Result<((usize, usize), Spans, (usize, usize), Sizes)> {
    let (m, nc, a) = s.point.space;
    let count = Pairs::new(m, nc, a)?.count();
    let full = s.alpha.count() * s.beta.count();
    let roots = s.point.weights.len();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let tables = Tables::new(&mut device, s)?;
    let _ = Response::new(
        &mut device,
        &mut pinned,
        &tables.sigmas.0,
        (&s.alpha, &s.beta),
        (m, nc, a),
        (roots, 1),
    )
    .deflating(&mut device, &mut pinned);
    let _ = BlockSpans::new(&mut device, &mut pinned, (count, roots, full), 1);
    let base = (device.bytes(), pinned.bytes());
    let layout = layout_of(s);
    let length = tables.sigmas.0.dim(layout);
    let z = Sizes {
        count,
        full,
        length,
        roots,
        scratch: tables.sigmas.0.scratch_len(layout),
    };
    let (fr, lr) = (full * roots, length * roots);
    let spans = Spans {
        orbital: [(); 6].map(|()| device.span(count)),
        full: [(); 3].map(|()| device.span(fr)),
        z: device.span(fr * K),
        packed: [(); 5].map(|()| device.span(lr * K)),
        roots: device.span(lr),
        precondition: device.span(lr.max(full)),
        projection: device.span(roots * roots * K),
        sigma_scratch: device.span(z.scratch),
        pcg: Pcg::new(&mut device, &mut pinned, length, roots * K),
        h_io: pinned.span(host_len(z)),
    };
    Ok((base, spans, (device.bytes(), pinned.bytes()), z))
}

/// H₀, its sets and layout: the inner operator's sigma.
pub(crate) type H0<'s> = (
    &'s Sigma<'s>,
    &'s DeviceStringSet<'s>,
    &'s DeviceStringSet<'s>,
    CiLayout,
);

/// The `n` vectors `v` (`l` each) off the `r` roots `c`, `v − c cᵀ v`,
/// the overlaps through `projection`.
pub(crate) fn off_roots(
    gpu: &GpuResources,
    (c, projection): (&DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (l, r, n): (usize, usize, usize),
    v: &mut PartMut<'_, f64>,
) -> Status {
    // Within an i32: `Pcg::new`'s contract held L R K.
    let (li, ri, ni) = (l as i32, r as i32, n as i32);
    let mut overlaps = part_mut(projection, 0, r * n);
    gpu.gemm(
        OP_T,
        OP_N,
        ri,
        ni,
        li,
        1.0,
        c,
        li,
        &*v,
        li,
        0.0,
        &mut overlaps,
        ri,
    )?;
    gpu.gemm(
        OP_N, OP_N, li, ni, ri, -1.0, c, li, &overlaps, ri, 1.0, v, li,
    )
}

/// `P (H₀ − E_j) P` on the vectors of `input` into `output`, E_j
/// `shifts[j]`, P off the `r` roots: the input projected into `projected`,
/// **one sigma call** over all of them, the output projected. `l` is a
/// vector's length in the layout.
#[allow(
    clippy::too_many_arguments,
    reason = "H₀, the tenants, the extents and the shifts"
)]
pub(crate) fn shifted(
    gpu: &GpuResources,
    (sigma, alpha, beta, layout): H0<'_>,
    (c, projection, projected, scratch): (
        &DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
        &mut DeviceScratch<'_, f64>,
    ),
    (l, r): (usize, usize),
    shifts: &[f64],
    input: &impl DeviceSlice<f64>,
    output: &mut impl DeviceSliceMut<f64>,
) -> Status {
    let n = shifts.len();
    let mut x = part_mut(projected, 0, l * n);
    gpu.stream().copy_device(&mut x, &part(input, 0, l * n))?;
    off_roots(gpu, (c, projection), (l, r, n), &mut x)?;
    let mut y = part_mut(output, 0, l * n);
    sigma.apply_shifted(gpu, alpha, beta, layout, &x, &mut y, scratch, shifts)?;
    off_roots(gpu, (c, projection), (l, r, n), &mut y)
}

/// One inner solve's costs: its sigma calls (a product each, the closing
/// one's among them), the vectors those took, its sweeps, the host waits
/// and the seconds, synced (the solve ends on its residuals' read); each
/// column's w in H̃'s layout (`L R`, unit right-hand side), its smallest
/// Ritz value of `M A` over its vectors, and its inner residual by the
/// check.
#[derive(Clone, Debug, Default)]
pub struct Pass {
    pub calls: usize,
    pub vectors: usize,
    pub sweeps: usize,
    pub waits: u64,
    pub seconds: f64,
    pub w: Vec<Vec<f64>>,
    pub ritz: Vec<f64>,
    pub residuals: Vec<f64>,
}

impl Pass {
    /// The passes summed, each column's w, Ritz value and residual side by
    /// side.
    fn sum(passes: &[Pass]) -> Pass {
        let mut total = Pass::default();
        for p in passes {
            total.calls += p.calls;
            total.vectors += p.vectors;
            total.sweeps += p.sweeps;
            total.waits += p.waits;
            total.seconds += p.seconds;
            total.w.extend(p.w.iter().cloned());
            total.ritz.extend(&p.ritz);
            total.residuals.extend(&p.residuals);
        }
        total
    }
}

/// A sigma's seconds over `vectors` vectors alone: one call over them and
/// one wait (`one_call`), and a call a vector with a wait each
/// (`a_call_each`), each the mean of [`REPEATS`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub vectors: usize,
    pub one_call: f64,
    pub a_call_each: f64,
}

/// A point's results.
#[derive(Clone, Debug, Default)]
pub struct Inner {
    pub n_pairs: usize,
    /// The full layout's length, H̃'s layout's (L), and the roots.
    pub dim: usize,
    pub length: usize,
    pub roots: usize,
    /// H̃'s build: its J/K passes and seconds.
    pub build: (usize, f64),
    /// Each column's name, its tolerance t_j and its inner one τ_j.
    pub columns: Vec<(&'static str, f64, f64)>,
    /// Each root's largest preconditioner value, `1 / min |diag(H₀) − E_r|`.
    pub most_m: Vec<f64>,
    /// The three columns one at a time (k = 1), then in one block (k = 3).
    pub alone: Vec<Pass>,
    pub block: Pass,
    /// Each column's ‖w_block − w_alone‖, and its bar `2 τ_j max M / θ`.
    pub differences: Vec<f64>,
    pub bars: Vec<f64>,
    /// A sigma at 1, 2 and 3 vectors.
    pub timings: Vec<Timing>,
}

/// What a solve reads past the tenants' b̂ (unit a column over its
/// roots): each vector's norm, `[j][r]`, the roots' energies and each
/// column's inner tolerance τ_j.
struct System<'s> {
    norms: &'s [Vec<f64>],
    energies: &'s [f64],
    tolerances: &'s [f64],
}

/// Columns `columns` of b̂ solved in one lockstep `pcg`, a column's R
/// vectors each (the module's), into a [`Pass`].
///
/// # Errors
/// `pcg`'s `Divergence` or `MaxIterationsExceeded`; an enqueue's, a
/// launch's or a read's failure.
#[allow(clippy::too_many_lines, reason = "the solve, step by step")]
fn solve(
    u: &mut Tenants<'_>,
    held: &mut Held<'_>,
    h0: H0<'_>,
    z: Sizes,
    system: &System<'_>,
    columns: &[usize],
) -> Result<Pass> {
    let (l, r) = (z.length, z.roots);
    let Tenants {
        packed,
        roots,
        precondition,
        projection,
        sigma_scratch,
        solver,
        h_io,
        ..
    } = u;
    let [b_hat, rhs, x, projected, _] = packed;
    let tightest = columns
        .iter()
        .map(|&j| system.tolerances[j])
        .fold(1.0, f64::min);
    // (column's place, root, the scale of its right-hand side).
    let mut vectors = Vec::new();
    for (at, &j) in columns.iter().enumerate() {
        for root in 0..r {
            let size = system.norms[j][root];
            if size > 0.0 {
                vectors.push((at, root, tightest / (system.tolerances[j] * size)));
            }
        }
    }
    let nv = vectors.len();
    // Within an i32: `Pcg::new`'s contract held L R K.
    let li = l as i32;
    let gpu = held.gpu(0);
    for (i, &(at, root, scale)) in vectors.iter().enumerate() {
        let from = part(b_hat, (columns[at] * r + root) * l, l);
        gpu.geam(
            OP_N,
            OP_N,
            li,
            1,
            -scale,
            &from,
            li,
            0.0,
            &from,
            li,
            &mut part_mut(rhs, i * l, l),
            li,
        )?;
    }
    let root_of = |i: usize| vectors[i].1;
    let (mut calls, mut taken) = (0, 0);
    let mut residuals = vec![0.0; nv];
    RITZ_LINES.lock().unwrap().clear();
    RITZ.store(true, Ordering::Relaxed);
    let (waits, start) = (sync_meter().0, Instant::now());
    let sweeps = {
        let mut op = |held: &mut Held<'_>,
                      block: &[usize],
                      input: &Part<'_, f64>,
                      output: &mut PartMut<'_, f64>,
                      _: bool|
         -> Status {
            calls += 1;
            taken += block.len();
            let shifts: Vec<f64> = block.iter().map(|&i| system.energies[root_of(i)]).collect();
            shifted(
                held.gpu(0),
                h0,
                (
                    &*roots,
                    &mut *projection,
                    &mut *projected,
                    &mut *sigma_scratch,
                ),
                (l, r),
                &shifts,
                input,
                output,
            )
        };
        solver.solve_grouped(
            held,
            STEP,
            (
                &part(rhs, 0, l * nv),
                &part(precondition, 0, l * r),
                &root_of,
            ),
            &mut part_mut(x, 0, l * nv),
            (tightest, MAX_SWEEPS),
            (&mut residuals, None),
            &mut op,
        )
    };
    let seconds = start.elapsed().as_secs_f64();
    let waited = sync_meter().0 - waits;
    RITZ.store(false, Ordering::Relaxed);
    let sweeps = sweeps?;
    let least = ritz(nv);

    // x off the roots (the preconditioner moves it along them), down, and
    // scaled back a vector.
    off_roots(
        held.gpu(0),
        (&*roots, &mut *projection),
        (l, r, nv),
        &mut part_mut(x, 0, l * nv),
    )?;
    let host = h_io.take().expect("the host end is home");
    let host = held
        .gpu(0)
        .stream()
        .download(host, &part(x, 0, l * nv))?
        .sync()?;
    let mut w = vec![vec![0.0; l * r]; columns.len()];
    let mut ritz_of = vec![f64::INFINITY; columns.len()];
    for (i, &(at, root, scale)) in vectors.iter().enumerate() {
        for (to, v) in w[at][root * l..][..l].iter_mut().zip(&host[i * l..][..l]) {
            *to = v / scale;
        }
        ritz_of[at] = ritz_of[at].min(least[i]);
    }
    *h_io = Some(host);
    Ok(Pass {
        calls,
        vectors: taken,
        sweeps,
        waits: waited,
        seconds,
        w,
        ritz: ritz_of,
        residuals: Vec::new(),
    })
}

/// Column j's inner residual `‖P (H₀ − E_r) P w + b̂‖` over its roots, by
/// one more sigma call, `b` b̂ on the host.
fn check(
    u: &mut Tenants<'_>,
    held: &mut Held<'_>,
    h0: H0<'_>,
    (z, energies): (Sizes, &[f64]),
    (w, b): (&[f64], &[f64]),
) -> Result<f64> {
    let (l, r) = (z.length, z.roots);
    let Tenants {
        packed,
        roots,
        projection,
        sigma_scratch,
        h_io,
        ..
    } = u;
    let [_, _, x, projected, y] = packed;
    let mut host = h_io.take().expect("the host end is home");
    host[..l * r].copy_from_slice(w);
    host = held
        .gpu(0)
        .stream()
        .upload(&mut part_mut(x, 0, l * r), host)?
        .sync()?;
    let shifts: Vec<f64> = (0..r).map(|root| energies[root]).collect();
    shifted(
        held.gpu(0),
        h0,
        (
            &*roots,
            &mut *projection,
            &mut *projected,
            &mut *sigma_scratch,
        ),
        (l, r),
        &shifts,
        &part(x, 0, l * r),
        &mut part_mut(y, 0, l * r),
    )?;
    let host = held
        .gpu(0)
        .stream()
        .download(host, &part(y, 0, l * r))?
        .sync()?;
    let residual = (host[..l * r].iter().zip(b))
        .map(|(y, b)| (y + b).powi(2))
        .sum::<f64>()
        .sqrt();
    *h_io = Some(host);
    Ok(residual)
}

/// The harness's point step, then this module's solves on its H̃.
#[derive(Clone, Copy)]
struct InnerS;

impl Step<Run> for InnerS {
    const NAME: &'static str = "inner_block";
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
        let pass = EriManager::jk_least(&s.dims, (Some(nc + a), 1), PassSize::new(2, RING));
        on.bytes(EriS, integrals.0.max(pass.0), integrals.1.max(pass.1));
    }

    fn mem_budget(s: &Shared, budget: &Budget<'_>) -> Result<PointOutput> {
        let out = <PointS as Step<Run>>::mem_budget(s, budget)?;
        let (base, _, whole, _) = laid(s)?;
        budget.scratch(0, Kind::Device, whole.0 - base.0);
        budget.scratch(0, Kind::Pinned, whole.1 - base.1);
        Ok(out)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the harness's point, then the solves"
    )]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        // The harness's `PointS::compute`, to H̃.
        let s = view.shared();
        let p = &s.point;
        let (tables, response, _) = out.layouts.take().expect("laid out once");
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

        // This module's tenants, and the inner operator's pieces.
        let (_, spans, _, z) = laid(s)?;
        let mut u = spans.carve(lease, z)?;
        let layout = layout_of(s);
        let (l, r, full) = (z.length, z.roots, z.full);
        let (fr, lr) = (full * r, l * r);
        let h0: H0<'_> = (&t.sigma, &t.sets.0, &t.sets.1, layout);
        let gpu = held.gpu(0);
        match layout {
            CiLayout::Symmetric => pack(
                gpu,
                s.alpha.count(),
                r,
                &part(&out.roots, 0, rows),
                &mut u.roots,
            )?,
            CiLayout::Full => gpu
                .stream()
                .copy_device(&mut u.roots, &part(&out.roots, 0, rows))?,
        }

        // Each root's preconditioner from diag(H₀), in H̃'s layout
        // (`fb_mcscf::relaxed_hessian`'s), and its largest value.
        t.sigma.diagonal(
            gpu,
            &t.sets.0,
            &t.sets.1,
            &mut part_mut(&mut u.precondition, 0, full),
        )?;
        let host = u.h_io.take().expect("the host end is home");
        let mut d = gpu
            .stream()
            .download(host, &part(&u.precondition, 0, full))?
            .sync()?;
        if layout == CiLayout::Symmetric {
            // The full layout's `I_α n + I_β` to the triangle's, in place.
            let ns = s.alpha.count();
            for ia in 0..ns {
                for ib in 0..=ia {
                    d[ia * (ia + 1) / 2 + ib] = d[ia * ns + ib];
                }
            }
        }
        let diag_h0 = d[..l].to_vec();
        let mut most_m = vec![0.0; r];
        for (root, e) in p.energies.iter().enumerate() {
            for (to, v) in d[..l].iter_mut().zip(&diag_h0) {
                *to = 1.0 / (v - e).abs().max(DENOMINATOR_FLOOR);
            }
            most_m[root] = d[..l].iter().copied().fold(0.0, f64::max);
            d = gpu
                .stream()
                .upload(&mut part_mut(&mut u.precondition, root * l, l), d)?
                .sync()?;
        }
        u.h_io = Some(d);

        // Each column's first product of H̃ (#4798's first), its response z.
        let inverse: Vec<f64> = (diagonal.iter())
            .map(|d| if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 })
            .collect();
        let mut along = vec![0.0; r * r];
        {
            let [b, minus, y_o, zeros, direction, product] = &mut u.orbital;
            let [minus_y, w, y_c] = &mut u.full;
            held.gpu(0).stream().zero(zeros)?;
            for (j, column) in out.columns.iter().enumerate() {
                let mut host = u.h_io.take().expect("the host end is home");
                host[..count].copy_from_slice(&column.orbital);
                host = held
                    .gpu(0)
                    .stream()
                    .upload(&mut part_mut(b, 0, count), host)?
                    .sync()?;
                for (at, (to, v)) in host[..fr].iter_mut().zip(&column.ci).enumerate() {
                    *to = -v / (2.0 * p.weights[at / dim]);
                }
                host = held
                    .gpu(0)
                    .stream()
                    .upload(&mut part_mut(minus_y, 0, fr), host)?
                    .sync()?;
                if column.ci.iter().any(|v| *v != 0.0) {
                    relaxed.respond(
                        held,
                        1,
                        &part(minus_y, 0, fr),
                        &mut part_mut(w, 0, fr),
                        SHARE * tightest,
                    )?;
                    relaxed.apply_coupled(
                        held,
                        1,
                        (&part(zeros, 0, count), &part(w, 0, fr), &[]),
                        (
                            &mut part_mut(y_o, 0, count),
                            &mut part_mut(y_c, 0, fr),
                            &mut [],
                        ),
                    )?;
                } else {
                    held.gpu(0).stream().zero(y_o)?;
                }
                // Within an i32: the harness's H holds the pairs.
                let ci = count as i32;
                held.gpu(0).geam(
                    OP_N,
                    OP_N,
                    ci,
                    1,
                    -1.0,
                    &part(b, 0, count),
                    ci,
                    -1.0,
                    &part(y_o, 0, count),
                    ci,
                    &mut part_mut(minus, 0, count),
                    ci,
                )?;
                host = held
                    .gpu(0)
                    .stream()
                    .download(host, &part(minus, 0, count))?
                    .sync()?;
                for (v, m) in host[..count].iter_mut().zip(&inverse) {
                    *v *= m;
                }
                host = held
                    .gpu(0)
                    .stream()
                    .upload(&mut part_mut(direction, 0, count), host)?
                    .sync()?;
                u.h_io = Some(host);
                relaxed.apply(
                    held,
                    &[0],
                    &part(direction, 0, count),
                    &mut part_mut(product, 0, count),
                    false,
                )?;
                relaxed.delta(held, 0, &mut part_mut(&mut u.z, j * fr, fr), &mut along)?;
            }
        }

        // b = P (H₀ − E_r) P z a vector, the three columns' at once, in
        // H̃'s layout; then each column normalized over its roots.
        {
            let [b_hat, _, x, projected, _] = &mut u.packed;
            let gpu = held.gpu(0);
            match layout {
                CiLayout::Symmetric => pack(
                    gpu,
                    s.alpha.count(),
                    r * K,
                    &part(&u.z, 0, fr * K),
                    &mut part_mut(x, 0, lr * K),
                )?,
                CiLayout::Full => gpu
                    .stream()
                    .copy_device(&mut part_mut(x, 0, lr * K), &part(&u.z, 0, fr * K))?,
            }
            let shifts: Vec<f64> = (0..K * r).map(|i| p.energies[i % r]).collect();
            shifted(
                gpu,
                h0,
                (
                    &u.roots,
                    &mut u.projection,
                    &mut *projected,
                    &mut u.sigma_scratch,
                ),
                (l, r),
                &shifts,
                &part(x, 0, lr * K),
                &mut part_mut(b_hat, 0, lr * K),
            )?;
        }
        let host = u.h_io.take().expect("the host end is home");
        let mut host = held
            .gpu(0)
            .stream()
            .download(host, &part(&u.packed[0], 0, lr * K))?
            .sync()?;
        let mut b_hat = Vec::with_capacity(K);
        let mut norms = Vec::with_capacity(K);
        for j in 0..K {
            let column = &mut host[j * lr..][..lr];
            let size = norm(column);
            if size == 0.0 {
                return Err(Error::numerical(format!(
                    "inner_block: {}'s first product's response is zero",
                    out.columns[j].name
                )));
            }
            column.iter_mut().for_each(|v| *v /= size);
            norms.push((0..r).map(|root| norm(&column[root * l..][..l])).collect());
            b_hat.push(column.to_vec());
        }
        host = held
            .gpu(0)
            .stream()
            .upload(&mut part_mut(&mut u.packed[0], 0, lr * K), host)?
            .sync()?;
        u.h_io = Some(host);

        // The three columns one at a time (k = 1), then in one block
        // (k = 3), each column checked by one more sigma.
        let tolerances: Vec<f64> = (out.columns.iter())
            .map(|c| response_tolerance_for(c.tolerance))
            .collect();
        let system = System {
            norms: &norms,
            energies: &p.energies,
            tolerances: &tolerances,
        };
        let mut alone = Vec::with_capacity(K);
        for (j, b) in b_hat.iter().enumerate() {
            let mut pass = solve(&mut u, held, h0, z, &system, &[j])?;
            let residual = check(&mut u, held, h0, (z, &p.energies), (&pass.w[0], b))?;
            pass.residuals.push(residual);
            alone.push(pass);
        }
        let columns: Vec<usize> = (0..K).collect();
        let mut block = solve(&mut u, held, h0, z, &system, &columns)?;
        for (j, b) in b_hat.iter().enumerate() {
            let residual = check(&mut u, held, h0, (z, &p.energies), (&block.w[j], b))?;
            block.residuals.push(residual);
        }
        let most = most_m.iter().copied().fold(0.0, f64::max);
        let (mut differences, mut bars) = (Vec::with_capacity(K), Vec::with_capacity(K));
        for j in 0..K {
            let difference = (block.w[j].iter().zip(&alone[j].w[0]))
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let theta = block.ritz[j].min(alone[j].ritz[0]);
            differences.push(difference);
            bars.push(2.0 * tolerances[j] * most / theta);
        }

        // A sigma at 1, 2 and 3 vectors alone, over b̂'s first vectors.
        let mut timings = Vec::with_capacity(K);
        {
            let [b_hat_d, _, _, _, y] = &mut u.packed;
            let shifts: Vec<f64> = (0..K).map(|i| p.energies[i % r]).collect();
            let gpu = held.gpu(0);
            let (sigma, alpha, beta, _) = h0;
            let mut call = |v: usize, at: usize| -> Status {
                sigma.apply_shifted(
                    gpu,
                    alpha,
                    beta,
                    layout,
                    &part(b_hat_d, at * l, v * l),
                    &mut part_mut(y, 0, v * l),
                    &mut u.sigma_scratch,
                    &shifts[at..at + v],
                )
            };
            call(1, 0)?;
            gpu.stream().sync()?;
            for v in 1..=K {
                let start = Instant::now();
                for _ in 0..REPEATS {
                    call(v, 0)?;
                    gpu.stream().sync()?;
                }
                let one_call = start.elapsed().as_secs_f64() / REPEATS as f64;
                let start = Instant::now();
                for _ in 0..REPEATS {
                    for at in 0..v {
                        call(1, at)?;
                        gpu.stream().sync()?;
                    }
                }
                let a_call_each = start.elapsed().as_secs_f64() / REPEATS as f64;
                timings.push(Timing {
                    vectors: v,
                    one_call,
                    a_call_each,
                });
            }
        }

        *RESULTS.lock().unwrap() = Some(Inner {
            n_pairs: count,
            dim,
            length: l,
            roots: r,
            build: out.build,
            columns: (out.columns.iter().zip(&tolerances))
                .map(|(c, t)| (c.name, c.tolerance, *t))
                .collect(),
            most_m,
            alone,
            block,
            differences,
            bars,
            timings,
        });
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
        _: &WriteScratch<'_>,
    ) -> Status {
        Ok(())
    }
}

impl Inner {
    /// The three columns one at a time, summed.
    #[must_use]
    pub fn alone_total(&self) -> Pass {
        Pass::sum(&self.alone)
    }
}

/// `point`'s H̃ built on gpu0, then this module's first products, inner
/// solves at k = 1 and k = 3, checks and sigma timings, in one plan.
///
/// # Errors
/// The bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(point: &Point) -> Result<Inner> {
    // The harness's `run`, with this module's step in `PointS`'s place.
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
            alpha,
            beta,
        },
        eri: Slot::new(),
        point: Slot::new(),
    });
    let mut dag = Dag::new();
    dag.add(EriS).add(InnerS);
    let plan: Plan<Run> = dag.build(bus)?;
    let executor = Executor::new(2);
    plan.budget(&executor)?;
    plan.execute(&executor)?;
    RESULTS
        .lock()
        .unwrap()
        .take()
        .ok_or_else(|| Error::numerical("inner_block: the step left no results"))
}
