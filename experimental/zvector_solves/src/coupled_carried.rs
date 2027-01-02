//! The coupled orbital–CI PCG from a carried (x, δ) (#5415), beside the
//! block solve's carried start and the coupled PCG cold, at the carried
//! step's `response_tolerance` 1e-6.
//!
//! Over #4853's points and transport ([`crate::path`]): at each point
//! x_k, for its two physical columns (root 1's g_1 with no CI rows and the
//! coupling's g^(01)) at 1e-6 and `nac::tolerance(1e-6, E_1 − E_0)`, in
//! one process on one H̃:
//!
//! - **carried** (k ≥ 1): `BlockTenants::solve` from the start
//!   λ₀ = transport(λ_{k−1}), λ_{k−1} this row's own at point k − 1, H̃
//!   handed point k − 1's ρ (`RelaxedHessian::probed`), so no probe runs:
//!   the carried step's solve (#4966). At k = 0 the same call from zero,
//!   with its probe ("block, cold"), which seeds the row;
//! - **coupled, cold**: `coupled::solve` from zero, a column a call;
//! - **coupled_carried** (k ≥ 1): λ₀ = transport(λ_{k−1}), λ_{k−1} this
//!   row's own (at k = 0 the cold coupled λ), one `apply_coupled` for
//!   r₀ = b + A λ₀, its CI rows off every root, then `coupled::solve` of
//!   `A Δ = −r₀` from zero to the column's own (absolute) stop, and
//!   λ = λ₀ + Δ: a PCG from λ₀, whose first residual is r₀. Its products
//!   are r₀'s and the PCG's, products of the coupled operator (a J/K pass
//!   and two sigmas a root), not of H̃. ρ is handed over as the carried
//!   row's is: the coupled solve reads none;
//! - **the reference**: `BlockTenants::solve` from zero at the harness's
//!   1e-10 (and the coupling's gap-scaled 1e-10), H̃'s response at
//!   `response_tolerance_for` it, last, so that its products harvest
//!   nothing the 1e-6 rows use.
//!
//! The 1e-6 rows run in that order, at `response_tolerance_for` the
//! tighter 1e-6 column; the CI response's deflation is harvested by the
//! first product on H̃, the carried row's, as in the step. Every final λ
//! is checked by the harness's [`unreduced`] on its own column.
//!
//! The step is [`crate::carried`]'s copy of the harness's point step to H̃
//! with the coupled solve's tenants beside it: its PCG's spans after the
//! harness's scratch, and −b, x, the preconditioner, the overlaps and a
//! staging of `count + R L`, made in `mem_budget` and handed to `compute`
//! through a static, as the starts come in and the rows go out.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{
    Backing, Budget, Caps, DeviceBuf, Kind, Layout, Lease, Ledger, PinnedBuf,
};
use fb_core_gpu::device::{DeviceSlice, part, part_mut, sync_meter};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response, ResponseCounts};
use fb_mcscf::zvector::{BlockSpans, BlockTenants, Lambda, response_tolerance_for};
use fb_recipes::pcg::Pcg;

use crate::coupled;
use crate::path::{Along, transport};
use crate::{
    Column, EriS, PROBE_LINES, PointOutput, PointS, RING, Residual, Run, Shared, Solved, TOLERANCE,
    Tables, checked, download, norm, unreduced, upload,
};

/// The carried step's `[casscf] response_tolerance` (#4969).
pub const STEP_TOLERANCE: f64 = 1e-6;

/// The coupled preconditioner's floors, `coupled`'s.
pub(crate) const DIAGONAL_FLOOR: f64 = 1e-8;
pub(crate) const DENOMINATOR_FLOOR: f64 = 1e-3;

/// One row's solve of one physical column.
#[derive(Clone, Default)]
pub struct Row {
    /// "block, cold", "carried", "coupled, cold" or "coupled_carried".
    pub name: &'static str,
    /// The physical column's index, 0 for g_1 and 1 for g^(01).
    pub column: usize,
    /// ‖r₀‖ / ‖b‖ in the solve's coordinates: 1 from zero.
    pub start: f64,
    /// Products: of H̃ (its probe's among them) for the block solve, of
    /// the coupled operator for the coupled PCG (r₀'s among them).
    pub products: usize,
    pub probe: usize,
    pub sigmas: usize,
    pub passes: usize,
    pub waits: u64,
    pub seconds: f64,
    /// The final λ (orbital rows, CI rows), in the solve's coordinates.
    pub lambda: (Vec<f64>, Vec<f64>),
    /// The harness's unreduced residual at λ on the row's column.
    pub residual: Residual,
}

/// A point's run.
pub struct Point {
    pub n_pairs: usize,
    pub dim: usize,
    /// H̃'s build: J/K passes and seconds.
    pub build: (usize, f64),
    /// The two columns at 1e-6, and at the reference's 1e-10.
    pub columns: Vec<Column>,
    pub reference_columns: Vec<Column>,
    /// The reference's two solves and their residuals.
    pub reference: Vec<Solved>,
    pub reference_residuals: Vec<Residual>,
    pub rows: Vec<Row>,
    /// The ρ H̃ ran with: its probe's at k = 0, the handed one after.
    pub rho: f64,
}

/// What a point hands the next: each row's λ a column, and ρ.
#[derive(Clone)]
pub struct Carry {
    pub block: Vec<(Vec<f64>, Vec<f64>)>,
    pub coupled: Vec<(Vec<f64>, Vec<f64>)>,
    pub rho: f64,
}

/// The starts at this point: (block, coupled) a column, and ρ.
#[allow(clippy::type_complexity, reason = "two λ₀ a column")]
struct Input {
    starts: Option<(Vec<(Vec<f64>, Vec<f64>)>, Vec<(Vec<f64>, Vec<f64>)>)>,
    rho: Option<f64>,
}

/// The coupled solve's buffers: −b, x, the preconditioner, the overlaps,
/// and its staging.
pub(crate) struct System {
    pub(crate) b: DeviceBuf<f64>,
    pub(crate) x: DeviceBuf<f64>,
    pub(crate) inverse: DeviceBuf<f64>,
    pub(crate) overlap: DeviceBuf<f64>,
    pub(crate) staging: Option<PinnedBuf<f64>>,
}

static INPUT: Mutex<Option<Input>> = Mutex::new(None);
static SYSTEM: Mutex<Option<System>> = Mutex::new(None);
#[allow(clippy::type_complexity, reason = "the step's results")]
static OUTPUT: Mutex<Option<(Vec<Row>, Vec<Column>, Vec<Solved>, Vec<Residual>, f64)>> =
    Mutex::new(None);

/// The harness's scratch at k = 1, as `PointS::mem_budget` lays it, then
/// the coupled PCG's at one column of `count + R L`: its spans, and the
/// bytes it adds (device, pinned).
pub(crate) fn laid(s: &Shared) -> Result<(Pcg, (usize, usize))> {
    let (m, nc, a) = s.point.space;
    let count = Pairs::new(m, nc, a)?.count();
    let dim = s.alpha.count() * s.beta.count();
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
    let _ = BlockSpans::new(&mut device, &mut pinned, (count, roots, dim), 1);
    let base = (device.bytes(), pinned.bytes());
    let pcg = Pcg::new(&mut device, &mut pinned, count + dim * roots, 1);
    Ok((pcg, (device.bytes() - base.0, pinned.bytes() - base.1)))
}

/// The coupled PCG's scratch past the harness's ([`laid`]) and its
/// [`System`], from `budget` in a step's `mem_budget`.
///
/// # Errors
/// `Allocation` for a buffer past the cap; the pairs'.
pub(crate) fn system(s: &Shared, budget: &Budget<'_>) -> Result<System> {
    let (_, extra) = laid(s)?;
    budget.scratch(0, Kind::Device, extra.0);
    budget.scratch(0, Kind::Pinned, extra.1);
    let (m, nc, a) = s.point.space;
    let count = Pairs::new(m, nc, a)?.count();
    let roots = s.point.weights.len();
    let order = count + s.alpha.count() * s.beta.count() * roots;
    let dev = |what: &str, len: usize| checked(what, budget.device(0, len), len);
    let staging = budget.pinned(0, order);
    if staging.len() < order {
        return Err(Error::allocation(
            "the coupled solve's staging: past the cap",
        ));
    }
    Ok(System {
        b: dev("−b", order)?,
        x: dev("x", order)?,
        inverse: dev("M", order)?,
        overlap: dev("Cᵀ δ", roots * roots)?,
        staging: Some(staging),
    })
}

/// `A x` at x = (`orbital`, `ci`) by one `apply_coupled`, no rotation
/// rows, through the check's buffers (`carried`'s).
#[allow(clippy::type_complexity, reason = "A x's two rows and the staging")]
pub(crate) fn product(
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    (orbital, ci): (&[f64], &[f64]),
    [x_o, x_c, y_o, y_c]: [&mut DeviceBuf<f64>; 4],
    mut staging: PinnedBuf<f64>,
) -> Result<((Vec<f64>, Vec<f64>), PinnedBuf<f64>)> {
    let (count, rows) = (orbital.len(), ci.len());
    staging = upload(held, orbital, x_o, staging)?;
    staging = upload(held, ci, x_c, staging)?;
    relaxed.apply_coupled(
        held,
        1,
        (&part(x_o, 0, count), &part(x_c, 0, rows), &[]),
        (
            &mut part_mut(y_o, 0, count),
            &mut part_mut(y_c, 0, rows),
            &mut [],
        ),
    )?;
    let (yo, back) = download(held, y_o, count, staging)?;
    let (yc, back) = download(held, y_c, rows, back)?;
    Ok(((yo, yc), back))
}

/// Each root's block of `ci` (`dim` rows a root) off every root of
/// `roots` (the CI vectors, `dim` each, orthonormal).
pub(crate) fn off_roots(ci: &mut [f64], roots: &[f64], dim: usize) {
    for block in ci.chunks_mut(dim) {
        for root in roots.chunks(dim) {
            let along: f64 = block.iter().zip(root).map(|(x, y)| x * y).sum();
            block
                .iter_mut()
                .zip(root)
                .for_each(|(x, y)| *x -= along * y);
        }
    }
}

/// The correction's column at λ₀ from `A λ₀` = (`y_o`, `y_c`): r₀ =
/// b + A λ₀ in the energy's rows (CI rows times 2 w_r), its CI rows off
/// every root, at `column`'s tolerance; and ‖r₀‖ / ‖b‖ in the solve's
/// coordinates.
pub(crate) fn correction(
    column: &Column,
    (y_o, y_c): (&[f64], &[f64]),
    (weights, roots): (&[f64], &[f64]),
) -> (Column, f64) {
    let dim = column.ci.len() / weights.len();
    let twice = |at: usize| 2.0 * weights[at / dim];
    let orbital: Vec<f64> = (y_o.iter().zip(&column.orbital))
        .map(|(y, b)| y + b)
        .collect();
    let mut ci: Vec<f64> = (y_c.iter().zip(&column.ci).enumerate())
        .map(|(at, (y, b))| y * twice(at) + b)
        .collect();
    off_roots(&mut ci, roots, dim);
    let solve = |o: &[f64], c: &[f64]| {
        let rows: f64 = (c.iter().enumerate())
            .map(|(at, v)| (v / twice(at)).powi(2))
            .sum();
        (norm(o).powi(2) + rows).sqrt()
    };
    let ratio = solve(&orbital, &ci) / solve(&column.orbital, &column.ci);
    let corrected = Column {
        name: column.name,
        orbital,
        ci,
        tolerance: column.tolerance,
    };
    (corrected, ratio)
}

/// The probe's products said since the last clear: 0 for a reused ρ.
fn probe_count() -> usize {
    let lines = std::mem::take(&mut *PROBE_LINES.lock().unwrap());
    lines.last().map_or(0, |line| {
        line.split("after ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(0)
    })
}

/// `BlockTenants::solve` of `column` from `start` (or zero), and what it
/// cost: the harness's `baseline` with a start.
#[allow(clippy::too_many_arguments, reason = "the solve, its column and start")]
fn block_solve(
    block: &mut BlockTenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    column: &Column,
    diagonal: &[f64],
    start: Option<(&[f64], &[f64])>,
) -> Result<Solved> {
    let mut solved = Solved {
        orbital: vec![0.0; column.orbital.len()],
        ci: vec![0.0; column.ci.len()],
        ..Solved::default()
    };
    let (mut products, mut reported) = ([0], [0.0]);
    let before = (relaxed.counts(), manager.passes());
    let waits = sync_meter().0;
    PROBE_LINES.lock().unwrap().clear();
    let clock = Instant::now();
    solved.rho = block.solve(
        held,
        relaxed,
        (&column.orbital, &column.ci, &[]),
        diagonal,
        column.tolerance,
        None,
        start.map(|(o, c)| (o, c, &[] as &[f64])),
        &mut Lambda {
            orbital: &mut solved.orbital,
            ci: &mut solved.ci,
            theta: &mut [],
            products: &mut products,
            residuals: &mut reported,
        },
    )?;
    solved.seconds = clock.elapsed().as_secs_f64();
    solved.waits = sync_meter().0 - waits;
    solved.passes = manager.passes() - before.1;
    let (now, was) = (relaxed.counts(), before.0);
    solved.counts = ResponseCounts {
        columns: now.columns - was.columns,
        solves: now.solves - was.solves,
        sweeps: now.sweeps - was.sweeps,
        most_sweeps: now.most_sweeps,
        solve_sigmas: now.solve_sigmas - was.solve_sigmas,
        derivative_sigmas: now.derivative_sigmas - was.derivative_sigmas,
    };
    solved.probe = probe_count();
    solved.products = products[0];
    solved.reported = reported[0];
    Ok(solved)
}

/// A block solve's row.
fn block_row(name: &'static str, column: usize, start: f64, s: Solved) -> Row {
    Row {
        name,
        column,
        start,
        products: s.products + s.probe,
        probe: s.probe,
        sigmas: s.counts.solve_sigmas + s.counts.derivative_sigmas,
        passes: s.passes,
        waits: s.waits,
        seconds: s.seconds,
        lambda: (s.orbital, s.ci),
        residual: Residual::default(),
    }
}

/// ‖r₀‖ / ‖b‖ of a block solve's start, by one coupled product outside
/// its costs: what the start leaves, for the table.
#[allow(clippy::type_complexity, reason = "the ratio and the staging")]
fn start_ratio(
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    (column, weights, roots): (&Column, &[f64], &[f64]),
    start: (&[f64], &[f64]),
    check: [&mut DeviceBuf<f64>; 4],
    staging: PinnedBuf<f64>,
) -> Result<(f64, PinnedBuf<f64>)> {
    let ((y_o, y_c), back) = product(held, relaxed, start, check, staging)?;
    let (_, ratio) = correction(column, (&y_o, &y_c), (weights, roots));
    Ok((ratio, back))
}

/// [`crate::carried`]'s copy of the harness's point step, then this
/// module's rows on the same H̃.
#[derive(Clone, Copy)]
struct CoupledCarriedS;

impl Step<Run> for CoupledCarriedS {
    const NAME: &'static str = "coupled_carried";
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
        *SYSTEM.lock().unwrap() = Some(system(s, budget)?);
        Ok(out)
    }

    #[allow(clippy::too_many_lines, reason = "the harness's point, then the rows")]
    fn compute(
        out: &mut PointOutput,
        view: &View<'_, Run, Self>,
        held: &mut Held<'_>,
        _: &StepStreams,
        lease: &Lease<'_>,
    ) -> Status {
        // The harness's `PointS::compute`, to the columns.
        let s = view.shared();
        let p = &s.point;
        let (tables, response, block) = out.layouts.take().expect("laid out once");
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

        // The two physical columns in the energy's rows, at the step's
        // 1e-6 and at the reference's 1e-10.
        let (g1, g01) = gradients.split_at(count);
        let gap = p.energies[1] - p.energies[0];
        let columns_at = |t: f64| {
            vec![
                Column {
                    name: "g_1, no CI rows",
                    orbital: g1.to_vec(),
                    ci: vec![0.0; rows],
                    tolerance: t,
                },
                Column {
                    name: "coupling g^(01)",
                    orbital: g01.to_vec(),
                    ci: vec![0.0; rows],
                    tolerance: nac::tolerance(t, gap),
                },
            ]
        };
        let columns = columns_at(STEP_TOLERANCE);
        let reference_columns = columns_at(TOLERANCE);
        let tightest = |c: &[Column]| c.iter().map(|c| c.tolerance).fold(1.0, f64::min);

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

        // The coupled solve's preconditioner (`coupled`'s): 1 / diag(H)
        // over the pairs, 1 / (2 w_r max(|diag(H₀) − E_r|, 1e-3)) over
        // root r's CI rows.
        let mut system = SYSTEM.lock().unwrap().take().expect("the system's buffers");
        let h0 = &mut out.check[3];
        t.sigma
            .diagonal(held.gpu(0), &t.sets.0, &t.sets.1, &mut part_mut(h0, 0, dim))?;
        let (h0, back) = download(held, &out.check[3], dim, staging)?;
        staging = back;
        let mut inverse: Vec<f64> = (diagonal.iter())
            .map(|d| if *d > DIAGONAL_FLOOR { 1.0 / d } else { 1.0 })
            .collect();
        for (e, w) in p.energies.iter().zip(&p.weights) {
            inverse.extend(
                (h0.iter()).map(|d| 1.0 / (2.0 * w * (d - e).abs().max(DENOMINATOR_FLOOR))),
            );
        }
        let back = system.staging.take().expect("the system's staging");
        system.staging = Some(upload(held, &inverse, &mut system.inverse, back)?);

        let input = INPUT.lock().unwrap().take().expect("the step's input");
        let mut responding = response.carve(lease);
        let relaxed = RelaxedHessian::new(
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
        .response_tolerance(response_tolerance_for(tightest(&columns)));
        let mut relaxed = match input.rho {
            Some(rho) => relaxed.probed(rho),
            None => relaxed,
        };
        out.build = (manager.passes() - passes0, start.elapsed().as_secs_f64());
        let mut block = block.carve(lease);
        let (pcg, _) = laid(s)?;
        let mut solver = pcg.carve(lease);
        let mut rows_out = Vec::new();

        // The block solve: carried from λ₀ with ρ handed over, or cold at
        // k = 0 with its probe.
        for (j, column) in columns.iter().enumerate() {
            let begin = input.starts.as_ref().map(|(b, _)| &b[j]);
            let solved = block_solve(
                &mut block,
                held,
                &mut relaxed,
                manager,
                column,
                &diagonal,
                begin.map(|(o, c)| (o.as_slice(), c.as_slice())),
            )?;
            let ratio = match begin {
                Some((o, c)) => {
                    let ratio;
                    (ratio, staging) = start_ratio(
                        held,
                        &mut relaxed,
                        (column, &p.weights, &p.ci),
                        (o, c),
                        out.check.each_mut(),
                        staging,
                    )?;
                    ratio
                }
                None => 1.0,
            };
            let name = if begin.is_some() {
                "carried"
            } else {
                "block, cold"
            };
            rows_out.push(block_row(name, j, ratio, solved));
        }
        let rho = input
            .rho
            .unwrap_or_else(|| relaxed.rho().expect("the cold block solve's probe set ρ"));

        // The coupled PCG: cold, then from the carried (x, δ).
        let mut coupled_solve = |held: &mut Held<'_>,
                                 relaxed: &mut RelaxedHessian<'_, '_>,
                                 check: &mut [DeviceBuf<f64>; 4],
                                 system: &mut System,
                                 column: &Column|
         -> Result<coupled::Coupled> {
            let [x_o, x_c, y_o, y_c] = check;
            let staging = system.staging.take().expect("the system's staging");
            let (solved, back) = coupled::solve(
                &mut solver,
                held,
                (relaxed, manager),
                (&out.roots, &p.ci, &p.weights, &system.inverse),
                std::slice::from_ref(column),
                [
                    &mut system.b,
                    &mut system.x,
                    x_o,
                    x_c,
                    y_o,
                    y_c,
                    &mut system.overlap,
                ],
                staging,
            )?;
            system.staging = Some(back);
            Ok(solved)
        };
        for (j, column) in columns.iter().enumerate() {
            let (passes, waits, clock) = (manager.passes(), sync_meter().0, Instant::now());
            let c = coupled_solve(held, &mut relaxed, &mut out.check, &mut system, column)?;
            let mut lambda = c.lambda.into_iter().next().expect("one column");
            off_roots(&mut lambda.1, &p.ci, dim);
            rows_out.push(Row {
                name: "coupled, cold",
                column: j,
                start: 1.0,
                products: c.products,
                probe: 0,
                sigmas: c.sigmas,
                passes: manager.passes() - passes,
                waits: sync_meter().0 - waits,
                seconds: clock.elapsed().as_secs_f64(),
                lambda,
                residual: Residual::default(),
            });
        }
        if let Some((_, starts)) = &input.starts {
            for (j, (column, (o, c))) in columns.iter().zip(starts).enumerate() {
                let (passes, waits, clock) = (manager.passes(), sync_meter().0, Instant::now());
                let ((y_o, y_c), back) =
                    product(held, &mut relaxed, (o, c), out.check.each_mut(), staging)?;
                staging = back;
                let (corrected, ratio) = correction(column, (&y_o, &y_c), (&p.weights, &p.ci));
                let solved =
                    coupled_solve(held, &mut relaxed, &mut out.check, &mut system, &corrected)?;
                let (mut d_o, mut d_c) = solved.lambda.into_iter().next().expect("one column");
                d_o.iter_mut().zip(o).for_each(|(d, v)| *d += v);
                d_c.iter_mut().zip(c).for_each(|(d, v)| *d += v);
                off_roots(&mut d_c, &p.ci, dim);
                rows_out.push(Row {
                    name: "coupled_carried",
                    column: j,
                    start: ratio,
                    products: solved.products + 1,
                    probe: 0,
                    sigmas: solved.sigmas + 2 * roots,
                    passes: manager.passes() - passes,
                    waits: sync_meter().0 - waits,
                    seconds: clock.elapsed().as_secs_f64(),
                    lambda: (d_o, d_c),
                    residual: Residual::default(),
                });
            }
        }

        // The reference: the block solve from zero at 1e-10, last.
        let mut relaxed =
            relaxed.response_tolerance(response_tolerance_for(tightest(&reference_columns)));
        let mut reference = Vec::new();
        for column in &reference_columns {
            let solved = block_solve(
                &mut block,
                held,
                &mut relaxed,
                manager,
                column,
                &diagonal,
                None,
            )?;
            reference.push(solved);
        }

        // The harness's check of every λ on its own column.
        let [x_o, x_c, y_o, y_c] = &mut out.check;
        let mut reference_residuals = Vec::new();
        for (column, solved) in reference_columns.iter().zip(&reference) {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (column, &p.weights),
                (&solved.orbital, &solved.ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            reference_residuals.push(residual);
        }
        for row in &mut rows_out {
            (row.residual, staging) = unreduced(
                held,
                &mut relaxed,
                (&columns[row.column], &p.weights),
                (&row.lambda.0, &row.lambda.1),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
        }
        out.columns = columns;
        *OUTPUT.lock().unwrap() = Some((
            rows_out,
            reference_columns,
            reference,
            reference_residuals,
            rho,
        ));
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

/// Point `k`'s starts from point k − 1's `Carry`: each row's λ_{k−1}
/// transported by the MO overlap; the coupling's column (index 1) is
/// bilinear in roots 0 and 1.
#[allow(clippy::type_complexity, reason = "two λ₀ a column")]
fn starts(
    along: &[Along],
    k: usize,
    before: &[Carry],
) -> Result<Option<(Vec<(Vec<f64>, Vec<f64>)>, Vec<(Vec<f64>, Vec<f64>)>)>> {
    if k == 0 {
        return Ok(None);
    }
    let pair = |j: usize| (j == 1).then_some((0, 1));
    let carry = &before[k - 1];
    let moved = |lambda: &[(Vec<f64>, Vec<f64>)]| -> Result<Vec<(Vec<f64>, Vec<f64>)>> {
        (lambda.iter().enumerate())
            .map(|(j, (o, c))| transport(&along[k - 1], &along[k], (o, c), pair(j)))
            .collect()
    };
    Ok(Some((moved(&carry.block)?, moved(&carry.coupled)?)))
}

/// Point `k` of `along`'s H̃ on gpu0, then the rows from point k − 1's
/// `Carry` (`before`, k of them) and the reference, each λ checked by
/// [`unreduced`], in one plan.
///
/// # Errors
/// `InvalidConfig` for fewer than k earlier points or a transport's; the
/// bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(along: &[Along], k: usize, before: &[Carry]) -> Result<Point> {
    if before.len() < k || along.len() <= k {
        return Err(Error::config(format!(
            "coupled_carried: point {k} needs {k} earlier points' λ and ρ"
        )));
    }
    let point = &along[k].point;
    if fb_mcscf::zvector::rotating_pairs(&point.weights).any(|r| r) {
        return Err(Error::config(format!(
            "{}: the coupled solve takes no rotation rows, and weights {:?} rotate",
            point.name, point.weights
        )));
    }
    *INPUT.lock().unwrap() = Some(Input {
        starts: starts(along, k, before)?,
        rho: k.checked_sub(1).map(|j| before[j].rho),
    });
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
    dag.add(EriS).add(CoupledCarriedS);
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
    let o = plan.output(CoupledCarriedS);
    let (rows, reference_columns, reference, reference_residuals, rho) =
        OUTPUT.lock().unwrap().take().expect("the step's output");
    // The system's buffers, if `compute` never took them.
    drop(SYSTEM.lock().unwrap().take());
    Ok(Point {
        n_pairs,
        dim,
        build: o.build,
        columns: o.columns.clone(),
        reference_columns,
        reference,
        reference_residuals,
        rows,
        rho,
    })
}
