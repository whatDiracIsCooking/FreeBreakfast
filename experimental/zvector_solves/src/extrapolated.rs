//! The carried start extrapolated over two points, 2 λ₁′ − λ₀′ (#5414).
//!
//! Over #4853's points ([`crate::path`]), at each point x_k, three
//! physical columns (root 0's g_0 and root 1's g_1, each with no CI rows,
//! and the coupling's g^(01) at `nac::tolerance`: the CASSCF's stand-ins
//! for the step's two states' Lagrangians and their coupling), in one
//! process on one H̃:
//!
//! - **cold, 1e-10**: `BlockTenants::solve` from zero at the harness's
//!   [`TOLERANCE`], H̃'s response at `response_tolerance_for(1e-10)`. Its
//!   first call runs the point's probe; the reference λ of the bars.
//! - Then H̃'s response goes to `response_tolerance_for(1e-6)`, the
//!   carried step's (#4969), and each column is solved at [`LOOSE`] (the
//!   coupling at `nac::tolerance(1e-6, E_1 − E_0)`), with ρ the one H̃
//!   holds, so no row probes ("ρ carried as today"):
//!   - **cold, 1e-6**: from zero. At k = 0 it is what the next point
//!     carries;
//!   - **carried** (k ≥ 1): the production start (#4966, #4983),
//!     λ₀ = T_{k−1→k}(λ_{k−1}), handed to `BlockTenants::solve`'s `start`;
//!   - **extrapolated** (k ≥ 2): λ₀ = 2 T_{k−1→k}(λ_{k−1}) −
//!     T_{k−2→k}(λ_{k−2}), each point's λ transported straight to this
//!     geometry by [`transport`] (S at x_k, the MO overlap of the two
//!     frames, the roots' signs; the coupling's column also by s_0 s_1).
//!
//! λ_j is the carried row's final λ at point j (the cold 1e-6 one at
//! j = 0): what a trajectory at 1e-6 would have written. At k = 1 there is
//! one earlier point, so the extrapolated start is the carried one.
//! ‖r₀‖ / ‖b‖ is the harness's [`unreduced`] at λ₀ (not counted in the
//! row's costs), and every final λ is checked by it on the physical
//! column.
//!
//! The step is a copy of [`crate::carried`]'s (private there) to H̃, its
//! columns three, then this module's solves; its starts come in, and its
//! rows go out, through two statics.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use fb_basis::molecule::nuclear_repulsion_energy;
use fb_ci::rdm;
use fb_ci::sigma::Layout as CiLayout;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Error, Result, Status};
use fb_core_gpu::budget::{Backing, Budget, Caps, Lease, Ledger};
use fb_core_gpu::device::{DeviceSlice, part, part_mut};
use fb_core_gpu::flow::{
    Dag, Demands, Executor, Held, Locks, Placement, Plan, Slot, Step, StepStreams, View,
    WriteScratch,
};
use fb_integrals::df_eri::{ActiveSpaceInto, EriDims, EriManager, PassSize};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::nac;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, ResponseCounts};
use fb_mcscf::zvector::{BlockTenants, Lambda, response_tolerance_for};

use crate::coupled;
use crate::coupled_carried::{
    DENOMINATOR_FLOOR, DIAGONAL_FLOOR, System, correction, laid, off_roots, product, system,
};
use crate::path::{Along, transport};
use crate::{
    Column, EriS, PROBE_LINES, PointOutput, PointS, RING, Residual, Run, Shared, Solved, TOLERANCE,
    download, norm, unreduced, upload,
};

/// The carried step's `response_tolerance` (#4969).
pub const LOOSE: f64 = 1e-6;

/// A λ a physical column: its orbital rows and CI rows, the solve's
/// coordinates.
pub type Lambdas = Vec<(Vec<f64>, Vec<f64>)>;

/// The coupled PCG's row from the extrapolated start (#5982).
pub const COUPLED_EXTRAPOLATED: &str = "coupled, extrapolated λ₀";

/// One row: a column solved from a start at [`LOOSE`].
#[derive(Clone)]
pub struct Row {
    /// "cold, 1e-6", "carried", "extrapolated" or
    /// [`COUPLED_EXTRAPOLATED`]. The last's products are of the coupled
    /// operator (a J/K pass and two sigmas a root, r₀'s among them), the
    /// others' of H̃.
    pub name: &'static str,
    /// The physical column's index: 0 g_0, 1 g_1, 2 g^(01).
    pub column: usize,
    /// ‖r₀‖ / ‖b‖ at the start, 1 from zero.
    pub start: f64,
    /// The final λ and what the call cost.
    pub solved: Solved,
    /// The harness's unreduced residual at the final λ.
    pub residual: Residual,
    /// The tolerance it was solved to.
    pub tolerance: f64,
}

/// A point's run: the cold 1e-10 columns (the reference) and the rows.
pub struct Extrapolated {
    pub n_pairs: usize,
    pub dim: usize,
    pub build: (usize, f64),
    pub columns: Vec<Column>,
    pub cold: Vec<Solved>,
    pub residuals: Vec<Residual>,
    pub rows: Vec<Row>,
}

/// The step's input: the named starts, a λ₀ a column each.
static INPUT: Mutex<Option<Vec<(&'static str, Lambdas)>>> = Mutex::new(None);
static OUTPUT: Mutex<Option<Vec<Row>>> = Mutex::new(None);
/// The coupled PCG's buffers, made in `mem_budget`.
static SYSTEM: Mutex<Option<System>> = Mutex::new(None);

/// The harness's [`crate::baseline`] from `start`, if given: one
/// `BlockTenants::solve` call, its costs metered. Its probe's products
/// are 0 when H̃ holds a ρ (the reused line).
fn solve(
    block: &mut BlockTenants<'_>,
    held: &mut Held<'_>,
    relaxed: &mut RelaxedHessian<'_, '_>,
    manager: &EriManager,
    (column, diagonal): (&Column, &[f64]),
    start: Option<&(Vec<f64>, Vec<f64>)>,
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
    let began = Instant::now();
    solved.rho = block.solve(
        held,
        relaxed,
        (&column.orbital, &column.ci, &[]),
        diagonal,
        column.tolerance,
        None,
        start.map(|(o, c)| (o.as_slice(), c.as_slice(), &[][..])),
        &mut Lambda {
            orbital: &mut solved.orbital,
            ci: &mut solved.ci,
            theta: &mut [],
            products: &mut products,
            residuals: &mut reported,
        },
    )?;
    solved.seconds = began.elapsed().as_secs_f64();
    solved.waits = fb_core_gpu::device::sync_meter().0 - waits;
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
    let lines = std::mem::take(&mut *PROBE_LINES.lock().unwrap());
    solved.probe = match lines.last() {
        Some(line) if line.contains("reused") => 0,
        Some(line) => line
            .split("after ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|n| n.parse().ok())
            .ok_or_else(|| Error::numerical(format!("no products in '{line}'")))?,
        None => return Err(Error::numerical("no probe column's line")),
    };
    solved.products = products[0];
    solved.reported = reported[0];
    Ok(solved)
}

/// [`crate::carried`]'s step, its three physical columns, then this
/// module's rows on the same H̃.
#[derive(Clone, Copy)]
struct ExtrapolatedS;

impl Step<Run> for ExtrapolatedS {
    const NAME: &'static str = "extrapolated";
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

    #[allow(
        clippy::too_many_lines,
        reason = "the harness's point, then the variants"
    )]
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

        // g_0 at root 0's RDMs (read back first), g_1 at root 1's, g^(01)
        // at the pair's symmetrized transition RDMs, then the Fock at the
        // weighted RDMs, H's.
        let mut one_hot = vec![0.0; roots];
        one_hot[1] = 1.0;
        let mut zero_hot = vec![0.0; roots];
        zero_hot[0] = 1.0;
        let len = out.rdm_scratch.len();
        let mut g0 = Vec::new();
        for what in [3, 0, 1, 2] {
            let gpu = held.gpu(0);
            let (gamma, gamma2) = (
                &mut part_mut(&mut out.gamma, 0, a * a),
                &mut part_mut(&mut out.gamma2, 0, a.pow(4)),
            );
            let scratch = &mut part_mut(&mut out.rdm_scratch, 0, len);
            let vectors = part(&out.roots, 0, rows);
            match what {
                0 | 3 => rdm::rdm12(
                    gpu,
                    (&t.sets.0, &t.sets.1),
                    CiLayout::Full,
                    if what == 0 { &one_hot } else { &zero_hot },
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
                0 | 3 => gpu.stream().copy_device(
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
            if what == 3 {
                (g0, staging) = download(held, &out.gradients, count, staging)?;
            }
        }
        let (gradients, back) = download(held, &out.gradients, 2 * count, staging)?;
        staging = back;

        // The three physical columns, in the energy's rows.
        let (g1, g01) = gradients.split_at(count);
        let gap = p.energies[1] - p.energies[0];
        out.columns = vec![
            Column {
                name: "g_0, no CI rows",
                orbital: g0,
                ci: vec![0.0; rows],
                tolerance: TOLERANCE,
            },
            Column {
                name: "g_1, no CI rows",
                orbital: g1.to_vec(),
                ci: vec![0.0; rows],
                tolerance: TOLERANCE,
            },
            Column {
                name: "coupling g^(01)",
                orbital: g01.to_vec(),
                ci: vec![0.0; rows],
                tolerance: nac::tolerance(TOLERANCE, gap),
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

        // Cold at 1e-10, a physical column each: the first call probes.
        let starts = INPUT.lock().unwrap().take().expect("the step's input");
        let mut block = block.carve(lease);
        for column in &out.columns {
            let solved = solve(
                &mut block,
                held,
                &mut relaxed,
                manager,
                (column, &diagonal),
                None,
            )?;
            out.solved.push(solved);
        }
        let [x_o, x_c, y_o, y_c] = &mut out.check;
        for (column, solved) in out.columns.iter().zip(&out.solved) {
            let residual;
            (residual, staging) = unreduced(
                held,
                &mut relaxed,
                (column, &p.weights),
                (&solved.orbital, &solved.ci),
                [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                staging,
            )?;
            out.residuals.push(residual);
        }

        // At the carried step's tolerance, ρ the one H̃ now holds.
        let mut relaxed = relaxed.response_tolerance(response_tolerance_for(LOOSE));
        let loose: Vec<Column> = (out.columns.iter())
            .map(|c| Column {
                tolerance: if c.name.starts_with("coupling") {
                    nac::tolerance(LOOSE, gap)
                } else {
                    LOOSE
                },
                ..c.clone()
            })
            .collect();
        let mut named: Vec<(&'static str, Option<&Lambdas>)> = vec![("cold, 1e-6", None)];
        named.extend(starts.iter().map(|(name, l)| (*name, Some(l))));
        let mut rows_out = Vec::new();
        for (name, lambdas) in named {
            for (j, column) in loose.iter().enumerate() {
                let start = lambdas.map(|l| &l[j]);
                let ratio = match start {
                    Some((o, c)) => {
                        let at;
                        (at, staging) = unreduced(
                            held,
                            &mut relaxed,
                            (column, &p.weights),
                            (o, c),
                            [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                            staging,
                        )?;
                        at.total / norm(&column.orbital)
                    }
                    None => 1.0,
                };
                let solved = solve(
                    &mut block,
                    held,
                    &mut relaxed,
                    manager,
                    (column, &diagonal),
                    start,
                )?;
                let residual;
                (residual, staging) = unreduced(
                    held,
                    &mut relaxed,
                    (column, &p.weights),
                    (&solved.orbital, &solved.ci),
                    [&mut *x_o, &mut *x_c, &mut *y_o, &mut *y_c],
                    staging,
                )?;
                rows_out.push(Row {
                    name,
                    column: j,
                    start: ratio,
                    solved,
                    residual,
                    tolerance: column.tolerance,
                });
            }
        }

        // The coupled PCG from the extrapolated λ₀ (#5982), as
        // `coupled_carried`'s row from its carried one: r₀ = b + A λ₀ by
        // one `apply_coupled`, its CI rows off every root, `A Δ = −r₀`
        // from zero to the column's stop, λ = λ₀ + Δ. Its preconditioner
        // (`coupled`'s) is built outside the row's costs.
        let mut system = SYSTEM.lock().unwrap().take().expect("the system's buffers");
        if let Some((_, lambdas)) = starts.iter().find(|(name, _)| *name == "extrapolated") {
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
            let (pcg, _) = laid(s)?;
            let mut solver = pcg.carve(lease);
            for (j, (column, (o, c))) in loose.iter().zip(lambdas).enumerate() {
                let (passes, waits, clock) = (
                    manager.passes(),
                    fb_core_gpu::device::sync_meter().0,
                    Instant::now(),
                );
                let ((y_o, y_c), back) =
                    product(held, &mut relaxed, (o, c), out.check.each_mut(), staging)?;
                staging = back;
                let (corrected, ratio) = correction(column, (&y_o, &y_c), (&p.weights, &p.ci));
                let [x_o, x_c, y_o, y_c] = &mut out.check;
                let back = system.staging.take().expect("the system's staging");
                let (delta, back) = coupled::solve(
                    &mut solver,
                    held,
                    (&mut relaxed, manager),
                    (&out.roots, &p.ci, &p.weights, &system.inverse),
                    std::slice::from_ref(&corrected),
                    [
                        &mut system.b,
                        &mut system.x,
                        x_o,
                        x_c,
                        y_o,
                        y_c,
                        &mut system.overlap,
                    ],
                    back,
                )?;
                system.staging = Some(back);
                let (mut d_o, mut d_c) = delta.lambda.into_iter().next().expect("one column");
                d_o.iter_mut().zip(o).for_each(|(d, v)| *d += v);
                d_c.iter_mut().zip(c).for_each(|(d, v)| *d += v);
                off_roots(&mut d_c, &p.ci, dim);
                let solved = Solved {
                    orbital: d_o,
                    ci: d_c,
                    products: delta.products + 1,
                    counts: ResponseCounts {
                        solve_sigmas: delta.sigmas + 2 * roots,
                        ..ResponseCounts::default()
                    },
                    passes: manager.passes() - passes,
                    waits: fb_core_gpu::device::sync_meter().0 - waits,
                    seconds: clock.elapsed().as_secs_f64(),
                    ..Solved::default()
                };
                let residual;
                (residual, staging) = unreduced(
                    held,
                    &mut relaxed,
                    (column, &p.weights),
                    (&solved.orbital, &solved.ci),
                    out.check.each_mut(),
                    staging,
                )?;
                rows_out.push(Row {
                    name: COUPLED_EXTRAPOLATED,
                    column: j,
                    start: ratio,
                    solved,
                    residual,
                    tolerance: column.tolerance,
                });
            }
        }
        drop(system);
        *OUTPUT.lock().unwrap() = Some(rows_out);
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

/// The starts at point `k` of `along` from the earlier points' λ
/// (`before`, k of them): none at k = 0; "carried", T_{k−1→k}(λ_{k−1}),
/// from k = 1; and "extrapolated", 2 T_{k−1→k}(λ_{k−1}) −
/// T_{k−2→k}(λ_{k−2}), from k = 2. The coupling's column (index 2) is
/// bilinear in roots 0 and 1.
///
/// # Errors
/// A transport's.
fn starts(along: &[Along], k: usize, before: &[Lambdas]) -> Result<Vec<(&'static str, Lambdas)>> {
    let mut out = Vec::new();
    if k == 0 {
        return Ok(out);
    }
    let pair = |j: usize| (j == 2).then_some((0, 1));
    let carry = |from: usize| -> Result<Lambdas> {
        (before[from].iter().enumerate())
            .map(|(j, (o, c))| transport(&along[from], &along[k], (o, c), pair(j)))
            .collect()
    };
    let first = carry(k - 1)?;
    if k >= 2 {
        let second = carry(k - 2)?;
        let extrapolated = (first.iter().zip(&second))
            .map(|((o1, c1), (o0, c0))| {
                (
                    o1.iter().zip(o0).map(|(a, b)| 2.0 * a - b).collect(),
                    c1.iter().zip(c0).map(|(a, b)| 2.0 * a - b).collect(),
                )
            })
            .collect();
        out.push(("carried", first));
        out.push(("extrapolated", extrapolated));
    } else {
        out.push(("carried", first));
    }
    Ok(out)
}

/// Point `k` of `along`'s H̃ built on gpu0, its three physical columns
/// cold at 1e-10, then at [`LOOSE`] cold and from the starts carried from
/// the earlier points' λ (`before`, k of them), each λ checked by
/// [`unreduced`], in one plan.
///
/// # Errors
/// `InvalidConfig` for fewer than k earlier points or a transport's; the
/// bases', the caps', the plan's budget and execution.
///
/// # Panics
/// If the runtime's library mismatches.
pub fn run(along: &[Along], k: usize, before: &[Lambdas]) -> Result<Extrapolated> {
    if before.len() < k || along.len() <= k {
        return Err(Error::config(format!(
            "extrapolated: point {k} needs {k} earlier points' λ"
        )));
    }
    *INPUT.lock().unwrap() = Some(starts(along, k, before)?);
    let point = &along[k].point;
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
    dag.add(EriS).add(ExtrapolatedS);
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
    let o = plan.output(ExtrapolatedS);
    let rows = OUTPUT.lock().unwrap().take().expect("the step's output");
    Ok(Extrapolated {
        n_pairs,
        dim,
        build: o.build,
        columns: o.columns.clone(),
        cold: o.solved.clone(),
        residuals: o.residuals.clone(),
        rows,
    })
}
