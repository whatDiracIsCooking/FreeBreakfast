//! The coordinates' stacks (the parent's doc): [`stacks`] over the runs of
//! atoms, a run's tangents ([`run_tangents`]) taken into the coordinates
//! ([`accumulate_run`]), then ċ, λ_o and κ_nr there ([`in_coordinates`]).

use std::ops::Range;

use fb_core::error_handling::{Result, Status};
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_mcscf::derivative;
use fb_mrpt::nevpt2::divisions::{Order, rotations};
use fb_mrpt::nevpt2::hessian::accumulate;
use fb_mrpt::nevpt2::hessian_tangents::{qd_tangents, tangents};

use super::super::tenants::RUN;
use super::{At, Cartesian, Fitted, Found, Lens};
use crate::steps::GPU0;
use crate::steps::nevpt2::response::order;

/// [`stacks`]' scratch on gpu0: a run's integrals (h^x, τ^x, W^x), a
/// run's Cartesian tangents (ḣ, κ and, of a QD state, ċ), the tangents'
/// host end and their work.
pub(in crate::steps::nevpt2::hessian) struct Scratch<'a, 'l, D> {
    h_run: &'a mut D,
    tau_run: &'a mut D,
    w_run: &'a mut D,
    h_chunk: &'a mut D,
    k_chunk: &'a mut D,
    c_chunk: &'a mut D,
    end: &'a mut Option<PinnedScratch<'l, f64>>,
    work: &'a mut D,
}

impl<'a, 'l, D> Scratch<'a, 'l, D> {
    /// The scratch over the layout's `run` spans and its `chunk` ones but
    /// Ḃ's ([`Fitted::Whole`]'s), in their order.
    pub(in crate::steps::nevpt2::hessian) fn of(
        [h_run, tau_run, w_run]: [&'a mut D; 3],
        [h_chunk, k_chunk, c_chunk]: [&'a mut D; 3],
        end: &'a mut Option<PinnedScratch<'l, f64>>,
        work: &'a mut D,
    ) -> Self {
        Self {
            h_run,
            tau_run,
            w_run,
            h_chunk,
            k_chunk,
            c_chunk,
            end,
            work,
        }
    }
}

/// The coordinates' stacks [`stacks`] fills, k columns each, and Q's rows
/// on gpu0 that take a Cartesian into them.
pub(in crate::steps::nevpt2::hessian) struct Stacks<'a, D> {
    pub(in crate::steps::nevpt2::hessian) q_t: Part<'a, f64>,
    pub(in crate::steps::nevpt2::hessian) h_dot: &'a mut D,
    pub(in crate::steps::nevpt2::hessian) fitted: Fitted<'a, D>,
    pub(in crate::steps::nevpt2::hessian) kappa: &'a mut D,
    pub(in crate::steps::nevpt2::hessian) kappa_nr: &'a mut D,
    pub(in crate::steps::nevpt2::hessian) c_dot: &'a mut D,
    pub(in crate::steps::nevpt2::hessian) lambda_q: &'a mut D,
}

/// The coordinates' stacks (the step's doc, stage 2): t_x a run of atoms
/// at a time, [`derivative::Tenants::integrals`]' (h^x, τ^x, W^x) into
/// `run`, then [`tangents`] at λ^x into the Cartesian `chunk`, each run
/// taken into `(h_dot, kappa)`'s k columns and [`Fitted`]'s by
/// [`accumulate`] at Q (`q_t`, Q's rows on gpu0); then ċ and λ_o in the coordinates from the
/// Cartesian CP columns, κ_nr unpacked from the latter. Of a QD state the
/// tangents are [`qd_tangents`]' over every root, κ_oo at f^SA along the
/// run's weight slot too where there is one, θ every pair's, and ċ the
/// run's, taken into the coordinates as ḣ is. It hands
/// back what it [`Found`], κ_oo left 0 at a pair PC's rule recorded (none
/// under SC).
///
/// # Errors
/// The derivative's, the tangents' (`Numerical` for a degenerate inactive
/// pair SC refuses, naming the Cartesian), in a QD cubic's run
/// [`rotations`]' (`Numerical` for a θ past 1 per bohr), the gemms', the
/// zeros' and the unpacks' failures.
pub(in crate::steps::nevpt2::hessian) fn stacks<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    walk: &mut derivative::Tenants<'_>,
    point: &At<'_>,
    cartesian: &Cartesian<'_>,
    mut scratch: Scratch<'_, '_, D>,
    mut stacks: Stacks<'_, D>,
) -> Result<Found> {
    let (shared, dims) = (point.shared, &point.shared.dims);
    let lens = Lens::of(point, &stacks.q_t);
    let Lens {
        m2,
        qm2,
        count,
        dim,
        coords,
        ..
    } = lens;
    {
        let stream = held.gpu(GPU0).stream();
        let zero = |stack: &mut D, len: usize| stream.zero(&mut part_mut(stack, 0, len));
        match &mut stacks.fitted {
            Fitted::Whole { b_dot, .. } => zero(b_dot, coords * qm2)?,
            Fitted::Batch { w, width, t } => {
                zero(w, *width * qm2)?;
                zero(t, coords * m2)?;
            }
        }
        zero(stacks.h_dot, coords * m2)?;
        zero(stacks.kappa, coords * m2)?;
        zero(stacks.c_dot, coords * dim)?;
        zero(stacks.lambda_q, coords * count)?;
    }
    let mut found = Found {
        max_kappa_oo: 0.0,
        degenerate: Vec::new(),
        theta: Vec::new(),
        max_theta: 0.0,
    };
    for run in chunk_ranges(0..dims.n_atom, RUN) {
        let (first, k) = (3 * run.start, 3 * run.len());
        let block = first * m2..(first + k) * m2;
        walk.integrals(
            point.manager,
            (&dims.eri, (&shared.basis, point.aux)),
            held,
            run,
            (&cartesian.ao.0[block.clone()], &cartesian.ao.1[block]),
            cartesian.m1,
            cartesian.c,
            (
                &mut part_mut(scratch.h_run, 0, k * m2),
                &mut part_mut(scratch.tau_run, 0, k * m2),
                &mut part_mut(scratch.w_run, 0, k * qm2),
            ),
        )?;
        let columns = first..first + k;
        run_tangents(
            held,
            point,
            cartesian,
            &mut scratch,
            &mut stacks,
            columns.clone(),
            &mut found,
        )?;
        accumulate_run(held, lens, &scratch, &mut stacks, columns)?;
    }
    // The cubic's bound, where every pair's θ is first formed.
    if let (Some((weights, _)), Some(Order::Cubic)) = (point.qd, order(&shared.config)) {
        rotations(&found.theta, weights.len())?;
    }
    in_coordinates(held, point, cartesian, lens, &mut stacks)?;
    Ok(found)
}

/// The Cartesian tangents of the run's `columns` into the chunk, what
/// they found into `found`; of a QD state [`qd_tangents`]' over every
/// root, its ċ taken into the coordinates, else [`tangents`]'.
fn run_tangents<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    point: &At<'_>,
    cartesian: &Cartesian<'_>,
    scratch: &mut Scratch<'_, '_, D>,
    stacks: &mut Stacks<'_, D>,
    columns: Range<usize>,
    found: &mut Found,
) -> Status {
    let At {
        f,
        pc,
        point_mo,
        strings,
        vector,
        qd,
        ..
    } = *point;
    let lens = Lens::of(point, &stacks.q_t);
    let Lens {
        m2,
        qm2,
        x,
        count,
        dim,
        coords,
    } = lens;
    let (first, k) = (columns.start, columns.len());
    let (lambda_o, lambda_c) = cartesian.lambda;
    let rotating = match qd {
        Some(_) => cartesian.theta.len() / x,
        None => 0,
    };
    let runs = (
        part(&*scratch.h_run, 0, k * m2),
        part(&*scratch.tau_run, 0, k * m2),
    );
    let (q_t, w_run) = (stacks.q_t, &mut *scratch.w_run);
    let b_run = (stacks.fitted).slab(held, lens, q_t, first..first + k, w_run, runs.1)?;
    let columns = (
        part(&lambda_o, first * count, k * count),
        part(&lambda_c, first * dim, k * dim),
    );
    if let Some((weights, energies)) = qd {
        let got = qd_tangents(
            held.gpu(GPU0),
            f,
            (weights, energies),
            point_mo,
            strings,
            &vector,
            runs,
            (
                columns.0,
                columns.1,
                &cartesian.theta[first * rotating..(first + k) * rotating],
                (cartesian.w_dot).map(|w| &w[first * weights.len()..(first + k) * weights.len()]),
            ),
            (first, pc),
            (
                &mut part_mut(scratch.h_chunk, 0, k * m2),
                &mut part_mut(b_run, 0, k * qm2),
                &mut part_mut(scratch.c_chunk, 0, k * dim),
                &mut part_mut(scratch.k_chunk, 0, k * m2),
            ),
            scratch.end,
            scratch.work,
        )?;
        found.degenerate.extend(got.inactive.degenerate);
        found.max_kappa_oo = found.max_kappa_oo.max(got.inactive.max_kappa_oo);
        found.max_theta = found.max_theta.max(got.max_theta);
        found.theta.extend(got.theta);
        let into = &mut part_mut(stacks.c_dot, 0, coords * dim);
        let chunk = part(&*scratch.c_chunk, 0, k * dim);
        accumulate(
            held.gpu(GPU0),
            (stacks.q_t, x),
            (first, k),
            (chunk, dim),
            into,
        )?;
    } else {
        let got = tangents(
            held.gpu(GPU0),
            f,
            point_mo,
            strings,
            &vector,
            runs,
            columns,
            (first, pc),
            (
                &mut part_mut(scratch.h_chunk, 0, k * m2),
                &mut part_mut(b_run, 0, k * qm2),
                &mut part_mut(scratch.k_chunk, 0, k * m2),
            ),
            scratch.end,
            scratch.work,
        )?;
        found.degenerate.extend(got.degenerate);
        found.max_kappa_oo = found.max_kappa_oo.max(got.max_kappa_oo);
    }
    Ok(())
}

/// The run's chunk of ḣ, κ and Ḃ, or of T its κ, taken into the
/// coordinates' stacks at Q, [`accumulate`] each.
fn accumulate_run<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    lens: Lens,
    scratch: &Scratch<'_, '_, D>,
    stacks: &mut Stacks<'_, D>,
    columns: Range<usize>,
) -> Status {
    let Lens {
        m2, qm2, x, coords, ..
    } = lens;
    let (first, k, q_t) = (columns.start, columns.len(), stacks.q_t);
    let gpu = held.gpu(GPU0);
    let fitted = match &mut stacks.fitted {
        Fitted::Whole { b_dot, chunk } => (&**chunk, qm2, &mut **b_dot),
        Fitted::Batch { t, .. } => (&*scratch.k_chunk, m2, &mut **t),
    };
    for (chunk, rows, stack) in [
        (&*scratch.h_chunk, m2, &mut *stacks.h_dot),
        fitted,
        (&*scratch.k_chunk, m2, &mut *stacks.kappa),
    ] {
        let into = &mut part_mut(stack, 0, coords * rows);
        accumulate(
            gpu,
            (q_t, x),
            (first, k),
            (part(chunk, 0, k * rows), rows),
            into,
        )?;
    }
    Ok(())
}

/// ċ (one root's) and λ_o in the coordinates from the Cartesian CP
/// columns, and κ_nr unpacked from the latter.
fn in_coordinates<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    point: &At<'_>,
    cartesian: &Cartesian<'_>,
    lens: Lens,
    stacks: &mut Stacks<'_, D>,
) -> Status {
    let Lens {
        m2,
        x,
        count,
        dim,
        coords,
        ..
    } = lens;
    let ((lambda_o, lambda_c), q_t) = (cartesian.lambda, stacks.q_t);
    let gpu = held.gpu(GPU0);
    // A QD state's ċ is the tangents' own, ξ with θ's rotations, taken in
    // the walk above.
    if point.qd.is_none() {
        let into = &mut part_mut(stacks.c_dot, 0, coords * dim);
        accumulate(gpu, (q_t, x), (0, x), (lambda_c, dim), into)?;
    }
    let into = &mut part_mut(stacks.lambda_q, 0, coords * count);
    accumulate(gpu, (q_t, x), (0, x), (lambda_o, count), into)?;
    for i in 0..coords {
        let column = part(&*stacks.lambda_q, i * count, count);
        point
            .pairs
            .unpack(gpu, &column, &mut part_mut(stacks.kappa_nr, i * m2, m2))?;
    }
    Ok(())
}
