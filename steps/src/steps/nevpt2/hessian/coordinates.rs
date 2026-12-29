//! `nevpt2_hessian_response`'s tangents in the coordinates (the step's
//! doc, stage 2; `docs/nevpt2_hessian.md`, "The single-state assembly",
//! **Coordinates**), in a module of its own beside the step's body, which
//! would pass its length's cap with it: Q from `[hessian] coordinates`,
//! the stacks of t_i = Σ_x Q_ix t_x a run of atoms at a time, and the parts
//! the coordinates' stacks give brought back to Cartesians, Qᵀ P Q.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core::primitives::chunk_ranges;
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::derivative;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::divisions::{Order, rotations};
use fb_mrpt::nevpt2::hessian::{Coordinates, accumulate};
use fb_mrpt::nevpt2::hessian_tangents::{Degenerate, qd_tangents, tangents};

use super::tenants::RUN;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::hessian::sum::Hessian;
use crate::steps::nevpt2::response::order;

/// Q from `[hessian] coordinates`, its k rows each a coordinate over the
/// `3 n_atom` Cartesians, k at most `3 n_atom`, and whether the key gave
/// it; without the key Q is the identity, the parts already Cartesian.
///
/// # Errors
/// [`Coordinates::new`]'s: `InvalidConfig` for rows the config's check
/// passed and that are not orthonormal to its 1e-10.
pub(super) fn coordinates(shared: &Shared) -> Result<(Coordinates, bool)> {
    let x = 3 * shared.dims.n_atom;
    let Some(rows) = &shared.options::<Hessian<crate::Scf>>().coordinates else {
        return Ok((Coordinates::cartesian(x), false));
    };
    let q: Vec<f64> = rows.iter().flatten().copied().collect();
    Ok((Coordinates::new(q, x)?, true))
}

/// The parts the coordinates' stacks give back in Cartesians at Q (the
/// parent module's "The coordinates"): `parts`' `x × x` row-major slots,
/// each holding its `k × k` part in the coordinates in its first `k²`,
/// become Qᵀ P Q each ([`Coordinates::to_cartesian`]). Row-major in and
/// out, as P read column-major is Pᵀ and Qᵀ Pᵀ Q is (Qᵀ P Q)ᵀ.
pub(super) fn to_cartesian(q: &Coordinates, parts: &mut [f64]) {
    let x = q.rows().len() / q.k().max(1);
    let k = q.k();
    for slot in parts.chunks_exact_mut(x * x) {
        let cartesian = q.to_cartesian(&slot[..k * k]);
        slot.copy_from_slice(&cartesian);
    }
}

/// Π = QᵀQ, `x × x`, where `[hessian] coordinates` gives fewer than
/// `x = 3 n_atom` rows: the projector onto the rows' span, which
/// the sum takes every Cartesian part into (the parent module's
/// "The coordinates"); `None` otherwise, where Π is the identity.
pub(in crate::steps::nevpt2) fn projector(shared: &Shared) -> Option<Vec<f64>> {
    let x = 3 * shared.dims.n_atom;
    let rows = shared
        .options::<Hessian<crate::Scf>>()
        .coordinates
        .as_ref()?;
    (rows.len() < x).then(|| {
        (0..x * x)
            .map(|at| rows.iter().map(|r| r[at / x] * r[at % x]).sum())
            .collect()
    })
}

/// Π P Π of an `x × x` part `p` at the projector `pi` ([`projector`]'s),
/// in place: either order, as Π is symmetric.
pub(super) fn project(pi: &[f64], p: &mut [f64]) {
    let x = pi.len().isqrt();
    #[expect(clippy::disallowed_macros, reason = "Π P, x × x on the host")]
    let mut pp = vec![0.0; x * x];
    for i in 0..x {
        for j in 0..x {
            pp[i * x + j] = (0..x).map(|l| pi[i * x + l] * p[l * x + j]).sum();
        }
    }
    for i in 0..x {
        for j in 0..x {
            p[i * x + j] = (0..x).map(|l| pp[i * x + l] * pi[l * x + j]).sum();
        }
    }
}

/// The point the tangents are taken at: the functional, h and B over
/// every orbital, the strings and the root (every root of a QD state's
/// average), whether the tangents take PC's degenerate-pair rule, and of
/// a QD state the roots' weights and energies.
#[derive(Clone, Copy)]
pub(super) struct At<'a> {
    pub(super) f: &'a Functional,
    pub(super) pc: bool,
    pub(super) point_mo: (Part<'a, f64>, Part<'a, f64>),
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) vector: Part<'a, f64>,
    pub(super) qd: Option<(&'a [f64], &'a [f64])>,
}

/// What [`stacks`] found beside the stacks: the largest |κ_oo| over the
/// Cartesians, the degenerate pairs PC's rule recorded along each, and of
/// a QD state every Cartesian's rotation of every pair of roots
/// ([`QdResponse::theta`]'s layout) and the largest |θ|.
///
/// [`QdResponse::theta`]: fb_mrpt::nevpt2::hessian_tangents::QdResponse::theta
pub(super) struct Found {
    pub(super) max_kappa_oo: f64,
    pub(super) degenerate: Vec<Degenerate>,
    pub(super) theta: Vec<f64>,
    pub(super) max_theta: f64,
}

/// The derivative's integrals and the CP columns of the Cartesians, in
/// the call's order.
pub(super) struct Cartesian<'a> {
    /// S^x and h^x on the host, every Cartesian's AO blocks.
    pub(super) ao: (&'a [f64], &'a [f64]),
    pub(super) m1: Part<'a, f64>,
    pub(super) c: Part<'a, f64>,
    /// λ_o and λ_c on gpu0, the packed pairs and the determinants (every
    /// root's) a Cartesian.
    pub(super) lambda: (Part<'a, f64>, Part<'a, f64>),
    /// Of a QD state, the CP solve's Θ on the host, the rotating pairs' a
    /// Cartesian; empty otherwise.
    pub(super) theta: &'a [f64],
    /// Of a QD state at dynamic weights, the weight slot ẇ^x on the host,
    /// `n` roots a Cartesian at `r + n x`, which κ_oo's f^SA tangent takes
    /// (`docs/nevpt2_hessian.md`, "Dynamic weights"); `None` otherwise.
    pub(super) w_dot: Option<&'a [f64]>,
}

/// The coordinates' stacks (the step's doc, stage 2): t_x a run of atoms
/// at a time, [`derivative::Tenants::integrals`]' (h^x, τ^x, W^x) into
/// `run`, then [`tangents`] at λ^x into the Cartesian `chunk`, each run
/// taken into `(h_dot, b_dot, kappa)`'s k columns by [`accumulate`] at Q
/// (`q_t`, Q's rows on gpu0); then ċ and λ_o in the coordinates from the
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
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's pass, the point, the Cartesians, Q, the run's spans and the stacks"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one walk over the runs of atoms, filling every stack from the same integrals"
)]
pub(super) fn stacks<'h, D: DeviceSliceMut<f64>>(
    (manager, shared, aux): (&EriManager, &Shared, &BasisSet),
    held: &mut Held<'_>,
    walk: &mut derivative::Tenants<'_>,
    point: &At<'_>,
    cartesian: &Cartesian<'_>,
    (q_t, pairs): (Part<'_, f64>, &Pairs),
    ([h_run, tau_run, w_run], [h_chunk, b_chunk, k_chunk, c_chunk]): ([&mut D; 3], [&mut D; 4]),
    [h_dot, b_dot, kappa, kappa_nr, c_dot, lambda_q]: [&mut D; 6],
    end: &mut Option<PinnedScratch<'h, f64>>,
    work: &mut D,
) -> Result<Found> {
    let At {
        f,
        pc,
        point_mo,
        strings,
        vector,
        qd,
    } = *point;
    let dims = &shared.dims;
    let (n_atom, m, q) = (dims.n_atom, dims.n_ao, dims.eri.n_aux);
    let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
    let (count, dim) = (pairs.count(), vector.len());
    // The coordinates' count, k: Qᵀ is x × k.
    let coords = q_t.len() / x;
    let (lambda_o, lambda_c) = cartesian.lambda;
    {
        let stream = held.gpu(GPU0).stream();
        for (stack, len) in [(&mut *h_dot, m2), (&mut *b_dot, qm2), (&mut *kappa, m2)] {
            stream.zero(&mut part_mut(stack, 0, coords * len))?;
        }
        for (stack, len) in [(&mut *c_dot, dim), (&mut *lambda_q, count)] {
            stream.zero(&mut part_mut(stack, 0, coords * len))?;
        }
    }
    let mut found = Found {
        max_kappa_oo: 0.0,
        degenerate: Vec::new(),
        theta: Vec::new(),
        max_theta: 0.0,
    };
    let rotating = match qd {
        Some(_) => cartesian.theta.len() / x,
        None => 0,
    };
    for run in chunk_ranges(0..n_atom, RUN) {
        let (first, k) = (3 * run.start, 3 * run.len());
        let block = first * m2..(first + k) * m2;
        walk.integrals(
            manager,
            (&dims.eri, (&shared.basis, aux)),
            held,
            run,
            (&cartesian.ao.0[block.clone()], &cartesian.ao.1[block]),
            cartesian.m1,
            cartesian.c,
            (
                &mut part_mut(h_run, 0, k * m2),
                &mut part_mut(tau_run, 0, k * m2),
                &mut part_mut(w_run, 0, k * qm2),
            ),
        )?;
        let runs = (
            part(&*h_run, 0, k * m2),
            part(&*tau_run, 0, k * m2),
            part(&*w_run, 0, k * qm2),
        );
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
                    (cartesian.w_dot)
                        .map(|w| &w[first * weights.len()..(first + k) * weights.len()]),
                ),
                (first, pc),
                (
                    &mut part_mut(h_chunk, 0, k * m2),
                    &mut part_mut(b_chunk, 0, k * qm2),
                    &mut part_mut(c_chunk, 0, k * dim),
                    &mut part_mut(k_chunk, 0, k * m2),
                ),
                end,
                work,
            )?;
            found.degenerate.extend(got.inactive.degenerate);
            found.max_kappa_oo = found.max_kappa_oo.max(got.inactive.max_kappa_oo);
            found.max_theta = found.max_theta.max(got.max_theta);
            found.theta.extend(got.theta);
            let into = &mut part_mut(c_dot, 0, coords * dim);
            let chunk = part(&*c_chunk, 0, k * dim);
            accumulate(held.gpu(GPU0), (q_t, x), (first, k), (chunk, dim), into)?;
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
                    &mut part_mut(h_chunk, 0, k * m2),
                    &mut part_mut(b_chunk, 0, k * qm2),
                    &mut part_mut(k_chunk, 0, k * m2),
                ),
                end,
                work,
            )?;
            found.degenerate.extend(got.degenerate);
            found.max_kappa_oo = found.max_kappa_oo.max(got.max_kappa_oo);
        }
        let gpu = held.gpu(GPU0);
        for (chunk, rows, stack) in [
            (&*h_chunk, m2, &mut *h_dot),
            (&*b_chunk, qm2, &mut *b_dot),
            (&*k_chunk, m2, &mut *kappa),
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
    }
    // The cubic's bound, where every pair's θ is first formed.
    if let (Some((weights, _)), Some(Order::Cubic)) = (qd, order(&shared.config)) {
        rotations(&found.theta, weights.len())?;
    }
    let gpu = held.gpu(GPU0);
    // A QD state's ċ is the tangents' own, ξ with θ's rotations, taken in
    // the walk above.
    if qd.is_none() {
        let into = &mut part_mut(c_dot, 0, coords * dim);
        accumulate(gpu, (q_t, x), (0, x), (lambda_c, dim), into)?;
    }
    let into = &mut part_mut(lambda_q, 0, coords * count);
    accumulate(gpu, (q_t, x), (0, x), (lambda_o, count), into)?;
    for i in 0..coords {
        let column = part(&*lambda_q, i * count, count);
        pairs.unpack(gpu, &column, &mut part_mut(kappa_nr, i * m2, m2))?;
    }
    Ok(found)
}
