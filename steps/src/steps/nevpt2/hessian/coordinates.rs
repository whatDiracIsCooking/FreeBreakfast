//! `nevpt2_hessian_response`'s tangents in the coordinates (the step's
//! doc, stage 2; `docs/nevpt2_hessian.md`, "The single-state assembly",
//! **Coordinates**), in a module of its own beside the step's body, which
//! would pass its length's cap with it: Q from `[hessian] coordinates`,
//! the stacks of t_i = Σ_x Q_ix t_x a run of atoms at a time, and the parts
//! the coordinates' stacks give brought back to Cartesians, Qᵀ P Q.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::PinnedScratch;
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::EriManager;
use fb_mcscf::derivative;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian::{Coordinates, accumulate};
use fb_mcscf::nevpt2::hessian_tangents::tangents;
use fb_mcscf::orbital_pairs::Pairs;

use super::tenants::RUN;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::hessian::sum::Hessian;

/// Q, and Qᵀ's rows where `[hessian] coordinates` gives Q: at Qᵀ,
/// [`Coordinates::to_coordinates`] is Qᵀ P Q, a part in the coordinates
/// back in Cartesians. Without the key Q is the identity and there is no
/// Qᵀ, the parts already Cartesian.
///
/// # Errors
/// [`Coordinates::new`]'s, `InvalidConfig` for rows the config's check
/// passed and that are not orthonormal to its 1e-10 transposed.
pub(super) fn coordinates(shared: &Shared) -> Result<(Coordinates, Option<Coordinates>)> {
    let x = 3 * shared.dims.n_atom;
    let Some(rows) = &shared.options::<Hessian<crate::Scf>>().coordinates else {
        return Ok((Coordinates::cartesian(x), None));
    };
    // Q and Qᵀ, 3 n_atom squared doubles each on the host.
    let q: Vec<f64> = rows.iter().flatten().copied().collect();
    let t: Vec<f64> = (0..x * x).map(|k| q[(k % x) * x + k / x]).collect();
    Ok((Coordinates::new(q, x)?, Some(Coordinates::new(t, x)?)))
}

/// The parts the coordinates' stacks give, `parts`' `x × x` row-major
/// blocks, back in Cartesians at `back` (Qᵀ's rows, [`coordinates`]'):
/// Qᵀ P Q each. Row-major in and out, as P read column-major is Pᵀ and Q
/// Pᵀ Qᵀ is (Q P Qᵀ)ᵀ.
pub(super) fn to_cartesian(back: &Coordinates, parts: &mut [f64]) {
    let x = back.k();
    for block in parts.chunks_exact_mut(x * x) {
        let cartesian = back.to_coordinates(block);
        block.copy_from_slice(&cartesian);
    }
}

/// The point the tangents are taken at: the functional, h and B over
/// every orbital, the strings and the root, and whether the tangents take
/// PC's degenerate-pair rule.
#[derive(Clone, Copy)]
pub(super) struct At<'a> {
    pub(super) f: &'a Functional,
    pub(super) pc: bool,
    pub(super) point_mo: (Part<'a, f64>, Part<'a, f64>),
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) vector: Part<'a, f64>,
}

/// The derivative's integrals and the CP columns of the Cartesians, in
/// the call's order.
pub(super) struct Cartesian<'a> {
    /// S^x and h^x on the host, every Cartesian's AO blocks.
    pub(super) ao: (&'a [f64], &'a [f64]),
    pub(super) m1: Part<'a, f64>,
    pub(super) c: Part<'a, f64>,
    /// λ_o and λ_c on gpu0, the packed pairs and the determinants a
    /// Cartesian.
    pub(super) lambda: (Part<'a, f64>, Part<'a, f64>),
}

/// The coordinates' stacks (the step's doc, stage 2): t_x a run of atoms
/// at a time, [`derivative::Tenants::integrals`]' (h^x, τ^x, W^x) into
/// `run`, then [`tangents`] at λ^x into the Cartesian `chunk`, each run
/// taken into `(h_dot, b_dot, kappa)`'s k columns by [`accumulate`] at Q
/// (`q_t`, Q's rows on gpu0); then ċ and λ_o in the coordinates from the
/// Cartesian CP columns, κ_nr unpacked from the latter. It hands back the
/// largest |κ_oo| over the Cartesians.
///
/// # Errors
/// The derivative's, the tangents' (`Numerical` for a degenerate inactive
/// pair SC refuses, naming the Cartesian), `Unsupported` for one PC's
/// rule records, whose terms are not built (#3367), naming the pair, its
/// gap and the Cartesian; the gemms', the zeros' and the unpacks'
/// failures.
#[allow(
    clippy::too_many_arguments,
    reason = "the manager's pass, the point, the Cartesians, Q, the run's spans and the stacks"
)]
pub(super) fn stacks<'h, D: DeviceSliceMut<f64>>(
    (manager, shared, aux): (&EriManager, &Shared, &BasisSet),
    held: &mut Held<'_>,
    walk: &mut derivative::Tenants<'_>,
    point: &At<'_>,
    cartesian: &Cartesian<'_>,
    (q_t, pairs): (Part<'_, f64>, &Pairs),
    ([h_run, tau_run, w_run], [h_chunk, b_chunk, k_chunk]): ([&mut D; 3], [&mut D; 3]),
    [h_dot, b_dot, kappa, kappa_nr, c_dot, lambda_q]: [&mut D; 6],
    end: &mut Option<PinnedScratch<'h, f64>>,
    work: &mut D,
) -> Result<f64> {
    let At {
        f,
        pc,
        point_mo,
        strings,
        vector,
    } = *point;
    let dims = &shared.dims;
    let (n_atom, m, q) = (dims.n_atom, dims.n_ao, dims.eri.n_aux);
    let (m2, qm2, x) = (m * m, q * m * m, 3 * n_atom);
    let (count, dim) = (pairs.count(), vector.len());
    let (lambda_o, lambda_c) = cartesian.lambda;
    {
        let stream = held.gpu(GPU0).stream();
        for (stack, len) in [(&mut *h_dot, m2), (&mut *b_dot, qm2), (&mut *kappa, m2)] {
            stream.zero(&mut part_mut(stack, 0, x * len))?;
        }
        for (stack, len) in [(&mut *c_dot, dim), (&mut *lambda_q, count)] {
            stream.zero(&mut part_mut(stack, 0, x * len))?;
        }
    }
    let mut max_kappa_oo = 0.0_f64;
    for start in (0..n_atom).step_by(RUN) {
        let run = start..(start + RUN).min(n_atom);
        let (first, k) = (3 * start, 3 * run.len());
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
        let got = tangents(
            held.gpu(GPU0),
            f,
            point_mo,
            strings,
            &vector,
            (
                part(&*h_run, 0, k * m2),
                part(&*tau_run, 0, k * m2),
                part(&*w_run, 0, k * qm2),
            ),
            (
                part(&lambda_o, first * count, k * count),
                part(&lambda_c, first * dim, k * dim),
            ),
            (first, pc),
            (
                &mut part_mut(h_chunk, 0, k * m2),
                &mut part_mut(b_chunk, 0, k * qm2),
                &mut part_mut(k_chunk, 0, k * m2),
            ),
            end,
            work,
        )?;
        if let Some(d) = got.degenerate.first() {
            return Err(Error::unsupported(format!(
                "nevpt2_hessian_response: orbitals {} and {} are a degenerate inactive pair, \
                 ε_p − ε_q = {:.3e} Eh along Cartesian {}: PC's terms of a degenerate pair are \
                 not built (#3367)",
                d.p, d.q, d.gap, d.coordinate
            )));
        }
        max_kappa_oo = max_kappa_oo.max(got.max_kappa_oo);
        let gpu = held.gpu(GPU0);
        for (chunk, rows, stack) in [
            (&*h_chunk, m2, &mut *h_dot),
            (&*b_chunk, qm2, &mut *b_dot),
            (&*k_chunk, m2, &mut *kappa),
        ] {
            let into = &mut part_mut(stack, 0, x * rows);
            accumulate(
                gpu,
                (q_t, x),
                (first, k),
                (part(chunk, 0, k * rows), rows),
                into,
            )?;
        }
    }
    let gpu = held.gpu(GPU0);
    let columns = [
        (lambda_c, dim, &mut *c_dot),
        (lambda_o, count, &mut *lambda_q),
    ];
    for (column, rows, stack) in columns {
        let into = &mut part_mut(stack, 0, x * rows);
        accumulate(gpu, (q_t, x), (0, x), (column, rows), into)?;
    }
    for i in 0..x {
        let column = part(&*lambda_q, i * count, count);
        pairs.unpack(gpu, &column, &mut part_mut(kappa_nr, i * m2, m2))?;
    }
    Ok(max_kappa_oo)
}
