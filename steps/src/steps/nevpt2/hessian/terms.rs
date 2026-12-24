//! `nevpt2_hessian_response`'s rotation terms and the third derivative's
//! action (the step's doc, stages 5 and 6), in a module of their own beside
//! the step's body, which would pass its length's cap with them.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::Lease;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::fock::Matrices;
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian::{RotationTerms, mixing_step, rotation_terms};
use fb_mcscf::third_derivative::ThirdDerivative;
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use super::tenants::{WEIGHTS, copy_up, down, up};
use crate::bus::Shared;
use crate::steps::GPU0;

/// τκ, κκ and the κ_oo rows ([`rotation_terms`]) at the Lagrangian's
/// `adjoint`, its h̄ and Λ up into `(h_bar, lambda)` through the host end
/// `io` and B's `b_end`, over the coordinates' stacks `(ḣ, Ḃ, κ, κ_nr)`;
/// `end` and `work` the layout's host end and device scratch.
///
/// # Errors
/// An upload's or [`rotation_terms`]' failure.
///
/// # Panics
/// If the host end is not home: an earlier copy failed and took it.
#[allow(
    clippy::too_many_arguments,
    reason = "the point, the adjoint and its buffers, the stacks and the scratch"
)]
#[debug_requires(
    adjoint.lambda.0.iter().all(Option::is_none),
    "Λ is on the host, no row of it on a device"
)]
#[allow(
    clippy::type_complexity,
    reason = "the four stacks, as rotation_terms takes them"
)]
pub(super) fn rotation<'h, D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    f: &Functional,
    point_mo: (Part<'_, f64>, Part<'_, f64>),
    adjoint: &MoAdjoint<'_>,
    (h_bar, lambda): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (io, b_end): (&mut Option<PinnedScratch<'h, f64>>, PinnedScratch<'_, f64>),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (end, work): (&mut Option<PinnedScratch<'h, f64>>, &mut D),
) -> Result<RotationTerms> {
    let m2 = f.n_mo() * f.n_mo();
    let host = io.take().expect("the copies' host end is home");
    *io = Some(copy_up(held, host, adjoint.h_bar, h_bar)?);
    let _ = copy_up(held, b_end, adjoint.lambda.1, lambda)?;
    rotation_terms(
        held.gpu(GPU0),
        f,
        point_mo,
        (part(&*h_bar, 0, m2), part(&*lambda, 0, f.counts.aux * m2)),
        stacks,
        end,
        work,
    )
}

/// Y = T(·, Λ, Z) of the operator `op` over the `k` CP `columns`, each
/// `size` doubles packed through the host end `packed` up into `v` and
/// applied into `y`, then read back through it, Y's column j at `j size`.
///
/// # Errors
/// An upload's, the action's or a read's failure.
pub(super) fn third<'h>(
    held: &mut Held<'_>,
    op: &mut ThirdDerivative<'_, '_>,
    columns: &Columns<'_>,
    (v, y): (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    mut packed: PinnedScratch<'h, f64>,
    (k, size): (usize, usize),
) -> Result<PinnedScratch<'h, f64>> {
    for i in 0..k {
        columns.pack(i, &mut packed[i * size..(i + 1) * size]);
    }
    let packed = up(held, packed, k * size, v)?;
    op.apply(
        held,
        k,
        &part(&*v, 0, k * size),
        &mut part_mut(y, 0, k * size),
    )?;
    down(held, packed, &*y, k * size)
}

/// SC's mixing step ([`mixing_step`]) over the stacks' total κ and κ_nr
/// `(total, nonredundant)` on the host, at the canonical orbital energies
/// `eps` of `(n_core, n_act)`; infinite under PC, invariant to an inactive
/// rotation.
///
/// # Errors
/// [`mixing_step`]'s refusal.
pub(super) fn mix(
    pc: bool,
    (total, nonredundant): (&[f64], &[f64]),
    eps: &[f64],
    orbitals: (usize, usize),
) -> Result<f64> {
    match pc {
        true => Ok(f64::INFINITY),
        false => mixing_step(total, nonredundant, eps, orbitals),
    }
}

/// The one-root Z terms' L_AB ([`sa_terms::Tenants::lxy`]) into `out` at
/// the Lagrangian's `z`, at the point `(c, h, F, (γ, Γ), root)` of weight
/// 1, `(s_x, h_x)` the AO first derivatives, the fit's `(metric, m1)` and
/// the active space's `(e_core, integrals)`; the connection's and the
/// explicit pass's spans carved from `scratch` here.
///
/// # Errors
/// [`sa_terms::Tenants::lxy`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "lxy's: the manager's passes, the walk and the CI, the spans, the point, the integrals, z and out"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point and the integrals, as lxy takes them"
)]
pub(super) fn l_ab(
    terms: &mut sa_terms::Tenants<'_>,
    (manager, shared, aux): (&EriManager, &Shared, &BasisSet),
    held: &mut Held<'_>,
    (walk, sigma, strings): (
        &mut derivative::Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (connection, explicit, scratch): (exy::Spans, hessian_explicit::Spans, &Lease<'_>),
    (c, h, fock, rdms, roots): (
        Part<'_, f64>,
        Part<'_, f64>,
        &Matrices<'_>,
        (Part<'_, f64>, Part<'_, f64>),
        Part<'_, f64>,
    ),
    (s_x, h_x, fit, (e_core, into)): (
        &[f64],
        &[f64],
        (Part<'_, f64>, Part<'_, f64>),
        (f64, &ActiveSpaceInto<'_>),
    ),
    z: &[f64],
    out: &mut [f64],
) -> Status {
    let ppaa = into.ppaa.len();
    let point = Point {
        c,
        h,
        fock,
        integrals: (part(&into.ppaa, 0, ppaa), part(&into.papa, 0, ppaa)),
        rdms,
        roots,
        weights: &WEIGHTS,
    };
    let (mut connection, mut explicit) = (connection.carve(scratch), explicit.carve(scratch));
    terms.lxy(
        manager,
        (&shared.dims.eri, (&shared.basis, aux)),
        held,
        (walk, sigma, strings),
        (&mut connection, &mut explicit),
        (s_x, h_x, &point_charges(&shared.molecule)),
        fit,
        &point,
        (e_core, into),
        z,
        out,
    )
}

/// The parts into `parts`, `x × x` blocks in [`PARTS`](super::files::PARTS)' order, `x 3
/// n_atom + y` each, but L_AB's, whose block it hands back: I^x Z against
/// λ^y in both orders and λ^xᵀ Y_y over the `x` Cartesians, from the CP
/// columns `lambda`, I^x Z `lxl` and Y = T(·, Λ, Z) `y`, a column of the
/// operator's layout a Cartesian each; then the product's, the three
/// rotation terms' and PC's degenerate pairs' (0 where it is empty, as
/// under SC), each `k × k` column-major over the k coordinates, row-major
/// in its block's first `k²` for `to_cartesian` to bring back; a QD
/// state's three past them zeroed.
///
pub(super) fn pair<'p>(
    parts: &'p mut [f64],
    (lambda, lxl, y): (&Columns<'_>, &[f64], &[f64]),
    (hvp, rotation): (&[f64], [&[f64]; 4]),
    x: usize,
) -> &'p mut [f64] {
    let k = hvp.len().isqrt();
    let size = lxl.len() / x.max(1);
    // A QD state's own, zero until it writes them.
    parts[8 * x * x..].fill(0.0);
    let mut blocks = parts.chunks_exact_mut(x * x);
    let [z_lxy, z_lx, z_third, product, tau, kappa, koo, degenerate] =
        std::array::from_fn(|_| blocks.next().unwrap_or_default());
    for i in 0..x {
        for j in 0..x {
            let (lxl_i, lxl_j) = (&lxl[i * size..][..size], &lxl[j * size..][..size]);
            z_lx[i * x + j] = lambda.dot(j, lxl_i) + lambda.dot(i, lxl_j);
            z_third[i * x + j] = lambda.dot(i, &y[j * size..][..size]);
        }
    }
    for i in 0..k {
        for j in 0..k {
            product[i * k + j] = hvp[i + k * j];
            for (to, from) in [&mut *tau, &mut *kappa, &mut *koo, &mut *degenerate]
                .into_iter()
                .zip(rotation)
            {
                to[i * k + j] = from.get(i + k * j).copied().unwrap_or(0.0);
            }
        }
    }
    z_lxy
}
