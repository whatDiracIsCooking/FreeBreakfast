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
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::fock::Matrices;
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::hessian::{RotationTerms, mixing_step, rotation_terms};
use fb_mcscf::{exy, hessian_explicit, sa_terms};

use super::tenants::{WEIGHTS, copy_up};
use crate::bus::Shared;
use crate::steps::GPU0;

/// τκ, κκ and the κ_oo rows ([`rotation_terms`]) at an MO `adjoint`, the
/// Lagrangian's or a coupling pair's, its h̄ and Λ up into `(h_bar,
/// lambda)` through the host end `io` and B's `b_end`, each home again
/// after, over the coordinates' stacks `(ḣ, Ḃ, κ, κ_nr)`; `end` and
/// `work` the layout's host end and device scratch.
///
/// # Errors
/// An upload's or [`rotation_terms`]' failure.
///
/// # Panics
/// If a host end is not home: an earlier copy failed and took it.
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
    (io, b_end): (
        &mut Option<PinnedScratch<'h, f64>>,
        &mut Option<PinnedScratch<'_, f64>>,
    ),
    stacks: (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    (end, work): (&mut Option<PinnedScratch<'h, f64>>, &mut D),
) -> Result<RotationTerms> {
    let m2 = f.n_mo() * f.n_mo();
    let host = io.take().expect("the copies' host end is home");
    *io = Some(copy_up(held, host, adjoint.h_bar, h_bar)?);
    let host = b_end.take().expect("B's host end is home");
    *b_end = Some(copy_up(held, host, adjoint.lambda.1, lambda)?);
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
/// n_atom + y` each, but L_AB's, whose block it hands back, and the two
/// Z terms' past it, [`ZTerms::run`](super::z_terms::ZTerms::run)'s: the product's, the three
/// rotation terms' and PC's degenerate pairs' (0 where it is empty, as
/// under SC), each `k × k` column-major over the k coordinates, row-major
/// in its block's first `k²` for `to_cartesian` to bring back; a QD
/// state's three past them zeroed.
///
pub(super) fn pair<'p>(
    parts: &'p mut [f64],
    terms: (&[f64], [&[f64]; 4]),
    x: usize,
) -> &'p mut [f64] {
    // A QD state's own, zero until it writes them.
    parts[8 * x * x..].fill(0.0);
    let (head, rest) = parts.split_at_mut(3 * x * x);
    rows(&mut rest[..5 * x * x], terms, x);
    &mut head[..x * x]
}

/// The product's, the three rotation terms' and the degenerate pairs'
/// blocks into `into`, five `x × x` blocks in [`PARTS`](super::files::PARTS)'
/// order from `hvp`, each `k × k` row-major in its first `k²`
/// ([`pair`]'s layout).
pub(super) fn rows(into: &mut [f64], (hvp, rotation): (&[f64], [&[f64]; 4]), x: usize) {
    let k = hvp.len().isqrt();
    let mut blocks = into.chunks_exact_mut(x * x);
    let [product, tau, kappa, koo, degenerate] =
        std::array::from_fn(|_| blocks.next().unwrap_or_default());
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
}
