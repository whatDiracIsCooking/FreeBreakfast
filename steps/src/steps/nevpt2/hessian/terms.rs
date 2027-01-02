//! `nevpt2_hessian_response`'s rotation terms and the third derivative's
//! action (the step's doc, stages 5 and 6), in a module of their own beside
//! the step's body, which would pass its length's cap with them.

use contracts::debug_requires;
use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{DeviceSlice, DeviceSliceMut, Part, part};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_integrals_host::v_potential_en::point_charges;
use fb_mcscf::derivative::{self, Point};
use fb_mcscf::fock::Matrices;
use fb_mcscf::gradient::MoAdjoint;
use fb_mcscf::sa_terms;
use fb_mrpt::functional::Functional;
use fb_mrpt::nevpt2::hessian::{RotationTerms, mixing_step, rotation_terms, rotation_x};

use super::tenants::{LAbTenants, WEIGHTS, copy_up};
use crate::bus::Shared;
use crate::steps::GPU0;

/// What the rotation terms run over and through, past the functional and
/// the adjoint.
pub(super) struct Turn<'s, 'p, 'l, 'h, 'b, D> {
    /// h and B in MOs at the point, on gpu0.
    pub(super) point_mo: (Part<'p, f64>, Part<'p, f64>),
    /// The coordinates' stacks `(ḣ, Ḃ, κ, κ_nr)`.
    pub(super) stacks: (Part<'p, f64>, Part<'p, f64>, Part<'p, f64>, Part<'p, f64>),
    /// The adjoint's h̄ on gpu0.
    pub(super) h_bar: &'s mut DeviceScratch<'l, f64>,
    /// The adjoint's Λ on gpu0.
    pub(super) lambda: &'s mut DeviceScratch<'l, f64>,
    /// The coordinates' X(t) at the adjoint, on gpu0.
    pub(super) x_t: &'s mut DeviceScratch<'l, f64>,
    /// The copies' host end.
    pub(super) io: &'s mut Option<PinnedScratch<'h, f64>>,
    /// B's host end.
    pub(super) b_end: &'s mut Option<PinnedScratch<'b, f64>>,
    /// The layout's host end.
    pub(super) end: &'s mut Option<PinnedScratch<'h, f64>>,
    /// The layout's device scratch.
    pub(super) work: &'s mut D,
}

/// τκ, κκ and the κ_oo rows at an MO `adjoint`: the adjoint up
/// ([`adjoint_up`]), the coordinates' X(t) there from the whole stacks
/// ([`rotation_x`]), then [`turned`].
///
/// # Errors
/// [`adjoint_up`]'s, [`rotation_x`]'s or [`turned`]'s.
pub(super) fn rotation<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    f: &Functional,
    adjoint: &MoAdjoint<'_>,
    at: Turn<'_, '_, '_, '_, '_, D>,
) -> Result<RotationTerms> {
    adjoint_up(
        held,
        adjoint,
        [&mut *at.h_bar, &mut *at.lambda],
        at.io,
        at.b_end,
    )?;
    let m2 = f.n_mo() * f.n_mo();
    let (h_bar, lambda) = (
        part(&*at.h_bar, 0, m2),
        part(&*at.lambda, 0, f.counts.aux * m2),
    );
    let (h_dot, b_dot, _, _) = at.stacks;
    rotation_x(held.gpu(GPU0), f, h_bar, lambda, h_dot, b_dot, at.x_t)?;
    turned(held, f, at)
}

/// An MO `adjoint`'s h̄ and Λ, the Lagrangian's or a coupling pair's, up
/// into `to` through the host ends `io`, the copies', and `b_end`, B's, each
/// home again after.
///
/// # Errors
/// An upload's failure.
///
/// # Panics
/// If a host end is not home: an earlier copy failed and took it.
#[debug_requires(
    adjoint.lambda.0.iter().all(Option::is_none),
    "Λ is on the host, no row of it on a device"
)]
pub(super) fn adjoint_up(
    held: &mut Held<'_>,
    adjoint: &MoAdjoint<'_>,
    to: [&mut DeviceScratch<'_, f64>; 2],
    io: &mut Option<PinnedScratch<'_, f64>>,
    b_end: &mut Option<PinnedScratch<'_, f64>>,
) -> Status {
    let [h_bar, lambda] = to;
    let host = io.take().expect("the copies' host end is home");
    *io = Some(copy_up(held, host, adjoint.h_bar, h_bar)?);
    let host = b_end.take().expect("B's host end is home");
    *b_end = Some(copy_up(held, host, adjoint.lambda.1, lambda)?);
    Ok(())
}

/// τκ, κκ and the κ_oo rows ([`rotation_terms`]) at the adjoint in `at`'s
/// `h_bar` and `lambda`, over the coordinates' X(t) in its `x_t`, filled
/// there; `at`'s Ḃ is not read.
///
/// # Errors
/// [`rotation_terms`]' failure.
pub(super) fn turned<D: DeviceSliceMut<f64>>(
    held: &mut Held<'_>,
    f: &Functional,
    at: Turn<'_, '_, '_, '_, '_, D>,
) -> Result<RotationTerms> {
    let m2 = f.n_mo() * f.n_mo();
    let (h_dot, _, kappa, kappa_nr) = at.stacks;
    rotation_terms(
        held.gpu(GPU0),
        f,
        at.point_mo,
        (
            part(&*at.h_bar, 0, m2),
            part(&*at.lambda, 0, f.counts.aux * m2),
        ),
        (part(&*at.x_t, 0, h_dot.len()), kappa, kappa_nr),
        at.end,
        at.work,
    )
}

/// SC's mixing step ([`mixing_step`]) over the stacks' `total` κ and
/// `nonredundant` κ_nr on the host, at the canonical orbital energies
/// `eps` of `n_core` and `n_act` orbitals; infinite under PC, invariant to
/// an inactive rotation.
///
/// # Errors
/// [`mixing_step`]'s refusal.
pub(super) fn mix(
    pc: bool,
    total: &[f64],
    nonredundant: &[f64],
    eps: &[f64],
    n_core: usize,
    n_act: usize,
) -> Result<f64> {
    match pc {
        true => Ok(f64::INFINITY),
        false => mixing_step(total, nonredundant, eps, (n_core, n_act)),
    }
}

/// What L_AB's passes run through: the Z terms' tenants, the walk and the
/// CI, and its own tenants.
pub(super) struct Passes<'r, 't, 'w, 's> {
    pub(super) terms: &'r mut sa_terms::Tenants<'t>,
    pub(super) walk: &'r mut derivative::Tenants<'w>,
    pub(super) sigma: &'r mut Sigma<'s>,
    pub(super) tenants: LAbTenants,
}

/// Where L_AB is taken: the manager and the bases, the point of weight 1,
/// the first derivatives, the fit and the active space, and z.
pub(super) struct LAb<'a> {
    pub(super) manager: &'a EriManager,
    pub(super) shared: &'a Shared,
    pub(super) aux: &'a BasisSet,
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) c: Part<'a, f64>,
    pub(super) h: Part<'a, f64>,
    pub(super) fock: &'a Matrices<'a>,
    /// γ.
    pub(super) rdm1: Part<'a, f64>,
    /// Γ.
    pub(super) rdm2: Part<'a, f64>,
    pub(super) root: Part<'a, f64>,
    /// The AO overlap's first derivatives.
    pub(super) s_x: &'a [f64],
    /// The AO core Hamiltonian's.
    pub(super) h_x: &'a [f64],
    /// The fit's metric.
    pub(super) metric: Part<'a, f64>,
    /// The fit's M¹.
    pub(super) m1: Part<'a, f64>,
    pub(super) e_core: f64,
    /// The active space's integrals at C.
    pub(super) into: &'a ActiveSpaceInto<'a>,
    /// The Lagrangian's z.
    pub(super) z: &'a [f64],
}

/// The one-root Z terms' L_AB ([`sa_terms::Tenants::lxy`]) into `out` at
/// `at`; the connection's and the explicit pass's spans carved from
/// `scratch` here.
///
/// # Errors
/// [`sa_terms::Tenants::lxy`]'s.
pub(super) fn l_ab(
    held: &mut Held<'_>,
    passes: Passes<'_, '_, '_, '_>,
    scratch: &Lease<'_>,
    at: &LAb<'_>,
    out: &mut [f64],
) -> Status {
    let (shared, into) = (at.shared, at.into);
    let ppaa = into.ppaa.len();
    let point = Point {
        c: at.c,
        h: at.h,
        fock: at.fock,
        integrals: (part(&into.ppaa, 0, ppaa), part(&into.papa, 0, ppaa)),
        rdms: (at.rdm1, at.rdm2),
        roots: at.root,
        weights: &WEIGHTS,
    };
    let (mut connection, mut explicit) = (
        passes.tenants.connection.carve(scratch),
        passes.tenants.explicit.carve(scratch),
    );
    passes.terms.lxy(
        at.manager,
        (&shared.dims.eri, (&shared.basis, at.aux)),
        held,
        (passes.walk, passes.sigma, at.strings),
        (&mut connection, &mut explicit),
        (at.s_x, at.h_x, &point_charges(&shared.molecule)),
        (at.metric, at.m1),
        &point,
        (at.e_core, into),
        at.z,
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
pub(super) fn pair<'p>(
    parts: &'p mut [f64],
    hvp: &[f64],
    rotation: [&[f64]; 4],
    x: usize,
) -> &'p mut [f64] {
    // A QD state's own, zero until it writes them.
    parts[8 * x * x..].fill(0.0);
    let (head, rest) = parts.split_at_mut(3 * x * x);
    rows(&mut rest[..5 * x * x], hvp, rotation, x);
    &mut head[..x * x]
}

/// The product's, the three rotation terms' and the degenerate pairs'
/// blocks into `into`, five `x × x` blocks in [`PARTS`](super::files::PARTS)'
/// order from `hvp`, each `k × k` row-major in its first `k²`
/// ([`pair`]'s layout).
pub(super) fn rows(into: &mut [f64], hvp: &[f64], rotation: [&[f64]; 4], x: usize) {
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
