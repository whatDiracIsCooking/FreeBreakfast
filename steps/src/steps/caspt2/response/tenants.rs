//! `caspt2_response`'s scratch on gpu0 ([`layout`]): the point's, laid as
//! `nevpt2_response` lays it with B on gpu0, then the sums' h̄, Λ and X, the
//! Lagrangian's and the multipliers' host ends (`docs/caspt2_gradient.md`,
//! "What it holds").

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::flow::Step;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::caspt2::Space;
use fb_mrpt::caspt2::adjoint::Functional;
use fb_mrpt::caspt2::lagrangian::{Shape, Spans as LagrangianSpans};
use fb_mrpt::integrals::Counts;

use super::Caspt2ResponseStep;
use crate::bus::Shared;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::tenants::{Over, tile};
use crate::steps::casscf::CasscfStep;
use crate::steps::nevpt2::response::tenants::{self as point, PreludeSpans, point_layout};

/// The step's tenants of its scratch on gpu0, and their host ends.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) point: PreludeSpans,
    pub(super) spans: Spans,
}

/// The Lagrangian's part of [`Tenants`].
pub(super) struct Spans {
    pub(super) lagrangian: LagrangianSpans,
    /// h̄, Λ and X on gpu0, `n_mo²`, `n_aux n_mo²` and `n_mo²`.
    pub(super) adjoint: [Span<f64>; 3],
    /// Z's and z's host ends, on their way up.
    pub(super) multipliers: [Span<f64>; 2],
}

/// [`Tenants`] over the reference's space and strings, `lwork` syevd's work at
/// an order on gpu0.
///
/// # Errors
/// [`point_layout`]'s, the shifts' refusal, [`Pairs::new`]'s and
/// [`LagrangianSpans::new`]'s.
pub(super) fn layout(
    shared: &Shared,
    Over { space, sets, .. }: &Over,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (point, (mut device, mut pinned)) = point_layout(
        Caspt2ResponseStep::NAME,
        point::Over {
            shared,
            space,
            sets,
        },
    )?;
    let (dims, options) = (&shared.dims, shared.options::<Caspt2Step>());
    let (m, q, nc, a) = (dims.n_ao, dims.eri.n_aux, space.n_core, space.n_act);
    let (dim, roots) = (
        sets.0.count() * sets.1.count(),
        shared.options::<CasscfStep>().nroots,
    );
    let adjoint = [m * m, q * m * m, m * m].map(|len| device.span(len));
    // `Caspt2Table::check` refuses a count past the reference's core.
    let frozen = options.frozen(dims).min(nc);
    let functional = Functional {
        space: Space {
            counts: Counts {
                aux: q,
                core: nc - frozen,
                act: a,
                virt: m - nc - a,
            },
            frozen,
        },
        shift: options.denominators()?,
    };
    let shape = Shape {
        alpha: &sets.0,
        beta: &sets.1,
        dims: &dims.eri,
        roots,
        width: tile(a, dim),
        gate: shared.options::<Caspt2ResponseStep>().symmetry_gate,
        turned: false,
    };
    let lagrangian = LagrangianSpans::new(&mut device, &mut pinned, &functional, &shape, lwork)?;
    let count = Pairs::new(m, nc, a)?.count();
    let multipliers = [count, roots * dim].map(|len| pinned.span(len));
    Ok(Tenants {
        device,
        pinned,
        point,
        spans: Spans {
            lagrangian,
            adjoint,
            multipliers,
        },
    })
}
