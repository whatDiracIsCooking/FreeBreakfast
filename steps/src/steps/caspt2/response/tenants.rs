//! `caspt2_response`'s scratch on gpu0 ([`lay`]): the point's, laid as
//! `nevpt2_response` lays it with B on gpu0, then the sums' h̄, Λ and X, the
//! Lagrangian's, the multipliers' host ends, a state average's and a
//! coupling's combinations' (`docs/caspt2_gradient.md`, "What it holds").

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::flow::Step;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mrpt::caspt2::Space;
use fb_mrpt::caspt2::adjoint::Functional;
use fb_mrpt::caspt2::lagrangian::{Shape, Spans as LagrangianSpans};
use fb_mrpt::integrals::Counts;

use super::{Caspt2ResponseStep, average, coupling};
use crate::bus::Shared;
use crate::steps::caspt2::Caspt2Step;
use crate::steps::caspt2::options::Multistate;
use crate::steps::caspt2::tenants::{Over, tile};
use crate::steps::nevpt2::response::nac::Spans as Combinations;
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
    /// Of a state average, a root's frame and the dynamic weights'.
    pub(super) average: Option<average::Spans>,
    /// Of a coupling, its combinations'.
    pub(super) coupling: Option<Combinations>,
    /// The orbital spaces.
    pub(super) space: Space,
}

/// [`Tenants`] over the reference's space and strings, `lwork` syevd's work at
/// an order on gpu0.
///
/// # Errors
/// [`point_layout`]'s, the shifts' refusal, [`Pairs::new`]'s,
/// [`LagrangianSpans::new`]'s, of a multistate form
/// [`LagrangianSpans::xms`]'s or [`LagrangianSpans::xdw`]'s,
/// [`average::Spans::new`]'s, and of a coupling [`Combinations::new`]'s.
pub(super) fn lay(
    shared: &Shared,
    over: &Over,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (space, sets, roots) = (&over.space, &over.sets, over.roots);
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
    let dim = over.dim();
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
    let multistate = options.multistate != Multistate::None;
    let shape = Shape {
        alpha: &sets.0,
        beta: &sets.1,
        dims: &dims.eri,
        roots,
        width: tile(a, dim),
        turned: roots > 1 && !multistate,
        gate: shared.options::<Caspt2ResponseStep>().symmetry_gate,
    };
    let ends = (&mut device, &mut pinned);
    let lagrangian = match (multistate, options.zeta()) {
        (true, None) => LagrangianSpans::xms(ends.0, ends.1, &functional, &shape, lwork)?,
        (_, Some(_)) => LagrangianSpans::xdw(ends.0, ends.1, &functional, &shape, lwork)?,
        (false, None) => LagrangianSpans::new(ends.0, ends.1, &functional, &shape, lwork)?,
    };
    let count = Pairs::new(m, nc, a)?.count();
    let multipliers = [count, roots * dim].map(|len| pinned.span(len));
    let average = average::Spans::new(shared, &mut device, &mut pinned, over, count)?;
    let ends = (&mut device, &mut pinned);
    let coupling = coupling::pair_states(&shared.config)
        .map(|_| Combinations::new(ends, (m, nc, a), (roots, dim, count)))
        .transpose()?;
    Ok(Tenants {
        device,
        pinned,
        point,
        spans: Spans {
            lagrangian,
            adjoint,
            multipliers,
            average,
            coupling,
            space: functional.space,
        },
    })
}
