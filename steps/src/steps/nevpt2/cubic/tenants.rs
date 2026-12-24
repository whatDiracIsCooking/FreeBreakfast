//! `nevpt2_cubic_response`'s scratch on gpu0 ([`layout`]), in a module of
//! its own beside the step, as the Hessian's: the body's own tenants at
//! the region's start
//! ([`Spans::new`](fb_mcscf::nevpt2::cubic::response::Spans::new)), then
//! `nevpt2_response`'s point
//! ([`layout_past`](crate::steps::nevpt2::response::tenants::layout_past)),
//! then the parts' body
//! ([`Spans::body`](fb_mcscf::nevpt2::cubic::response::Spans::body)).

use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Layout;
use fb_core_gpu::device::syevd_lwork;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::cubic::one_root;
use fb_mcscf::nevpt2::cubic::response::{Pc, Spans};

use crate::bus::Shared;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::response::tenants::{self as point, layout_past};
use crate::steps::selection::Space;
use crate::{Contraction, DEFAULT_MEM_PER_GPU, HessianTable, Nevpt2Step};

/// The step's tenants on gpu0 and their host ends: the body's own, then
/// `nevpt2_response`'s point (`point`, its layouts the region's), then
/// the parts' body; and PC's floor and walks' work, none under SC.
pub(super) struct Tenants {
    pub(super) spans: Spans,
    pub(super) point: point::Tenants,
    pub(super) body: one_root::Spans,
    pub(super) pc: Option<Pc>,
}

/// [`Tenants`] over `space` and its strings `sets` at the functional `f`,
/// for `k` coordinates, `lwork` syevd's work at an order on gpu0 (the
/// point's, and PC's walks' over its largest basis, `max(n_act³, 2
/// n_act²)`, as `nevpt2_response`'s), PC's floor `[hessian] pc_floor`
/// ([`HessianTable::floor`]), each batch the widest within `[eri]
/// mem_per_gpu` (unset, [`DEFAULT_MEM_PER_GPU`]).
///
/// # Errors
/// [`Spans::new`]'s, the scratch query's, [`layout_past`]'s and
/// [`Spans::body`]'s.
pub(super) fn layout(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    (f, k): (&Functional, usize),
    mut lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let dims = &shared.dims;
    let a = space.n_act;
    let room = shared.options::<EriStep>().mem_per_gpu;
    let room = room.unwrap_or(DEFAULT_MEM_PER_GPU);
    let pc = match shared.options::<Nevpt2Step>().contraction {
        Contraction::Sc => None,
        Contraction::Pc => Some(Pc {
            floor: HessianTable::floor(&shared.config),
            lwork: syevd_lwork(1..=a.pow(3).max(2 * a * a), &mut lwork)?,
        }),
    };
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let at = (&dims.eri, dims.n_atom);
    let spans = Spans::new(
        (&mut device, &mut pinned),
        at,
        (f, sets),
        (space.n_core, k),
        (room, pc, "nevpt2_cubic_response"),
    )?;
    let mut point = layout_past(shared, space, sets, pc.is_some(), lwork, (device, pinned))?;
    let body = spans.body((&mut point.device, &mut point.pinned), at, (f, sets))?;
    Ok(Tenants {
        spans,
        point,
        body,
        pc,
    })
}
