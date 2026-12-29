//! `nevpt2_cubic_response`'s scratch on gpu0 ([`layout`]), in a module of
//! its own beside the step, as the Hessian's: the body's own tenants at
//! the region's start
//! ([`Spans::new`](fb_mcscf::nevpt2::cubic::response::Spans::new)), then
//! `nevpt2_response`'s point
//! ([`layout_past`](crate::steps::nevpt2::response::tenants::layout_past)),
//! then the parts' body
//! ([`Spans::body`](fb_mcscf::nevpt2::cubic::response::Spans::body)); at a
//! QD state [`qd_response`]'s and its body's in the one-root ones' place.

use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::Layout;
use fb_core_gpu::device::syevd_lwork;
use fb_mcscf::nevpt2::adjoint::Functional;
use fb_mcscf::nevpt2::cubic::response::{Pc, Spans};
use fb_mcscf::nevpt2::cubic::{one_root, qd_body, qd_response};

use crate::bus::Shared;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::cubic::average;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::response::tenants::{self as point, layout_past};
use crate::steps::selection::Space;
use crate::{Contraction, DEFAULT_MEM_PER_GPU, HessianTable, Nevpt2Step};

/// The step's tenants on gpu0 and their host ends: the body's own, then
/// `nevpt2_response`'s point (`point`, its layouts the region's), then
/// the parts' body; and PC's floor and walks' work, none under SC.
pub(super) struct Tenants {
    pub(super) spans: Bodies,
    pub(super) point: point::Tenants,
    pub(super) pc: Option<Pc>,
}

/// The method crate's body and its parts' one: one root's, or a QD
/// state's.
#[allow(
    clippy::large_enum_variant,
    reason = "one is laid out a call and moved into its body; it is never stored"
)]
pub(super) enum Bodies {
    One(Spans, one_root::Spans),
    Qd(qd_response::Spans, qd_body::Spans),
}

impl Bodies {
    /// The body's host work, doubles.
    pub(super) fn host_work(&self) -> usize {
        match self {
            Bodies::One(spans, _) => spans.host_work(),
            Bodies::Qd(spans, _) => spans.host_work(),
        }
    }

    /// The parts' bytes on every other GPU, device and pinned.
    pub(super) fn others(&self) -> (usize, usize) {
        match self {
            Bodies::One(_, body) => body.others(),
            Bodies::Qd(_, body) => body.others(),
        }
    }
}

/// [`Tenants`] over `space` and its strings `sets` at the functional `f`,
/// for `k` coordinates, `lwork` syevd's work at an order on gpu0 (the
/// point's, and PC's walks' over its largest basis, `max(n_act³, 2
/// n_act²)`, as `nevpt2_response`'s), PC's floor `[hessian] pc_floor`
/// ([`HessianTable::floor`]), each batch the widest within `[eri]
/// mem_per_gpu` (unset, [`DEFAULT_MEM_PER_GPU`]). `converged` are the
/// CASSCF's weights, where `compute` has them: the tenants keep those they
/// are laid out at and average by them, and at dynamic weights
/// `mem_budget` knows distinct ones alone. The extents read no more of the
/// weights than which pairs rotate, every one at those and at converged
/// ones [`average`] does not refuse, so the two layouts are one size.
///
/// # Errors
/// [`average`]'s;
/// [`Spans::new`]'s or at a QD state
/// [`qd_response::Spans::new`](fb_mcscf::nevpt2::cubic::qd_response::Spans::new)'s,
/// the scratch query's, [`layout_past`]'s and
/// [`Spans::body`]'s.
pub(super) fn layout(
    shared: &Shared,
    (space, sets): (&Space, &(StringSet, StringSet)),
    (f, k): (&Functional, usize),
    converged: Option<&[f64]>,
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
    let room = (room, pc, "nevpt2_cubic_response");
    let casscf = shared.options::<CasscfStep>();
    if casscf.nroots == 1 {
        let start = (&mut device, &mut pinned);
        let spans = Spans::new(start, at, (f, sets), (space.n_core, k), room)?;
        let mut point = layout_past(shared, space, sets, pc.is_some(), lwork, (device, pinned))?;
        let body = spans.body((&mut point.device, &mut point.pinned), at, (f, sets))?;
        let spans = Bodies::One(spans, body);
        return Ok(Tenants { spans, point, pc });
    }
    let average = average(shared, converged)?;
    let weights = average.map_or_else(|| Vec::from([1.0]), |average| average.weights);
    let start = (&mut device, &mut pinned);
    let spans = qd_response::Spans::new(start, at, (f, sets), (&weights, k), room)?;
    let mut point = layout_past(shared, space, sets, pc.is_some(), lwork, (device, pinned))?;
    let past = (&mut point.device, &mut point.pinned);
    let body = spans.body(past, at, (f, sets), &weights)?;
    let spans = Bodies::Qd(spans, body);
    Ok(Tenants { spans, point, pc })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use fb_core_gpu::budget::Backing;
    use fb_core_gpu::flow::Bus;

    use super::layout;
    use crate::Config;
    use crate::bus::MainBus;
    use crate::steps::nevpt2::response::tenants::functional;
    use crate::steps::nevpt2::tenants::space;

    /// The layout at converged dynamic weights is the plan's in bytes, SC's
    /// and PC's, on gpu0 and past it, near-equal ones and one at its floor among them,
    /// and is refused where two agree or one is under it: the plan never
    /// budgets less than `compute` carves.
    #[test]
    fn the_layout_at_the_converged_weights_is_the_plans_size() {
        the_layout_is_the_plans_size("sc");
        the_layout_is_the_plans_size("pc");
    }

    /// The above under `contraction`.
    fn the_layout_is_the_plans_size(contraction: &str) {
        let text = "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                    [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[casscf]\nncas = 2\nnelecas = 2\n\
                    nroots = 2\ndynamic_weights_beta = 3.0\n[nevpt2]\nquasi_degenerate = true\n\
                    contraction = \"sc\"\n[cubic]\n"
            .replace("\"sc\"", &format!("\"{contraction}\""));
        let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
        let config = Config::parse(&text, &examples).expect("the config parses");
        let bus = MainBus::setup(config, Backing::Dry).expect("setup");
        let shared = bus.shared();
        let (space, sets) = space(shared).expect("the active space");
        let f = functional(shared, &space);
        let bytes = |converged: Option<&[f64]>| {
            let k = 3 * shared.dims.n_atom;
            let t = layout(shared, (&space, &sets), (&f, k), converged, |n| {
                Ok(4 * n * n)
            })?;
            Ok::<_, fb_core::error_handling::Error>((
                t.point.device.bytes(),
                t.point.pinned.bytes(),
                t.spans.others(),
            ))
        };
        let plan = bytes(None).expect("the plan's");
        for w in [0.4, 0.5 - 1e-6, 1.000_001e-6] {
            assert_eq!(bytes(Some(&[1.0 - w, w])).expect("its own"), plan, "{w}");
        }
        for w in [0.5, 0.0, 1e-9] {
            assert!(bytes(Some(&[1.0 - w, w])).is_err(), "{w} is refused");
        }
    }
}
