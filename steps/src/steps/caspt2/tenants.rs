//! The `caspt2` step's scratch on gpu0 ([`layout`]): the strings, `(h,
//! B)` in the orbitals and B's host end, then the body's, the
//! state-specific or the multistate; and the reference's space
//! ([`space`]).

use fb_ci::rdm::{Parity, rdm3_scratch_len, rdm4_f_scratch_len};
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_mcscf::caspt2::state::Spans;
use fb_mcscf::caspt2::{Space, multistate};
use fb_mcscf::nevpt2::adjoint::TILE_BYTES;
use fb_mcscf::nevpt2::integrals::Counts;

use super::Caspt2Step;
use super::options::Multistate;
use crate::bus::{Config, Dims, Shared};
use crate::steps::nevpt2::tenants::reference;
use crate::steps::selection;

/// The body's tenants: the state-specific or the multistate.
pub(super) enum Body {
    /// The state-specific.
    State(Spans),
    /// The multistate.
    Multistate(multistate::Spans),
}

/// The step's scratch: the strings, `(h, B)` in the orbitals and B's host
/// end, then the body's ([`Spans::new`]).
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) strings: StringSpans,
    /// `Cᵀ h C`, `n²`.
    pub(super) h: Span<f64>,
    /// B, `[p][q][Q]`, `n² n_aux`; its first `n²` hold `h C` before.
    pub(super) b: Span<f64>,
    /// B's host end, the transform's slab.
    pub(super) slab: Span<f64>,
    pub(super) body: Body,
}

/// The reference's space, its strings and its roots: `[casci]`'s where
/// the config writes it, else `[casscf]`'s.
///
/// # Errors
/// [`selection::Space::new`]'s and [`StringSet::new`]'s, which setup
/// refuses first.
pub(super) fn space(
    config: &Config,
    dims: &Dims,
) -> Result<(selection::Space, (StringSet, StringSet), usize)> {
    let (space, roots) = reference(config, dims)?;
    let (na, nb) = space.electrons;
    let sets = (
        StringSet::new(space.n_act, na)?,
        StringSet::new(space.n_act, nb)?,
    );
    Ok((space, sets, roots))
}

/// The widest RDM tile, in determinants of `dim`, whose `rdm3` and
/// `rdm4_f` scratch each fit [`TILE_BYTES`] over `a` active orbitals; one
/// determinant where none does.
fn tile(a: usize, dim: usize) -> usize {
    let fits = |w: usize| {
        let len = rdm3_scratch_len(a, dim, w, Parity::None).max(rdm4_f_scratch_len(
            a,
            dim,
            w,
            Parity::None,
        ));
        len.saturating_mul(size_of::<f64>()) <= TILE_BYTES
    };
    let (mut lo, mut hi) = (1, dim.max(1));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match fits(mid) {
            true => lo = mid,
            false => hi = mid - 1,
        }
    }
    lo
}

/// [`Tenants`] over the space and its strings, `lwork` syevd's work at an
/// order on gpu0, the body the multistate one with `multistate`.
///
/// # Errors
/// [`Spans::new`]'s and [`multistate::Spans::new`]'s.
pub(super) fn layout(
    shared: &Shared,
    (space, sets, roots): (&selection::Space, &(StringSet, StringSet), usize),
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (na, nb) = space.electrons;
    let strings = StringSpans::new(&mut device, &mut pinned, sets, na != nb);
    let (n, q) = (shared.dims.n_ao, shared.dims.eri.n_aux);
    let (h, b, slab) = (
        device.span(n * n),
        device.span(n * n * q),
        pinned.span(n * n * q),
    );
    let (nc, a) = (space.n_core, space.n_act);
    // `Caspt2Table::check` refuses a count past the reference's core.
    let options = shared.options::<Caspt2Step>();
    let frozen = options.frozen(&shared.dims).min(nc);
    let body_space = Space {
        counts: Counts {
            aux: q,
            core: nc - frozen,
            act: a,
            virt: n - nc - a,
        },
        frozen,
    };
    let dim = sets.0.count() * sets.1.count();
    let shape = (dim, roots, tile(a, dim));
    let body = match options.multistate {
        Multistate::None => Body::State(Spans::new(
            &mut device,
            &mut pinned,
            body_space,
            shape,
            lwork,
        )?),
        _ => Body::Multistate(multistate::Spans::new(
            &mut device,
            &mut pinned,
            body_space,
            shape,
            lwork,
        )?),
    };
    Ok(Tenants {
        device,
        pinned,
        strings,
        h,
        b,
        slab,
        body,
    })
}
