//! The `caspt2` step's scratch on gpu0 ([`layout`]): the strings, `(h,
//! B)` in the orbitals and B's host end, then the body's, the
//! state-specific or the multistate; and the reference's space
//! ([`space`]).

use fb_ci::rdm::{Parity, rdm3_scratch_len, rdm4_f_scratch_len};
use fb_ci::strings::{Space as CiSpace, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_mcscf::caspt2::state::Spans;
use fb_mcscf::caspt2::{Space, multistate};
use fb_mcscf::nevpt2::adjoint::TILE_BYTES;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::{casci, ras};

use super::Caspt2Step;
use super::options::Multistate;
use crate::bus::{Config, Dims, Shared};
use crate::steps::casci::body::Strings;
use crate::steps::casci::{CasciStep, RasciStep};
use crate::steps::casscf::{CasscfStep, RasscfStep};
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
    pub(super) strings: Strings,
    /// `Cᵀ h C`, `n²`.
    pub(super) h: Span<f64>,
    /// B, `[p][q][Q]`, `n² n_aux`; its first `n²` hold `h C` before.
    pub(super) b: Span<f64>,
    /// B's host end, the transform's slab.
    pub(super) slab: Span<f64>,
    pub(super) body: Body,
}

/// What the reference is over: its space, its strings and its roots,
/// and of a RAS reference its spec, and its space and extended space over
/// the strings.
pub(super) struct Over {
    pub(super) space: selection::Space,
    pub(super) sets: (StringSet, StringSet),
    pub(super) roots: usize,
    pub(super) ras: Option<(ras::Spec, CiSpace, CiSpace)>,
}

impl Over {
    /// A CI vector's length: every determinant, or the RAS space's.
    pub(super) fn dim(&self) -> usize {
        self.ras.as_ref().map_or_else(
            || self.sets.0.count() * self.sets.1.count(),
            |(_, over, _)| over.dimension(),
        )
    }
}

/// The reference the config writes, the one of `[casscf]`, `[casci]`,
/// `[rasscf]` and `[rasci]` (`docs/caspt2.md`, "The four references"),
/// `[casscf]`'s where it writes none, which setup refuses first.
///
/// # Errors
/// [`selection::Space::new`]'s, the RAS tables' refusals and
/// [`casci::determinants`]', which setup refuses first.
pub(super) fn space(config: &Config, dims: &Dims) -> Result<Over> {
    let (space, spec, roots) = if config.written::<RasscfStep>() {
        let table = config.options::<RasscfStep>();
        let (space, spec) = table.over(config, dims)?;
        (space, Some(spec), table.nroots)
    } else if config.written::<RasciStep>() {
        let table = config.options::<RasciStep>();
        let (space, spec) = table.over(config, dims)?;
        (space, Some(spec), table.nroots)
    } else if config.written::<CasciStep>() {
        let table = config.options::<CasciStep>();
        (table.space(config, dims)?, None, table.nroots)
    } else {
        let table = config.options::<CasscfStep>();
        (table.space(config, dims)?, None, table.nroots)
    };
    let (sets, spaces) = casci::determinants(space.n_act, space.electrons, spec.as_ref())?;
    let ras = spec
        .zip(spaces)
        .map(|(spec, (over, extended))| (spec, over, extended));
    Ok(Over {
        space,
        sets,
        roots,
        ras,
    })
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

/// [`Tenants`] over the reference, `lwork` syevd's work at an order on
/// gpu0, the body the multistate one with `multistate`, and over a RAS
/// reference [`Spans::restricted`]'s or [`multistate::Spans::restricted`]'s.
///
/// # Errors
/// [`Spans::new`]'s, [`Spans::restricted`]'s, [`multistate::Spans::new`]'s
/// and [`multistate::Spans::restricted`]'s.
pub(super) fn layout(
    shared: &Shared,
    over: &Over,
    lwork: impl FnMut(usize) -> Result<usize>,
) -> Result<Tenants> {
    let (space, roots) = (&over.space, over.roots);
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (na, nb) = space.electrons;
    let strings = Strings::new(&mut device, &mut pinned, &over.sets, na != nb);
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
    let dim = over.dim();
    // The RDMs' tiles walk every determinant, or the extended space's.
    let rows = over.ras.as_ref().map_or(dim, |(_, _, e)| e.dimension());
    let width = tile(a, rows);
    let at = (&mut device, &mut pinned);
    let body = match (options.multistate, &over.ras) {
        (Multistate::None, None) => Body::State(Spans::new(
            at.0,
            at.1,
            body_space,
            (dim, roots, width),
            lwork,
        )?),
        (Multistate::None, Some((spec, _, _))) => Body::State(Spans::restricted(
            at.0,
            at.1,
            body_space,
            spec,
            (roots, width),
            lwork,
        )?),
        (_, None) => Body::Multistate(multistate::Spans::new(
            at.0,
            at.1,
            body_space,
            (dim, roots, width),
            lwork,
        )?),
        (_, Some((spec, _, _))) => Body::Multistate(multistate::Spans::restricted(
            at.0,
            at.1,
            body_space,
            spec,
            (roots, width),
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
