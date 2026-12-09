//! The `casscf_df_gradient` step's scratch, one layout for `mem_budget`'s
//! declaration and the body's carving ([`Tenants`]), and the space it is
//! laid out over, in a module of its own beside the step, which would
//! pass its length's cap with it.

use fb_ci::rdm;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_mcscf::fock;
use fb_mcscf::gradient;
use fb_mcscf::orbital_pairs::Pairs;

use crate::bus::{Dims, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::selection::Space;

/// The step's scratch on gpu0, one layout for `mem_budget`'s declaration
/// and the body's carving: [`gradient::Spans`]' first, the manager's
/// tenants at the start of each kind, then the active-space integrals,
/// γ and Γ, the four Fock matrices, the Fock's and the RDMs' scratch, D
/// and W; pinned, the strings' staging, the half-transform's slab, the
/// energy's two sums and the host ends of γ, Γ, D and W.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) body: gradient::Spans,
    pub(super) h_eff: Span<f64>,
    pub(super) eri: Span<f64>,
    pub(super) ppaa: Span<f64>,
    pub(super) papa: Span<f64>,
    pub(super) gamma: Span<f64>,
    pub(super) gamma2: Span<f64>,
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    pub(super) rdm: Span<f64>,
    pub(super) d: Span<f64>,
    pub(super) w: Span<f64>,
    pub(super) h_strings: (Span<u64>, Span<u64>),
    pub(super) h_slab: Span<f64>,
    pub(super) h_energy: Span<f64>,
    pub(super) h_gamma: Span<f64>,
    pub(super) h_gamma2: Span<f64>,
    pub(super) h_d: Span<f64>,
    pub(super) h_w: Span<f64>,
}

/// [`Tenants`] over `space` and the strings `sets`.
///
/// # Errors
/// [`Pairs::new`]'s, for a space that does not fit the orbitals.
pub(super) fn layout(dims: &Dims, space: &Space, sets: &(StringSet, StringSet)) -> Result<Tenants> {
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let m = n;
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let body = gradient::Spans::new(&dims.eri, dims.n_atom, (m, a));
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (d0, p0) = body.gpu0();
    let _: Span<u8> = device.span(d0);
    let _: Span<u8> = pinned.span(p0);
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    Ok(Tenants {
        h_eff: device.span(a * a),
        eri: device.span(a4),
        ppaa: device.span(m2a2),
        papa: device.span(m2a2),
        gamma: device.span(a * a),
        gamma2: device.span(a4),
        matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
        fock: device.span(fock::scratch_len(n, m, a)),
        rdm: device.span(rdm::scratch_len(a, dim)),
        d: device.span(n * n),
        w: device.span(n * n),
        h_strings: (
            pinned.span(DeviceStringSet::staging_len(&sets.0)),
            pinned.span(DeviceStringSet::staging_len(&sets.1)),
        ),
        h_slab: pinned.span(q * a * m),
        h_energy: pinned.span(2),
        h_gamma: pinned.span(a * a),
        h_gamma2: pinned.span(a4),
        h_d: pinned.span(n * n),
        h_w: pinned.span(n * n),
        device,
        pinned,
        body,
    })
}

/// The space `[casscf]` names, and its strings.
///
/// # Errors
/// [`Space::new`]'s and [`StringSet::new`]'s, which setup refuses first.
pub(super) fn space_of(shared: &Shared) -> Result<(Space, (StringSet, StringSet))> {
    let space = (shared.options::<CasscfStep>()).space(&shared.config, &shared.dims)?;
    let (na, nb) = space.electrons;
    let sets = (
        StringSet::new(space.n_act, na)?,
        StringSet::new(space.n_act, nb)?,
    );
    Ok((space, sets))
}
