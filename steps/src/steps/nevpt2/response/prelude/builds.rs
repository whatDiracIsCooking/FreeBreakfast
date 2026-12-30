//! The point's builds past the active-space integrals, each over its own
//! tenants and then the next: γ, Γ, the Fock matrices and g
//! ([`densities`]), then H, H̃ and the body at the [`Point`]
//! ([`hessians`]).

use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::{Held, Scope};
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::zvector::response_tolerance_for;
use fb_mrpt::nevpt2::state::Reference;

use super::Point;
use crate::steps::GPU0;

/// What every build of the point is taken at.
pub(super) struct At<'a, 's, 'l> {
    pub(super) manager: &'a EriManager,
    pub(super) at: (&'a EriDims, &'a BasisSet),
    pub(super) scratch: &'l Lease<'s>,
    /// The core Hamiltonian, the orbitals and their count.
    pub(super) orbitals: (Part<'a, f64>, Part<'a, f64>, usize),
    /// The core and the active orbitals.
    pub(super) space: (usize, usize),
    pub(super) sets: &'a (StringSet, StringSet),
    /// The roots' energies, their weights and the roots on gpu0.
    pub(super) roots: (&'a [f64], &'a [f64], Part<'a, f64>),
    /// `[casscf] response_tolerance`.
    pub(super) tolerance: f64,
    /// The packed rotating pairs.
    pub(super) count: usize,
}

/// The spans of [`densities`]' tenants, and [`hessians`]'.
pub(super) struct Later {
    pub(super) gamma: Span<f64>,
    pub(super) gamma2: Span<f64>,
    pub(super) rdm: Span<f64>,
    /// F^I, F^A, F and g.
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    pub(super) h_energy: Span<f64>,
    pub(super) h_g: Span<f64>,
    pub(super) hessians: HessianSpans,
}

/// The spans of H's store and its host end, and of H̃'s response.
pub(super) struct HessianSpans {
    pub(super) store: Span<f64>,
    pub(super) response: Response,
    pub(super) h_hessian: Span<f64>,
}

/// What the point holds once H₀ is in its sigma.
pub(super) struct First<'p, 'l> {
    /// The scope `point`, which ends before the body.
    pub(super) point: Scope,
    pub(super) strings: (&'p DeviceStringSet<'p>, &'p DeviceStringSet<'p>),
    pub(super) e_core: f64,
    pub(super) sigma: &'p Sigma<'p>,
    /// H̃'s response sigma.
    pub(super) response: &'p mut Sigma<'l>,
    pub(super) into: &'p ActiveSpaceInto<'p>,
    /// h and B over every orbital on gpu0, B empty where it is not there.
    pub(super) integrals: (Part<'p, f64>, Part<'p, f64>),
    pub(super) h_b: PinnedScratch<'l, f64>,
    pub(super) active_space: ActiveSpaceScratch<DeviceScratch<'l, f64>>,
}

/// What [`densities`] builds: γ and Γ, the Fock matrices, and g over the
/// packed pairs on the host.
struct Second<'p> {
    rdms: (Part<'p, f64>, Part<'p, f64>),
    fock: &'p Matrices<'p>,
    gradient: &'p [f64],
}

/// γ and Γ of the roots at their weights, the Fock matrices and g
/// ([`fock::build`]), g down to the host; then [`hessians`].
///
/// # Errors
/// The RDMs', the Fock's or a read's failure; then [`hessians`]'.
pub(super) fn densities<'l, R>(
    p: &At<'_, '_, 'l>,
    held: &mut Held<'_>,
    t: Later,
    first: First<'_, 'l>,
    body: impl FnOnce(&mut Held<'_>, Point<'_, 'l>) -> Result<R>,
) -> Result<R> {
    let (scratch, (h, c, m), (nc, a)) = (p.scratch, p.orbitals, p.space);
    let (_, weights, vectors) = p.roots;
    let dev = |span| scratch.device(GPU0, span);
    let (mut gamma, mut gamma2) = (dev(t.gamma), dev(t.gamma2));
    fb_ci::rdm::rdm12(
        held.gpu(GPU0),
        first.strings,
        fb_ci::sigma::Layout::Full,
        weights,
        &vectors,
        &mut gamma,
        &mut gamma2,
        &mut dev(t.rdm),
    )?;
    let [inactive, active, generalized, g_packed] = t.matrices;
    let (mut inactive, mut active) = (dev(inactive), dev(active));
    let (mut generalized, mut g_packed) = (dev(generalized), dev(g_packed));
    let mut matrices = Matrices {
        inactive: part_mut(&mut inactive, 0, m * m),
        active: part_mut(&mut active, 0, m * m),
        generalized: part_mut(&mut generalized, 0, m * m),
        gradient: part_mut(&mut g_packed, 0, p.count),
    };
    let mut fock_scratch = dev(t.fock);
    let (_, _energy_end) = fock::build(
        p.manager,
        p.at,
        held,
        (h, c, m),
        (nc, a),
        (first.e_core, first.into),
        (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        (&mut fock_scratch, scratch.pinned(GPU0, t.h_energy)),
        &mut matrices,
    )?;
    let gradient = turn_read!(
        (held.gpu(GPU0).stream()).download(scratch.pinned(GPU0, t.h_g), &matrices.gradient)?
    )?;
    let second = Second {
        rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        fock: &matrices,
        gradient: &gradient[..p.count],
    };
    hessians(p, held, t.hessians, first, &second, body)
}

/// H ([`Hessian::new`]) and H̃ over it at the roots' energies
/// ([`RelaxedHessian`]), its response at [`response_tolerance_for`] the
/// Z-vector's; then `body` at the [`Point`], past the scope `point`.
///
/// # Errors
/// H's and H̃'s; then `body`'s.
fn hessians<'l, R>(
    p: &At<'_, '_, 'l>,
    held: &mut Held<'_>,
    t: HessianSpans,
    first: First<'_, 'l>,
    second: &Second<'_>,
    body: impl FnOnce(&mut Held<'_>, Point<'_, 'l>) -> Result<R>,
) -> Result<R> {
    let (scratch, (h, c, m), (nc, a)) = (p.scratch, p.orbitals, p.space);
    let (sets, (_, _, vectors)) = (p.sets, p.roots);
    let mut store = scratch.device(GPU0, t.store);
    let (hessian, diagonal) = Hessian::new(
        p.manager,
        p.at,
        held,
        (h, c, m),
        (nc, a),
        first.into,
        second.rdms,
        second.fock,
        (&mut store, scratch.pinned(GPU0, t.h_hessian)),
    )?;
    let mut responding = t.response.carve(scratch);
    let relaxed = RelaxedHessian::new(
        hessian,
        held,
        (first.sigma, first.response),
        first.strings,
        p.roots,
        (
            part(&second.fock.inactive, 0, m * m),
            part(&first.into.ppaa, 0, m * m * a * a),
            part(&first.into.papa, 0, m * m * a * a),
        ),
        &mut responding,
    )?
    .response_tolerance(response_tolerance_for(p.tolerance));
    drop(first.point);
    body(
        held,
        Point {
            roots: (
                first.strings,
                (vectors, Reference::parity_of((&sets.0, &sets.1))),
            ),
            e_core: first.e_core,
            sigma: first.sigma,
            into: first.into,
            integrals: first.integrals,
            fock: second.fock,
            rdms: second.rdms,
            relaxed,
            gradient: second.gradient,
            diagonal: &diagonal[..p.count],
            h_b: first.h_b,
            active_space: first.active_space,
        },
    )
}
