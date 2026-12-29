//! `nevpt2_response`'s point, the first part of its body ([`prelude`]): what
//! the Lagrangian is taken at, over the caller's lease, so another step can
//! build it once and solve a Lagrangian at it as often as it needs
//! (`docs/nevpt2_gradient.md`, "What it holds").

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::sigma::Sigma;
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Lease, PinnedScratch};
use fb_core_gpu::device::{Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::{scope, turn_read};
use fb_integrals::df_eri::{ActiveSpaceInto, ActiveSpaceScratch, EriDims, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::Hessian;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::response_tolerance_for;
use fb_mrpt::nevpt2::state::Reference;

use super::tenants::{PreludeSpans, integrals};
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::eri::EriStep;

/// What [`prelude`] hands its body: the strings on gpu0 and the roots over
/// them of the parity their solve leaves them
/// ([`Reference::parity_of`]), the core energy,
/// H₀'s sigma and the active-space integrals, h and B over every orbital on gpu0
/// (`n_mo²` and `[p][q][Q]`; B empty where the layout holds it on its host
/// end alone, `tenants::layout`'s), H̃ over H at [`response_tolerance_for`]
/// the Z-vector's, g and H's diagonal over the packed pairs on the host,
/// and B's host end: B itself where B is not on gpu0, the body's to read
/// until it is done with B, else free for the body's own reads; and the
/// active-space integrals' scratch, done with, for the body's own calls at
/// the same orbital counts (the Lagrangian's gate,
/// `fb_mrpt::nevpt2::lagrangian::Spans::carve_lent`).
pub(in crate::steps) struct Point<'p, 'l> {
    pub(in crate::steps) roots: (
        (&'p DeviceStringSet<'p>, &'p DeviceStringSet<'p>),
        (Part<'p, f64>, Parity),
    ),
    pub(in crate::steps) e_core: f64,
    pub(in crate::steps) sigma: &'p Sigma<'p>,
    pub(in crate::steps) into: &'p ActiveSpaceInto<'p>,
    pub(in crate::steps) integrals: (Part<'p, f64>, Part<'p, f64>),
    /// F^I, F^A and F at the roots' γ and Γ, and γ (`n_act²`) and Γ
    /// (`n_act⁴`) on gpu0.
    pub(in crate::steps) fock: &'p Matrices<'p>,
    pub(in crate::steps) rdms: (Part<'p, f64>, Part<'p, f64>),
    pub(in crate::steps) relaxed: RelaxedHessian<'p, 'l>,
    pub(in crate::steps) gradient: &'p [f64],
    pub(in crate::steps) diagonal: &'p [f64],
    pub(in crate::steps) h_b: PinnedScratch<'l, f64>,
    pub(in crate::steps) active_space: ActiveSpaceScratch<DeviceScratch<'l, f64>>,
}

/// `nevpt2_response`'s calls' least of the ERI buffer, device and pinned:
/// the active-space integrals', the pass of two densities over the occupied
/// orbitals (F^I's, H's and the gate's), B's transform of C by C and Λ's
/// half-transform over every orbital; none without an active space or an
/// aux basis.
pub(super) fn least(shared: &Shared) -> Option<(usize, usize)> {
    let (Ok((space, _)), Some(_)) = (crate::steps::nevpt2::space(shared), &shared.aux) else {
        return None;
    };
    let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
    let m = d.n_ao;
    let calls = [
        EriManager::active_space_least(d, (m, space.n_act), eri.ring),
        EriManager::jk_least(d, (Some(space.n_core + space.n_act), 1), (2, eri.ring)),
        EriManager::transform_least(d, (m, m)),
        EriManager::lambda_least(d, (m, m)),
    ];
    Some((calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1))))
}

/// The swap parity `nevpt2_response`'s roots declare to the builders over
/// `sets`, which its layout plans `rdm3` and its adjoint at: none in a
/// Hessian's run, whose builders declare none, else the solver's, the
/// [`Point`]'s ([`Reference::parity_of`]; `docs/nevpt2.md`, "Conventions
/// and layouts").
pub(super) fn parity(shared: &Shared, sets: &(StringSet, StringSet)) -> Parity {
    let hessian = (shared.config).written::<crate::steps::hessian::sum::Hessian<crate::Scf>>();
    match hessian {
        true => Parity::None,
        false => Reference::parity_of((&sets.0, &sets.1)),
    }
}

/// `nevpt2_response`'s point, under its scope `point`, in `t`'s tenants of
/// the caller's `scratch` on gpu0, at the core Hamiltonian `h` and the
/// orbitals `c`, `m` of them, every one an AO's, `nc` core and `a` active:
/// h and B over every orbital ([`integrals`]), the strings `sets` and the
/// two sigmas, the active-space integrals and H₀ into the sigma, γ and Γ of
/// the roots `vectors` at `weights`, the Fock matrices and g
/// ([`fock::build`]), H ([`Hessian::new`]) and H̃ over it at the roots'
/// `energies` ([`RelaxedHessian`]), its response at
/// [`response_tolerance_for`] `tolerance`; then `body` at the [`Point`],
/// whose answer it hands back. Another step runs it once and solves at the
/// point inside `body` as often as it needs, `nevpt2_response`'s
/// Lagrangian once.
///
/// # Errors
/// [`Pairs::new`]'s, a gemm's, a copy's or a read's failure, the manager
/// calls', the RDMs', the Fock's, H's and H̃'s; then `body`'s.
#[expect(
    clippy::type_complexity,
    reason = "the orbitals and their counts, then the roots, as compute holds them"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the point's builds in the order their shared scratch allows, each reading the last one's"
)]
pub(in crate::steps) fn prelude<'l, R>(
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    (t, scratch): (PreludeSpans, &'l Lease<'_>),
    ((h, c, m), (nc, a), e_nuc): ((Part<'_, f64>, Part<'_, f64>, usize), (usize, usize), f64),
    (sets, (energies, weights, vectors), tolerance): (
        &(StringSet, StringSet),
        (&[f64], &[f64], Part<'_, f64>),
        f64,
    ),
    body: impl FnOnce(&mut Held<'_>, Point<'_, 'l>) -> Result<R>,
) -> Result<R> {
    let q = at.0.n_aux;
    let count = Pairs::new(m, nc, a)?.count();
    let dev = |span| scratch.device(GPU0, span);

    let point = scope!(info, "point");
    let (mut h_mo, mut b_mo, h_b) = (dev(t.h_mo), t.b_mo.map(dev), scratch.pinned(GPU0, t.h_b));
    let into = (&mut dev(t.t), &mut h_mo, b_mo.as_mut(), h_b);
    let h_b = integrals(manager, at, held, (h, c, m), into)?;

    let strings = (t.strings).carve(held.gpu(GPU0).stream(), sets, scratch)?;
    let strings = (&strings.0, strings.1.as_ref().unwrap_or(&strings.0));
    let (mut sigma, mut response) = (
        t.sigmas.0.carve(scratch, GPU0),
        t.sigmas.1.carve(scratch, GPU0),
    );
    let (mut h_eff, mut eri_act) = (dev(t.h_eff), dev(t.eri));
    let (mut ppaa, mut papa) = (dev(t.ppaa), dev(t.papa));
    let mut into = ActiveSpaceInto {
        h_eff: part_mut(&mut h_eff, 0, a * a),
        eri: part_mut(&mut eri_act, 0, a.pow(4)),
        ppaa: part_mut(&mut ppaa, 0, m * m * a * a),
        papa: part_mut(&mut papa, 0, m * m * a * a),
    };
    let mut slab = scratch.pinned(GPU0, t.h_slab);
    let mut active_space = t.active_space.carve(scratch);
    let e_core = manager.active_space(
        at.0,
        at.1,
        held,
        (h, c, m),
        (nc, a),
        e_nuc,
        (&mut active_space, &mut slab),
        &mut into,
    )?;
    // H₀ into the sigma: (tu|vw) column-major is its row-major order,
    // by its 8-fold symmetry, and h_eff is symmetric.
    let on = held.gpu(GPU0).stream();
    let reads = on
        .download(scratch.pinned(GPU0, t.h_h_eff), &into.h_eff)?
        .join(on.download(scratch.pinned(GPU0, t.h_eri), &into.eri)?)?;
    let (h_h_eff, h_eri) = turn_read!(reads)?;
    let staging = scratch.pinned(GPU0, t.h_sigma);
    drop(sigma.set_integrals(on, e_core, &h_h_eff[..a * a], &h_eri[..a.pow(4)], staging)?);

    let (mut gamma, mut gamma2) = (dev(t.gamma), dev(t.gamma2));
    fb_ci::rdm::rdm12(
        held.gpu(GPU0),
        strings,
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
        gradient: part_mut(&mut g_packed, 0, count),
    };
    let mut fock_scratch = dev(t.fock);
    let (_, _energy_end) = fock::build(
        manager,
        at,
        held,
        (h, c, m),
        (nc, a),
        (e_core, &into),
        (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        (&mut fock_scratch, scratch.pinned(GPU0, t.h_energy)),
        &mut matrices,
    )?;
    let gradient = turn_read!(
        (held.gpu(GPU0).stream()).download(scratch.pinned(GPU0, t.h_g), &matrices.gradient)?
    )?;
    let mut store = dev(t.store);
    let (hessian, diagonal) = Hessian::new(
        manager,
        at,
        held,
        (h, c, m),
        (nc, a),
        &into,
        (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
        &matrices,
        (&mut store, scratch.pinned(GPU0, t.h_hessian)),
    )?;
    let mut responding = t.response.carve(scratch);
    let relaxed = RelaxedHessian::new(
        hessian,
        held,
        (&sigma, &mut response),
        strings,
        (energies, weights, vectors),
        (
            part(&matrices.inactive, 0, m * m),
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        &mut responding,
    )?
    .response_tolerance(response_tolerance_for(tolerance));
    drop(point);
    body(
        held,
        Point {
            roots: (strings, (vectors, Reference::parity_of((&sets.0, &sets.1)))),
            e_core,
            sigma: &sigma,
            into: &into,
            integrals: (
                part(&h_mo, 0, m * m),
                b_mo.as_ref()
                    .map_or(part(&h_mo, 0, 0), |b| part(b, 0, q * m * m)),
            ),
            fock: &matrices,
            rdms: (part(&gamma, 0, a * a), part(&gamma2, 0, a.pow(4))),
            relaxed,
            gradient: &gradient[..count],
            diagonal: &diagonal[..count],
            h_b,
            active_space,
        },
    )
}
