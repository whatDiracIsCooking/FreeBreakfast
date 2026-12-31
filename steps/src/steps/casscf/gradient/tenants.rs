//! The scratch of `DfGradient<Casscf>` ([`Tenants`]) and of
//! `casscf_response` ([`ResponseTenants`]), each one layout for
//! `mem_budget`'s declaration and the body's carving, and the space they
//! are laid out over, in a module of its own beside the steps, which
//! would pass their length's cap with it.

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::{StringSet, StringSpans};
use fb_core::error_handling::{Error, Result};
use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, EriManager, PassSize};
use fb_mcscf::hessian::{self, host_len};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::Response;
use fb_mcscf::{fock, gradient, nac, zvector};

use super::dynamic::{self, Solves};
use crate::bus::{Dims, Shared};
use crate::steps::caspt2::Caspt2Step;
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::options::ResponseSolve;
use crate::steps::eri::EriStep;
use crate::steps::nevpt2::Nevpt2Step;
use crate::steps::selection::Space;

/// The step's scratch on gpu0, one layout for `mem_budget`'s declaration
/// and the body's carving: [`gradient::Spans`]' first (a state average's
/// [`gradient::Spans::lagrangian`]), the manager's
/// tenants at the start of each kind, then the active-space integrals,
/// γ and Γ, the four Fock matrices, the Fock's and the RDMs' scratch, D
/// and W, of a coupling the CSF matrix's scratch
/// ([`nac::scratch_len`]), both strings and the active-space call's
/// scratch ([`EriManager::active_space_scratch`]); pinned, the strings'
/// staging, the
/// half-transform's slab, the energy's two sums and the host ends of γ, Γ,
/// D and W.
pub(in crate::steps) struct Tenants {
    pub(in crate::steps) device: Layout,
    pub(in crate::steps) pinned: Layout,
    pub(in crate::steps) body: gradient::Spans,
    pub(in crate::steps) prelude: PreludeSpans,
    pub(in crate::steps) d: Span<f64>,
    pub(in crate::steps) w: Span<f64>,
    pub(in crate::steps) csf: Option<Span<f64>>,
    pub(in crate::steps) strings: StringSpans,
    pub(in crate::steps) h_gamma: Span<f64>,
    pub(in crate::steps) h_gamma2: Span<f64>,
    pub(in crate::steps) h_d: Span<f64>,
    pub(in crate::steps) h_w: Span<f64>,
}

/// [`Tenants`]' share that `passes::prelude` carves: the active space's
/// integrals and its call's scratch, γ and Γ, the four Fock matrices and
/// the Fock's and the RDMs' scratch; pinned, the half-transform's slab and
/// the energy's two sums.
pub(in crate::steps) struct PreludeSpans {
    pub(in crate::steps) h_eff: Span<f64>,
    pub(in crate::steps) eri: Span<f64>,
    pub(in crate::steps) ppaa: Span<f64>,
    pub(in crate::steps) papa: Span<f64>,
    pub(in crate::steps) gamma: Span<f64>,
    pub(in crate::steps) gamma2: Span<f64>,
    pub(in crate::steps) matrices: [Span<f64>; 4],
    pub(in crate::steps) fock: Span<f64>,
    pub(in crate::steps) rdm: Span<f64>,
    pub(in crate::steps) active_space: ActiveSpaceScratch<Span<f64>>,
    pub(in crate::steps) h_slab: Span<f64>,
    pub(in crate::steps) h_energy: Span<f64>,
}

/// [`Tenants`] over `space` and the strings `sets`, for `roots` roots:
/// one root's functional alone, or a state average's Lagrangian, a
/// `coupling`'s with the CSF matrix's scratch; one root's Lagrangian too
/// where an `extra` MO adjoint joins its pass (`nevpt2_response`'s), its
/// `k` adjoints' one pass ([`gradient::Spans::lagrangian`] at k) with D and
/// W k times over.
///
/// # Errors
/// [`Pairs::new`]'s, for a space that does not fit the orbitals.
pub(in crate::steps) fn layout(
    dims: &Dims,
    space: &Space,
    sets: &(StringSet, StringSet),
    (roots, coupling, extra, k): (usize, bool, bool, usize),
) -> Result<Tenants> {
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let m = n;
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let body = match roots {
        1 if !extra => gradient::Spans::new(&dims.eri, dims.n_atom, (m, a)),
        _ => gradient::Spans::lagrangian(&dims.eri, dims.n_atom, (m, nc, a), (roots, dim), k),
    };
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (d0, p0) = body.gpu0();
    let _: Span<u8> = device.span(d0);
    let _: Span<u8> = pinned.span(p0);
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    // Laid in this order, which the carving's offsets are.
    let (h_eff, eri) = (device.span(a * a), device.span(a4));
    let (ppaa, papa) = (device.span(m2a2), device.span(m2a2));
    let (gamma, gamma2) = (device.span(a * a), device.span(a4));
    let matrices = [m * m, m * m, m * m, count].map(|len| device.span(len));
    let fock = device.span(fock::scratch_len(n, m, a));
    let rdm = device.span(rdm::scratch_len(a, dim));
    let (d, w) = (device.span(k * n * n), device.span(k * n * n));
    let csf = coupling.then(|| device.span(nac::scratch_len(n, a, dim)));
    let strings = StringSpans::new(&mut device, &mut pinned, sets, true);
    let active_space = EriManager::active_space_scratch(&mut device, &dims.eri, (m, a));
    let (h_slab, h_energy) = (pinned.span(q * a * m), pinned.span(2));
    Ok(Tenants {
        prelude: PreludeSpans {
            h_eff,
            eri,
            ppaa,
            papa,
            gamma,
            gamma2,
            matrices,
            fock,
            rdm,
            active_space,
            h_slab,
            h_energy,
        },
        d,
        w,
        csf,
        strings,
        h_gamma: pinned.span(a * a),
        h_gamma2: pinned.span(a4),
        h_d: pinned.span(n * n),
        h_w: pinned.span(n * n),
        device,
        pinned,
        body,
    })
}

/// The `casscf_response` step's scratch on gpu0, one layout for
/// `mem_budget`'s declaration and the body's carving: the active-space
/// integrals, γ and Γ, the four Fock matrices, the Fock's and the RDMs'
/// scratch, H's store and the right-hand side g_I (with dynamic weights G,
/// every root's g_r side by side, then a coupling's g^(IJ)), then one H̃ product's
/// ([`Response::new`], one column) and the solves' ([`Solves`]), both
/// strings, the two sigmas' tables (H₀'s and the response's H′) and the
/// active-space call's scratch; pinned, the strings' staging, the half-transform's slab, the energy's two sums,
/// h_eff's and (tu|vw)'s host ends, the sigma's staging and H's host, then
/// theirs.
pub(super) struct ResponseTenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) h_eff: Span<f64>,
    pub(super) eri: Span<f64>,
    pub(super) ppaa: Span<f64>,
    pub(super) papa: Span<f64>,
    pub(super) gamma: Span<f64>,
    pub(super) gamma2: Span<f64>,
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    pub(super) rdm: Span<f64>,
    pub(super) store: Span<f64>,
    pub(super) rhs: Span<f64>,
    pub(super) strings: StringSpans,
    pub(super) sigmas: (SigmaSpans, SigmaSpans),
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    pub(super) h_slab: Span<f64>,
    pub(super) h_energy: Span<f64>,
    pub(super) h_h_eff: Span<f64>,
    pub(super) h_eri: Span<f64>,
    pub(super) h_sigma: Span<f64>,
    pub(super) h_hessian: Span<f64>,
    pub(super) response: Response,
    pub(super) solves: Solves,
}

/// [`ResponseTenants`] over `space` and the strings `sets`, for `[casscf]`'s roots and dynamic weights where
/// given, of a coupling where the plan's ([`pair`]).
///
/// [`pair`]: super::coupling::pair
///
/// # Errors
/// [`Pairs::new`]'s, for a space that does not fit the orbitals,
/// [`SigmaSpans::new`]'s, and `[casscf]`'s refusal of its dynamic
/// weights, which setup refuses first.
pub(super) fn response_layout(
    shared: &Shared,
    space: &Space,
    sets: &(StringSet, StringSet),
) -> Result<ResponseTenants> {
    let (dims, casscf) = (&shared.dims, shared.options::<CasscfStep>());
    let (roots, weights) = (casscf.nroots, casscf.dynamic_weights()?);
    let coupling = super::coupling::pair(&shared.config).is_some();
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let m = n;
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    let h_eff = device.span(a * a);
    let eri = device.span(a4);
    let ppaa = device.span(m2a2);
    let papa = device.span(m2a2);
    let gamma = device.span(a * a);
    let gamma2 = device.span(a4);
    let matrices = [m * m, m * m, m * m, count].map(|len| device.span(len));
    let fock = device.span(fock::scratch_len(n, m, a));
    let rdm = device.span(rdm::scratch_len(a, dim));
    let store = device.span(hessian::store_len(n, m, nc, a));
    let rhs = device.span(count * columns(roots, weights.is_some(), coupling));
    let strings = StringSpans::new(&mut device, &mut pinned, sets, true);
    let sigma = |device: &mut Layout| SigmaSpans::new(device, &sets.0, &sets.1);
    let sigmas = (sigma(&mut device)?, sigma(&mut device)?);
    let active_space = EriManager::active_space_scratch(&mut device, &dims.eri, (m, a));
    let h_slab = pinned.span(q * a * m);
    let h_energy = pinned.span(2);
    let h_h_eff = pinned.span(a * a);
    let h_eri = pinned.span(a4);
    let h_sigma = pinned.span(sigmas.0.staging_len());
    let h_hessian = pinned.span(host_len(m, nc, a));
    let response = Response::new(
        &mut device,
        &mut pinned,
        &sigmas.0,
        (&sets.0, &sets.1),
        (m, nc, a),
        (roots, 1),
    )
    .deflating(&mut device, &mut pinned);
    let solves = match weights {
        Some(weights) => Solves::Dynamic(dynamic::Spans::new(
            &mut device,
            &mut pinned,
            (count, weights, coupling),
            (roots, dim * roots),
        )),
        None if casscf.response_solve == ResponseSolve::Coupled => Solves::Coupled(Box::new(
            super::coupled::Spans::new(&mut device, &mut pinned, (count, roots, dim)),
        )),
        None => Solves::One(zvector::Spans::new(&mut device, &mut pinned, count, roots)),
    };
    Ok(ResponseTenants {
        device,
        pinned,
        h_eff,
        eri,
        ppaa,
        papa,
        gamma,
        gamma2,
        matrices,
        fock,
        rdm,
        store,
        rhs,
        strings,
        sigmas,
        active_space,
        h_slab,
        h_energy,
        h_h_eff,
        h_eri,
        h_sigma,
        h_hessian,
        response,
        solves,
    })
}

/// The right-hand sides `casscf_response` solves, each its own solve:
/// the functional's one at fixed weights; with dynamic weights each of
/// the `roots` roots' g_r, then a coupling's g^(IJ) where `coupling`.
pub(super) fn columns(roots: usize, dynamic: bool, coupling: bool) -> usize {
    match dynamic {
        true => roots + usize::from(coupling),
        false => 1,
    }
}

/// The length of `DfGradient<Casscf>`'s store and of its partner, each
/// on the heap: `n_aux × n_occ × n_occ` for one root, `n_aux × n_occ ×
/// n_mo` for a state average's Lagrangian, `n_occ` the `occupied`, and
/// `n_aux × n_mo × n_mo` beside an extra MO adjoint where `adjoint`
/// (the gradient's pass beside `[nevpt2]` or `[caspt2]`, [`extra`];
/// [`gradient::adjoint_fits`]'s refusals at the store k times over beside
/// its one partner, k the shared pass's adjoints, `passes::adjoints`): the
/// CASSCF Hessian's one-root pass takes none, `[nevpt2]` or not.
///
/// # Errors
/// `Unsupported`: [`gradient::fits`]'s (of a state average
/// [`gradient::lagrangian_fits`]'s) over `gpus` GPUs, naming `[eri]
/// mem_per_gpu`; and the store and its partner past the host cap.
pub(in crate::steps::casscf) fn pass_store_len(
    shared: &Shared,
    aux: &BasisSet,
    (occupied, adjoint): (usize, bool),
    gpus: usize,
) -> Result<usize> {
    let (dims, o) = (&shared.dims, occupied);
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let limit = shared.options::<EriStep>().mem_per_gpu;
    let k = match shared.options::<CasscfStep>().nroots {
        _ if adjoint => {
            let caps = (limit, shared.host_cap);
            let k = super::passes::adjoints(&shared.config);
            gradient::adjoint_fits(&dims.eri, aux, (o, n), gpus, caps, k)?;
            return Ok(q * n * n);
        }
        1 => {
            gradient::fits(&dims.eri, aux, o, gpus, limit)?;
            o
        }
        _ => {
            gradient::lagrangian_fits(&dims.eri, aux, (o, n), gpus, limit)?;
            n
        }
    };
    let len = q.checked_mul(o).and_then(|len| len.checked_mul(k));
    let bytes = len.and_then(|len| len.checked_mul(2 * size_of::<f64>()));
    len.filter(|_| bytes.is_some_and(|b| b as u64 <= shared.host_cap))
        .ok_or_else(|| {
            Error::unsupported(format!(
                "[casscf]: the gradient's store and its partner, {q} aux functions × {o} \
                 occupied orbitals × {k} orbitals each, pass the host cap's {} bytes; there is \
                 no disk-backed store",
                shared.host_cap
            ))
        })
}

/// `DfGradient<Casscf>`'s calls' least of the ERI buffer over `gpus`
/// GPUs, device and pinned bytes: the active-space integrals'
/// ([`EriManager::active_space_least`]), the Fock's pass of two densities
/// over the occupied orbitals ([`EriManager::jk_least`]) and the
/// gradient's transform, fitted Coulomb vector, fit and pass two at its
/// `n_occ × n_occ` store ([`gradient::least`]); of a state average, the
/// Lagrangian's at `n_occ × n_mo` ([`gradient::lagrangian_least`]). None
/// before setup's refusals of the space or a missing aux set.
pub(super) fn df_least(shared: &Shared, gpus: usize) -> Option<(usize, usize)> {
    let (Ok((space, _)), Some(aux)) = (space_of(shared), &shared.aux) else {
        return None;
    };
    let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
    let o = space.n_core + space.n_act;
    let pass = match shared.options::<CasscfStep>().nroots {
        _ if extra(shared) => gradient::adjoint_least(d, aux, (o, d.n_ao), gpus),
        1 => gradient::least(d, aux, o, gpus),
        _ => gradient::lagrangian_least(d, aux, (o, d.n_ao), gpus),
    };
    let calls = [
        EriManager::active_space_least(d, (d.n_ao, space.n_act), eri.ring),
        EriManager::jk_least(d, (Some(o), 1), PassSize::new(2, eri.ring)),
        pass,
    ];
    Some((calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1))))
}

/// Whether `DfGradient<Casscf>`'s pass takes an extra MO adjoint,
/// `nevpt2_response`'s or `caspt2_response`'s: `[gradient]` beside
/// `[nevpt2]` or `[caspt2]` (`docs/nevpt2_gradient.md`, "The derivative
/// pass"), its store then `n_aux × n_mo × n_mo`.
pub(in crate::steps::casscf) fn extra(shared: &Shared) -> bool {
    let config = &shared.config;
    config.written::<Nevpt2Step>() || config.written::<Caspt2Step>()
}

/// The step whose multipliers `DfGradient<Casscf>`'s pass takes, an
/// optional read it asks for: `nevpt2_response`'s beside `[nevpt2]`,
/// `caspt2_response`'s beside `[caspt2]` ([`extra`]), `casscf_response`'s
/// of a state average, none at one root.
pub(super) fn multipliers(shared: &Shared) -> Option<&'static str> {
    let response = (shared.options::<CasscfStep>().nroots > 1).then_some("casscf_response");
    match (
        shared.config.written::<Nevpt2Step>(),
        shared.config.written::<Caspt2Step>(),
    ) {
        (true, _) => Some("nevpt2_response"),
        (false, true) => Some("caspt2_response"),
        (false, false) => response,
    }
}

/// The space `[casscf]` names, and its strings.
///
/// # Errors
/// [`Space::new`]'s and [`StringSet::new`]'s, which setup refuses first.
pub(in crate::steps::casscf) fn space_of(
    shared: &Shared,
) -> Result<(Space, (StringSet, StringSet))> {
    let space = (shared.options::<CasscfStep>()).space(&shared.config, &shared.dims)?;
    let (na, nb) = space.electrons;
    let sets = (
        StringSet::new(space.n_act, na)?,
        StringSet::new(space.n_act, nb)?,
    );
    Ok((space, sets))
}
