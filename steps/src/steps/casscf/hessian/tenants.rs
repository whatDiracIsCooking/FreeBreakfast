//! `casscf_df_hessian`'s scratch ([`Tenants`]), its run of atoms
//! ([`atoms`]), a run's h^x ([`core_first`]) and its calls' least of the
//! ERI buffer ([`hessian_least`]), and `casscf_hessian_response`'s scratch
//! ([`CpTenants`]) and batch of CP columns ([`cp_columns`]), in a module
//! of their own beside the steps, which would pass their length's cap
//! with them.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, DEFAULT_MEM_PER_GPU, EriManager};
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::Response;
use fb_mcscf::zvector::{BlockSpans, rotating_pairs};
use fb_mcscf::{derivative, exy, fock, hessian, hessian_explicit, sa_terms};

use super::root::RootSpans;
use crate::bus::{Dims, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::HessianShellOutput;
use crate::steps::selection::{Space, StringSpans};

/// The step's scratch on gpu0, one layout for `mem_budget`'s declaration
/// and the body's carving: [`hessian_explicit::Spans`]' first (its fit's
/// and pass's resident scratch at the start of each kind, as on every
/// other GPU), then [`exy::Spans`]' and [`derivative::Spans`]' (each with
/// its manager's records first), then the active-space integrals, γ and
/// Γ, the four Fock matrices, the Fock's and the RDMs' scratch, M¹, both
/// strings, the derivative's sigma and the active-space call's scratch;
/// pinned, the strings' staging, the half-transform's slab, the energy's
/// two sums, the host ends of γ, Γ and M¹, S^x of every coordinate, and
/// a run's h^x and V^x, which h^x sums.
pub(super) struct Tenants {
    pub(super) device: Layout,
    pub(super) pinned: Layout,
    pub(super) explicit: hessian_explicit::Spans,
    pub(super) connection: exy::Spans,
    pub(super) derivative: derivative::Spans,
    pub(super) h_eff: Span<f64>,
    pub(super) eri: Span<f64>,
    pub(super) ppaa: Span<f64>,
    pub(super) papa: Span<f64>,
    pub(super) gamma: Span<f64>,
    pub(super) gamma2: Span<f64>,
    pub(super) matrices: [Span<f64>; 4],
    pub(super) fock: Span<f64>,
    pub(super) rdm: Span<f64>,
    pub(super) m1: Span<f64>,
    pub(super) strings: StringSpans,
    pub(super) sigma: SigmaSpans,
    pub(super) active_space: ActiveSpaceScratch<Span<f64>>,
    pub(super) h_slab: Span<f64>,
    pub(super) h_energy: Span<f64>,
    pub(super) h_gamma: Span<f64>,
    pub(super) h_gamma2: Span<f64>,
    pub(super) h_m1: Span<f64>,
    pub(super) h_sx: Span<f64>,
    pub(super) h_hx: Span<f64>,
    pub(super) h_vx: Span<f64>,
    /// A state average's root's own ([`RootSpans`]); none for one root.
    pub(super) root: Option<RootSpans>,
}

/// [`Tenants`] over `space` and the strings `sets`, the derivative and the
/// connection's `R Γ` in runs of at most `most` atoms, at the average's
/// `weights`: one root's, or past one a state average's root's, the
/// explicit pass's, the connection's and the derivative's rotations laid
/// out with [`RootSpans`].
///
/// # Errors
/// [`Pairs::new`]'s, for a space that does not fit the orbitals, and
/// [`SigmaSpans::new`]'s.
#[allow(clippy::too_many_lines, reason = "one tenant a line")]
pub(super) fn layout(
    dims: &Dims,
    space: &Space,
    sets: &(StringSet, StringSet),
    most: usize,
    weights: &[f64],
) -> Result<Tenants> {
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let (m, n_atom) = (n, dims.n_atom);
    let orbitals = (m, nc, a);
    let dim = sets.0.count() * sets.1.count();
    let count = Pairs::new(m, nc, a)?.count();
    let roots = weights.len();
    let averaged = roots > 1;
    let explicit = hessian_explicit::Spans::new(&dims.eri, n_atom, orbitals, most);
    let explicit = if averaged {
        explicit.with_rotation()
    } else {
        explicit
    };
    let (mut device, mut pinned) = (Layout::new(), Layout::new());
    let (d0, p0) = explicit.gpu0();
    let _: Span<u8> = device.span(d0);
    let _: Span<u8> = pinned.span(p0);
    let connection = exy::Spans::new(
        (&mut device, &mut pinned),
        &dims.eri,
        n_atom,
        orbitals,
        most,
    );
    let connection = if averaged {
        connection.with_rotation(&mut device)
    } else {
        connection
    };
    let sigma = SigmaSpans::new(&mut device, &sets.0, &sets.1)?;
    let derivative = derivative::Spans::new(
        (&mut device, &mut pinned),
        &dims.eri,
        &sigma,
        orbitals,
        (roots, most),
    );
    let derivative = if averaged {
        derivative.with_rotation((&mut device, &mut pinned))
    } else {
        derivative
    };
    let (m2a2, a4) = (m * m * a * a, a.pow(4));
    // The run's h^x and V^x, or every coordinate's at a state average.
    let hx = 3 * if averaged { n_atom } else { most } * n * n;
    let root = if averaged {
        let terms = sa_terms::Spans::new(
            (&mut device, &mut pinned),
            &dims.eri,
            orbitals,
            (dim, weights),
            most,
        )?
        .with_z((&mut device, &mut pinned), n_atom);
        let theta = rotating_pairs(weights).filter(|&p| p).count();
        let (n3, x2) = (3 * n_atom, 9 * n_atom * n_atom);
        Some(RootSpans {
            gamma: device.span(a * a),
            gamma2: device.span(a4),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
            terms,
            h_fock: pinned.span(3 * most * m * m),
            h_hamiltonian: pinned.span(3 * most * roots * roots),
            h_z_o: pinned.span(count),
            h_z_c: pinned.span(dim * roots),
            h_z: pinned.span(count + dim * roots + theta),
            h_transition: [a * a, a4, n3 * m * m].map(|len| pinned.span(len)),
            h_base: [a * a, a4].map(|len| pinned.span(len)),
            h_pieces: [x2, x2, x2, n * n, n * n].map(|len| pinned.span(len)),
        })
    } else {
        None
    };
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
        m1: device.span(3 * q * q),
        strings: StringSpans::new(&mut device, &mut pinned, sets, true),
        active_space: EriManager::active_space_scratch(&mut device, &dims.eri, (m, a)),
        h_slab: pinned.span(q * a * m),
        h_energy: pinned.span(2),
        h_gamma: pinned.span(a * a),
        h_gamma2: pinned.span(a4),
        h_m1: pinned.span(3 * q * q),
        h_sx: pinned.span(3 * n_atom * n * n),
        h_hx: pinned.span(hx),
        h_vx: pinned.span(hx),
        root,
        sigma,
        device,
        pinned,
        explicit,
        connection,
        derivative,
    })
}

/// The derivative J/K's least of the ERI buffer at a run of `s` atoms:
/// the active density's two factors, L and R, a column each.
fn run_least(shared: &Shared, aux: &BasisSet, s: usize) -> (usize, usize) {
    EriManager::jk_derivative_least(&shared.dims.eri, aux, 2, s)
}

/// The atoms a run of [`derivative::Tenants::run`] takes: the widest `s`
/// whose derivative J/K run is within `[eri] mem_per_gpu` (unset, the
/// manager's default), device and pinned, its stacks' `3 s n_mo²` a 32-bit
/// extent; 1 when none is, the least, which the step demands of the `eri`
/// step in any case. The widest is the fastest: the derivative J/K walks
/// the aux atoms once a run.
pub(super) fn atoms(shared: &Shared) -> usize {
    let Some(aux) = shared.aux.as_ref() else {
        return 1;
    };
    let dims = &shared.dims;
    let limit = (shared.options::<EriStep>().mem_per_gpu).unwrap_or(DEFAULT_MEM_PER_GPU);
    let admissible: Vec<usize> = (1..=dims.n_atom)
        .filter(|&s| i32::try_from(3 * s * dims.n_ao * dims.n_ao).is_ok())
        .collect();
    fb_core_gpu::budget::widest(&admissible, (limit, limit), |s| run_least(shared, aux, s))
        .unwrap_or(1)
}

/// The step's calls' least of the ERI buffer over `gpus` GPUs, device and
/// pinned bytes: the active-space integrals'
/// ([`EriManager::active_space_least`]), the Fock's pass of two densities
/// over the occupied orbitals ([`EriManager::jk_least`]), the derivative's
/// at a run of one atom ([`derivative::least`]) and its J/K at the run
/// [`atoms`] takes, the explicit pass's and cross terms'
/// ([`hessian_explicit::least`]), at a state average's root the rotated
/// pass's ([`hessian_explicit::rotated_least`], the Lagrangian gradient's
/// `(n_occ, n_mo)` among them), and the connection's transform
/// ([`exy::least`]). None before setup's refusals of the space or a
/// missing aux set.
pub(super) fn hessian_least(shared: &Shared, gpus: usize) -> Option<(usize, usize)> {
    let (Ok((space, _)), Some(aux)) = (space_of(shared), &shared.aux) else {
        return None;
    };
    let (eri, d) = (shared.options::<EriStep>(), &shared.dims.eri);
    let (nc, a) = (space.n_core, space.n_act);
    let calls = [
        EriManager::active_space_least(d, (d.n_ao, a), eri.ring),
        EriManager::jk_least(d, (Some(nc + a), 1), (2, eri.ring)),
        derivative::least(d, aux, (d.n_ao, nc, a)),
        run_least(shared, aux, atoms(shared)),
        hessian_explicit::least(d, aux, (nc, a), gpus),
        exy::least(d, d.n_ao),
        if shared.options::<CasscfStep>().nroots > 1 {
            hessian_explicit::rotated_least(d, aux, (d.n_ao, nc, a), gpus)
        } else {
            (0, 0)
        },
    ];
    Some((calls.into_iter()).fold((0, 0), |l, call| (l.0.max(call.0), l.1.max(call.1))))
}

/// h^x = T^x + V^x of the run `atoms` into `hx`, through `vx`, each `3 s
/// n_ao²`: gathered from `hessian_shell`'s store, or built where it holds
/// M¹ alone, past its host cap (`charges` given).
pub(super) fn core_first(
    shared: &Shared,
    (store, charges): (&HessianShellOutput, Option<&[PointCharge]>),
    atoms: &Range<usize>,
    (hx, vx): (&mut [f64], &mut [f64]),
) {
    let basis = &shared.basis;
    match charges {
        Some(charges) => {
            kinetic_derivative_into(basis, atoms.clone(), hx);
            potential_en_derivative_into(basis, charges, atoms.clone(), vx);
        }
        None => {
            let layout = store.layout();
            layout.gather_invariant(store.kinetic_first(), atoms.clone(), hx);
            layout.gather_potential_en(store.potential_first(), atoms.clone(), vx);
        }
    }
    hx.iter_mut().zip(vx.iter()).for_each(|(t, v)| *t += v);
}

/// `casscf_hessian_response`'s scratch on gpu0, one layout for
/// `mem_budget`'s declaration and the body's carving: the active-space
/// integrals, γ and Γ, the four Fock matrices, the Fock's and the RDMs'
/// scratch and H's store, then H̃'s response for a batch of `k` columns
/// ([`Response::new`]) and the block solve's ([`BlockSpans::new`]), both
/// strings, the two sigmas' tables (H₀'s and the response's H′) and the
/// active-space call's scratch; pinned, the strings' staging, the
/// half-transform's slab, the energy's two sums, h_eff's and (tu|vw)'s
/// host ends, the sigma's staging and H's host (its diagonal at its
/// head), then theirs.
pub(super) struct CpTenants {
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
    pub(super) block: BlockSpans,
}

/// [`CpTenants`] over `space` and the strings `sets`, one root, for
/// batches of `k` CP columns.
///
/// # Errors
/// [`Pairs::new`]'s, for a space that does not fit the orbitals, and
/// [`SigmaSpans::new`]'s.
pub(super) fn cp_layout(
    dims: &Dims,
    space: &Space,
    sets: &(StringSet, StringSet),
    k: usize,
) -> Result<CpTenants> {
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
    let strings = StringSpans::new(&mut device, &mut pinned, sets, true);
    let sigma = |device: &mut Layout| SigmaSpans::new(device, &sets.0, &sets.1);
    let sigmas = (sigma(&mut device)?, sigma(&mut device)?);
    let active_space = EriManager::active_space_scratch(&mut device, &dims.eri, (m, a));
    let response = Response::new(
        &mut device,
        &mut pinned,
        &sigmas.0,
        (&sets.0, &sets.1),
        (m, nc, a),
        (1, k),
    );
    let block = BlockSpans::new(&mut device, &mut pinned, (count, 1, dim), k);
    Ok(CpTenants {
        h_slab: pinned.span(q * a * m),
        h_energy: pinned.span(2),
        h_h_eff: pinned.span(a * a),
        h_eri: pinned.span(a4),
        h_sigma: pinned.span(sigmas.0.staging_len()),
        h_hessian: pinned.span(hessian::host_len(m, nc, a)),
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
        strings,
        sigmas,
        active_space,
        response,
        block,
    })
}

/// The CP columns a batch of the block solve takes: the widest, from one
/// to `3 n_atom`, whose [`CpTenants`] are within `[eri] mem_per_gpu`
/// (unset, the manager's default), device and pinned, as the
/// derivative's runs are ([`atoms`]); 1 when none is, the least, which the
/// device cap then accepts or refuses. None before setup's refusals of
/// the space.
pub(super) fn cp_columns(shared: &Shared) -> Option<usize> {
    let (space, sets) = space_of(shared).ok()?;
    let dims = &shared.dims;
    let limit = (shared.options::<EriStep>().mem_per_gpu).unwrap_or(DEFAULT_MEM_PER_GPU);
    let widths: Vec<usize> = (1..=3 * dims.n_atom).collect();
    let bytes = |k| {
        cp_layout(dims, &space, &sets, k).map_or((usize::MAX, usize::MAX), |t| {
            (t.device.bytes(), t.pinned.bytes())
        })
    };
    Some(fb_core_gpu::budget::widest(&widths, (limit, limit), bytes).unwrap_or(1))
}
