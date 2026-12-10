//! `casscf_df_hessian`'s scratch ([`Tenants`]), its run of atoms
//! ([`atoms`]), a run's h^x ([`core_first`]) and its calls' least of the
//! ERI buffer ([`hessian_least`]), in a module of their own beside the
//! steps, which would pass their length's cap with them.

use std::ops::Range;

use fb_basis::BasisSet;
use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::StringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Layout, Span};
use fb_integrals::df_eri::{ActiveSpaceScratch, DEFAULT_MEM_PER_GPU, EriManager};
use fb_integrals_host::df_metric_hessian::metric_first_gather;
use fb_integrals_host::one_electron_derivative::{
    kinetic_derivative_into, overlap_derivative_into, potential_en_derivative_into,
};
use fb_integrals_host::v_potential_en::PointCharge;
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::solve::resolved;
use fb_mcscf::zvector::rotating_pairs;
use fb_mcscf::{derivative, exy, fock, hessian_explicit, sa_terms};

use super::cp::cp_layout;
use super::field::carries;
use super::root::{PointSpans, RootSpans};
use crate::bus::{Dims, Shared};
use crate::steps::casscf::CasscfStep;
use crate::steps::casscf::gradient::space_of;
use crate::steps::eri::EriStep;
use crate::steps::hessian_shell::{HessianShellOutput, holds_first_derivatives};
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
/// a run's h^x and V^x, which h^x sums; where it runs the field's
/// ([`FieldSpans`]).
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
    /// The field's ([`FieldSpans`]); none where it does not run.
    pub(super) field: Option<FieldSpans>,
}

/// The field's tenants (`docs/casscf_hessian.md`, "The dipole
/// derivative"), wherever it runs ([`carries`]): on gpu0 the dipole
/// integrals r_c, then at a state average S, D and two products, then
/// W^F, `3 n_ao²`; a product's `n_ao × n_mo`; h^F, then sym(F^\[F\]),
/// `3 n_mo²`; at a state average F^\[F\] at the relaxed γ, `3 n_mo²`;
/// pinned the host ends of r_c, h^F, sym(F^\[F\]) and W^F, and at a
/// state average of S and D, `2 n_ao²`, and of F^\[F\].
pub(super) struct FieldSpans {
    pub(super) r: Span<f64>,
    pub(super) product: Span<f64>,
    pub(super) h: Span<f64>,
    pub(super) f: Span<f64>,
    pub(super) h_r: Span<f64>,
    pub(super) h_h: Span<f64>,
    pub(super) h_f: Span<f64>,
    pub(super) h_w: Span<f64>,
    pub(super) h_sd: Span<f64>,
    pub(super) h_g: Span<f64>,
}

/// [`Tenants`] over `space` and the strings `sets`, the derivative and the
/// connection's `R Γ` in runs of at most `most` atoms, at the average's
/// `weights` ([`layout_weights`]'): one root's, or past one a state
/// average's root's, the explicit pass's, the connection's and the
/// derivative's rotations laid out with [`RootSpans`], one set of
/// [`PointSpans`] at fixed weights and with `dynamic` weights one a root.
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
    (weights, dynamic): (&[f64], bool),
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
        let sets = if dynamic { roots } else { 1 };
        let point = |device: &mut Layout| PointSpans {
            gamma: device.span(a * a),
            gamma2: device.span(a4),
            matrices: [m * m, m * m, m * m, count].map(|len| device.span(len)),
        };
        let gradients = if dynamic { roots * count } else { 0 };
        Some(RootSpans {
            points: (0..sets).map(|_| point(&mut device)).collect(),
            terms,
            gradients: device.span(gradients),
            h_weights: pinned.span(sets * roots),
            h_gradients: pinned.span(gradients),
            h_rdms: [a * a, a4].map(|len| pinned.span(if dynamic { len } else { 0 })),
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
    let field = carries(weights, dynamic)
        .then(|| FieldSpans::new((&mut device, &mut pinned), (n, m), (true, averaged)));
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
        field,
        sigma,
        device,
        pinned,
        explicit,
        connection,
        derivative,
    })
}

/// The weights [`layout`] is laid out at, from `[casscf]`'s: the resolved
/// fixed ones, or with `dynamic_weights_beta` distinct ones, `2 (r + 1) /
/// (R (R + 1))` for root r, at which every pair rotates as it does at the
/// converged dynamic weights, which `mem_budget` does not know.
///
/// # Errors
/// [`resolved`]'s.
pub(super) fn layout_weights(shared: &Shared) -> Result<(Vec<f64>, bool)> {
    let casscf = shared.options::<CasscfStep>();
    let Some(_) = casscf.dynamic_weights_beta.filter(|_| casscf.nroots > 1) else {
        return Ok((resolved(&casscf.weights, casscf.nroots, None)?, false));
    };
    let r = casscf.nroots;
    #[allow(clippy::cast_precision_loss, reason = "a root count")]
    let weight = |s: usize| (2 * (s + 1)) as f64 / (r * (r + 1)) as f64;
    Ok(((0..r).map(weight).collect(), true))
}

/// The derivative J/K's least of the ERI buffer at a run of `s` atoms:
/// the active density's two factors, L and R, a column each.
fn run_least(shared: &Shared, aux: &BasisSet, s: usize) -> (usize, usize) {
    EriManager::jk_derivative_least(&shared.dims.eri, aux, 2, s)
}

/// The atoms a run of [`derivative::Tenants::run`] takes: the widest `s`
/// whose derivative J/K run is within `[eri] mem_per_gpu` (unset, the
/// manager's default), device and pinned, its stacks' `3 s n_mo²` a 32-bit
/// extent; at a state average also the widest whose [`layout`] at `s` is
/// within it, and `casscf_hessian_response`'s ([`cp_layout`]) at one CP
/// column, every buffer the run carves a coordinate at a time among them,
/// `sa_terms`' `3 s n_aux n_mo²` the largest, itself a 32-bit extent; 1
/// when none is, the least, which the step demands of the `eri` step and
/// the device cap then accepts or refuses. The widest is the fastest: the
/// derivative J/K walks the aux atoms once a run.
pub(super) fn atoms(shared: &Shared) -> usize {
    let Some(aux) = shared.aux.as_ref() else {
        return 1;
    };
    let dims = &shared.dims;
    let limit = (shared.options::<EriStep>().mem_per_gpu).unwrap_or(DEFAULT_MEM_PER_GPU);
    let averaged = shared.options::<CasscfStep>().nroots > 1;
    let (n, q) = (dims.n_ao, dims.eri.n_aux);
    let admissible: Vec<usize> = (1..=dims.n_atom)
        .filter(|&s| i32::try_from(3 * s * n * n).is_ok())
        .filter(|&s| !averaged || i32::try_from(3 * s * q * n * n).is_ok())
        .collect();
    let at = (averaged)
        .then(|| space_of(shared).ok().zip(layout_weights(shared).ok()))
        .flatten();
    fb_core_gpu::budget::widest(&admissible, (limit, limit), |s| {
        let (device, pinned) = run_least(shared, aux, s);
        let Some(((space, sets), (weights, dynamic))) = &at else {
            return (device, pinned);
        };
        let at_s = layout(dims, space, sets, s, (weights, *dynamic))
            .map(|t| (t.device.bytes(), t.pinned.bytes()));
        let cp = cp_layout(dims, space, sets, (weights, *dynamic), (1, s))
            .map(|t| (t.device.bytes(), t.pinned.bytes()));
        match (at_s, cp) {
            (Ok(df), Ok(cp)) => (device.max(df.0).max(cp.0), pinned.max(df.1).max(cp.1)),
            _ => (usize::MAX, usize::MAX),
        }
    })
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

/// M¹ into `m1` and every coordinate's S^x into `s_x`, `3 n_atom n_ao²`:
/// gathered from `hessian_shell`'s store, S^x built where the store holds
/// M¹ alone, past its host cap.
pub(super) fn first_derivatives(
    shared: &Shared,
    aux: &BasisSet,
    store: &HessianShellOutput,
    (m1, s_x): (&mut [f64], &mut [f64]),
) {
    let atoms = 0..shared.dims.n_atom;
    metric_first_gather(aux, store.metric_first(), m1);
    if !holds_first_derivatives(shared) {
        overlap_derivative_into(&shared.basis, atoms, s_x);
    } else {
        (store.layout()).gather_invariant(store.overlap_first(), atoms, s_x);
    }
}
