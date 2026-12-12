//! `casscf_hessian_response`'s scratch ([`CpTenants`]), with a state
//! average's root's own past it ([`SaSpans`]), its batch of CP columns
//! ([`cp_columns`]), one root's response ([`one_root`]) and a state
//! average's field block into the `Output` ([`field_block`]), in a module
//! of their own beside the step, which would pass its length's cap with
//! them.

use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::strings::DeviceStringSet;
use fb_ci::strings::StringSet;
use fb_core::error_handling::{Result, Status};
use fb_core_gpu::budget::{Layout, Span};
use fb_core_gpu::flow::Held;
use fb_integrals::df_eri::{ActiveSpaceScratch, DEFAULT_MEM_PER_GPU, EriManager};
use fb_mcscf::derivative::Point;
use fb_mcscf::df_hessian::{MixSpans, Sa, SaSpans, WoodburySpans};
use fb_mcscf::orbital_pairs::Pairs;
use fb_mcscf::relaxed_hessian::Response;
use fb_mcscf::zvector::{BlockSpans, rotating_pairs};
use fb_mcscf::{fock, hessian};

use super::files::CasscfHessianResponseOutput;
use super::stack_columns;
use super::tenants::{atoms, layout_weights};
use crate::bus::{Dims, Shared};
use crate::steps::casscf::gradient::space_of;
use crate::steps::eri::EriStep;
use crate::steps::hessian_response::DIPOLE;
use crate::steps::selection::Space;
use fb_ci::strings::StringSpans;

/// `casscf_hessian_response`'s scratch on gpu0, one layout for
/// `mem_budget`'s declaration and the body's carving: the active-space
/// integrals, γ and Γ, the four Fock matrices, the Fock's and the RDMs'
/// scratch, H's store and its block of `k` columns ([`hessian::Block`]),
/// then H̃'s response for a batch of `k` columns
/// ([`Response::new`]) and the block solve's ([`BlockSpans::new`]), both
/// strings, the two sigmas' tables (H₀'s and the response's H′) and the
/// active-space call's scratch; pinned, the strings' staging, the
/// half-transform's slab, the energy's two sums, h_eff's and (tu|vw)'s
/// host ends, the sigma's staging and H's host (its diagonal at its
/// head), then theirs; at a state average's root, [`SaSpans`] past them,
/// and with dynamic weights the Woodbury step's ([`WoodburySpans`]) and
/// the mix's ([`MixSpans`]).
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
    /// H's block of `k` columns ([`hessian::Block`]): one J/K pass a
    /// block of a product of H̃.
    pub(super) hessian: hessian::Block,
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
    /// A state average's root's own; none for one root.
    pub(super) root: Option<SaSpans>,
    /// The Woodbury step's, with dynamic weights; none at fixed.
    pub(super) dynamic: Option<WoodburySpans>,
    /// The mix's, with dynamic weights; none at fixed.
    pub(super) mix: Option<MixSpans>,
}

/// [`CpTenants`] over `space` and the strings `sets` at the average's
/// `weights` (one root's `[1.0]`), for batches of `k` CP columns; past
/// one root [`SaSpans`], its walk in runs of at most `most` atoms, and
/// with `dynamic` weights [`WoodburySpans`] and [`MixSpans`].
///
/// # Errors
/// [`Pairs::new`]'s, for a space that does not fit the orbitals, and
/// [`SigmaSpans::new`]'s.
#[allow(clippy::too_many_lines, reason = "one tenant a line")]
pub(super) fn cp_layout(
    dims: &Dims,
    space: &Space,
    sets: &(StringSet, StringSet),
    (weights, dynamic): (&[f64], bool),
    (k, most): (usize, usize),
) -> Result<CpTenants> {
    let (n, q, a, nc) = (dims.n_ao, dims.eri.n_aux, space.n_act, space.n_core);
    let m = n;
    let roots = weights.len();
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
    let blocked = hessian::Block::new(&mut device, (n, m, nc, a), k);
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
        (roots, k),
    );
    let block = BlockSpans::new(&mut device, &mut pinned, (count, roots, dim), k);
    let mix = dynamic.then(|| {
        let pairs = rotating_pairs(weights).filter(|&p| p).count();
        MixSpans::new(
            &mut pinned,
            (count, roots * dim, pairs),
            (stack_columns(dims.n_atom), roots),
        )
    });
    let dynamic =
        dynamic.then(|| WoodburySpans::new(&mut device, &mut pinned, (count, roots, roots * dim)));
    let root = if roots > 1 {
        Some(SaSpans::new(
            (&mut device, &mut pinned),
            &dims.eri,
            (n, (m, nc, a)),
            (sets, &sigmas.0),
            (dim, weights),
            (k, most, dims.n_atom),
            count,
        )?)
    } else {
        None
    };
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
        hessian: blocked,
        strings,
        sigmas,
        active_space,
        response,
        block,
        root,
        dynamic,
        mix,
    })
}

/// The CP columns a batch of the block solve takes: the widest, from one
/// to the stacks' [`stack_columns`], whose [`CpTenants`] are within `[eri] mem_per_gpu`
/// (unset, the manager's default), device and pinned, as the
/// derivative's runs are ([`atoms`]), and whose block's J/K pass
/// ([`block_pass_least`]) the same limit holds in the ERI buffer; 1 when
/// none is, the least, which the device cap then accepts or refuses. None
/// before setup's refusals of the space or the weights.
pub(super) fn cp_columns(shared: &Shared) -> Option<usize> {
    let (space, sets) = space_of(shared).ok()?;
    let (weights, dynamic) = layout_weights(shared).ok()?;
    let dims = &shared.dims;
    let most = atoms(shared);
    let eri = shared.options::<EriStep>();
    let limit = eri.mem_per_gpu.unwrap_or(DEFAULT_MEM_PER_GPU);
    let widths: Vec<usize> = (1..=stack_columns(dims.n_atom))
        .filter(|&k| block_pass_least(dims, &space, k, eri.ring).0 as u64 <= limit)
        .collect();
    let bytes = |k| {
        cp_layout(dims, &space, &sets, (&weights, dynamic), (k, most))
            .map_or((usize::MAX, usize::MAX), |t| {
                (t.device.bytes(), t.pinned.bytes())
            })
    };
    Some(fb_core_gpu::budget::widest(&widths, (limit, limit), bytes).unwrap_or(1))
}

/// The `(device, pinned)` bytes of the ERI buffer a product of H̃ over a
/// block of `k` CP columns takes at its least ([`EriManager::jk_least`]):
/// H's one pass of `2 k` densities, a left factor of `n_occ` columns
/// each with its own sum ([`hessian::Hessian::block`]), which the step
/// demands of the `eri` step at its batch.
pub(super) fn block_pass_least(
    dims: &Dims,
    space: &Space,
    k: usize,
    ring: usize,
) -> (usize, usize) {
    let n_occ = space.n_core + space.n_act;
    EriManager::jk_least(&dims.eri, (Some(n_occ), 1), (2 * k, ring))
}

/// One root's response into `out` (`docs/casscf_hessian.md`, "The
/// state-specific Hessian", "The dipole derivative"): `E_xλ λ^y = G^x_o ·
/// λ^y_o + G^x_c · λ^y_c` of the right-hand sides `(G_o, G_c)`, `count`
/// and `dim` a column, over the `n3` coordinates, and the field's E_xλ
/// λ^F, the same at y = F_c, the stacks' last three columns.
pub(super) fn one_root(
    out: &mut CasscfHessianResponseOutput,
    (rhs_orbital, rhs_ci): (&[f64], &[f64]),
    (count, dim, n3): (usize, usize, usize),
) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
    let (lambda_o, lambda_c) = (&out.lambda_orbital, &out.lambda_ci);
    let product = |x: usize, y: usize| {
        dot(
            &rhs_orbital[x * count..][..count],
            &lambda_o[y * count..][..count],
        ) + dot(&rhs_ci[x * dim..][..dim], &lambda_c[y * dim..][..dim])
    };
    for (at, e) in out.response.iter_mut().enumerate() {
        *e = product(at / n3, at % n3);
    }
    for (at, e) in out.field.iter_mut().enumerate() {
        *e = product(at / DIPOLE, n3 + at % DIPOLE);
    }
}

/// A state average's field block into `out` (`fb_mcscf::df_hessian::Sa`'s
/// [`rotation_field`](Sa::rotation_field), then [`split`](Sa::split) of
/// `squares` over Λ's `nx` columns past the `n3` coordinates), `at` the
/// roots' energies, root I and the stacks' H̃^x.
///
/// # Errors
/// The rotation's.
pub(super) fn field_block(
    (sa, held): (&mut Sa<'_>, &mut Held<'_>),
    (sets, point): ((&DeviceStringSet<'_>, &DeviceStringSet<'_>), &Point<'_>),
    (energies, root, hamiltonian): (&[f64], usize, &[f64]),
    (squares, n3, nx): (&[f64], usize, usize),
    out: &mut CasscfHessianResponseOutput,
) -> Status {
    let into = (
        hamiltonian,
        &out.lambda_orbital[..],
        &mut out.field_terms[..],
    );
    sa.rotation_field(held, (sets, point), (energies, root, n3), into)?;
    let into = (
        &mut out.terms[..],
        &mut out.field_terms[..],
        &mut out.field[..],
    );
    Sa::split(squares, (n3, nx), into);
    Ok(())
}
