//! E_ρ's two response places of a QD state (`docs/nevpt2_hessian.md`,
//! "The QD Hessian"), `nevpt2_hessian_response`'s, in a module of their
//! own beside the step's body, which would pass its length's cap with
//! them: the CP right-hand side at ρ against x in both orders (L_Ax) and
//! x_Aᵀ H̃_ρ x_B (L_xx), by
//! [`share`](fb_mcscf::nevpt2::hessian_share::share) over the CASSCF's
//! relaxed operator at ρ's RDMs and Fock moved to ρ
//! ([`RelaxedHessian::at_weights`]). Its third place, E_xy at ρ, is
//! `casscf_df_hessian`'s explicit pass.

use fb_ci::rdm;
use fb_ci::sigma::{Layout as CiLayout, Sigma, SigmaSpans};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, Layout, Lease, PinnedScratch, Span};
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::fock::{self, Matrices};
use fb_mcscf::hessian::{self, Hessian};
use fb_mcscf::nevpt2::hessian_share::{every_pair, share};
use fb_mcscf::relaxed_hessian::{RelaxedHessian, Response};
use fb_mcscf::sa_terms::Rhs;
use fb_mcscf::zvector::rotating_pairs;

use crate::bus::Shared;
use crate::steps::GPU0;

/// The columns of x the operator's coupled product takes at a time: one,
/// whose block's J/K pass is the least the step already demands
/// (`EriManager::jk_least` at two densities).
const COLUMNS: usize = 1;

/// E_ρ's places' own tenants on gpu0 and their host ends: H's store and
/// block, a second sigma the response sets to H′, the response's, the
/// Fock's scratch, the product's columns and rows; pinned, H's diagonal,
/// the Fock's energies, h_eff and (tu|vw) for the sigma's H₀ and its
/// staging, and the product's host end.
pub(super) struct ERhoTenants {
    store: Span<f64>,
    block: hessian::Block,
    response_sigma: SigmaSpans,
    response: Response,
    fock: Span<f64>,
    columns: [Span<f64>; 2],
    h_hessian: Span<f64>,
    h_energy: Span<f64>,
    h_integrals: [Span<f64>; 2],
    h_staging: Span<f64>,
    h_io: Span<f64>,
}

/// [`ERhoTenants`] after what `device` and `pinned` already hold, at
/// `(n_ao, n_core, n_act)` orbitals (`n_mo = n_ao`), the strings `sets`
/// the sigma `sigma` is laid out over, `count` packed pairs and `r` roots
/// of `dim` determinants.
///
/// # Errors
/// [`SigmaSpans::new`]'s.
pub(super) fn layout(
    (device, pinned): (&mut Layout, &mut Layout),
    sigma: &SigmaSpans,
    sets: &(StringSet, StringSet),
    (n, nc, a): (usize, usize, usize),
    (count, r, dim): (usize, usize, usize),
) -> Result<ERhoTenants> {
    let m = n;
    let store = device.span(hessian::store_len(n, m, nc, a));
    let block = hessian::Block::new(device, (n, m, nc, a), COLUMNS);
    let response_sigma = SigmaSpans::new(device, &sets.0, &sets.1)?;
    let response = Response::new(
        device,
        pinned,
        sigma,
        (&sets.0, &sets.1),
        (m, nc, a),
        (r, COLUMNS),
    );
    let fock = device.span(fock::scratch_len(n, m, a));
    let column = COLUMNS * (count + r * dim);
    Ok(ERhoTenants {
        store,
        block,
        response_sigma,
        response,
        fock,
        columns: [column, column].map(|l| device.span(l)),
        h_hessian: pinned.span(hessian::host_len(m, nc, a)),
        h_energy: pinned.span(2),
        h_integrals: [a * a, a.pow(4)].map(|l| pinned.span(l)),
        h_staging: pinned.span(sigma.staging_len()),
        h_io: pinned.span(column),
    })
}

/// The point E_ρ's places are taken at: h and C on gpu0, the core and
/// active orbitals' counts, the active-space integrals and the core
/// energy at C, the strings and the roots, their averaged weights and
/// energies.
pub(super) struct Point<'a> {
    pub(super) h_c: (Part<'a, f64>, Part<'a, f64>),
    pub(super) space: (usize, usize),
    pub(super) active: (f64, &'a ActiveSpaceInto<'a>),
    pub(super) strings: (&'a DeviceStringSet<'a>, &'a DeviceStringSet<'a>),
    pub(super) roots: Part<'a, f64>,
    pub(super) weights: &'a [f64],
    pub(super) energies: &'a [f64],
}

/// The scratch E_ρ's places share with the step's point, theirs once the
/// point's are read: γ, Γ, the RDMs' scratch and the four Fock tenants.
pub(super) struct Reused<'s, 'l> {
    pub(super) rdms: [&'s mut DeviceScratch<'l, f64>; 3],
    pub(super) matrices: [&'s mut DeviceScratch<'l, f64>; 4],
}

/// E_ρ's L_Ax and L_xx (the module's doc), each `k × k` row-major at
/// `a k + b` over x's `k` Cartesian columns, hartree/bohr²: x is `(x_o,
/// x_c, x_t)`, the CP columns' orbital and CI parts and every pair's θ
/// (`third_derivative`'s layout at every pair), `count` pairs and `rows`
/// CI rows a column; `rhs` the CP right-hand side at ρ, `casscf_df_hessian`'s
/// root stacks there, `[orbital, ci, theta]` a column a coordinate (Θ
/// every pair r < s, zero where ρ's two weights are equal), of which the
/// first `k` columns are read. ρ is `rho`, the QD state's diag W. The
/// operator is built here, at ρ's RDMs and Fock over `point`, in `t`.
///
/// # Errors
/// `InvalidConfig` for a ρ that is not a mixture
/// ([`mixture`](fb_mcscf::nevpt2::hessian_share::mixture)); an enqueue's,
/// a copy's, a read's, the Fock's, H's or the product's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the manager, the point, its sigma and scratch, ρ, x, the right-hand side and the tenants"
)]
#[allow(clippy::similar_names, reason = "ppaa and papa, PySCF's names")]
pub(super) fn places(
    (manager, shared): (&EriManager, &Shared),
    held: &mut Held<'_>,
    point: &Point<'_>,
    (sigma, reuse): (&mut Sigma<'_>, Reused<'_, '_>),
    rho: &[f64],
    (x_o, x_c, x_t): (&[f64], &[f64], &[f64]),
    (count, rows): (usize, usize),
    rhs: [&[f64]; 3],
    (t, scratch): (ERhoTenants, &Lease<'_>),
) -> Result<(Vec<f64>, Vec<f64>)> {
    let dims = &shared.dims;
    let k = x_o.len() / count.max(1);
    let m = dims.n_ao;
    let (h, c) = point.h_c;
    let (n_core, a) = point.space;
    let (e_core, into) = point.active;
    let r = rho.len();
    let every = r * r.saturating_sub(1) / 2;
    let Reused {
        rdms: [gamma, gamma2, rdm_scratch],
        matrices: [inactive, active, generalized, g_packed],
    } = reuse;

    // γ and Γ at ρ, and the Fock matrices there.
    rdm::rdm12(
        held.gpu(GPU0),
        point.strings,
        CiLayout::Full,
        rho,
        &point.roots,
        gamma,
        gamma2,
        rdm_scratch,
    )?;
    let mut matrices = Matrices {
        inactive: part_mut(inactive, 0, m * m),
        active: part_mut(active, 0, m * m),
        generalized: part_mut(generalized, 0, m * m),
        gradient: part_mut(g_packed, 0, count),
    };
    let mut fock_scratch = scratch.device(GPU0, t.fock);
    let _ = fock::build(
        manager,
        (&dims.eri, &shared.basis),
        held,
        (h, c, m),
        (n_core, a),
        (e_core, into),
        (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
        (&mut fock_scratch, scratch.pinned(GPU0, t.h_energy)),
        &mut matrices,
    )?;

    // H₀ into the sigma, as the CP solve's: (tu|vw) column-major is its
    // row-major order, by its 8-fold symmetry, and h_eff is symmetric.
    let on = held.gpu(GPU0).stream();
    let [h_h_eff, h_eri] = t.h_integrals.map(|s| scratch.pinned(GPU0, s));
    let reads = on
        .download(h_h_eff, &into.h_eff)?
        .join(on.download(h_eri, &into.eri)?)?;
    let (h_h_eff, h_eri) = turn_read!(reads)?;
    let staging = scratch.pinned(GPU0, t.h_staging);
    drop(sigma.set_integrals(on, e_core, &h_h_eff[..a * a], &h_eri[..a.pow(4)], staging)?);

    // H̃ at ρ's RDMs and Fock, its products at ρ.
    let mut store = scratch.device(GPU0, t.store);
    let mut blocking = t.block.carve(scratch);
    let (hessian, _host) = Hessian::new(
        manager,
        (&dims.eri, &shared.basis),
        held,
        (h, c, m),
        (n_core, a),
        into,
        (part(gamma, 0, a * a), part(gamma2, 0, a.pow(4))),
        &matrices,
        (&mut store, scratch.pinned(GPU0, t.h_hessian)),
    )?;
    let mut response_sigma = t.response_sigma.carve(scratch, GPU0);
    let mut responding = t.response.carve(scratch);
    let roots = part(&point.roots, 0, point.roots.len());
    let mut relaxed = RelaxedHessian::new(
        hessian.block(&mut blocking),
        held,
        (sigma, &mut response_sigma),
        point.strings,
        (point.energies, point.weights, roots),
        (
            part(&matrices.inactive, 0, m * m),
            part(&into.ppaa, 0, m * m * a * a),
            part(&into.papa, 0, m * m * a * a),
        ),
        &mut responding,
    )?
    .at_weights(rho);

    // The right-hand side at ρ, its Θ cut to the pairs that rotate at ρ,
    // as `share` reads it.
    let [rhs_o, rhs_c, rhs_t] = rhs;
    let rotates: Vec<bool> = rotating_pairs(rho).collect();
    let theta: Vec<f64> = (0..k)
        .flat_map(|j| {
            let column = &rhs_t[j * every..][..every];
            column
                .iter()
                .zip(&rotates)
                .filter_map(|(v, &on)| on.then_some(*v))
        })
        .collect();
    let at_rho = Rhs {
        orbital: &rhs_o[..k * count],
        ci: &rhs_c[..k * rows],
        theta: &theta,
        weights: rho,
    };
    let [mut v, mut y] = t.columns.map(|s| scratch.device(GPU0, s));
    let mut io: Option<PinnedScratch<'_, f64>> = Some(scratch.pinned(GPU0, t.h_io));
    #[allow(clippy::disallowed_macros, reason = "the k × k share on the host")]
    let mut both = vec![0.0; k * k];
    share(
        held,
        &mut relaxed,
        rho,
        (x_o, x_c, x_t),
        (count, rows),
        &at_rho,
        COLUMNS,
        (&mut v, &mut y),
        &mut io,
        &mut both,
    )?;

    // L_Ax alone, G_ρ^a · x^b + G_ρ^b · x^a, the Θ every pair's (zero
    // where ρ's pair is equal, `every_pair`'s layout of the same rows);
    // L_xx the rest.
    let rhs_theta = every_pair(rho, &theta, k);
    let dot = |u: &[f64], w: &[f64]| u.iter().zip(w).map(|(p, q)| p * q).sum::<f64>();
    let g = |a: usize, b: usize| {
        dot(&rhs_o[a * count..][..count], &x_o[b * count..][..count])
            + dot(&rhs_c[a * rows..][..rows], &x_c[b * rows..][..rows])
            + dot(&rhs_theta[a * every..][..every], &x_t[b * every..][..every])
    };
    let cp: Vec<f64> = (0..k * k)
        .map(|ab| g(ab / k, ab % k) + g(ab % k, ab / k))
        .collect();
    let root_hessian = both.iter().zip(&cp).map(|(s, p)| s - p).collect();
    Ok((cp, root_hessian))
}
