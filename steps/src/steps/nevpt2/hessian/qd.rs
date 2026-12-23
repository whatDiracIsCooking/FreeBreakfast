//! `nevpt2_hessian_response`'s QD state's own (the step's doc;
//! `docs/nevpt2_hessian.md`, "The QD Hessian"), in a module of its own
//! beside the step's body, which would pass its length's cap with them:
//! W = R_P R_Pᵀ from the state's H_eff eigenvector, and ζ's xx share over
//! the Cartesians' columns at ζ's folded transition RDMs.

use std::marker::PhantomData;

use fb_ci::rdm;
use fb_ci::sigma::SigmaSpans;
use fb_ci::sigma::{Layout as CiLayout, Sigma};
use fb_ci::strings::{DeviceStringSet, StringSet};
use fb_core::error_handling::Result;
use fb_core::error_handling::Status;
use fb_core_gpu::budget::Lease;
use fb_core_gpu::budget::{DeviceScratch, Layout, PinnedScratch, Span};
use fb_core_gpu::device::part_mut;
use fb_core_gpu::device::{DeviceSlice, Part, part};
use fb_core_gpu::flow::{Held, View};
use fb_core_gpu::scope;
use fb_integrals::df_eri::EriDims;
use fb_integrals::df_eri::{ActiveSpaceInto, EriManager};
use fb_mcscf::hessian_response::Columns;
use fb_mcscf::third_derivative::Rotations;
use fb_mcscf::zeta_terms::xx::{self, Blocks};

use super::e_rho::{self, ERhoTenants};
use super::response::Nevpt2HessianResponseStep;
use super::tenants::{Tenants, copy_up, down, up};
use crate::bus::MainBus;
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use crate::steps::core_hamiltonian::CoreHamiltonianStep;
use crate::steps::densities::Casscf;
use crate::steps::eri::EriStep;
use crate::steps::hessian::df::DfHessian;
use crate::steps::nevpt2::response::Nevpt2ResponseOutput;
use crate::steps::nevpt2::response::Nevpt2ResponseStep;
use crate::steps::nevpt2::tenants::space;

/// A QD state's own tenants (`docs/nevpt2_hessian.md`, "The QD
/// Hessian"): the two directions and two partners of a partnered pair,
/// ζ's xx share's, and the polarized roots ζ's folded RDMs are taken at.
pub(super) struct QdTenants {
    /// The roots' weights, `[casscf] weights` resolved.
    pub(super) weights: Vec<f64>,
    /// A partnered pair's two directions, then their two partners, ḣ, Ḃ
    /// and every ċ_r each.
    pub(super) pair: [Span<f64>; 2],
    /// ζ's xx share's.
    pub(super) zeta: ZetaTenants,
    /// E_ρ's L_Ax and L_xx places'.
    pub(super) e_rho: ERhoTenants,
}

/// ζ's xx share's tenants, a QD state's.
pub(super) struct ZetaTenants {
    /// The share's own ([`xx::Spans`]).
    pub(super) xx: xx::Spans,
    /// The polarized roots c ± C S, their γ and Γ, and the RDMs' scratch,
    /// on gpu0.
    pub(super) roots: [Span<f64>; 4],
    /// Their host ends: the roots, then γ's and Γ's reads in turn.
    pub(super) h_roots: [Span<f64>; 2],
    /// The share's four blocks, `k²` each, on the host.
    pub(super) h_xx: Span<f64>,
}

/// [`QdTenants`] after what `device` and `pinned` already hold, at
/// `(n_mo, n_core, n_act)` orbitals, `count` packed pairs, and `dim`
/// determinants a root over the strings `sets`, the roots at `weights`,
/// and `k` coordinates.
///
/// # Errors
/// [`xx::Spans::new`]'s and [`e_rho::layout`]'s.
pub(super) fn layout(
    (device, pinned): (&mut Layout, &mut Layout),
    dims: &EriDims,
    (sigma, sets): (&SigmaSpans, &(StringSet, StringSet)),
    (orbitals, dim, count): ((usize, usize, usize), usize, usize),
    (weights, k): (Vec<f64>, usize),
) -> Result<QdTenants> {
    let (m, a, q, r) = (orbitals.0, orbitals.2, dims.n_aux, weights.len());
    let rd = r * dim;
    let set = m * m + q * m * m + rd;
    let e_rho = e_rho::layout((device, pinned), sigma, sets, orbitals, (count, r, dim))?;
    Ok(QdTenants {
        e_rho,
        weights,
        pair: [2 * set, 2 * set].map(|l| device.span(l)),
        zeta: ZetaTenants {
            xx: xx::Spans::new((device, pinned), dims, sigma, orbitals, (r, k))?,
            roots: [rd, a * a, a.pow(4), rdm::scratch_len(a, dim)].map(|l| device.span(l)),
            h_roots: [rd, a.pow(4).max(a * a)].map(|l| pinned.span(l)),
            h_xx: pinned.span(4 * k * k),
        },
    })
}

/// The roots a body takes, a QD state's own tenants taken from `t`: their
/// weights, `casscf`'s converged ones (the dynamic ones with
/// `dynamic_weights_beta`; one root of weight 1 at one root), a partnered pair's spans,
/// ζ's xx share's and E_ρ's places', the root count and the rotations the
/// operator makes parameters (every pair's of a QD state, the unequal
/// ones' otherwise).
#[allow(
    clippy::type_complexity,
    reason = "the weights, the three QD spans' sets, the count and the rotations, taken apart at once"
)]
pub(super) fn roots(
    t: &mut Tenants,
    casscf: &crate::steps::casscf::CasscfOutput,
) -> (
    Vec<f64>,
    Option<[Span<f64>; 2]>,
    Option<(ZetaTenants, ERhoTenants)>,
    usize,
    Rotations,
) {
    match t.qd.take() {
        Some(q) => {
            let n = q.weights.len();
            let own = Some((q.zeta, q.e_rho));
            let weights = casscf.weights().to_vec();
            (weights, Some(q.pair), own, n, Rotations::Every)
        }
        None => {
            let one = super::tenants::WEIGHTS.to_vec();
            (one, None, None, 1, Rotations::Unequal)
        }
    }
}

/// The Lagrangian's (Z, {z_r}, Θ) into `z` in the operator's layout,
/// `count` packed pairs, `rd` CI rows and `theta` Θ slots: Z and z by two
/// copies on gpu0, Θ (every pair r < s, 0 at an equal pair, the slots at
/// `Every`) up through the host end `io`.
///
/// # Errors
/// A copy's or an upload's failure.
///
/// # Panics
/// If the host end is not home: an earlier copy failed and took it.
pub(super) fn multipliers(
    held: &mut Held<'_>,
    io: &mut Option<PinnedScratch<'_, f64>>,
    lagrangian: &Nevpt2ResponseOutput,
    z: &mut DeviceScratch<'_, f64>,
    (count, rd, theta): (usize, usize, usize),
) -> Status {
    let (z_o, z_c) = lagrangian.multipliers();
    let stream = held.gpu(GPU0).stream();
    stream.copy_device(&mut part_mut(z, 0, count), &part(z_o, 0, count))?;
    stream.copy_device(&mut part_mut(z, count, rd), &part(z_c, 0, rd))?;
    if theta > 0 {
        let end = io.take().expect("the copies' host end is home");
        let mut at = part_mut(z, count + rd, theta);
        *io = Some(copy_up(held, end, lagrangian.theta(0), &mut at)?);
    }
    Ok(())
}

/// ζ's xx share over the `k` Cartesians' `columns` (the operator's layout
/// at `Every`, on gpu0), `k × k` row-major at `x k + y`, hartree/bohr²:
/// [`Tenants::blocks`](fb_mcscf::zeta_terms::xx::Tenants::blocks)' total
/// at ζ's folded transition RDMs Σ_{r<s} ζ_sr T^(sr), taken here as half
/// the difference of the average RDMs (weights 1/n) of the polarized
/// roots c ± C S, S = (n/4) 𝒵, 𝒵 the symmetric matrix of the ζ with a
/// zero diagonal (`fb_mcscf::zeta_terms`, "The polarized roots"). `pairs`
/// is `nevpt2_response`'s ζ pair matrix, ζ_sr at `r + n s` for r < s;
/// `(h, c, roots)` the AO core Hamiltonian, the orbitals and the roots;
/// `active` the active-space integrals at C; `q` the share's tenants,
/// carved from `scratch` here, at `n` roots. Hands back the share beside
/// the largest of the products its blocks subtract.
///
/// # Errors
/// An enqueue's, a copy's, a read's or the share's failure.
#[allow(
    clippy::too_many_arguments,
    reason = "the manager, the CI, the point, the active space, ζ, the tenants and the columns"
)]
#[allow(clippy::similar_names, reason = "γ and Γ, plus and minus")]
pub(super) fn zeta_xx(
    (manager, shared): (&EriManager, &Shared),
    held: &mut Held<'_>,
    (sigma, strings): (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
    (h, c, roots): (Part<'_, f64>, Part<'_, f64>, Part<'_, f64>),
    active: (f64, &ActiveSpaceInto<'_>),
    (pairs, n, n_act): (&[f64], usize, usize),
    (q, scratch): (ZetaTenants, &Lease<'_>),
    columns: &Part<'_, f64>,
) -> Result<(Vec<f64>, f64)> {
    let rd = roots.len();
    let dim = rd / n.max(1);
    let k = 3 * shared.dims.n_atom;
    let (a2, a4) = (n_act * n_act, n_act.pow(4));
    // ζ a pair r < s in row order, and S = (n/4) 𝒵.
    let zeta: Vec<f64> = (0..n)
        .flat_map(|r| (r + 1..n).map(move |s| (r, s)))
        .map(|(r, s)| pairs[r + n * s])
        .collect();
    #[allow(clippy::cast_precision_loss, reason = "a root count")]
    let scale = n as f64 / 4.0;
    let s_of = |r: usize, s: usize| match r.cmp(&s) {
        std::cmp::Ordering::Less => scale * pairs[r + n * s],
        std::cmp::Ordering::Greater => scale * pairs[s + n * r],
        std::cmp::Ordering::Equal => 0.0,
    };
    let [mut polarized, mut gamma, mut gamma2, mut rdm_scratch] =
        q.roots.map(|span| scratch.device(GPU0, span));
    let [h_roots, h_rdms] = q.h_roots.map(|span| scratch.pinned(GPU0, span));
    let h_roots = down(held, h_roots, &roots, rd)?;
    let c0: Vec<f64> = h_roots[..rd].to_vec();
    #[allow(clippy::cast_precision_loss, reason = "a root count")]
    #[allow(clippy::disallowed_macros, reason = "the n roots' weights on the host")]
    let average = vec![1.0 / n as f64; n];
    let (mut end, mut rdms) = (Some(h_roots), Some(h_rdms));
    let mut halves: Vec<Vec<f64>> = Vec::new();
    for sign in [1.0, -1.0] {
        // Root r of c ± C S: c_r ± Σ_s c_s S_sr.
        let mut plus = end.take().expect("the roots' host end is home");
        for r in 0..n {
            for i in 0..dim {
                let turned: f64 = (0..n).map(|s| c0[s * dim + i] * s_of(s, r)).sum();
                plus[r * dim + i] = c0[r * dim + i] + sign * turned;
            }
        }
        end = Some(up(held, plus, rd, &mut polarized)?);
        rdm::rdm12(
            held.gpu(GPU0),
            strings,
            CiLayout::Full,
            &average,
            &part(&polarized, 0, rd),
            &mut gamma,
            &mut gamma2,
            &mut rdm_scratch,
        )?;
        let read = rdms.take().expect("the RDMs' host end is home");
        let read = down(held, read, &gamma, a2)?;
        let first = read[..a2].to_vec();
        let read = down(held, read, &gamma2, a4)?;
        let half: Vec<f64> = (first.into_iter())
            .chain(read[..a4].iter().copied())
            .collect();
        rdms = Some(read);
        halves.push(half);
    }
    let folded: Vec<f64> = (halves[0].iter().zip(&halves[1]))
        .map(|(p, m)| 0.5 * (p - m))
        .collect();
    let read = rdms.take().expect("the RDMs' host end is home");
    let read = copy_up(held, read, &folded[..a2], &mut gamma)?;
    let _end = copy_up(held, read, &folded[a2..], &mut gamma2)?;
    let mut tenants = q.xx.carve(scratch);
    let mut h_xx = scratch.pinned(GPU0, q.h_xx);
    let (orbital, rest) = h_xx.split_at_mut(k * k);
    let (ci, rest) = rest.split_at_mut(k * k);
    let (orbital_ci, total) = rest.split_at_mut(k * k);
    let pieces = tenants.blocks(
        manager,
        (&shared.dims.eri, &shared.basis),
        held,
        (sigma, strings),
        (h, c, roots),
        active,
        (&zeta, (part(&gamma, 0, a2), part(&gamma2, 0, a4))),
        columns,
        &mut Blocks {
            orbital,
            ci,
            orbital_ci,
            total: &mut total[..k * k],
        },
    )?;
    let xx = (0..k * k).map(|xy| total[xy / k + k * (xy % k)]).collect();
    Ok((xx, pieces))
}

/// A QD state's own three parts into `parts`, `3 × k²` in `files::PARTS`'
/// order from `cp` (`docs/nevpt2_hessian.md`, "The QD Hessian"): E_ρ's
/// L_Ax (`cp`) and L_xx (`root_hessian`) by [`e_rho::places`] at the
/// Lagrangian's mix (at dynamic weights v, its L_xx one-hot), and ζ's
/// three shares (`zeta`), `DfHessian<Casscf>`'s ∂²T/∂R∂R and ∂²T/∂R∂λ
/// against x in both orders, then the xx share by [`zeta_xx`]; each `k ×
/// k` row-major at `a k + b`, Cartesian. Past the step's sigma and
/// strings, `active` is the core energy and the active-space integrals at
/// C, and `reuse` the step's point's scratch, whose reads are done; `x` the CP columns `(λ_o, λ_c)` and every pair's
/// θ over the Cartesians, and Λ, the same columns on gpu0 in the
/// operator's layout. Hands back the largest |element| of ζ's four shares
/// before they are summed, and of the products the xx share's blocks
/// subtract.
///
/// # Errors
/// [`zeta_xx`]'s and [`e_rho::places`]', and `InvalidConfig` with no
/// `[eri]` or no `[casscf]` space.
#[allow(
    clippy::type_complexity,
    reason = "the point's three pieces, and x's host parts beside its columns, taken apart at once"
)]
pub(super) fn own_parts(
    view: &View<'_, MainBus, Nevpt2HessianResponseStep>,
    held: &mut Held<'_>,
    ((sigma, strings), active, reuse): (
        (&mut Sigma<'_>, (&DeviceStringSet, &DeviceStringSet)),
        (f64, &ActiveSpaceInto<'_>),
        e_rho::Reused<'_, '_>,
    ),
    ((x_o, x_c, x_t), columns): ((&[f64], &[f64], &[f64]), Part<'_, f64>),
    ((zeta, e), scratch): ((ZetaTenants, ERhoTenants), &Lease<'_>),
    parts: &mut [f64],
) -> Result<f64> {
    let shared = view.shared();
    let (casscf, h) = (view.read(CasscfStep), view.read(CoreHamiltonianStep));
    let (lagrangian, df) = (
        view.read(Nevpt2ResponseStep),
        view.read(DfHessian::<Casscf>(PhantomData)),
    );
    let manager = view.read(EriStep);
    let manager = manager.fitted()?;
    let (space, _) = space(shared)?;
    let (n, k) = (shared.dims.n_ao, 3 * shared.dims.n_atom);
    let weights = casscf.weights();
    // At dynamic weights the mix is v = ρ + q + u, E_ρ's places one-hot.
    let dynamic = (shared.options::<CasscfStep>().dynamic_weights_beta).is_some();
    let (count, rows) = (x_o.len() / k.max(1), x_c.len() / k.max(1));
    let point = e_rho::Point {
        h_c: (part(h.h(), 0, n * n), part(casscf.c(), 0, n * n)),
        space: (space.n_core, space.n_act),
        active,
        strings,
        roots: part(casscf.vectors(), 0, rows),
        weights,
        energies: casscf.energies(),
    };
    let (xx, pieces) = {
        let _zeta = scope!(info, "zeta xx");
        let (h, c) = point.h_c;
        zeta_xx(
            (manager, shared),
            held,
            (sigma, strings),
            (h, c, point.roots),
            active,
            (
                lagrangian.pairs(0).unwrap_or_default(),
                weights.len(),
                space.n_act,
            ),
            (zeta, scratch),
            &columns,
        )?
    };
    let [skeleton, mixed] = df.zeta();
    let size = mixed.len() / k.max(1);
    let lambda = Columns::new((x_o, x_c, x_t), (count, rows), k);
    let (cp, root_hessian) = {
        let _e_rho = scope!(info, "e_rho");
        e_rho::places(
            (manager, shared),
            held,
            &point,
            (sigma, reuse),
            (lagrangian.mix(0), dynamic),
            (x_o, x_c, x_t),
            (count, rows),
            df.root_rhs(),
            (e, scratch),
        )?
    };
    let mut blocks = parts.chunks_exact_mut(k * k);
    let [to_cp, to_root, to_zeta] = std::array::from_fn(|_| blocks.next().unwrap_or_default());
    to_cp.copy_from_slice(&cp);
    to_root.copy_from_slice(&root_hessian);
    let mut shares = pieces;
    for a in 0..k {
        for b in 0..k {
            let (m_a, m_b) = (&mixed[a * size..][..size], &mixed[b * size..][..size]);
            let four = [
                skeleton[a * k + b],
                lambda.dot(b, m_a),
                lambda.dot(a, m_b),
                xx[a * k + b],
            ];
            shares = four.iter().fold(shares, |l, v| l.max(v.abs()));
            to_zeta[a * k + b] = four.iter().sum();
        }
    }
    Ok(shares)
}
