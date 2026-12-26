//! `nevpt2_response`'s QD state (`docs/nevpt2_gradient.md`, "The QD
//! functional and its Lagrangian"): [`solve`], the QD walks forward and
//! H_eff's eigenpairs from the forward's elements ([`spectrum`], which a
//! coupling's shares) and backwards at W ([`backwards`](super::walks::backwards)), SC's or PC's at the
//! run's floor, in a Hessian's or a cubic's run the divisions
//! refused ([`super::edge`]), the state's part of the `Output` ([`set`]),
//! its record [`super::qd_record`]'s.

pub(super) mod seeds;
mod states;

pub(in crate::steps::nevpt2) use states::derivative_state;
pub(super) use states::{budget, end, line, states};

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core::primitives::max_abs;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::{device::Part, flow::Held, scope};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::nevpt2::adjoint::{BRead, Functional};
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::{QdLagrangian, Tenants, state};
use fb_mcscf::nevpt2::qd::heff;
use fb_mcscf::nevpt2::qd_adjoint::QdAdjoint;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;

use fb_core_gpu::budget::HeapBuf;
use serde::{Deserialize, Serialize};

use super::dynamic::Weighted;
use super::edge::{Edge, refuse};
use super::output::{Nevpt2ResponseOutput, Report};
use super::walks::{Elements, forward, qd_forward};
use crate::steps::GPU0;
use seeds::backwards;

/// QD state `k`'s Lagrangian into `out`'s `at`-th state (`docs/nevpt2_gradient.md`, "Steps") at the QD point's
/// `spectrum`, E\[W\]'s elements and H_eff's eigenpairs ([`spectrum`]'s, which the caller runs once
/// and a coupling's `nac::solve` shares): with an `edge` (a Hessian's or a cubic's run) the divisions refused
/// over H₀'s `sigma` ([`refuse`]), and W = u_k u_kᵀ ([`state`]), then [`Tenants::qd_lagrangian`] at
/// W over the walk backwards (with dynamic weights the `dynamic` roots' G and Z-vectors first,
/// after W, [`Roots::solve`](super::dynamic::Roots::solve), their residuals into the state's, and
/// [`Tenants::qd_lagrangian_dynamic`] over them, its p, a, q and u into `out`'s kept terms, the
/// roots left in `dynamic` for the caller to keep), its multipliers into the host ends `z_o` and
/// `z_c` and z^c, the sums' h̄ and X into `adjoint` and Λ into `out`'s, on the host (`uniform`, the
/// uniform space's, [`super::uniform::lagrangian`], its max |τ| into the state's report), the mix, ζ's
/// pair matrix and Θ into the state's ([`multipliers`]), and the rest by [`set`]. Beside a coupling
/// (`out`'s) and `pq`, at `[nac] mult_ediff` `mult_ediff`, E\[W\] backwards once over W and
/// h_PQ's W^PQ first ([`backwards`]), and the state's rest alone after it; h_PQ's answer back for `nac::solve`.
/// SC's walks hold their perturber-long vectors in `perturbers`. From
/// `start`, the state's carried (Z, z, Θ), its Z-vector starts there.
///
/// # Errors
/// The walks', [`refuse`]'s (`Numerical` for two roots, or the last and
/// the edge, under 1e-8 Eh), [`state`]'s (`Numerical` for a state within
/// 1e-8 of another), [`Roots::solve`](super::dynamic::Roots::solve)'s and [`Tenants::qd_lagrangian`]'s or
/// [`Tenants::qd_lagrangian_dynamic`]'s; beside a coupling [`backwards`]'.
#[allow(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, the point, the walk and its ends"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, as the Lagrangian takes them"
)]
pub(super) fn solve<'a: 'r, 'r>(
    out: &mut Nevpt2ResponseOutput,
    lagrange: &mut Tenants<'a>,
    (manager, on): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), (h_mo, b), (strings, (vectors, parity)), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
        (
            Part<'_, f64>,
            impl Into<BRead<'r, 'r, PinnedScratch<'a, f64>>>,
        ),
        (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (&[f64], &[f64]),
    ),
    (pc, (counts, uniform), ((at, k, pq), mult_ediff), dynamic): (
        Option<f64>,
        (&Counts, bool),
        ((usize, usize, bool), bool),
        &mut Option<Weighted<'_, '_>>,
    ),
    (elements, eigenvalues, eigenvectors): &(Elements, Vec<f64>, Vec<f64>),
    (edge, sigma): (Option<&mut Edge<'_>>, &Sigma<'_>),
    (relaxed, diagonal, tolerance, start): (
        &mut RelaxedHessian<'_, '_>,
        &[f64],
        f64,
        Option<(&[f64], &[f64], &[f64])>,
    ),
    adjoint: (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (z_o, z_c): (&mut [f64], &mut [f64]),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
) -> Result<Option<QdAdjoint<()>>> {
    let mut b: BRead<'_, '_, _> = b.into();
    // In a Hessian's or a cubic's run the divisions are refused here, before the
    // Lagrangian or any CP solve: the first point H_eff exists.
    let at_k = (energies, &eigenvalues[..], k);
    let least = elements.min_denominator.unwrap_or(f64::INFINITY);
    let gaps = (edge.map(|e| refuse(held, e, (sigma, strings), at_k, least))).transpose()?;
    let (w, heff_gap) = state(eigenvalues, eigenvectors, k)?;
    if let Some((roots, space)) = dynamic.as_mut() {
        roots.solve(
            (manager, on),
            held,
            ((c, h), (strings, &vectors), *space),
            relaxed,
            (diagonal, tolerance),
            &mut out.residuals,
        )?;
    }
    let dynamic = dynamic.as_ref().map(|(roots, _)| roots.dynamic(energies));
    let n = weights.len();
    let rotating = rotating_pairs(weights).filter(|&p| p).count();
    let zeros = |len: usize| -> Vec<f64> { (0..len).map(|_| 0.0).collect() };
    let (mut theta, mut zeta) = (zeros(rotating), zeros(n * (n - 1) / 2));
    let (mut walked, mut coupling) = (None, None);
    if pq {
        let [state, pq] = backwards(
            (out, at),
            lagrange,
            held,
            ((h_mo, b.reborrow()), (strings, (vectors, parity)), weights),
            (&w, (eigenvalues, eigenvectors), mult_ediff),
            (pc, counts, &mut *host_info, &mut *info, &mut *perturbers),
            &mut *adjoint.0,
        )?;
        (walked, coupling) = (Some((0, state)), Some(pq));
    }
    let zc = out.at(&out.zc, at);
    let got = super::uniform::lagrangian(
        uniform,
        lagrange,
        (manager, on),
        held,
        (c, h, h_mo, b),
        (strings, (vectors, parity)),
        (weights, energies, &w),
        (pc, counts, host_info, info, perturbers),
        (relaxed, diagonal, tolerance),
        (adjoint.0, out.lambda[at].rows().into(), adjoint.1),
        (&mut out.zc[zc], z_o, z_c, &mut theta[..], &mut zeta[..]),
        dynamic.as_ref(),
        (walked, None, start),
    )?;
    if let Some(kept) = out.kept.as_mut() {
        kept.set([&got.p, &got.a, &got.q, &got.u]);
    }
    let h_eff = (&eigenvalues[..], heff_gap);
    set(
        out,
        at,
        &got,
        (&w, weights, energies),
        &zeta,
        h_eff,
        elements,
    );
    if let Some(q) = out.qd.as_mut() {
        let one = |len: usize| len / q.states.len() * at..len / q.states.len() * (at + 1);
        let (mix, pairs, theta_at) = (one(q.mix.len()), one(q.pairs.len()), one(q.theta.len()));
        q.mix[mix].copy_from_slice(&got.mix);
        multipliers(
            weights,
            &zeta,
            &theta,
            (&mut q.pairs[pairs], &mut q.theta[theta_at]),
        );
        q.report[at].tau = uniform.then_some(got.tau);
        if let Some(g) = gaps {
            q.report[at].qd_gap = Some(g.qd_gap);
            q.report[at].edge_gap = g.edge_gap.is_finite().then_some(g.edge_gap);
        }
    }
    Ok(coupling)
}

/// The QD point every QD functional shares (`docs/nevpt2_gradient.md`,
/// "The QD functional and its Lagrangian"): E\[W\]'s elements [`forward`]
/// on the tenants `lagrange`, SC's or PC's at the floor `pc`, or with
/// `uniform`'s functional the uniform perturber space's
/// ([`super::uniform::forward`]), and H_eff's
/// eigenpairs ([`heff`]), ascending, eigenvector k at `k n`; the step runs
/// it once, and a state's [`solve`] and a coupling's `nac::numerator` each
/// take it, so a run of both walks forward once.
///
/// # Errors
/// The walk's.
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, as the walk takes them"
)]
pub(in crate::steps::nevpt2) fn spectrum<'a: 'r, 'r, 'b>(
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    (integrals, (strings, (vectors, parity)), (weights, energies)): (
        (
            Part<'_, f64>,
            impl Into<BRead<'r, 'b, PinnedScratch<'a, f64>>>,
        ),
        (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (&[f64], &[f64]),
    ),
    (pc, counts, uniform): (Option<f64>, &Counts, Option<&Functional>),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
) -> Result<(Elements, Vec<f64>, Vec<f64>)> {
    let forward_scope = scope!(info, "qd forward");
    let roots = (strings, (vectors, parity));
    let elements = qd_forward!(
        lagrange,
        held.gpu(GPU0),
        integrals,
        roots,
        weights,
        |gpu, built, blocks, host, scratch| match uniform {
            Some(f) => super::uniform::forward(
                (gpu, f, built, blocks),
                roots,
                (host, scratch),
                (&mut *host_info, &mut *info),
            ),
            None => forward(
                pc,
                (gpu, counts, built, blocks),
                (host, scratch),
                (&mut *host_info, &mut *info, &mut *perturbers),
            ),
        }
    )?;
    drop(forward_scope);
    let (eigenvalues, eigenvectors) = heff(energies, &elements.totals);
    Ok((elements, eigenvalues, eigenvectors))
}

/// The run's report and the QD state's spectrum from the Lagrangian's
/// answer `got` at `w` over `weights`: every pair's `zeta` (its largest),
/// the CASSCF roots' `energies` (their smallest gap), H_eff's
/// `eigenvalues`, its gap `heff_gap`, the `elements` (the state's classes
/// Σ_MN W_MN C^k_MN, each class's most dropped modes over the elements and
/// their smallest perturber denominator), Σ_M ρ_M E_M as `e_casscf` and
/// the classes' sum as `e_corr`, the `at`-th state's. The mix, ζ's pair
/// matrix and Θ are the caller's to place, the state's or h_PQ's
/// ([`multipliers`]).
pub(super) fn set<T>(
    out: &mut Nevpt2ResponseOutput,
    at: usize,
    got: &QdLagrangian<T>,
    (w, weights, energies): (&[f64], &[f64], &[f64]),
    zeta: &[f64],
    (eigenvalues, heff_gap): (&[f64], f64),
    elements: &Elements,
) {
    let n = weights.len();
    let mut classes = [0.0; 8];
    let mut dropped = [0u64; 8];
    for (mn, (element, cut)) in elements.classes.iter().zip(&elements.dropped).enumerate() {
        let weight = w[mn % n + n * (mn / n)];
        for k in 0..8 {
            classes[k] += weight * element[k];
            dropped[k] = dropped[k].max(cut[k]);
        }
    }
    let (to, cut) = (out.at(&out.classes, at), out.at(&out.dropped, at));
    out.classes[to].copy_from_slice(&classes);
    out.dropped[cut].copy_from_slice(&dropped);
    // ρ = diag W, not the mix: with dynamic weights q and u join the mix
    // and leave the energy.
    let e_casscf = (0..n).map(|r| w[r + n * r] * energies[r]).sum();
    let mut root_gap = f64::INFINITY;
    for r in 0..n {
        for s in r + 1..n {
            root_gap = root_gap.min((energies[s] - energies[r]).abs());
        }
    }
    out.report[at] = Report {
        e_casscf,
        e_corr: classes.iter().sum(),
        phi: got.phi,
        max_zc: got.multipliers.max_z,
        min_inactive_gap: got.multipliers.min_gap,
        residual: got.residual,
        products: got.products,
        asymmetry: got.asymmetry,
    };
    let Some(q) = out.qd.as_mut() else {
        return;
    };
    q.eigenvalues.copy_from_slice(eigenvalues);
    q.report[at] = QdReport {
        max_zeta: max_abs(zeta),
        root_gap,
        heff_gap,
        min_denominator: elements.min_denominator,
        ..QdReport::default()
    };
}

/// The Lagrangian's ζ (every pair r < s) and Θ (the rotating pairs'
/// over `weights`) as the derivative pass takes them
/// (`fb_mcscf::gradient::Tenants::with_adjoint`): ζ's pair matrix into
/// `pairs`, `n²`, ζ_sr at `r + n s` for r < s and 0 elsewhere, and Θ every
/// pair r < s into `theta_into`, 0 at a pair of equal weights.
pub(in crate::steps::nevpt2) fn multipliers(
    weights: &[f64],
    zeta: &[f64],
    theta: &[f64],
    (pairs, theta_into): (&mut [f64], &mut [f64]),
) {
    let n = weights.len();
    pairs.fill(0.0);
    theta_into.fill(0.0);
    let (mut at, mut rotated) = (0, 0);
    for r in 0..n {
        for s in r + 1..n {
            pairs[r + n * s] = zeta[at];
            at += 1;
        }
    }
    for (at, rotates) in rotating_pairs(weights).enumerate() {
        if rotates {
            theta_into[at] = theta[rotated];
            rotated += 1;
        }
    }
}

/// A QD state's part of the answer (`docs/nevpt2_gradient.md`, "The QD
/// functional and its Lagrangian"), over the n roots.
pub(crate) struct Qd {
    /// The states K, H_eff's eigenvalues ascending, in `[gradient] roots`'
    /// order, else `[gradient] root`'s one.
    pub(super) states: Vec<usize>,
    /// H_eff's eigenvalues, ascending, hartree.
    pub(super) eigenvalues: HeapBuf<f64>,
    /// The mix ρ = diag W, the derivative pass's; it, ζ's pair matrix, Θ
    /// and the report one a state, side by side.
    pub(super) mix: HeapBuf<f64>,
    /// ζ's pair matrix, `n²`, ζ_sr at `r + n s` for r < s, 0 elsewhere
    /// (`fb_mcscf::gradient::Tenants::with_adjoint`'s `pairs`).
    pub(super) pairs: HeapBuf<f64>,
    /// Θ every pair r < s in lexicographic order, 0 at a pair of equal
    /// weights.
    pub(super) theta: HeapBuf<f64>,
    pub(super) report: Vec<QdReport>,
}

/// A QD state's scalars.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct QdReport {
    /// The largest |ζ_sr|.
    pub(super) max_zeta: f64,
    /// The smallest gap between two CASSCF roots, hartree: ζ and t divide
    /// by it.
    pub(super) root_gap: f64,
    /// H_eff's smallest gap, hartree: u_K's derivative divides by it.
    pub(super) heff_gap: f64,
    /// The smallest perturber denominator over every state's kept
    /// perturbers, hartree, SC's `|Δ_t + H_t / N_t|` and PC's
    /// `|λ_k + Δ_t|` (`docs/nevpt2_hessian.md`, "The QD Hessian", its "What
    /// divides, and each one's refusal": reported, never refused); none
    /// under the uniform perturber space, whose walk reports none.
    pub(super) min_denominator: Option<f64>,
    /// In a Hessian's or a cubic's run the smallest |E_K − E_Q| over H_eff's states Q
    /// ≠ K, hartree; none outside one.
    pub(super) qd_gap: Option<f64>,
    /// Under the uniform perturber space, max |τ_sr| over the equal-weight
    /// pairs of the largest |ȳ| (`QdLagrangian::tau`); none otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) tau: Option<f64>,
    /// In a Hessian's or a cubic's run E_{n+1} − E_n, root n + 1 of the CI at the
    /// CASSCF's orbitals over its last root, hartree; none outside one,
    /// and none where the CI has no further root of the roots' spin.
    pub(super) edge_gap: Option<f64>,
}
