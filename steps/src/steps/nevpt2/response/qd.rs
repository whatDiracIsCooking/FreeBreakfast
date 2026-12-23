//! `nevpt2_response`'s QD state (`docs/nevpt2_gradient.md`, "The QD
//! functional and its Lagrangian"): [`solve`], the QD walks forward and
//! H_eff's eigenpairs from the forward's elements ([`spectrum`], which a
//! coupling's shares) and backwards at W ([`backwards`](super::walks::backwards)), SC's or PC's at the
//! run's floor, in a Hessian's run the divisions
//! refused ([`super::edge`]), the state's part of the `Output` ([`set`]),
//! its record [`super::qd_record`]'s.

pub(super) mod seeds;

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::{device::Part, flow::Held, scope};
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::nevpt2::adjoint::BAt;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::{QdLagrangian, Tenants, state};
use fb_mcscf::nevpt2::qd::heff;
use fb_mcscf::nevpt2::qd_adjoint::QdAdjoint;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;

use fb_core_gpu::budget::{Budget, HeapBuf};
use serde::{Deserialize, Serialize};

use super::dynamic::Weighted;
use super::edge::{Edge, refuse};
use super::files::{Nevpt2ResponseOutput, Report};
use super::walks::{Elements, forward, qd_forward};
use crate::bus::Shared;
use crate::steps::GPU0;
use crate::steps::casscf::CasscfStep;
use crate::steps::densities::Scf;
use crate::steps::gradient::sum::Gradient;
use crate::steps::hessian::sum::Hessian;
use seeds::{backwards, lagrangian};

/// QD state `k`'s Lagrangian into `out` (`docs/nevpt2_gradient.md`, "Steps") at the QD point's
/// `spectrum`, E\[W\]'s elements and H_eff's eigenpairs ([`spectrum`]'s, which the caller runs once
/// and a coupling's `nac::solve` shares): with an `edge` (a Hessian's run) the divisions refused
/// over H₀'s `sigma` ([`refuse`]), and W = u_k u_kᵀ ([`state`]), then [`Tenants::qd_lagrangian`] at
/// W over the walk backwards (with dynamic weights the `dynamic` roots' G and Z-vectors first,
/// after W, [`Roots::solve`](super::dynamic::Roots::solve), their residuals into the state's, and
/// [`Tenants::qd_lagrangian_dynamic`] over them, its p, a, q and u into `out`'s kept terms, the
/// roots left in `dynamic` for the caller to keep), its multipliers into the host ends `z_o` and
/// `z_c` and z^c, the sums' h̄ and X into `adjoint` and Λ into `out`'s, on the host, the mix, ζ's
/// pair matrix and Θ into the state's ([`multipliers`]), and the rest by [`set`]. Beside a coupling
/// (`out`'s), at `[nac] mult_ediff` `mult_ediff`, E\[W\] backwards once over W and h_PQ's W^PQ
/// first ([`backwards`]), and the state's rest alone after it; h_PQ's answer back for `nac::solve`.
/// SC's walks hold their perturber-long vectors in `perturbers`.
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
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), (h_mo, b), (strings, (vectors, parity)), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
        (
            Part<'_, f64>,
            impl Into<BAt<'r, 'r, PinnedScratch<'a, f64>>>,
        ),
        (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (&[f64], &[f64]),
    ),
    (pc, counts, (k, mult_ediff), dynamic): (
        Option<f64>,
        &Counts,
        (usize, bool),
        &mut Option<Weighted<'_, '_>>,
    ),
    (elements, eigenvalues, eigenvectors): &(Elements, Vec<f64>, Vec<f64>),
    (edge, sigma): (Option<&mut Edge<'_>>, &Sigma<'_>),
    (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    adjoint: (&mut DeviceScratch<'_, f64>, &mut DeviceScratch<'_, f64>),
    (z_o, z_c): (&mut [f64], &mut [f64]),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
) -> Result<Option<QdAdjoint<()>>> {
    let mut b: BAt<'_, '_, _> = b.into();
    // In a Hessian's run the divisions are refused here, before the
    // Lagrangian or any CP solve: the first point H_eff exists.
    let at_k = (energies, &eigenvalues[..], k);
    let gaps = (edge.map(|e| refuse(held, e, (sigma, strings), at_k, elements.min_denominator)))
        .transpose()?;
    let (w, heff_gap) = state(eigenvalues, eigenvectors, k)?;
    if let Some((roots, space)) = dynamic.as_mut() {
        roots.solve(
            (manager, at),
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
    if out.coupling.is_some() {
        let [state, pq] = backwards(
            out,
            lagrange,
            held,
            ((h_mo, b.reborrow()), (strings, (vectors, parity)), weights),
            (&w, (eigenvalues, eigenvectors), mult_ediff),
            (pc, counts, &mut *host_info, &mut *info, &mut *perturbers),
            &mut *adjoint.0,
        )?;
        (walked, coupling) = (Some((0, state)), Some(pq));
    }
    let got = lagrangian(
        lagrange,
        (manager, at),
        held,
        (c, h, h_mo, b),
        (strings, (vectors, parity)),
        (weights, energies, &w),
        (pc, counts, host_info, info, perturbers),
        (relaxed, diagonal, tolerance),
        (adjoint.0, (&mut out.lambda[..]).into(), adjoint.1),
        (&mut out.zc[..], z_o, z_c, &mut theta[..], &mut zeta[..]),
        dynamic.as_ref(),
        (walked, None),
    )?;
    if let Some(kept) = out.kept.as_mut() {
        kept.set([&got.p, &got.a, &got.q, &got.u]);
    }
    let h_eff = (&eigenvalues[..], heff_gap);
    set(out, &got, (&w, weights, energies), &zeta, h_eff, elements);
    if let Some(q) = out.qd.as_mut() {
        q.mix.copy_from_slice(&got.mix);
        multipliers(weights, &zeta, &theta, (&mut q.pairs, &mut q.theta));
        if let Some(g) = gaps {
            q.report.qd_gap = Some(g.qd_gap);
            q.report.edge_gap = g.edge_gap.is_finite().then_some(g.edge_gap);
        }
    }
    Ok(coupling)
}

/// The QD point every QD functional shares (`docs/nevpt2_gradient.md`,
/// "The QD functional and its Lagrangian"): E\[W\]'s elements [`forward`]
/// on the tenants `lagrange`, SC's or PC's at the floor `pc`, and H_eff's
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
            impl Into<BAt<'r, 'b, PinnedScratch<'a, f64>>>,
        ),
        (
            (&DeviceStringSet, &DeviceStringSet),
            (Part<'_, f64>, Parity),
        ),
        (&[f64], &[f64]),
    ),
    (pc, counts): (Option<f64>, &Counts),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
        &mut [f64],
    ),
) -> Result<(Elements, Vec<f64>, Vec<f64>)> {
    let forward_scope = scope!(info, "qd forward");
    let elements = qd_forward!(
        lagrange,
        held.gpu(GPU0),
        integrals,
        (strings, (vectors, parity)),
        weights,
        |gpu, built, blocks, host, scratch| {
            forward(
                pc,
                (gpu, counts, built, blocks),
                (host, scratch),
                (&mut *host_info, &mut *info, &mut *perturbers),
            )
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
/// the classes' sum as `e_corr`. The mix, ζ's pair matrix and Θ are the
/// caller's to place, the state's or h_PQ's ([`multipliers`]).
pub(super) fn set<T>(
    out: &mut Nevpt2ResponseOutput,
    got: &QdLagrangian<T>,
    (w, weights, energies): (&[f64], &[f64], &[f64]),
    zeta: &[f64],
    (eigenvalues, heff_gap): (&[f64], f64),
    elements: &Elements,
) {
    let n = weights.len();
    let mut classes = [0.0; 8];
    let mut dropped = [0u64; 8];
    for (at, (element, cut)) in elements.classes.iter().zip(&elements.dropped).enumerate() {
        let weight = w[at % n + n * (at / n)];
        for k in 0..8 {
            classes[k] += weight * element[k];
            dropped[k] = dropped[k].max(cut[k]);
        }
    }
    out.classes.copy_from_slice(&classes);
    out.dropped.copy_from_slice(&dropped);
    // ρ = diag W, not the mix: with dynamic weights q and u join the mix
    // and leave the energy.
    let e_casscf = (0..n).map(|r| w[r + n * r] * energies[r]).sum();
    let mut root_gap = f64::INFINITY;
    for r in 0..n {
        for s in r + 1..n {
            root_gap = root_gap.min((energies[s] - energies[r]).abs());
        }
    }
    out.report = Report {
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
    q.report = QdReport {
        max_zeta: zeta.iter().fold(0.0, |m, z| m.max(z.abs())),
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
    /// The state K, H_eff's eigenvalues ascending.
    pub(super) state: usize,
    /// H_eff's eigenvalues, ascending, hartree.
    pub(super) eigenvalues: HeapBuf<f64>,
    /// The mix ρ = diag W, the derivative pass's.
    pub(super) mix: HeapBuf<f64>,
    /// ζ's pair matrix, `n²`, ζ_sr at `r + n s` for r < s, 0 elsewhere
    /// (`fb_mcscf::gradient::Tenants::with_adjoint`'s `pairs`).
    pub(super) pairs: HeapBuf<f64>,
    /// Θ every pair r < s in lexicographic order, 0 at a pair of equal
    /// weights.
    pub(super) theta: HeapBuf<f64>,
    pub(super) report: QdReport,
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
    /// divides, and each one's refusal": reported, never refused).
    pub(super) min_denominator: f64,
    /// In a Hessian's run the smallest |E_K − E_Q| over H_eff's states Q
    /// ≠ K, hartree; none outside one.
    pub(super) qd_gap: Option<f64>,
    /// In a Hessian's run E_{n+1} − E_n, root n + 1 of the CI at the
    /// CASSCF's orbitals over its last root, hartree; none outside one,
    /// and none where the CI has no further root of the roots' spin.
    pub(super) edge_gap: Option<f64>,
}

/// `[casscf] nroots`, and past one root the QD state's part of the
/// `Output` on the heap, the state `[gradient] root`, else `[hessian]
/// root` (the eigenvector step's state), else of a coupling alone `[nac]
/// states`' bra, else 0: H_eff's eigenvalues, the mix and Θ a root or pair
/// each, ζ's pair matrix `nroots²`, the last three empty of a coupling
/// alone (h_PQ's are its own, [`super::solves_state`]).
pub(super) fn budget(shared: &Shared, budget: &Budget<'_>) -> (usize, Option<Qd>) {
    let r = shared.options::<CasscfStep>().nroots;
    // A coupling's mix, ζ and Θ are h_PQ's, its own.
    let solves = super::nac::solves_state(&shared.config);
    let bra = super::nac::states(&shared.config).filter(|_| !solves);
    let root = (shared.options::<Gradient<Scf>>().root)
        .or(shared.options::<Hessian<Scf>>().root)
        .or(bra.map(|s| s.0))
        .unwrap_or(0);
    let state = usize::from(solves);
    let qd = (r > 1).then(|| Qd {
        state: root,
        eigenvalues: budget.heap(r),
        mix: budget.heap(state * r),
        pairs: budget.heap(state * r * r),
        theta: budget.heap(state * r * (r - 1) / 2),
        report: QdReport::default(),
    });
    (r, qd)
}

/// The QD state's line of the step's report, in a Hessian's run its QD
/// gap and edge gap after it.
pub(super) fn line(q: &Qd) -> String {
    let r = &q.report;
    let gaps = r.qd_gap.map_or(String::new(), |g| {
        let edge = r.edge_gap.map_or("none".to_owned(), |e| format!("{e:.3e}"));
        format!(", QD gap {g:.3e}, edge gap {edge}")
    });
    format!(
        "nevpt2_response: QD state {} of H_eff's {:?}, mix {:?}; max |ζ| {:.3e}, root gap {:.3e}, \
         H_eff gap {:.3e}, smallest denominator {:.3e}{gaps}",
        q.state,
        &q.eigenvalues[..],
        &q.mix[..],
        r.max_zeta,
        r.root_gap,
        r.heff_gap,
        r.min_denominator
    )
}
