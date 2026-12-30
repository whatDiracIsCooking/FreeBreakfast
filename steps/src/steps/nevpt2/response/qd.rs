//! `nevpt2_response`'s QD state (`docs/nevpt2_gradient.md`, "The QD
//! functional and its Lagrangian"): [`solve`], the QD walks forward and
//! H_eff's eigenpairs from the forward's elements ([`spectrum`], which a
//! coupling's shares) and backwards at W ([`backwards`](super::walks::backwards)), SC's or PC's at the
//! run's floor, in a Hessian's or a cubic's run the divisions
//! refused ([`super::edge`]), the state's part of the `Output` ([`set`]),
//! its record [`super::qd_record`]'s.

mod report;
pub(super) mod roles;
pub(super) mod seeds;
mod states;

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, HeapBuf, PinnedScratch};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::{BRead, Functional};
use fb_mrpt::nevpt2::lagrangian::{Tenants, state};
use fb_mrpt::nevpt2::qd::heff;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;
use report::answered;
pub(in crate::steps::nevpt2) use report::multipliers;
pub(super) use report::{Reported, set};
use roles::{Ci, Ends, Reference, Seed, Solve, Walk, Walked};
use seeds::{Both, backwards};
use serde::{Deserialize, Serialize};
pub(in crate::steps::nevpt2) use states::derivative_state;
pub(super) use states::{budget, end, line, states};

use super::dynamic::Weighted;
use super::edge::{Edge, refuse};
use super::output::Nevpt2ResponseOutput;
use super::uniform::Forward;
use super::walks::{Elements, forward, qd_forward};
use crate::steps::GPU0;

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
#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
pub(super) fn solve<'a: 'r, 'r, 'l>(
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
    adjoint: (&mut DeviceScratch<'l, f64>, &mut DeviceScratch<'l, f64>),
    (z_o, z_c): (&mut [f64], &mut [f64]),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'l, i32>>,
        &mut DeviceScratch<'l, i32>,
        &mut [f64],
    ),
) -> Result<Option<QdAdjoint<()>>> {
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
    let ci = Ci {
        strings,
        vectors,
        parity,
    };
    let mut reference = Reference {
        manager,
        dims: on.0,
        basis: on.1,
        c,
        h,
        h_mo,
        b: b.into(),
        ci,
        weights,
        energies,
    };
    let mut walk = Walk {
        pc,
        counts,
        uniform,
        host_info,
        info,
        perturbers,
    };
    let (mut walked, mut coupling) = (None, None);
    if pq {
        let both = Both {
            at,
            w: &w,
            h_bar: &mut *adjoint.0,
            eigenvalues,
            eigenvectors,
            mult_ediff,
        };
        let (at_k, walk) = (reference.reborrow(), walk.reborrow());
        let [answer, pq] = backwards(out, lagrange, held, at_k, both, walk)?;
        (walked, coupling) = (Some(Walked { place: 0, answer }), Some(pq));
    }
    let zc = out.at(&out.zc, at);
    let got = super::uniform::lagrangian(
        lagrange,
        held,
        reference,
        walk,
        Solve {
            relaxed,
            diagonal,
            tolerance,
            start,
            dynamic: dynamic.as_ref(),
        },
        Ends {
            h_bar: adjoint.0,
            lambda: out.lambda[at].rows().into(),
            x: adjoint.1,
            zc: &mut out.zc[zc],
            z_o,
            z_c,
        },
        Seed {
            w: &w,
            theta: &mut theta[..],
            zeta: &mut zeta[..],
            walked,
            extra: None,
        },
    )?;
    let of = Reported {
        w: &w,
        weights,
        energies,
        zeta: &zeta,
        eigenvalues,
        heff_gap,
        elements,
    };
    answered(out, at, &got, &of, &theta, uniform, gaps);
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
#[expect(
    clippy::type_complexity,
    reason = "its callers are outside this file group"
)]
pub(in crate::steps::nevpt2) fn spectrum<'a: 'r, 'r, 'b, 'l>(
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
        &mut Option<PinnedScratch<'l, i32>>,
        &mut DeviceScratch<'l, i32>,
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
                Forward {
                    gpu,
                    built,
                    blocks,
                    host,
                    scratch,
                },
                f,
                Ci {
                    strings,
                    vectors,
                    parity,
                },
                Walk {
                    pc,
                    counts,
                    uniform: true,
                    host_info: &mut *host_info,
                    info: &mut *info,
                    perturbers: &mut *perturbers,
                },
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
