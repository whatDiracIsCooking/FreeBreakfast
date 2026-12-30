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

use fb_ci::sigma::Sigma;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, HeapBuf};
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::adjoint::Functional;
use fb_mrpt::nevpt2::lagrangian::{Tenants, state};
use fb_mrpt::nevpt2::qd::heff;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;
use report::answered;
pub(in crate::steps::nevpt2) use report::multipliers;
pub(super) use report::{Reported, set};
use roles::{Ends, Reference, Seed, Solve, Walk, Walked};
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

/// A QD state's solve among the step's: which state, the QD point it is
/// taken at, and the step's ends it writes.
pub(super) struct State<'s, 'p, 'l> {
    /// The state's place among `out`'s.
    pub(super) at: usize,
    /// The QD state, H_eff's eigenvalues ascending.
    pub(super) k: usize,
    /// Beside a coupling, whether h_PQ's seed is walked with the state's.
    pub(super) pq: bool,
    /// `[nac] mult_ediff`.
    pub(super) mult_ediff: bool,
    /// With dynamic weights, the roots and the point's space.
    pub(super) dynamic: &'s mut Option<Weighted<'l, 'p>>,
    /// E\[W\]'s elements and H_eff's eigenpairs ([`spectrum`]'s).
    pub(super) spectrum: &'s (Elements, Vec<f64>, Vec<f64>),
    /// In a Hessian's or a cubic's run, the divisions' tenants.
    pub(super) edge: Option<&'s mut Edge<'l>>,
    /// H₀'s sigma.
    pub(super) sigma: &'s Sigma<'p>,
    /// The sums' h̄ and X, on gpu0.
    pub(super) h_bar: &'s mut DeviceScratch<'l, f64>,
    pub(super) x: &'s mut DeviceScratch<'l, f64>,
    /// The multipliers' host ends.
    pub(super) z_o: &'s mut [f64],
    pub(super) z_c: &'s mut [f64],
}

/// The QD state `of`'s Lagrangian into `out` (`docs/nevpt2_gradient.md`, "Steps") at the `reference`
/// and the QD point's spectrum, E\[W\]'s elements and H_eff's eigenpairs ([`spectrum`]'s, which the
/// caller runs once and a coupling's `nac::solve` shares): with an edge (a Hessian's or a cubic's
/// run) the divisions refused over H₀'s sigma ([`refuse`]), and W = u_k u_kᵀ ([`state`]), then
/// [`Tenants::qd_lagrangian`] at W over the `walk` backwards (with dynamic weights the roots' G and
/// Z-vectors first, after W, [`Roots::solve`](super::dynamic::Roots::solve), their residuals into
/// the state's, and [`Tenants::qd_lagrangian_dynamic`] over them, its p, a, q and u into `out`'s
/// kept terms, the roots left for the caller to keep), its multipliers into the host ends and z^c,
/// the sums' h̄ and X into the state's ends and Λ into `out`'s, on the host (the uniform space's,
/// [`super::uniform::lagrangian`], its max |τ| into the state's report), the mix, ζ's pair matrix
/// and Θ into the state's ([`multipliers`]), and the rest by [`set`]. Beside a coupling (`out`'s)
/// and its `pq`, E\[W\] backwards once over W and h_PQ's W^PQ first ([`backwards`]), and the
/// state's rest alone after it; h_PQ's answer back for `nac::solve`. SC's walks hold their
/// perturber-long vectors in the `walk`'s. Its Z-vector is `solve`'s, from its start, the state's
/// carried (Z, z, Θ).
///
/// # Errors
/// The walks', [`refuse`]'s (`Numerical` for two roots, or the last and
/// the edge, under 1e-8 Eh), [`state`]'s (`Numerical` for a state within
/// 1e-8 of another), [`Roots::solve`](super::dynamic::Roots::solve)'s and [`Tenants::qd_lagrangian`]'s or
/// [`Tenants::qd_lagrangian_dynamic`]'s; beside a coupling [`backwards`]'.
pub(super) fn solve<'a: 'r, 'r, 'l>(
    out: &mut Nevpt2ResponseOutput,
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    mut reference: Reference<'_, 'r, 'r, 'a>,
    mut walk: Walk<'_, 'l>,
    solve: Solve<'_, '_, '_>,
    of: State<'_, '_, 'l>,
) -> Result<Option<QdAdjoint<()>>> {
    let (at, k, dynamic) = (of.at, of.k, of.dynamic);
    let (elements, eigenvalues, eigenvectors) = of.spectrum;
    let (weights, energies, ci) = (reference.weights, reference.energies, reference.ci);
    // In a Hessian's or a cubic's run the divisions are refused here, before the
    // Lagrangian or any CP solve: the first point H_eff exists.
    let at_k = (energies, &eigenvalues[..], k);
    let least = elements.min_denominator.unwrap_or(f64::INFINITY);
    let refused = |e| refuse(held, e, (of.sigma, ci.strings), at_k, least);
    let gaps = of.edge.map(refused).transpose()?;
    let (w, heff_gap) = state(eigenvalues, eigenvectors, k)?;
    if let Some((roots, space)) = dynamic.as_mut() {
        roots.solve(
            (reference.manager, (reference.dims, reference.basis)),
            held,
            (
                (reference.c, reference.h),
                (ci.strings, &ci.vectors),
                *space,
            ),
            solve.relaxed,
            (solve.diagonal, solve.tolerance),
            &mut out.residuals,
        )?;
    }
    let dynamic = dynamic.as_ref().map(|(roots, _)| roots.dynamic(energies));
    let n = weights.len();
    let rotating = rotating_pairs(weights).filter(|&p| p).count();
    let zeros = |len: usize| -> Vec<f64> { (0..len).map(|_| 0.0).collect() };
    let (mut theta, mut zeta) = (zeros(rotating), zeros(n * (n - 1) / 2));
    let (mut walked, mut coupling) = (None, None);
    if of.pq {
        let both = Both {
            at,
            w: &w,
            h_bar: &mut *of.h_bar,
            eigenvalues,
            eigenvectors,
            mult_ediff: of.mult_ediff,
        };
        let (at_k, walk) = (reference.reborrow(), walk.reborrow());
        let [answer, pq] = backwards(out, lagrange, held, at_k, both, walk)?;
        (walked, coupling) = (Some(Walked { place: 0, answer }), Some(pq));
    }
    let (zc, uniform) = (out.at(&out.zc, at), walk.uniform);
    let got = super::uniform::lagrangian(
        lagrange,
        held,
        reference,
        walk,
        Solve {
            dynamic: dynamic.as_ref(),
            ..solve
        },
        Ends {
            h_bar: of.h_bar,
            lambda: out.lambda[at].rows().into(),
            x: of.x,
            zc: &mut out.zc[zc],
            z_o: of.z_o,
            z_c: of.z_c,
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
/// on the tenants `lagrange` at the reference `at`, SC's or PC's at the
/// `walk`'s floor, or where the `walk` is the uniform perturber space's,
/// over its functional `f` ([`super::uniform::forward`]), and H_eff's
/// eigenpairs ([`heff`]), ascending, eigenvector k at `k n`; the step runs
/// it once, and a state's [`solve`] and a coupling's `nac::numerator` each
/// take it, so a run of both walks forward once.
///
/// # Errors
/// The walk's.
pub(in crate::steps::nevpt2) fn spectrum<'a>(
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    mut walk: Walk<'_, '_>,
    f: &Functional,
) -> Result<(Elements, Vec<f64>, Vec<f64>)> {
    let forward_scope = scope!(info, "qd forward");
    let ci = at.ci;
    let roots = (ci.strings, (ci.vectors, ci.parity));
    let elements = qd_forward!(
        lagrange,
        held.gpu(GPU0),
        (at.h_mo, at.b),
        roots,
        at.weights,
        |gpu, built, blocks, host, scratch| match walk.uniform {
            true => super::uniform::forward(
                Forward {
                    gpu,
                    built,
                    blocks,
                    host,
                    scratch,
                },
                f,
                ci,
                walk.reborrow(),
            ),
            false => forward(
                walk.pc,
                (gpu, walk.counts, built, blocks),
                (host, scratch),
                (&mut *walk.host_info, &mut *walk.info, &mut *walk.perturbers),
            ),
        }
    )?;
    drop(forward_scope);
    let (eigenvalues, eigenvectors) = heff(at.energies, &elements.totals);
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
