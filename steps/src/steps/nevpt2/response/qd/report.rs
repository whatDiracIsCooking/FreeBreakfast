//! What a QD state's Lagrangian leaves in the `Output`
//! (`docs/nevpt2_gradient.md`, "The QD functional and its Lagrangian"):
//! the run's report and the state's spectrum ([`set`], at a [`Reported`]),
//! the state's own terms after it ([`answered`]), and ζ and Θ as the
//! derivative pass takes them ([`multipliers`]).

use fb_core::primitives::max_abs;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::divisions::Divisions;
use fb_mrpt::nevpt2::lagrangian::QdLagrangian;

use super::super::output::{Nevpt2ResponseOutput, Report};
use super::super::walks::Elements;
use super::QdReport;

/// What [`set`] reports a Lagrangian's answer at: its W over the roots'
/// `weights` and `energies`, its ζ (every pair), H_eff's `eigenvalues`,
/// `eigenvectors` and gap `heff_gap`, and E\[W\]'s `elements`.
pub(in crate::steps::nevpt2::response) struct Reported<'s> {
    pub(in crate::steps::nevpt2::response) w: &'s [f64],
    pub(in crate::steps::nevpt2::response) weights: &'s [f64],
    pub(in crate::steps::nevpt2::response) energies: &'s [f64],
    pub(in crate::steps::nevpt2::response) zeta: &'s [f64],
    pub(in crate::steps::nevpt2::response) eigenvalues: &'s [f64],
    pub(in crate::steps::nevpt2::response) eigenvectors: &'s [f64],
    pub(in crate::steps::nevpt2::response) heff_gap: f64,
    pub(in crate::steps::nevpt2::response) elements: &'s Elements,
}

/// The run's report and the QD state's spectrum from the Lagrangian's
/// answer `got`, the `at`-th state's.
///
/// At `of`: every pair's ζ (its largest), the CASSCF roots' energies (their
/// smallest gap), H_eff's eigenpairs and its gap, the elements (the
/// state's classes Σ_MN W_MN C^k_MN, each class's most dropped modes over
/// the elements and their smallest perturber denominator), Σ_M ρ_M E_M as
/// `e_casscf` and the classes' sum as `e_corr`. The mix, ζ's pair matrix
/// and Θ are the caller's to place, the state's or h_PQ's
/// ([`multipliers`]).
pub(in crate::steps::nevpt2::response) fn set<T>(
    out: &mut Nevpt2ResponseOutput,
    at: usize,
    got: &QdLagrangian<T>,
    of: &Reported<'_>,
) {
    let Reported {
        w,
        weights,
        energies,
        zeta,
        eigenvalues,
        eigenvectors,
        heff_gap,
        elements,
    } = *of;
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
    q.eigenvectors.copy_from_slice(eigenvectors);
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

/// The Lagrangian's answer `got` into `out`'s `at`-th state.
///
/// With dynamic weights its p, a, q and u into the kept terms, the report
/// and the spectrum at `of` ([`set`]), then into the QD state's part its
/// mix, ζ's pair matrix and Θ `theta` ([`multipliers`]), under the uniform
/// space (`uniform`) its max |τ|, and in a Hessian's or a cubic's run the
/// `gaps`.
pub(super) fn answered(
    out: &mut Nevpt2ResponseOutput,
    at: usize,
    got: &QdLagrangian<()>,
    of: &Reported<'_>,
    theta: &[f64],
    uniform: bool,
    gaps: Option<Divisions>,
) {
    if let Some(kept) = out.kept.as_mut() {
        kept.set([&got.p, &got.a, &got.q, &got.u]);
    }
    set(out, at, got, of);
    let Some(q) = out.qd.as_mut() else {
        return;
    };
    let one = |len: usize| len / q.states.len() * at..len / q.states.len() * (at + 1);
    let (mix, pairs, theta_at) = (one(q.mix.len()), one(q.pairs.len()), one(q.theta.len()));
    q.mix[mix].copy_from_slice(&got.mix);
    multipliers(
        of.weights,
        of.zeta,
        theta,
        (&mut q.pairs[pairs], &mut q.theta[theta_at]),
    );
    q.report[at].tau = uniform.then_some(got.tau);
    if let Some(g) = gaps {
        q.report[at].qd_gap = Some(g.qd_gap);
        q.report[at].edge_gap = g.edge_gap.is_finite().then_some(g.edge_gap);
    }
}
