//! `nevpt2_response`'s QD coupling's h_PQ part (`docs/nevpt2_gradient.md`,
//! "The coupling"): [`numerator`], h_PQ's Z-vector at a pair of QD states
//! the caller names, over the caller's tenants and lease, which
//! [`super::solve`] runs at `[nac] states` and another step may run a pair
//! at a time, each over the QD point's spectrum its caller ran once.

use fb_core::error_handling::Result;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_mcscf::zvector::rotating_pairs;
use fb_mrpt::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mrpt::nevpt2::nac::pair;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;

pub(in crate::steps::nevpt2) use super::super::qd::roles::LambdaEnd;
use super::super::qd::roles::{Ends, Reference, Seed, Solve, Walk, Walked};

/// What [`numerator`] answers: h_PQ's Lagrangian with its Θ (the rotating
/// pairs') and ζ (every pair r < s).
pub(in crate::steps::nevpt2) struct Numerator {
    pub(in crate::steps::nevpt2) got: QdLagrangian<()>,
    pub(in crate::steps::nevpt2) theta: Vec<f64>,
    pub(in crate::steps::nevpt2) zeta: Vec<f64>,
}

/// The pair of QD states a coupling is taken at: `states`, bra and ket,
/// among H_eff's `eigenvalues` and `eigenvectors`, the QD point's, the gap
/// refused under `[nac] mult_ediff` `mult_ediff`.
pub(in crate::steps::nevpt2) struct Pq<'s> {
    pub(in crate::steps::nevpt2) states: (usize, usize),
    pub(in crate::steps::nevpt2) eigenvalues: &'s [f64],
    pub(in crate::steps::nevpt2) eigenvectors: &'s [f64],
    pub(in crate::steps::nevpt2) mult_ediff: bool,
}

/// The pair [`seeded`] is taken at and how its Lagrangian is seeded.
pub(super) struct Seeded<'s> {
    pub(super) pq: Pq<'s>,
    /// h_PQ's answer of a [`Tenants::qd_backwards_rows`] at W^PQ beside QD
    /// state K's, its second seed.
    pub(super) walked: Option<QdAdjoint<()>>,
    /// (e, s, t): s e, e over the packed pairs, joins h_PQ's orbital
    /// right-hand side, solved to t.
    pub(super) fold: Option<(&'s [f64], f64, f64)>,
}

/// h_PQ's Z-vector at the pair `pq` of QD states, read from no config
/// (`docs/nevpt2_gradient.md`, "The coupling").
///
/// At H_eff's eigenpairs, the QD point's
/// ([`spectrum`](super::super::qd::spectrum)'s, which the caller runs once
/// and a QD state's solve shares): the pair ([`pair`], refused under
/// `mult_ediff`'s gap and within 1e-8 of another state) and the Lagrangian
/// at W^PQ and its
/// [`Pair::tolerance`](fb_mrpt::nevpt2::nac::Pair::tolerance) of the
/// solve's (`super::super::uniform::lagrangian`, the uniform space's with
/// the walk's `uniform`), z^c and the multipliers into the ends, over the
/// caller's tenants and lease; with dynamic weights at the solve's
/// `dynamic`. [`solve`](super::solve)'s h_PQ part, and the h_PQ-only form
/// another step runs a pair at a time.
///
/// # Errors
/// The walks', [`pair`]'s and the Lagrangian's.
pub(in crate::steps::nevpt2) fn numerator<'a>(
    pq: Pq<'_>,
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    walk: Walk<'_, '_>,
    solve: Solve<'_, '_, '_>,
    ends: Ends<'_, '_, LambdaEnd<'_, '_>>,
) -> Result<Numerator> {
    let seed = Seeded {
        pq,
        walked: None,
        fold: None,
    };
    seeded(seed, lagrange, held, at, walk, solve, ends)
}

/// [`numerator`], or the rest of a walked seed, or the folded solve.
///
/// With the seed's `walked`, h̄ and Λ left in the ends by the walk
/// backwards, the Lagrangian's rest alone; with its `fold` the folded
/// solve (`docs/nevpt2_gradient.md`, "The coupling"), solved to the fold's
/// tolerance in place of
/// [`Pair::tolerance`](fb_mrpt::nevpt2::nac::Pair::tolerance); from the
/// solve's `start`, h_PQ's (Z, z, Θ), its Z-vector starts there.
///
/// # Errors
/// [`numerator`]'s.
pub(super) fn seeded<'a>(
    seed: Seeded<'_>,
    lagrange: &mut Tenants<'a>,
    held: &mut Held<'_>,
    at: Reference<'_, '_, '_, 'a>,
    walk: Walk<'_, '_>,
    solve: Solve<'_, '_, '_>,
    ends: Ends<'_, '_, LambdaEnd<'_, '_>>,
) -> Result<Numerator> {
    let Seeded { pq, walked, fold } = seed;
    let n = at.weights.len();
    let pq = pair(pq.eigenvalues, pq.eigenvectors, pq.states, pq.mult_ediff)?;
    let rotating = rotating_pairs(at.weights).filter(|&p| p).count();
    let zeros = |len: usize| -> Vec<f64> { (0..len).map(|_| 0.0).collect() };
    let (mut theta, mut zeta) = (zeros(rotating), zeros(n * (n - 1) / 2));
    let solve_to = fold.map_or(pq.tolerance(solve.tolerance), |(_, _, t)| t);
    let numerator = scope!(info, "h_PQ lagrangian");
    let got = super::super::uniform::lagrangian(
        lagrange,
        held,
        at,
        walk,
        Solve {
            tolerance: solve_to,
            ..solve
        },
        ends,
        Seed {
            w: &pq.w,
            theta: &mut theta,
            zeta: &mut zeta,
            walked: walked.map(|answer| Walked { place: 1, answer }),
            extra: fold.map(|(e, s, _)| (e, s)),
        },
    )?;
    drop(numerator);
    Ok(Numerator { got, theta, zeta })
}
