//! `nevpt2_response`'s QD coupling's h_PQ part (`docs/nevpt2_gradient.md`,
//! "The coupling"): [`numerator`], h_PQ's Z-vector at a pair of QD states
//! the caller names, over the caller's tenants and lease, which
//! [`super::solve`] runs at `[nac] states` and another step may run a pair
//! at a time, each over the QD point's spectrum its caller ran once.

use fb_basis::BasisSet;
use fb_ci::rdm::Parity;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};
use fb_mrpt::integrals::Counts;
use fb_mrpt::nevpt2::adjoint::BRead;
use fb_mrpt::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mrpt::nevpt2::nac::pair;
use fb_mrpt::nevpt2::qd_adjoint::QdAdjoint;

pub(in crate::steps::nevpt2) use super::super::qd::roles::LambdaEnd;
use super::super::qd::roles::{Ci, Ends, Reference, Seed, Solve, Walk, Walked};

/// What [`numerator`] answers: h_PQ's Lagrangian with its Θ (the rotating
/// pairs') and ζ (every pair r < s).
pub(in crate::steps::nevpt2) struct Numerator {
    pub(in crate::steps::nevpt2) got: QdLagrangian<()>,
    pub(in crate::steps::nevpt2) theta: Vec<f64>,
    pub(in crate::steps::nevpt2) zeta: Vec<f64>,
}

/// h_PQ's Z-vector at QD states `states`, bra and ket, read from no
/// config (`docs/nevpt2_gradient.md`, "The coupling"), at H_eff's
/// `eigenvalues` and `eigenvectors`, the QD point's
/// ([`spectrum`](super::super::qd::spectrum)'s, which the caller runs once
/// and a QD state's solve shares): the pair ([`pair`],
/// refused under `mult_ediff`'s gap and within 1e-8 of another state) and
/// the Lagrangian at W^PQ and its
/// [`Pair::tolerance`](fb_mrpt::nevpt2::nac::Pair::tolerance)
/// (`super::super::uniform::lagrangian`, the uniform space's with
/// `uniform`), z^c into `zc` and the multipliers into the host ends
/// `z_o` and `z_c`, over the caller's tenants and lease; with dynamic
/// weights at the roots' `dynamic` solve. [`solve`]'s h_PQ part, and the
/// h_PQ-only form another step runs a pair at a time.
///
/// # Errors
/// The walks', [`pair`]'s and the Lagrangian's.
#[expect(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, the point, the walk and its ends"
)]
#[expect(
    clippy::type_complexity,
    reason = "the point's fields, as the Lagrangian takes them"
)]
pub(in crate::steps::nevpt2) fn numerator<'a: 'r, 'r, 'b, 'x, 'y: 'x, 'l>(
    (states, (eigenvalues, eigenvectors)): ((usize, usize), (&[f64], &[f64])),
    lagrange: &mut Tenants<'a>,
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), integrals, (strings, (vectors, parity)), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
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
    (pc, (counts, uniform), mult_ediff): (Option<f64>, (&Counts, bool), bool),
    dynamic: Option<&Dynamic<'_>>,
    (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    (h_bar, lambda, x): (
        &mut DeviceScratch<'l, f64>,
        impl Into<LambdaEnd<'x, 'y>>,
        &mut DeviceScratch<'l, f64>,
    ),
    (zc, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'l, i32>>,
        &mut DeviceScratch<'l, i32>,
        &mut [f64],
    ),
) -> Result<Numerator> {
    seeded(
        (states, (eigenvalues, eigenvectors)),
        lagrange,
        (manager, at),
        held,
        (
            (c, h),
            integrals,
            (strings, (vectors, parity)),
            (weights, energies),
        ),
        (pc, (counts, uniform), mult_ediff),
        dynamic,
        (relaxed, diagonal, tolerance),
        (h_bar, lambda, x),
        (zc, z_o, z_c),
        (host_info, info, perturbers),
        (None, None, None),
    )
}

/// [`numerator`], under the uniform perturber space with `uniform`
/// (`super::super::uniform::lagrangian`), or with `walked` h_PQ's answer of a
/// [`Tenants::qd_backwards_rows`] at W^PQ beside QD state K's (its second
/// seed, h̄ and Λ left in `h_bar` and `lambda`), the Lagrangian's rest
/// alone; with `fold`, (e, s, t), the folded solve
/// (`docs/nevpt2_gradient.md`, "The coupling"): s e joined to h_PQ's
/// orbital right-hand side, e over the packed pairs, and solved to t in
/// place of [`Pair::tolerance`](fb_mrpt::nevpt2::nac::Pair::tolerance);
/// from `start`, h_PQ's (Z, z, Θ), its Z-vector starts there.
///
/// # Errors
/// [`numerator`]'s.
#[expect(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, the point, the walk and its ends"
)]
#[expect(
    clippy::type_complexity,
    reason = "the point's fields, as the Lagrangian takes them"
)]
pub(super) fn seeded<'a: 'r, 'r, 'b, 'x, 'y: 'x, 'l>(
    (states, (eigenvalues, eigenvectors)): ((usize, usize), (&[f64], &[f64])),
    lagrange: &mut Tenants<'a>,
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), integrals, (strings, (vectors, parity)), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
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
    (pc, (counts, uniform), mult_ediff): (Option<f64>, (&Counts, bool), bool),
    dynamic: Option<&Dynamic<'_>>,
    (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    (h_bar, lambda, x): (
        &mut DeviceScratch<'l, f64>,
        impl Into<LambdaEnd<'x, 'y>>,
        &mut DeviceScratch<'l, f64>,
    ),
    (zc, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    (host_info, info, perturbers): (
        &mut Option<PinnedScratch<'l, i32>>,
        &mut DeviceScratch<'l, i32>,
        &mut [f64],
    ),
    (walked, fold, start): (
        Option<QdAdjoint<()>>,
        Option<(&[f64], f64, f64)>,
        Option<(&[f64], &[f64], &[f64])>,
    ),
) -> Result<Numerator> {
    let n = weights.len();
    let pq = pair(eigenvalues, eigenvectors, states, mult_ediff)?;
    let rotating = rotating_pairs(weights).filter(|&p| p).count();
    let zeros = |len: usize| -> Vec<f64> { (0..len).map(|_| 0.0).collect() };
    let (mut theta, mut zeta) = (zeros(rotating), zeros(n * (n - 1) / 2));
    let solve_to = fold.map_or(pq.tolerance(tolerance), |(_, _, t)| t);
    let numerator = scope!(info, "h_PQ lagrangian");
    let ci = Ci {
        strings,
        vectors,
        parity,
    };
    let got = super::super::uniform::lagrangian(
        lagrange,
        held,
        Reference {
            manager,
            dims: at.0,
            basis: at.1,
            c,
            h,
            h_mo: integrals.0,
            b: integrals.1.into(),
            ci,
            weights,
            energies,
        },
        Walk {
            pc,
            counts,
            uniform,
            host_info,
            info,
            perturbers,
        },
        Solve {
            relaxed,
            diagonal,
            tolerance: solve_to,
            start,
            dynamic,
        },
        Ends {
            h_bar,
            lambda: lambda.into(),
            x,
            zc,
            z_o,
            z_c,
        },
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
