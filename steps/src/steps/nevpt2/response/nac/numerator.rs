//! `nevpt2_response`'s QD coupling's first part (`docs/nevpt2_gradient.md`,
//! "The coupling"): [`numerator`], h_PQ's Z-vector at a pair of QD states
//! the caller names, over the caller's tenants and lease, which
//! [`super::solve`] runs at `[nac] states` and another step may run a pair
//! at a time.

use fb_basis::BasisSet;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{DeviceScratch, PinnedScratch};
use fb_core_gpu::device::Part;
use fb_core_gpu::flow::Held;
use fb_core_gpu::scope;
use fb_integrals::df_eri::{EriDims, EriManager};
use fb_mcscf::nevpt2::adjoint::BMo;
use fb_mcscf::nevpt2::integrals::Counts;
use fb_mcscf::nevpt2::lagrangian::{QdLagrangian, Tenants};
use fb_mcscf::nevpt2::nac::{Pair, pair};
use fb_mcscf::nevpt2::qd::heff;
use fb_mcscf::relaxed_hessian::RelaxedHessian;
use fb_mcscf::zvector::{Dynamic, rotating_pairs};

use super::super::dynamic::{LambdaEnd, lagrangian};
use super::super::walks::{Elements, forward, qd_forward};
use crate::steps::GPU0;

/// What [`numerator`] answers: the pair, H_eff's spectrum, E\[W\]'s
/// elements and h_PQ's Lagrangian with its Θ (the rotating pairs') and ζ
/// (every pair r < s).
pub(in crate::steps::nevpt2) struct Numerator {
    pub(in crate::steps::nevpt2) pq: Pair,
    pub(in crate::steps::nevpt2) eigenvalues: Vec<f64>,
    pub(in crate::steps::nevpt2) eigenvectors: Vec<f64>,
    pub(in crate::steps::nevpt2) elements: Elements,
    pub(in crate::steps::nevpt2) got: QdLagrangian<()>,
    pub(in crate::steps::nevpt2) theta: Vec<f64>,
    pub(in crate::steps::nevpt2) zeta: Vec<f64>,
}

/// h_PQ's Z-vector at QD states `states`, bra and ket, read from no
/// config (`docs/nevpt2_gradient.md`, "The coupling"): E\[W\]'s elements
/// [`forward`], H_eff's eigenpairs ([`heff`]), the pair ([`pair`],
/// refused under `mult_ediff`'s gap and within 1e-8 of another state) and
/// the Lagrangian at W^PQ and its
/// [`Pair::tolerance`] ([`lagrangian`]), z^c into `zc` and the
/// multipliers into the host ends `z_o` and `z_c`, over the caller's
/// tenants and lease; with dynamic weights at the roots' `dynamic` solve.
/// [`solve`]'s first part, and the h_PQ-only form another step runs a
/// pair at a time.
///
/// # Errors
/// The walks', [`pair`]'s and the Lagrangian's.
#[allow(
    clippy::too_many_arguments,
    reason = "the Lagrangian's call, the point, the walk and its ends"
)]
#[allow(
    clippy::type_complexity,
    reason = "the point's fields, as the Lagrangian takes them"
)]
pub(in crate::steps::nevpt2) fn numerator<'a, 'b, 'x, 'y: 'x>(
    states: (usize, usize),
    lagrange: &mut Tenants<'a>,
    (manager, at): (&EriManager, (&EriDims, &BasisSet)),
    held: &mut Held<'_>,
    ((c, h), integrals, (strings, vectors), (weights, energies)): (
        (Part<'_, f64>, Part<'_, f64>),
        (Part<'_, f64>, impl Into<BMo<'b>> + Copy),
        ((&DeviceStringSet, &DeviceStringSet), Part<'_, f64>),
        (&[f64], &[f64]),
    ),
    (pc, counts, mult_ediff): (Option<f64>, &Counts, bool),
    dynamic: Option<&Dynamic<'_>>,
    (relaxed, diagonal, tolerance): (&mut RelaxedHessian<'_, '_>, &[f64], f64),
    (h_bar, lambda, x): (
        &mut DeviceScratch<'_, f64>,
        impl Into<LambdaEnd<'x, 'y>>,
        &mut DeviceScratch<'_, f64>,
    ),
    (zc, z_o, z_c): (&mut [f64], &mut [f64], &mut [f64]),
    (host_info, info): (
        &mut Option<PinnedScratch<'_, i32>>,
        &mut DeviceScratch<'_, i32>,
    ),
) -> Result<Numerator> {
    let n = weights.len();
    let forward_scope = scope!(info, "qd forward");
    let elements = qd_forward!(
        lagrange,
        held.gpu(GPU0),
        integrals,
        (strings, vectors),
        weights,
        |gpu, built, blocks, host, scratch| {
            forward(
                pc,
                (gpu, counts, built, blocks),
                (host, scratch),
                (&mut *host_info, &mut *info),
            )
        }
    )?;
    drop(forward_scope);
    let (eigenvalues, eigenvectors) = heff(energies, &elements.totals);
    let pq = pair(&eigenvalues, &eigenvectors, states, mult_ediff)?;
    let rotating = rotating_pairs(weights).filter(|&p| p).count();
    let zeros = |len: usize| -> Vec<f64> { (0..len).map(|_| 0.0).collect() };
    let (mut theta, mut zeta) = (zeros(rotating), zeros(n * (n - 1) / 2));
    let numerator = scope!(info, "h_PQ lagrangian");
    let got = lagrangian(
        lagrange,
        (manager, at),
        held,
        (c, h, integrals.0, integrals.1.into()),
        (strings, vectors),
        (weights, energies, &pq.w),
        (pc, counts, &mut *host_info, &mut *info),
        (&mut *relaxed, diagonal, pq.tolerance(tolerance)),
        (h_bar, lambda.into(), x),
        (zc, z_o, z_c, &mut theta, &mut zeta),
        dynamic,
    )?;
    drop(numerator);
    Ok(Numerator {
        pq,
        eigenvalues,
        eigenvectors,
        elements,
        got,
        theta,
        zeta,
    })
}
