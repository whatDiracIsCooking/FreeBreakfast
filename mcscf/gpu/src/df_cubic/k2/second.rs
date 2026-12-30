//! The second-order values' arrays of [`k2_z`](super::k2_z) at one
//! coordinate, and the CI directions they read.

use std::borrow::Cow;

use fb_basis::BasisSet;
use fb_ci::sigma::Sigma;
use fb_ci::strings::DeviceStringSet;
use fb_core::error_handling::Status;
use fb_core_gpu::device::{DeviceSlice, Part, part, part_mut};
use fb_core_gpu::flow::Held;
use fb_core_gpu::turn_read;
use fb_integrals::df_eri::{EriDims, EriManager};

use super::spans::{AverageTenants, Shape};
use super::{GPU0, K2Average, K2Inputs};
use crate::cubic::densities::{self, STENCIL};
use crate::derivative::{self, Point};
use crate::sa_terms::Transition;
use crate::third_derivative::Rotations;
use crate::zvector::rotating_pairs;
use crate::{OP_N, as_i32, home};

/// F^\[x\] along `kappa` at `point`'s RDMs into `fock` (`3 n_atom n_mo²`),
/// [`derivative::Tenants::fock_rotated`] over runs of at most `most` of
/// the `atoms` atoms.
///
/// # Errors
/// `fock_rotated`'s.
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's passes, the walk, the runs, the integrals, the point and the stack"
)]
#[track_caller]
pub(super) fn fock_along(
    manager: &EriManager,
    (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    walk: &mut derivative::Tenants<'_>,
    (atoms, most): (usize, usize),
    (h_x, m1): (&[f64], Part<'_, f64>),
    (point, kappa): (&Point<'_>, Part<'_, f64>),
    fock: &mut [f64],
) -> Status {
    let (n2, m2) = (dims.n_ao * dims.n_ao, kappa.len());
    for start in (0..atoms).step_by(most) {
        let end = (start + most).min(atoms);
        walk.fock_rotated(
            manager,
            (dims, bases),
            held,
            start..end,
            &h_x[3 * start * n2..3 * end * n2],
            m1,
            point,
            kappa,
            &mut fock[3 * start * m2..3 * end * m2],
        )?;
    }
    Ok(())
}

/// The second-order values' arrays at one coordinate (the module's),
/// into `at`: T̄_λ by z_c along λ^z's `column` at the average, ḡ + T̄_λ up
/// and F^\[x\] along K_z there, the product's generator and F^\[x\]
/// along it, ½ g_st and its F^\[x\] at C; then, at a nonzero step `h`,
/// each [`STENCIL`] point's orbitals C (1 + s_k K_λ), its F^\[x\] along
/// K_z and T̄_z with its F^\[x\] there, and the explicit side's orbitals
/// C (1 + s_k (K_λ + τ^z)). `at` holds the roots, z's direction, `c ± ½
/// A_z c` and K_z already.
///
/// # Errors
/// The passes', an enqueue's and a read's.
#[expect(
    clippy::too_many_arguments,
    reason = "the manager's passes, the walk and the CI, the tenants, the inputs, the coordinate and the step"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the CI side, the product, then the stencil's points"
)]
#[track_caller]
pub(super) fn second_order(
    manager: &EriManager,
    (dims, bases): (&EriDims, (&BasisSet, &BasisSet)),
    held: &mut Held<'_>,
    (walk, sigma, sets): (
        &mut derivative::Tenants<'_>,
        &mut Sigma<'_>,
        (&DeviceStringSet<'_>, &DeviceStringSet<'_>),
    ),
    (shape, at): (Shape, &mut AverageTenants<'_>),
    input: &K2Inputs<'_>,
    average: &K2Average<'_>,
    (column, (kappa_lambda, tau)): (&[f64], (Part<'_, f64>, Part<'_, f64>)),
    h: f64,
) -> Status {
    let Shape {
        n,
        m,
        a,
        count,
        dim,
        roots,
        atoms,
        most,
        rotations,
        ..
    } = shape;
    let (nm, m2, a2, lr, r2) = (n * m, m * m, a * a, dim * roots, roots * roots);
    let (ga, stride) = (a2 + a.pow(4), 3 * atoms * m2);
    let (ni, mi) = (as_i32(n)?, as_i32(m)?);
    let K2Inputs {
        first: (s_x, h_x),
        fit,
        active,
        ..
    } = *input;
    let point = average.point;
    let AverageTenants {
        terms,
        kappa_z,
        product,
        moved,
        rdms,
        h_ci,
        h_base,
        h_rdms,
        h_stacks,
        halves,
        ..
    } = at;
    let ci = h_ci.as_mut().expect("the roots' host end is home");
    let (c, rest) = ci.split_at_mut(lr);
    let (d_lambda, rest) = rest.split_at_mut(lr);
    let (theta_lambda, rest) = rest.split_at_mut(r2);
    let (d_z, rest) = rest.split_at_mut(lr);
    let (theta_z, rest) = rest.split_at_mut(r2);
    let (plus_z, rest) = rest.split_at_mut(lr);
    let (minus_z, rest) = rest.split_at_mut(lr);
    let (up, rest) = rest.split_at_mut(2 * lr);
    let down = &mut rest[..2 * lr];
    direction(
        &column[count..],
        c,
        (point.weights, rotations),
        (d_lambda, theta_lambda),
    );
    densities::ci_rows(c, (d_lambda, theta_lambda), (d_z, theta_z), (up, down));
    let (t_z, rest) = h_rdms.split_at_mut(a2);
    let (t_z2, rest) = rest.split_at_mut(ga - a2);
    let (t_lambda, rest) = rest.split_at_mut(a2);
    let (t_lambda2, rest) = rest.split_at_mut(ga - a2);
    let (half, rest) = rest.split_at_mut(a2);
    let half2 = &mut rest[..ga - a2];
    let (side, rest) = h_stacks.split_at_mut(stride);
    let (along_product, rest) = rest.split_at_mut(stride);
    let (half_fock, rest) = rest.split_at_mut(stride);
    let (along, at_t) = rest.split_at_mut(STENCIL.len() * stride);
    let k_z = part(&*kappa_z, 0, m2);
    // T̄_λ, its F^[x] dropped into the CI side's stack.
    terms.z_c(
        manager,
        (dims, bases),
        held,
        (&mut *walk, &mut *sigma, sets),
        (s_x, h_x),
        fit.1,
        point,
        active,
        &at_weights(column, count + lr, (point.weights, rotations)),
        Transition {
            gamma: &mut *t_lambda,
            gamma2: &mut *t_lambda2,
            fock: &mut *side,
        },
    )?;
    // The CI side: F^[x] along K_z at ḡ + T̄_λ.
    let mut base = home(h_base, "CI side's upload");
    for (i, to) in base[..ga].iter_mut().enumerate() {
        let bar = if i < a2 {
            average.rdms.0[i]
        } else {
            average.rdms.1[i - a2]
        };
        *to = bar
            + if i < a2 {
                t_lambda[i]
            } else {
                t_lambda2[i - a2]
            };
    }
    base = turn_read!(
        held.gpu(GPU0)
            .stream()
            .upload(&mut part_mut(&mut *rdms, 0, ga), base)?
    )?;
    *h_base = Some(base);
    let at_side = Point {
        rdms: (part(&*rdms, 0, a2), part(&*rdms, a2, ga - a2)),
        ..*point
    };
    fock_along(
        manager,
        (dims, bases),
        held,
        walk,
        (atoms, most),
        (h_x, fit.1),
        (&at_side, k_z),
        side,
    )?;
    // The product: −K_z − ½ [K_λ, K_z], F^[x] along it at ḡ.
    densities::product(held.gpu(GPU0), (kappa_lambda, k_z), &mut *product)?;
    fock_along(
        manager,
        (dims, bases),
        held,
        walk,
        (atoms, most),
        (h_x, fit.1),
        (point, part(&*product, 0, m2)),
        along_product,
    )?;
    // g_st and F^[x] there at C, halved.
    terms.transition(
        manager,
        (dims, bases),
        held,
        (&mut *walk, &mut *sigma, sets),
        (s_x, h_x),
        fit.1,
        point,
        (point.c, Some(active)),
        (&halves[..], &*up, &*down),
        Transition {
            gamma: &mut *half,
            gamma2: &mut *half2,
            fock: &mut *half_fock,
        },
    )?;
    for x in half
        .iter_mut()
        .chain(half2.iter_mut())
        .chain(half_fock.iter_mut())
    {
        *x *= 0.5;
    }
    if h == 0.0 {
        return Ok(());
    }
    // Each point: C (1 + s_k K_λ), T̄_z and F^[x] there, F^[x] along K_z.
    for (k, &(offset, _, _)) in STENCIL.iter().enumerate() {
        densities::displace(
            held.gpu(GPU0),
            (point.c, kappa_lambda),
            offset * h,
            &mut part_mut(&mut *moved, k * nm, nm),
        )?;
        let orbitals = part(&*moved, k * nm, nm);
        terms.transition(
            manager,
            (dims, bases),
            held,
            (&mut *walk, &mut *sigma, sets),
            (s_x, h_x),
            fit.1,
            point,
            (orbitals, None),
            (point.weights, &*plus_z, &*minus_z),
            Transition {
                gamma: &mut *t_z,
                gamma2: &mut *t_z2,
                fock: &mut at_t[k * stride..][..stride],
            },
        )?;
        let displaced = Point {
            c: orbitals,
            ..*point
        };
        fock_along(
            manager,
            (dims, bases),
            held,
            walk,
            (atoms, most),
            (h_x, fit.1),
            (&displaced, k_z),
            &mut along[k * stride..][..stride],
        )?;
    }
    // The explicit side: C (1 + s_k (K_λ + τ^z)).
    let gpu = held.gpu(GPU0);
    let explicit = STENCIL.iter().filter(|&&(_, we, _)| we != 0.0);
    for (j, &(offset, _, _)) in explicit.enumerate() {
        let s = offset * h;
        let mut to = part_mut(&mut *moved, (STENCIL.len() + j) * nm, nm);
        densities::displace(gpu, (point.c, kappa_lambda), s, &mut to)?;
        gpu.gemm(
            OP_N, OP_N, ni, mi, mi, s, &point.c, ni, &tau, mi, 1.0, &mut to, ni,
        )?;
    }
    Ok(())
}

/// `column` in the layout `sa_terms::Tenants::z_c` takes, Θ at the rotating
/// pairs alone past `head`: an equal pair's transition Σ_r w_r is
/// antisymmetric in it, zero.
pub(super) fn at_weights<'a>(
    column: &'a [f64],
    head: usize,
    (weights, rotations): (&[f64], Rotations),
) -> Cow<'a, [f64]> {
    if rotations == Rotations::Unequal || rotating_pairs(weights).all(|rotates| rotates) {
        return Cow::Borrowed(column);
    }
    let theta = (column[head..].iter().zip(rotating_pairs(weights)))
        .filter_map(|(&value, rotates)| rotates.then_some(value));
    Cow::Owned(column[..head].iter().copied().chain(theta).collect())
}

/// A column's CI rows and Θ (`column`, past its pairs) at `weights` as
/// [`densities::ci_rows`]' direction over the roots `roots`: `d` the rows
/// taken off every root, `theta` Θ R × R, Θ_sr at `s + R r`, from the
/// slots at the pairs `rotations` keeps (`sa_terms::Tenants::z_c`'s dc).
pub(super) fn direction(
    column: &[f64],
    roots: &[f64],
    (weights, rotations): (&[f64], Rotations),
    (d, theta): (&mut [f64], &mut [f64]),
) {
    let nr = weights.len();
    let (lr, dim) = (roots.len(), roots.len() / nr);
    d.copy_from_slice(&column[..lr]);
    for r in 0..nr {
        for s in 0..nr {
            let c_s = &roots[s * dim..][..dim];
            let d_r = &mut d[r * dim..][..dim];
            let overlap: f64 = c_s.iter().zip(&*d_r).map(|(x, y)| x * y).sum();
            for (to, x) in d_r.iter_mut().zip(c_s) {
                *to -= overlap * x;
            }
        }
    }
    theta.fill(0.0);
    let mut slots = column[lr..].iter();
    let pairs = (0..nr).flat_map(|low| (low + 1..nr).map(move |high| (low, high)));
    for ((low, high), rotates) in pairs.zip(rotations.pairs(weights)) {
        if rotates && let Some(&value) = slots.next() {
            theta[high + nr * low] = value;
            theta[low + nr * high] = -value;
        }
    }
}

/// `Σ_s Θ_sr c_s` added to each root r's block of `into`, the roots `roots`
/// and Θ [`direction`]'s.
pub(super) fn rotate(roots: &[f64], theta: &[f64], into: &mut [f64]) {
    let nr = theta.len().isqrt();
    let dim = roots.len() / nr;
    for r in 0..nr {
        for s in 0..nr {
            let weight = theta[s + nr * r];
            for (to, c_s) in into[r * dim..][..dim]
                .iter_mut()
                .zip(&roots[s * dim..][..dim])
            {
                *to += weight * c_s;
            }
        }
    }
}
