//! Adds the two rank-`nroots` corrections dynamic weights leave past the fixed-weight pieces.
//!
//! # Dynamic weights
//!
//! With `[casscf] dynamic_weights_beta` term (i) is eq. `hess` over the
//! augmented parameters, the weights among them under ω = w(E), and what
//! that adds past the fixed-weight pieces (`docs/nevpt2_hessian.md`,
//! "Dynamic weights": the second derivative) is two rank-`nroots`
//! corrections over per-root scalars and covectors, the weights' slot
//! ẇ^x = W′ dE/dx of each t_x
//! ([`crate::nevpt2::hessian_tangents::weight_tangents`]) among them:
//!
//! ```text
//! dynamic_first   H′_xy = Σ_r (ẇ^x_r D_y a_r + ẇ^y_r D_x a_r) + Σ_r ẇ^x_r Ṅ_r(t_y)
//! dynamic_second  H″_xy = Σ_rst W″_rst (a_r + p_r) dE_s/dx dE_t/dy
//! ```
//!
//! a_r = z·g_r, p_r = N_r = ∂(E\[W\] + Φ^SA)/∂w_r and Ṅ(t_y) its tangent
//! along t_y, the QD product's weight row. [`dynamic_first`] is the W′
//! cross terms of zᵀ Σ_r ω_r g_r and Ẽ's weight row ⟨ẇ^x, Ṅ(t_y)⟩, taken
//! once; [`dynamic_second`] the W″ terms of the multipliers' and of
//! Σ_r N_r ẅ_r. ẅ's W′ part is not here: it joins the mix
//! v = ρ + q + u, at which the steps run E_ρ's three places. ẇ's and H″'s
//! calls refuse a converged weight under
//! [`crate::nevpt2::hessian_tangents::WEIGHT_FLOOR`], naming β; at fixed weights
//! (no β) ẇ is 0 and neither correction adds anything. New: the C++ tree
//! had no dynamically weighted NEVPT2 Hessian.

use contracts::debug_requires;
use fb_core::error_handling::Status;
use fb_core::{eq, le};
use fb_mcscf::dynamic_weights::DynamicWeights;

use super::super::hessian_tangents::weight_floor;

/// Adds H′, the dynamic weights' first-order terms of a QD state's Hessian
/// (the module's "Dynamic weights"), into `hessian` (`P × P` at `x + P
/// y`).
///
/// It is built from each coordinate's weight slot `w_dot`, ẇ^x_r
/// ([`crate::nevpt2::hessian_tangents::weight_tangents`]), the total derivative
/// `moved` of each root's multiplier dot, D_x a_r = z·g_r^(x) + z·H_r·λ^x,
/// and the weight derivative's tangent `n_dot`, Ṅ_r(t_y) = d p_r along t_y
/// (the QD product's weight row), each `R × P` at `r + R x`:
///
/// ```text
/// H′_xy = Σ_r (ẇ^x_r D_y a_r + ẇ^y_r D_x a_r) + Σ_r ẇ^x_r Ṅ_r(t_y)
/// ```
///
/// ⟨ẇ, Ṅ⟩ taken once, never with (x ↔ y) added: the product along t_y,
/// its weight slot ẇ^y included, already gives ẇ^y's cross terms in its
/// other rows, so H′ alone is not symmetric, the assembled Hessian is.
///
/// ```
/// use fb_mrpt::nevpt2::hessian::dynamic_first;
///
/// // One coordinate, two roots: ẇ sums to 0.
/// let mut h = [0.0];
/// dynamic_first((&[0.5, -0.5], &[1.0, 3.0], &[2.0, 0.0]), &mut h);
/// assert_eq!(h, [2.0 * (0.5 - 1.5) + 1.0]);
/// ```
#[debug_requires(
    le!(1, hessian.len())
        && eq!(hessian.len().isqrt().pow(2), hessian.len())
        && eq!(w_dot.len() % hessian.len().isqrt(), 0)
        && eq!(moved.len(), w_dot.len())
        && eq!(n_dot.len(), w_dot.len()),
    "ẇ, D a and Ṅ are R × P and the Hessian P × P"
)]
pub fn dynamic_first((w_dot, moved, n_dot): (&[f64], &[f64], &[f64]), hessian: &mut [f64]) {
    let p = hessian.len().isqrt();
    let r = w_dot.len() / p;
    // Σ_r a[r + R i] b[r + R j], columns i and j of two R × P stacks.
    let dot = |(a, i): (&[f64], usize), (b, j): (&[f64], usize)| -> f64 {
        (0..r).map(|k| a[k + r * i] * b[k + r * j]).sum()
    };
    for y in 0..p {
        for x in 0..p {
            hessian[x + p * y] += dot((w_dot, x), (moved, y))
                + dot((w_dot, y), (moved, x))
                + dot((w_dot, x), (n_dot, y));
        }
    }
}

/// Adds H″, the dynamic weights' W″ term of a QD state's Hessian (the
/// module's "Dynamic weights"), into `hessian` (`P × P` at `x + P y`,
/// symmetric).
///
/// With W″ the weights' Hessian at the roots' `energies`, `b` each root's
/// a_r + p_r (its multiplier dot z·g_r and the weight derivative p_r =
/// ∂(E\[W\] + Φ^SA)/∂w_r) and `total` each root's total first derivative
/// dE_s/dx at `s + R x`,
///
/// ```text
/// H″_xy = Σ_rst W″_rst (a_r + p_r) dE_s/dx dE_t/dy
/// ```
///
/// `dynamic_hessian`'s H″ with a_r + p_r in a_r's place: Σ_r p_r ẅ_r's W″
/// part beside z's. With no dynamic `weights`, W″ = 0 and nothing is
/// added.
///
/// ```
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// use fb_mrpt::nevpt2::hessian::dynamic_second;
///
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let mut h = [0.0];
/// // Two roots moving together: no weight moves at any order.
/// dynamic_second(Some(dw), (&[-1.2, -1.0], &[0.3, 0.7], &[1.0, 1.0]), &mut h).unwrap();
/// assert!(h[0].abs() < 1e-14);
/// ```
///
/// # Errors
/// `Numerical` for a converged weight under
/// [`crate::nevpt2::hessian_tangents::WEIGHT_FLOOR`], naming the root, its weight
/// and β.
#[debug_requires(
    le!(1, energies.len())
        && eq!(b.len(), energies.len())
        && eq!(total.len() % energies.len(), 0)
        && eq!(hessian.len(), (total.len() / energies.len()).pow(2)),
    "a root, a_r + p_r a root, dE/dx R × P and the Hessian P × P"
)]
pub fn dynamic_second(
    weights: Option<DynamicWeights>,
    (energies, b, total): (&[f64], &[f64], &[f64]),
    hessian: &mut [f64],
) -> Status {
    let Some(weights) = weights else {
        return Ok(());
    };
    weight_floor(weights, energies)?;
    let r = energies.len();
    let p = total.len() / r;
    // K_st = Σ_r b_r W″_rst: H″_xy = Σ_st K_st dE_s/dx dE_t/dy.
    let w2 = weights.hessian(energies);
    let k: Vec<f64> = (0..r * r)
        .map(|st| (0..r).map(|q| b[q] * w2[q + r * st]).sum())
        .collect();
    for y in 0..p {
        for x in 0..p {
            let (tx, ty) = (&total[r * x..][..r], &total[r * y..][..r]);
            hessian[x + p * y] += (0..r * r)
                .map(|st| k[st] * tx[st % r] * ty[st / r])
                .sum::<f64>();
        }
    }
    Ok(())
}
