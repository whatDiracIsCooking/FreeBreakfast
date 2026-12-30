//! Forms the weight slot ẇ^x of a dynamically weighted tangent.
//!
//! # Dynamic weights
//!
//! With `[casscf] dynamic_weights_beta` the weights move with the roots'
//! energies, and t_x gains a weight slot (`docs/nevpt2_hessian.md`,
//! "Dynamic weights": the responses): [`weight_tangents`]'
//! ẇ^x = W′ dE/dx, from the roots' total first derivatives the
//! dynamically weighted CASSCF Hessian forms, which the builders' tangent
//! takes as γ̇_SA += Σ_r ẇ^x_r γ_r and the QD product answers with p's
//! tangent. It refuses a converged weight under [`WEIGHT_FLOOR`], naming β.
//! This is new: the C++ tree had no dynamically weighted NEVPT2 Hessian.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Status};
use fb_core::{eq, le};
use fb_mcscf::dynamic_weights::DynamicWeights;

/// Sets the floor under which a converged dynamic weight is refused, the
/// CASSCF Hessian's floor (`docs/nevpt2_hessian.md`, "Dynamic weights").
///
/// A CP column's CI rows for root r scale with w_r, so its error at a
/// residual τ grows as τ / w_r.
pub const WEIGHT_FLOOR: f64 = 1e-6;

/// The converged dynamic weights at `energies` against [`WEIGHT_FLOOR`],
/// before anything is formed.
pub(in crate::nevpt2) fn weight_floor(weights: DynamicWeights, energies: &[f64]) -> Status {
    let w = weights.weights(energies);
    match w.iter().position(|&x| x.is_nan() || x < WEIGHT_FLOOR) {
        Some(r) => Err(Error::numerical(format!(
            "nevpt2 QD Hessian: root {r}'s converged weight {:.3e} at [casscf] \
             dynamic_weights_beta = {} is under the floor {WEIGHT_FLOOR:e}: its CP columns' \
             error grows as the response tolerance over the weight",
            w[r],
            weights.beta()
        ))),
        None => Ok(()),
    }
}

/// Writes the weights' slot ẇ^x of each coordinate's tangent t_x into
/// `w_dot`, `R × P` at `r + R x` (the module's "Dynamic weights").
///
/// With W′ the weights' Jacobian at the roots' `energies` and `total` each
/// root's total first derivative dE_s/dx = e_s^x + g_s·λ^x at `s + R x`,
///
/// ```text
/// ẇ^x_r = Σ_s W′_rs dE_s/dx
/// ```
///
/// summing to 0 over the roots. With no dynamic `weights`, the fixed
/// weights, W′ = 0 and so is ẇ.
///
/// ```
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// use fb_mrpt::nevpt2::hessian_tangents::weight_tangents;
///
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let mut w_dot = [0.0; 4];
/// // Raising the upper root alone moves weight onto the lower one.
/// weight_tangents(Some(dw), &[-1.2, -1.0], &[0.0, 1.0, 0.5, 0.5], &mut w_dot).unwrap();
/// assert!(w_dot[0] > 0.0 && (w_dot[0] + w_dot[1]).abs() < 1e-15);
/// // Two roots moving together change no weight.
/// assert!(w_dot[2].abs() < 1e-15 && w_dot[3].abs() < 1e-15);
/// ```
///
/// # Errors
/// `Numerical` for a converged weight under [`WEIGHT_FLOOR`], naming the
/// root, its weight and β.
#[debug_requires(
    le!(1, energies.len()) && eq!(total.len() % energies.len(), 0),
    "a root, and dE_s/dx a root a coordinate"
)]
#[debug_requires(eq!(w_dot.len(), total.len()), "ẇ is dE/dx's shape")]
pub fn weight_tangents(
    weights: Option<DynamicWeights>,
    energies: &[f64],
    total: &[f64],
    w_dot: &mut [f64],
) -> Status {
    let Some(weights) = weights else {
        w_dot.fill(0.0);
        return Ok(());
    };
    weight_floor(weights, energies)?;
    let r = energies.len();
    let jacobian = weights.jacobian(energies);
    for (column, out) in total.chunks_exact(r).zip(w_dot.chunks_exact_mut(r)) {
        for (row, w) in out.iter_mut().enumerate() {
            *w = (0..r).map(|s| jacobian[row + r * s] * column[s]).sum();
        }
    }
    Ok(())
}
