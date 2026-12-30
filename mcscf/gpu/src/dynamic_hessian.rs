//! Computes what dynamic weights add to a root's Hessian past the
//! fixed-weight machinery at the mix v = e_I + u (`docs/casscf_hessian.md`,
//! "Dynamic weights").
//!
//! It is host arithmetic on `R`-sized arrays and `R × P` stacks, R roots and
//! P perturbations (the 3 n_atom coordinates, then any field components),
//! from per-root scalars the fixed-weight pieces give at one-hot weights.
//! Nothing here touches a GPU.
//!
//! With W′ and W″ the weights' Jacobian and Hessian
//! ([`DynamicWeights::jacobian`], [`DynamicWeights::hessian`]) at the
//! roots' energies, z the dynamic weights' multipliers and λ^x the CP
//! columns:
//!
//! 1. **The CP right-hand side's term** ([`right_hand_side`]): ∂_x F gains
//!    Σ_rs W′_rs E_s^(x) g_r, a coefficient on each root's orbital gradient
//!    g_r a perturbation, which the solve adds to its right-hand side.
//! 2. **The corrections** ([`corrections`]): the page's W′ and W″ lines of
//!    L_xy, L_xλ and L_λλ, contracted with λ as the 2n+1 sum
//!    L_xy + L_xλ λ^y + L_yλ λ^x + λ^xᵀ L_λλ λ^y takes them, fold into
//!    each root's total first derivative dE_s/dx = E_s^(x) + g_s·λ^x and
//!    the total derivative of its multiplier dot a_r = z·g_r,
//!    D_x a_r = z·g_r^(x) + z·H_r·λ^x:
//!
//! ```text
//! H′_xy = Σ_rs W′_rs (dE_s/dx D_y a_r + dE_s/dy D_x a_r)
//! H″_xy = Σ_rst W″_rst a_r dE_s/dx dE_t/dy
//! ```
//!
//! The mix's u = W′ᵀ a, the remaining W′ term (the curvature term joined to
//! root I's), is the Z-vector's ([`crate::dynamic_response`]'s
//! `Tenants::correction`), solved before any of this.
//!
//! 3. **The moved weights** ([`moved_weights`]): the cubic's z^x
//!    right-hand side (`docs/casscf_cubic.md`, "Dynamic weights", eq. bdw)
//!    moves the weights and the mix's u along each perturbation, from the
//!    same totals dE_s/dx and D_x a_r:
//!
//! ```text
//! w_s^x = Σ_t W′_st dE_t/dx
//! u_s^x = Σ_r (D_x a_r W′_rs + a_r Σ_s′ W″_rss′ dE_s′/dx)
//! ```

use contracts::debug_requires;
use fb_core::{eq, le};

use crate::dynamic_weights::DynamicWeights;

/// The per-root scalars the corrections take, each `R × P` stack at
/// `r + R x`, column x a perturbation, R the roots and P the
/// perturbations.
#[derive(Clone, Copy, Debug)]
pub struct Roots<'a> {
    /// E_r, hartree: where W′ and W″ are taken.
    pub energies: &'a [f64],
    /// E_s^(x), each root's derivative at fixed parameters.
    pub energy_x: &'a [f64],
    /// a_r = z·g_r, R of them.
    pub z_g: &'a [f64],
    /// z·g_r^(x), z against each root's orbital gradient's derivative.
    pub z_g_x: &'a [f64],
    /// g_s·λ^x, each root's gradient against each CP column.
    pub g_lambda: &'a [f64],
    /// z·H_r·λ^x, each root's own parameter Hessian between z and each
    /// CP column (one one-hot product a root).
    pub z_h_lambda: &'a [f64],
}

/// The W′ and W″ terms of a root's Hessian, each `P × P` at `x + P y`,
/// symmetric, in the units of the Hessian.
#[derive(Clone, Debug, PartialEq)]
pub struct Corrections {
    /// H′, the W′ cross terms.
    pub w_prime: Vec<f64>,
    /// H″, the W″ term.
    pub w_double_prime: Vec<f64>,
}

/// The weights and the mix's u moved along each perturbation, each
/// `R × P` at `r + R x`.
#[derive(Clone, Debug, PartialEq)]
pub struct Moved {
    /// w^x, per bohr.
    pub w_x: Vec<f64>,
    /// u^x, per bohr.
    pub u_x: Vec<f64>,
}

/// The coefficients the CP right-hand side ∂_x F gains on each root's
/// orbital gradient, Σ_s W′_rs E_s^(x) at `r + R x`, from the roots'
/// `energies` and `energy_x`, E_s^(x) at `s + R x`.
///
/// ```
/// use fb_mcscf::dynamic_hessian::right_hand_side;
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// let dw = DynamicWeights::new(3.0).unwrap();
/// // Two roots moving together change no weight.
/// let c = right_hand_side(dw, &[-1.2, -1.0], &[0.5, 0.5]);
/// assert!(c.iter().all(|x| x.abs() < 1e-15));
/// ```
#[debug_requires(
    le!(1, energies.len()) && eq!(energy_x.len() % energies.len(), 0),
    "a root, and E_s^(x) a root a perturbation"
)]
#[must_use]
pub fn right_hand_side(weights: DynamicWeights, energies: &[f64], energy_x: &[f64]) -> Vec<f64> {
    weighted(&weights.jacobian(energies), energies.len(), energy_x)
}

/// H′ and H″, the W′ and W″ terms of a root's Hessian at `weights`, from
/// the per-root scalars `roots`.
///
/// ```
/// use fb_mcscf::dynamic_hessian::{Roots, corrections};
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let (one, zero) = ([0.1, -0.2], [0.0, 0.0]);
/// // No multiplier, no correction.
/// let roots = Roots {
///     energies: &[-1.2, -1.0],
///     energy_x: &one,
///     z_g: &zero,
///     z_g_x: &zero,
///     g_lambda: &one,
///     z_h_lambda: &zero,
/// };
/// let h = corrections(dw, &roots);
/// assert_eq!(h.w_prime, [0.0]);
/// assert_eq!(h.w_double_prime, [0.0]);
/// ```
#[debug_requires(
    le!(1, roots.energies.len())
        && eq!(roots.z_g.len(), roots.energies.len())
        && eq!(roots.energy_x.len() % roots.energies.len(), 0)
        && eq!(roots.z_g_x.len(), roots.energy_x.len())
        && eq!(roots.g_lambda.len(), roots.energy_x.len())
        && eq!(roots.z_h_lambda.len(), roots.energy_x.len()),
    "a root, a_r a root, and every stack a root a perturbation"
)]
#[must_use]
pub fn corrections(weights: DynamicWeights, roots: &Roots<'_>) -> Corrections {
    let r = roots.energies.len();
    let p = roots.energy_x.len() / r;
    let sum = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x + y).collect() };
    // dE_s/dx and D_x a_r.
    let total = sum(roots.energy_x, roots.g_lambda);
    let moved = sum(roots.z_g_x, roots.z_h_lambda);
    // A_r^x = Σ_s W′_rs dE_s/dx: H′_xy = Σ_r (A_r^x D_y a_r + A_r^y D_x a_r).
    let jacobian = weights.jacobian(roots.energies);
    let a = weighted(&jacobian, r, &total);
    let w_prime = (0..p * p)
        .map(|at| {
            let (x, y) = (at % p, at / p);
            (0..r)
                .map(|k| a[k + r * x] * moved[k + r * y] + a[k + r * y] * moved[k + r * x])
                .sum()
        })
        .collect();
    // K_st = Σ_r a_r W″_rst: H″_xy = Σ_st K_st dE_s/dx dE_t/dy.
    let hessian = weights.hessian(roots.energies);
    let kst: Vec<f64> = (0..r * r)
        .map(|st| (0..r).map(|k| roots.z_g[k] * hessian[k + r * st]).sum())
        .collect();
    let kt = weighted(&kst, r, &total);
    let w_double_prime = (0..p * p)
        .map(|at| {
            let (x, y) = (at % p, at / p);
            (0..r).map(|s| total[s + r * x] * kt[s + r * y]).sum()
        })
        .collect();
    Corrections {
        w_prime,
        w_double_prime,
    }
}

/// w^x and u^x at `weights`, from the roots' `energies` and, each `R × P`
/// at `r + R x`, their totals dE_s/dx = E_s^(x) + g_s·λ^x (`total`), a_r =
/// z·g_r (`a`, R of them) and D_x a_r = z·g_r^(x) + z·H_r·λ^x (`moved`).
///
/// ```
/// use fb_mcscf::dynamic_hessian::moved_weights;
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// let dw = DynamicWeights::new(3.0).unwrap();
/// // Two roots moving together move no weight, and with no multiplier
/// // the mix stays put.
/// let m = moved_weights(dw, &[-1.2, -1.0], (&[0.5, 0.5], &[0.0, 0.0], &[0.0, 0.0]));
/// assert!(m.w_x.iter().chain(&m.u_x).all(|x| x.abs() < 1e-15));
/// ```
#[debug_requires(
    le!(1, energies.len())
        && eq!(a.len(), energies.len())
        && eq!(total.len() % energies.len(), 0)
        && eq!(moved.len(), total.len()),
    "a root, a_r a root, and the totals a root a perturbation"
)]
#[must_use]
pub fn moved_weights(
    weights: DynamicWeights,
    energies: &[f64],
    (total, a, moved): (&[f64], &[f64], &[f64]),
) -> Moved {
    let r = energies.len();
    let jacobian = weights.jacobian(energies);
    let transposed: Vec<f64> = (0..r * r)
        .map(|at| jacobian[at / r + r * (at % r)])
        .collect();
    // K_ss′ = Σ_r a_r W″_rss′.
    let hessian = weights.hessian(energies);
    let kst: Vec<f64> = (0..r * r)
        .map(|st| (0..r).map(|k| a[k] * hessian[k + r * st]).sum())
        .collect();
    let u_x = (weighted(&transposed, r, moved).into_iter())
        .zip(weighted(&kst, r, total))
        .map(|(first, second)| first + second)
        .collect();
    Moved {
        w_x: weighted(&jacobian, r, total),
        u_x,
    }
}

/// M X for the `r × r` column-major `m` and the `r × P` stack `x`.
fn weighted(m: &[f64], r: usize, x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|at| {
            let (row, column) = (at % r, at / r);
            (0..r).map(|s| m[row + r * s] * x[s + r * column]).sum()
        })
        .collect()
}
