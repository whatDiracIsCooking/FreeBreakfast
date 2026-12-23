//! Eq. dw's total (`docs/casscf_cubic.md`, "Dynamic weights"): root I's
//! cubic at dynamic weights, host arithmetic over what the bodies run a
//! root at a time. Every piece linear in a root's densities is a sum over
//! the roots, so the mix v = e_I + u is never run as a vector: root I's
//! term is [`k3_averaged`](super::k3_averaged()) and
//! [`response_averaged`](super::response_averaged()) with z and z^x, each
//! D_xyz E_s is [`k3`](super::k3()) and `response_averaged` at root s
//! with z = z^x = 0, and the rest is
//! [`products`](crate::cubic::dynamic::products()):
//!
//! ```text
//! E_I^xyz = (D_xyz E_I + Σ_r w_r a_{r,xyz}) + Σ_s u_s D_xyz E_s + P_xyz,   u = W′ᵀ a
//! ```
//!
//! Nothing here touches a GPU.

use contracts::debug_requires;
use fb_core::eq;

use crate::cubic::dynamic::{Roots, products};
use crate::dynamic_weights::DynamicWeights;

/// E_I^xyz, `n³` at `(x n + y) n + z` in hartree/bohr³, at `weights`, from
/// `term`, root I's D_xyz E_I + Σ_r w_r a_{r,xyz}, `thirds`, each root's
/// D_xyz E_s in that layout, and the roots' scalars `roots`.
///
/// ```
/// use fb_mcscf::cubic::dynamic::Roots;
/// use fb_mcscf::df_cubic::dynamic;
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let zero = [0.0, 0.0];
/// // With no ε derivative, u and the products vanish: root I's term alone.
/// let roots = Roots {
///     energies: &[-1.2, -1.0],
///     energy_x: &[0.1, -0.2],
///     energy_xy: &[0.3, 0.4],
///     a: &zero,
///     a_x: &zero,
///     a_xy: &zero,
/// };
/// assert_eq!(dynamic(dw, &roots, (&[0.5], &[&[2.0], &[3.0]])), [0.5]);
/// ```
#[debug_requires(
    eq!(thirds.len(), roots.energies.len())
        && eq!(
            term.len() * roots.energies.len().pow(3),
            roots.energy_x.len().pow(3)
        ),
    "a D_xyz E_s a root, root I's term n³"
)]
#[debug_requires(
    thirds.iter().all(|third| third.len() == term.len()),
    "each D_xyz E_s is n³"
)]
#[must_use]
pub fn dynamic(
    weights: DynamicWeights,
    roots: &Roots<'_>,
    (term, thirds): (&[f64], &[&[f64]]),
) -> Vec<f64> {
    let r = roots.energies.len();
    let w1 = weights.jacobian(roots.energies);
    // u_s = Σ_r a_r W′_rs, W′_rs at `r + R s`.
    let u: Vec<f64> = (0..r)
        .map(|s| (0..r).map(|q| roots.a[q] * w1[q + r * s]).sum())
        .collect();
    let mut total = products(weights, roots);
    for (at, e) in total.iter_mut().enumerate() {
        *e += term[at] + (0..r).map(|s| u[s] * thirds[s][at]).sum::<f64>();
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Path agreement: with the coupling off (a_s, a_{s,x} and a_{s,xy}
    /// all 0, so u = 0 and the products vanish) the total is root I's term
    /// exactly, whatever the roots' D_xyz E_s, at two roots and n = 2.
    #[test]
    fn without_the_coupling_the_total_is_root_is_term() {
        let dw = DynamicWeights::new(10.0).unwrap();
        let (r, n) = (2, 2);
        let seeded = |k: usize| -> Vec<f64> {
            (0..k)
                .map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.4)
                .collect()
        };
        let (zero_r, zero_x, zero_xy) = ([0.0; 2], [0.0; 4], [0.0; 8]);
        let (energy_x, energy_xy) = (seeded(r * n), seeded(r * n * n));
        let roots = Roots {
            energies: &[-1.2, -1.15],
            energy_x: &energy_x,
            energy_xy: &energy_xy,
            a: &zero_r,
            a_x: &zero_x,
            a_xy: &zero_xy,
        };
        let (term, thirds) = (seeded(n * n * n), [seeded(8), seeded(8)]);
        let total = dynamic(dw, &roots, (&term, &[&thirds[0], &thirds[1]]));
        assert_eq!(total, term);
    }
}
