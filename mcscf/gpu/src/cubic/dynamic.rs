//! Computes the scalar products of eq. dw (`docs/casscf_cubic.md`, "Dynamic
//! weights"), the part of a dynamically weighted root's cubic that is not
//! linear in a root's densities.
//!
//! It is host arithmetic on per-root scalars. Nothing here touches a GPU.
//!
//! With the weights' derivatives along the path w_r^x, w_r^xy and w_r^xyz
//! ([`DynamicWeights::jet`]'s, from W′, W″ and W‴),
//!
//! ```text
//! P_xyz = Σ_r [ Σ_(xy|z) (w_r^z a_{r,xy} + w_r^xy a_{r,z}) + (w_r^xyz − Σ_s W′_rs D_xyz E_s) a_r ]
//! ```
//!
//! so that E_I^xyz = D_xyz E_I + Σ_r w_r a_{r,xyz} + Σ_s u_s D_xyz E_s +
//! P_xyz, u = W′ᵀ a: the terms in D_xyz E_s and a_{r,xyz} run at the mix,
//! and no D_xyz E_s is read here. At fixed weights, W′ = W″ = W‴ = 0, P is
//! zero.

use contracts::debug_requires;
use fb_core::{eq, le};

use crate::dynamic_weights::DynamicWeights;

/// Each root's scalars along the path, R roots and n = 3 n_atom
/// coordinates: a root's at `r + R x` and `r + R (x + n y)`.
#[derive(Clone, Copy, Debug)]
pub struct Roots<'a> {
    /// E_r, hartree: where W′, W″ and W‴ are taken.
    pub energies: &'a [f64],
    /// D_x E_s, each root's total first derivative, R × n.
    pub energy_x: &'a [f64],
    /// D_xy E_s, each root's total second derivative, R × n².
    pub energy_xy: &'a [f64],
    /// a_r = ∂_ε E_r, R of them.
    pub a: &'a [f64],
    /// a_{r,x}, R × n.
    pub a_x: &'a [f64],
    /// a_{r,xy}, R × n².
    pub a_xy: &'a [f64],
}

/// P, the `n³` tensor at `(x n + y) n + z` in hartree/bohr³, from the
/// per-root scalars `roots` at `weights`.
///
/// ```
/// use fb_mcscf::cubic::dynamic::{Roots, products};
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let (one, zero) = ([0.1, -0.2], [0.0, 0.0]);
/// // Energies that do not move along the path move no weight.
/// let roots = Roots {
///     energies: &[-1.2, -1.0],
///     energy_x: &zero,
///     energy_xy: &zero,
///     a: &one,
///     a_x: &one,
///     a_xy: &one,
/// };
/// assert_eq!(products(dw, &roots), [0.0]);
/// ```
#[debug_requires(
    le!(1, roots.energies.len())
        && eq!(roots.a.len(), roots.energies.len())
        && eq!(roots.energy_x.len() % roots.energies.len(), 0)
        && eq!(roots.a_x.len(), roots.energy_x.len())
        && eq!(
            roots.energy_xy.len() * roots.energies.len(),
            roots.energy_x.len() * roots.energy_x.len()
        )
        && eq!(roots.a_xy.len(), roots.energy_xy.len()),
    "a root, a_r a root, the first derivatives a root a coordinate and the second a root a pair"
)]
#[must_use]
pub fn products(weights: DynamicWeights, roots: &Roots<'_>) -> Vec<f64> {
    let r = roots.energies.len();
    let n = roots.energy_x.len() / r;
    let (w1, w2, w3) = (
        weights.jacobian(roots.energies),
        weights.hessian(roots.energies),
        weights.third(roots.energies),
    );
    let (ex, exy) = (roots.energy_x, roots.energy_xy);
    let w_x: Vec<f64> = (0..r * n)
        .map(|at| {
            let (q, x) = (at % r, at / r);
            (0..r).map(|s| w1[q + r * s] * ex[s + r * x]).sum()
        })
        .collect();
    // W″ E^x E^y, the weights' second derivative less its W′ E^xy.
    let pair = |q: usize, x: usize, y: usize| -> f64 {
        (0..r * r)
            .map(|st| w2[q + r * st] * ex[st % r + r * x] * ex[st / r + r * y])
            .sum()
    };
    let w_xy: Vec<f64> = (0..r * n * n)
        .map(|at| {
            let (q, xy) = (at % r, at / r);
            let own: f64 = (0..r).map(|s| w1[q + r * s] * exy[s + r * xy]).sum();
            own + pair(q, xy % n, xy / n)
        })
        .collect();
    // One split of a root's: w^z a_xy + w^xy a_z + a W″ E^xy E^z.
    let split = |q: usize, x: usize, y: usize, z: usize| -> f64 {
        let xy = x + n * y;
        let moved: f64 = (0..r * r)
            .map(|st| w2[q + r * st] * exy[st % r + r * xy] * ex[st / r + r * z])
            .sum();
        w_x[q + r * z] * roots.a_xy[q + r * xy]
            + w_xy[q + r * xy] * roots.a_x[q + r * z]
            + roots.a[q] * moved
    };
    (0..n * n * n)
        .map(|at| {
            let (x, y, z) = (at / (n * n), at / n % n, at % n);
            (0..r)
                .map(|q| {
                    let three: f64 = (0..r * r * r)
                        .map(|stu| {
                            w3[q + r * stu]
                                * ex[stu % r + r * x]
                                * ex[stu / r % r + r * y]
                                * ex[stu / (r * r) + r * z]
                        })
                        .sum();
                    split(q, y, z, x) + split(q, x, z, y) + split(q, x, y, z) + roots.a[q] * three
                })
                .sum()
        })
        .collect()
}
