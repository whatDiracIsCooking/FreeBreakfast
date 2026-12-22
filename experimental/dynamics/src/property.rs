//! A model property for the cone and its cuts, for the quasi-diabatic run
//! ([`crate::diabatic`]).
//!
//! In the model's diabatic basis the property is
//!
//! `μ(r) = μ₀ σz + ε (g₀(r)·1 + g_x(r) σx)`,
//! `g₀(r) = 1 / (1 + |r|²)`, `g_x(r) = tanh(r₀ / ℓ)`,
//!
//! both smooth and bounded by 1, `r₀` the first coordinate (x on the cone and
//! on a cut). At `ε = 0` the property is diagonal in the model's diabats, so
//! the diabats that maximize `Σ_A (O_AA)²` are the model's own. For `ε > 0`
//! `g₀` shifts both diagonal elements alike and moves nothing; `g_x` turns
//! the property's eigenvectors, and so the maximizing diabats, from the
//! model's by `β(r) = ½ atan2(ε g_x(r), μ₀)`, which is the known amount by
//! which they are only quasi-diabatic.

use crate::electronic::Eigenvectors;
use crate::model::Mat2;

/// The property's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Property {
    /// `μ₀`, the diabats' splitting of the property.
    pub mu0: f64,
    /// `ε`, the size of the part that is not diagonal in the model's diabats.
    pub epsilon: f64,
    /// `ℓ`, the length (bohr) over which `g_x` turns from −1 to +1.
    pub length: f64,
}

impl Property {
    /// `μ₀ = 1`, `ℓ = 1` bohr, at the given `ε`.
    pub fn standard(epsilon: f64) -> Self {
        Property {
            mu0: 1.0,
            epsilon,
            length: 1.0,
        }
    }

    /// `g₀(r) = 1 / (1 + |r|²)`.
    pub fn g0(&self, r: &[f64]) -> f64 {
        1.0 / (1.0 + r.iter().map(|x| x * x).sum::<f64>())
    }

    /// `g_x(r) = tanh(r₀ / ℓ)`.
    pub fn gx(&self, r: &[f64]) -> f64 {
        (r[0] / self.length).tanh()
    }

    /// `μ(r)` in the model's diabatic basis.
    pub fn diabatic(&self, r: &[f64]) -> Mat2 {
        let shift = self.epsilon * self.g0(r);
        let off = self.epsilon * self.gx(r);
        [[shift + self.mu0, off], [off, shift - self.mu0]]
    }

    /// `β(r) = ½ atan2(ε g_x(r), μ₀)`: the angle from the model's diabats to
    /// the property's eigenvectors.
    pub fn turn(&self, r: &[f64]) -> f64 {
        0.5 * (self.epsilon * self.gx(r)).atan2(self.mu0)
    }

    /// `Ō = Vᵀ μ(r) V` in the adiabatic basis of the point whose eigenvectors
    /// are `v` (columns, with whatever signs the backend gave them), as a
    /// row-major 2×2 for [`fb_diabatization_toy::Stack`]; exactly symmetric.
    pub fn adiabatic(&self, r: &[f64], v: &Eigenvectors) -> Vec<f64> {
        let mu = self.diabatic(r);
        let v = &v.0;
        let element = |i: usize, j: usize| -> f64 {
            (0..2)
                .map(|p| (0..2).map(|q| v[p][i] * mu[p][q] * v[q][j]).sum::<f64>())
                .sum()
        };
        let off = 0.5 * (element(0, 1) + element(1, 0));
        vec![element(0, 0), off, off, element(1, 1)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{Electronic, Signs, Surrogate, Want};
    use crate::model::Cone;

    /// `Ō` changes with the backend's signs only by `±` on its off-diagonal
    /// pair, and its trace and determinant are `μ`'s (two invariants of the
    /// congruence by an orthogonal `V`), within rounding.
    #[test]
    fn adiabatic_is_a_congruence_of_the_diabatic() {
        let p = Property::standard(0.2);
        let mut on = Surrogate::new(Cone::STANDARD, Signs::Seeded(5003));
        let mut off = Surrogate::new(Cone::STANDARD, Signs::Off);
        for r in [[-2.0, 0.3], [0.4, -1.1], [3.0, 2.0]] {
            let (_, a) = on.evaluate(&r, &Want::default(), None).unwrap();
            let (_, b) = off.evaluate(&r, &Want::default(), None).unwrap();
            let (oa, ob) = (p.adiabatic(&r, &a), p.adiabatic(&r, &b));
            assert!((oa[0] - ob[0]).abs() <= 1e-15 && (oa[3] - ob[3]).abs() <= 1e-15);
            assert!((oa[1].abs() - ob[1].abs()).abs() <= 1e-15);
            let mu = p.diabatic(&r);
            let det = mu[0][0] * mu[1][1] - mu[0][1] * mu[1][0];
            assert!((oa[0] + oa[3] - mu[0][0] - mu[1][1]).abs() <= 1e-14);
            assert!((oa[0] * oa[3] - oa[1] * oa[2] - det).abs() <= 1e-14);
        }
    }

    /// At `ε = 0` the property in the model's own diabats is `μ₀ σz` exactly,
    /// and on a cut the turn `β` is zero; for `ε > 0` it is bounded by
    /// `½ ε / μ₀`, its first-order size.
    #[test]
    fn turn_is_zero_at_zero_epsilon_and_first_order_bounded() {
        let zero = Property::standard(0.0);
        assert_eq!(zero.diabatic(&[0.7]), [[1.0, 0.0], [0.0, -1.0]]);
        for x in [-4.0, -0.3, 0.0, 2.5] {
            assert_eq!(zero.turn(&[x]), 0.0);
            for eps in [0.01, 0.05, 0.2] {
                let p = Property::standard(eps);
                assert!(p.turn(&[x]).abs() <= 0.5 * eps / p.mu0);
            }
        }
    }
}
