//! The dynamic weights of a state average (`docs/casscf.md`, "Dynamic
//! weights"; Deskevich, Nesbitt and Werner, J. Chem. Phys. 120, 7281
//! (2004)): each root's weight a function of the roots' energies,
//!
//! ```text
//! s_r = sech²(β (E_r − E_0))        w_r = s_r / Σ_s s_s
//! ```
//!
//! E_0 the lowest root's energy, β in Eh⁻¹. This is the one place the
//! function is written: [`crate::solve`]'s loop sets its weights by it,
//! and the derivatives of a dynamically weighted energy differentiate it
//! (`docs/casscf_gradient.md`, `docs/casscf_hessian.md`, "Dynamic
//! weights"), which sech², smooth to every order and with no cutoff, lets
//! them do: with x_r = β (E_r − E_0), ∂s_r/∂x_r = −2 s_r tanh(x_r).
//!
//! The weights depend on the energies' differences alone and sum to 1. As
//! β → 0 they are equal ones; past a gap of a few 1/β a root's weight
//! vanishes, and at a large gap the ground state alone is left.

use contracts::debug_requires;
use fb_core::error_handling::{Error, Result};
use fb_core::le;

/// β of the dynamic weights (`[casscf] dynamic_weights_beta`), Eh⁻¹:
/// positive and finite by construction.
///
/// ```
/// use fb_mcscf::dynamic_weights::DynamicWeights;
/// let dw = DynamicWeights::new(3.0).unwrap();
/// let w = dw.weights(&[-113.9056, -113.7543]);
/// assert!((w[0] + w[1] - 1.0).abs() < 1e-15 && w[0] > w[1]);
/// assert!(DynamicWeights::new(0.0).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicWeights {
    beta: f64,
}

impl DynamicWeights {
    /// The weights at `beta`, Eh⁻¹.
    ///
    /// # Errors
    /// `InvalidConfig` naming `dynamic_weights_beta` for a β not positive
    /// and finite.
    pub fn new(beta: f64) -> Result<DynamicWeights> {
        if !(beta.is_finite() && beta > 0.0) {
            return Err(Error::config(format!(
                "mcscf: dynamic_weights_beta = {beta:e} is not a positive, finite number of \
                 inverse hartree"
            )));
        }
        Ok(DynamicWeights { beta })
    }

    /// β, Eh⁻¹.
    #[must_use]
    pub fn beta(self) -> f64 {
        self.beta
    }

    /// The weights of roots at `energies`, hartree, in their order: the
    /// module's w_r, E_0 the least of them.
    #[debug_requires(le!(1, energies.len()), "a root")]
    #[must_use]
    pub fn weights(self, energies: &[f64]) -> Vec<f64> {
        let e0 = energies.iter().copied().fold(f64::INFINITY, f64::min);
        // sech²(x) = 4 t / (1 + t)², t = e^{−2x}, x ≥ 0: no overflow, and
        // E_0's own term is 1, so the sum is at least 1.
        let s: Vec<f64> = energies
            .iter()
            .map(|e| {
                let t = (-2.0 * self.beta * (e - e0)).exp();
                4.0 * t / ((1.0 + t) * (1.0 + t))
            })
            .collect();
        let sum: f64 = s.iter().sum();
        s.into_iter().map(|x| x / sum).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fb_core::error_handling::ErrorKind;

    /// β not positive and finite is refused, naming the key.
    #[test]
    fn beta_not_positive_is_refused() {
        for beta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let e = DynamicWeights::new(beta).expect_err("refused");
            assert_eq!(e.kind, ErrorKind::InvalidConfig, "{e}");
            assert!(e.message.contains("dynamic_weights_beta"), "{e}");
        }
        assert_eq!(DynamicWeights::new(2.5).unwrap().beta(), 2.5);
    }

    /// The function against its closed form, summing to 1, and the two
    /// limits: β → 0 equal weights, a large gap the ground state alone.
    #[test]
    fn the_weights_and_their_limits() {
        let energies = [-1.2, -1.0, -0.9];
        let beta = 3.0;
        let s: Vec<f64> = energies
            .iter()
            .map(|e: &f64| 1.0 / (beta * (e + 1.2)).cosh().powi(2))
            .collect();
        let sum: f64 = s.iter().sum();
        let w = DynamicWeights::new(beta).unwrap().weights(&energies);
        for (got, want) in w.iter().zip(&s) {
            assert!((got - want / sum).abs() <= 1e-15, "{w:?}");
        }
        assert!((w.iter().sum::<f64>() - 1.0).abs() <= 1e-15);
        // Only the differences count.
        let shifted = energies.map(|e| e + 7.0);
        let moved = DynamicWeights::new(beta).unwrap().weights(&shifted);
        assert!(w.iter().zip(&moved).all(|(a, b)| (a - b).abs() <= 1e-14));
        // β → 0: equal weights, to second order in β ΔE.
        let w = DynamicWeights::new(1e-6).unwrap().weights(&energies);
        assert!(w.iter().all(|x| (x - 1.0 / 3.0).abs() <= 1e-12), "{w:?}");
        // A gap of 1e3 / β: the ground state alone, no overflow.
        let w = DynamicWeights::new(1e4).unwrap().weights(&energies);
        assert_eq!(w, [1.0, 0.0, 0.0]);
        // The lowest root need not come first.
        let w = DynamicWeights::new(beta).unwrap().weights(&[-1.0, -1.2]);
        assert!(w[1] > w[0]);
    }
}
