//! The denominators' shifts, [`Shift`].

use fb_core::error_handling::{Error, Result};

/// Names the shift of a run, `[caspt2]`'s `shift` or `imaginary_shift`
/// (`docs/caspt2.md`, "The shifts"; `docs/caspt2/caspt2.tex`, "The
/// shifts").
///
/// It moves each diagonal denominator D = λ_k + Δ_t of a class's
/// eigenbasis to D + σ(D), and the reported E2 is the unshifted Hylleraas
/// functional at the shifted amplitudes,
///
/// ```text
/// E2 = E_shift − Σ σ(D) x²,   x = y / (D + σ(D)),   E_shift = −Σ y² / (D + σ(D))
/// ```
///
/// each sum with its class's weights (PC's `2 x x − x x′` for Sijr and
/// Srsi, ½ for Srs and Sij), which removes the shift's first-order effect.
/// σ is [`Shift::sigma`], which the uncoupled classes read
/// ([`super::classes::shifted_class_energy`]).
///
/// ```
/// use fb_mrpt::caspt2::Shift;
///
/// assert_eq!(Shift::new(0.0, 0.0).unwrap(), Shift::None);
/// assert_eq!(Shift::new(0.2, 0.0).unwrap().sigma(4.0), 0.2);
/// assert_eq!(Shift::new(0.0, 0.2).unwrap().sigma(4.0), 0.2 * 0.2 / 4.0);
/// assert!(Shift::new(0.2, 0.2).is_err());
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Shift {
    /// No shift: the unshifted denominators, bitwise.
    #[default]
    None,
    /// The real shift ε: σ(D) = ε.
    Real(f64),
    /// The imaginary shift ε: σ(D) = ε² / D.
    Imaginary(f64),
}

impl Shift {
    /// The shift of the keys `shift` (`real`) and `imaginary_shift`, a 0
    /// none.
    ///
    /// # Errors
    /// `InvalidConfig` naming the key for a negative or non-finite value, and
    /// naming both when both are nonzero.
    pub fn new(real: f64, imaginary: f64) -> Result<Shift> {
        for (key, value) in [("shift", real), ("imaginary_shift", imaginary)] {
            if !value.is_finite() || value < 0.0 {
                return Err(Error::config(format!(
                    "[caspt2] {key} = {value}: a shift is finite and at least 0"
                )));
            }
        }
        match (real > 0.0, imaginary > 0.0) {
            (true, true) => Err(Error::config(format!(
                "[caspt2] shift = {real} and imaginary_shift = {imaginary}: at most one is nonzero"
            ))),
            (true, false) => Ok(Shift::Real(real)),
            (false, true) => Ok(Shift::Imaginary(imaginary)),
            (false, false) => Ok(Shift::None),
        }
    }

    /// σ(D), what the shift adds to the denominator `d`.
    #[must_use]
    pub fn sigma(self, d: f64) -> f64 {
        match self {
            Shift::None => 0.0,
            Shift::Real(eps) => eps,
            Shift::Imaginary(eps) => eps * eps / d,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Shift;

    #[test]
    fn both_nonzero_or_a_negative_is_refused() {
        assert_eq!(Shift::new(0.0, 0.0).unwrap(), Shift::None);
        assert_eq!(Shift::new(0.3, 0.0).unwrap(), Shift::Real(0.3));
        assert_eq!(Shift::new(0.0, 0.3).unwrap(), Shift::Imaginary(0.3));
        let refused = |real, imaginary| Shift::new(real, imaginary).unwrap_err().to_string();
        assert!(refused(0.1, 0.2).contains("at most one is nonzero"));
        assert!(refused(-0.1, 0.0).contains("[caspt2] shift = -0.1"));
        assert!(refused(0.0, f64::NAN).contains("[caspt2] imaginary_shift = NaN"));
    }
}
