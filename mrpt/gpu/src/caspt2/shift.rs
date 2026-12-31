//! The denominators' shifts, [`Shift`], and what each puts into a state's
//! reverse (`docs/caspt2_gradient.md`, "The amplitudes' multiplier", "The
//! adjoint's operands"): the multipliers' right-hand side
//! ([`Solution::multiplier_seed`]) and λ·Σ y's own bilinear terms
//! ([`Solution::shift_pairs`]).

use contracts::debug_requires;
use fb_core::eq;
use fb_core::error_handling::{Error, Result};

use super::Solution;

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
    pub fn new(real: f64, imaginary: f64) -> Result<Self> {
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
            (true, false) => Ok(Self::Real(real)),
            (false, true) => Ok(Self::Imaginary(imaginary)),
            (false, false) => Ok(Self::None),
        }
    }

    /// σ(D), what the shift adds to the denominator `d`.
    #[must_use]
    pub fn sigma(self, d: f64) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Real(eps) => eps,
            Self::Imaginary(eps) => eps * eps / d,
        }
    }
}

/// The shift's part of a state's reverse: the bilinear forms whose sum,
/// `Σ L·Ĥ T + Σ P·Ŝ R` at the bases held fixed, has λ·Σ y's derivative.
///
/// With `Ĥ = Uᵀ (A + Δ_t S) U` and `Ŝ = Uᵀ S U`, D's diagonal and 1 at the
/// point, the shift's operator is a function of both matrices whole, and
///
/// ```text
/// real        Σ = ε Ŝ             (P, R) = (ε λ, y)
/// imaginary   Σ = ε² Ŝ Ĥ⁻¹ Ŝ      (L, T) = (−ε² λ / D, y / D)
///                                 (P, R) = (ε² λ, y / D), (ε² λ / D, y)
/// ```
///
/// So a bar has the elements between two kept modes, `−ε² λ_k y_l / (D_k
/// D_l)`, which a weight on D alone would lose. Their values do not sum to
/// λ·Σ y; their derivatives do to its. No coupling reads them. Each set is
/// over [`Solution::amplitudes`]' coordinates, every class's.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShiftPairs {
    /// The pairs (L, T) on Ĥ.
    pub fock: Vec<[Vec<f64>; 2]>,
    /// The pairs (P, R) on Ŝ.
    pub metric: Vec<[Vec<f64>; 2]>,
}

impl Solution {
    /// The right-hand side `s = 2 w Σ y − s̄` of the state's multipliers
    /// ([`multipliers`](super::multipliers)), for a functional
    /// `w E2(y) + s̄·y` of its amplitudes y: `weight` w, `outside` s̄, zero
    /// with `None`.
    ///
    /// It is `−∂/∂y` of that functional at the solution, where
    /// `∂E2/∂y = −2 Σ y`: unshifted with no `outside`, zeros.
    #[debug_requires(
        outside.is_none_or(|s| s.len() == self.amplitudes.len()),
        "the outside gradient is over the amplitudes"
    )]
    #[must_use]
    pub fn multiplier_seed(&self, weight: f64, outside: Option<&[f64]>) -> Vec<f64> {
        (self.amplitudes.iter().zip(&self.denominators).enumerate())
            .map(|(k, (y, d))| {
                2.0 * weight * self.shift.sigma(*d) * y - outside.map_or(0.0, |s| s[k])
            })
            .collect()
    }

    /// The shift's own terms of the state's reverse at the multipliers
    /// `lambda` (the type's), none unshifted.
    #[debug_requires(eq!(lambda.len(), self.amplitudes.len()), "λ is over the amplitudes")]
    #[must_use]
    pub fn shift_pairs(&self, lambda: &[f64]) -> ShiftPairs {
        let (y, d) = (&self.amplitudes, &self.denominators);
        let times = |f: f64, x: &[f64]| -> Vec<f64> { x.iter().map(|x| f * x).collect() };
        let over =
            |f: f64, x: &[f64]| -> Vec<f64> { x.iter().zip(d).map(|(x, d)| f * x / d).collect() };
        match self.shift {
            Shift::None => ShiftPairs::default(),
            Shift::Real(eps) => ShiftPairs {
                fock: Vec::new(),
                metric: Vec::from([[times(eps, lambda), y.clone()]]),
            },
            Shift::Imaginary(eps) => {
                let e2 = eps * eps;
                ShiftPairs {
                    fock: Vec::from([[over(-e2, lambda), over(1.0, y)]]),
                    metric: Vec::from([
                        [times(e2, lambda), over(1.0, y)],
                        [over(e2, lambda), y.clone()],
                    ]),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use fb_core::stencil::FIRST_5;
    use fb_core::testing::Seeded;

    use super::{Shift, Solution};

    /// Two tuples of three kept modes, a denominator negative.
    const DENOMINATORS: [f64; 6] = [0.9, 1.6, 2.7, -0.8, 1.2, 3.1];
    /// The kept modes a tuple.
    const M: usize = 3;

    /// A solution at `shift` over [`DENOMINATORS`], of the amplitudes `y`
    /// alone.
    fn solution(shift: Shift, y: Vec<f64>) -> Solution {
        Solution {
            shift,
            classes: Vec::new(),
            amplitudes: y,
            denominators: DENOMINATORS.to_vec(),
            rhs: Vec::new(),
            metrics: Vec::new(),
            e_shift: 0.0,
            e2: 0.0,
            norm: 0.0,
            iterations: 0,
            residual: 0.0,
            least_denominator: 0.8,
        }
    }

    /// `a x`, `a` row-major `M × M`.
    fn times(a: &[f64], x: &[f64]) -> Vec<f64> {
        a.chunks(M)
            .map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum())
            .collect()
    }

    /// `x · a y`.
    fn form(x: &[f64], a: &[f64], y: &[f64]) -> f64 {
        x.iter().zip(times(a, y)).map(|(x, z)| x * z).sum()
    }

    /// `a⁻¹ b` by elimination without pivoting, `a` near its diagonal.
    fn solve(a: &[f64], b: &[f64]) -> Vec<f64> {
        let (mut a, mut x) = (a.to_vec(), b.to_vec());
        for k in 0..M {
            for i in (0..M).filter(|&i| i != k) {
                let f = a[i * M + k] / a[k * M + k];
                for j in 0..M {
                    a[i * M + j] -= f * a[k * M + j];
                }
                x[i] -= f * x[k];
            }
        }
        (0..M).map(|k| x[k] / a[k * M + k]).collect()
    }

    /// The sum of [`Solution::shift_pairs`]' forms along a seeded
    /// direction of Ĥ and Ŝ, their elements between two modes among it, is
    /// the five-point difference of λ·Σ(Ĥ, Ŝ) y, `ε Ŝ` and `ε² Ŝ Ĥ⁻¹ Ŝ`,
    /// within 1e-8 of it: the stencil's error at the step h is `4 h⁴ ρ⁵`
    /// relative, ρ the direction over the least |D|, about 3, so 1e-9.
    #[test]
    fn the_shift_pairs_are_the_derivative_in_both_matrices() {
        let mut seeded = Seeded::splitmix64(7249);
        let (y, lambda) = (seeded.uniform(2 * M), seeded.uniform(2 * M));
        let (dh, ds) = (seeded.symmetric(M), seeded.symmetric(M));
        let moved = |at: [f64; M], by: &[f64], t: f64| -> Vec<f64> {
            (0..M * M)
                .map(|k| t * by[k] + if k % (M + 1) == 0 { at[k / M] } else { 0.0 })
                .collect()
        };
        for shift in [Shift::None, Shift::Real(0.3), Shift::Imaginary(0.3)] {
            let pairs = solution(shift, y.clone()).shift_pairs(&lambda);
            let sum = |pairs: &[[Vec<f64>; 2]], by: &[f64]| -> f64 {
                (pairs.iter())
                    .flat_map(|[l, r]| l.chunks(M).zip(r.chunks(M)))
                    .map(|(l, r)| form(l, by, r))
                    .sum()
            };
            let got = sum(&pairs.fock, &dh) + sum(&pairs.metric, &ds);
            let h = 1e-3;
            let value = |k: i32| -> [f64; 1] {
                let t = f64::from(k) * h;
                let s = moved([1.0; M], &ds, t);
                let of = |tuple: usize| {
                    let at = tuple * M;
                    let d = [0, 1, 2].map(|k| DENOMINATORS[at + k]);
                    let (l, y) = (&lambda[at..at + M], &y[at..at + M]);
                    match shift {
                        Shift::None => 0.0,
                        Shift::Real(eps) => eps * form(l, &s, y),
                        Shift::Imaginary(eps) => {
                            let inner = solve(&moved(d, &dh, t), &times(&s, y));
                            eps * eps * form(l, &s, &inner)
                        }
                    }
                };
                [of(0) + of(1)]
            };
            let want = FIRST_5.accumulate(h, value)[0];
            let miss = (got - want).abs();
            assert!(
                miss <= 1e-8 * want.abs(),
                "{shift:?}: the forms give {got}, the difference {want}, off by {miss:e}"
            );
        }
    }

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
