//! The Hermite Coulomb integrals `R^n_tuv` (Helgaker, "Molecular
//! Electronic-Structure Theory", 9.9.2), the table the metric's two-center
//! integral and V's three-center one both read: [`HermiteCoulomb`], and
//! the bound past which its seeds drop the Boys function's `exp(-x)`:
//! [`is_far`]; and the Hermite expansion of a product of two Cartesian
//! Gaussians on one axis, [`hermite_expansion`], which V's direct route and
//! the metric's textbook one contract it with.

use crate::boys::boys;
use crate::shells::{norm2, tail_bound};

/// Whether the Boys function's `exp(-x)` is nothing beside what is kept,
/// at `x = alpha r²` and highest order `order`: `x >= 40 + 4 order`, where
/// [`HermiteCoulomb::fill_far`] may stand in for
/// [`HermiteCoulomb::fill`]. The metric's `x` is a shell pair's smallest
/// `a b / (a + b)` over `|A - B|²`, so the bound holds for every pair of its
/// primitives; V's is `p |P - C|²`.
///
/// `F_n` falls with `n` as `(2n-1)!! / (2x)^n`, so the dropped term's
/// relative size is about `exp(-x) (2x)^(n-1) / (2n-1)!!`; at this bound
/// that is under 1e-17 for every order to 20 (4e-18 at 0, 6e-22 at 6,
/// 1e-25 at 12), and `erf(sqrt(x))` is 1 from 36.
pub(crate) fn is_far(x: f64, order: usize) -> bool {
    x >= tail_bound(order)
}

/// The two-center Hermite expansion of one axis, `E^(ij)_t` of
/// `x_A^i x_B^j exp(-a x_A² - b x_B²) = exp(-mu X²) sum_t E^(ij)_t Λ_t`,
/// `i <= la`, `j <= lb`, `t <= i + j`, into `e` at
/// `(i * (lb + 1) + j) * d + t`, `d = la + lb + 1`: `E^(00)_0 = 1`, and
/// `E^(i+1,j)_t = E^(ij)_(t-1) / (2p) + X_PA E^(ij)_t + (t+1) E^(ij)_(t+1)`
/// and its `j` twin with `X_PB`.
///
/// At `lb = 0` and `X_PA = 0`, `p` the one exponent, it is the one-center
/// expansion of `x^i exp(-p x²)`, `E^i_t` at `i * (la + 1) + t`.
pub(crate) fn hermite_expansion(la: usize, lb: usize, p: f64, pa: f64, pb: f64, e: &mut [f64]) {
    let d = la + lb + 1;
    let db = lb + 1;
    let half = 0.5 / p;
    let e = &mut e[..(la + 1) * db * d];
    e.fill(0.0);
    e[0] = 1.0;
    let step = |e: &mut [f64], from: usize, to: usize, top: usize, x: f64| {
        for t in 0..=top + 1 {
            let below = if t > 0 { e[from + t - 1] } else { 0.0 };
            let above = if t < top { e[from + t + 1] } else { 0.0 };
            e[to + t] = half.mul_add(below, x.mul_add(e[from + t], (t + 1) as f64 * above));
        }
    };
    for i in 0..la {
        step(e, i * db * d, (i + 1) * db * d, i, pa);
    }
    for i in 0..=la {
        for j in 0..lb {
            step(e, (i * db + j) * d, (i * db + j + 1) * d, i + j, pb);
        }
    }
}

/// The Hermite Coulomb integrals `R^n_tuv` of total order up to `l` at
/// exponent `alpha` over the separation `r`, built from
/// `R^n_000 = (-2 alpha)^n F_n(alpha r²)` by
/// `R^n_(t+1)uv = t R^(n+1)_(t-1)uv + x R^(n+1)_tuv` and its `y` and `z`
/// twins. The metric's `alpha` is `a b / (a + b)` over `A - B`; V's is
/// `p = a + b` over `P - C`.
///
/// The table's side is the last fill's `l + 1`, not the largest it can
/// hold, so a low-order pair stays in a few cache lines.
pub(crate) struct HermiteCoulomb {
    /// The side of the last fill, its `l + 1`.
    d: usize,
    /// `R^n_tuv` at `((n * d + t) * d + u) * d + v`.
    r: Vec<f64>,
    /// The Boys values of one separation.
    f: Vec<f64>,
}

impl HermiteCoulomb {
    /// A table that holds every order up to `l`.
    pub(crate) fn new(l: usize) -> HermiteCoulomb {
        let d = l + 1;
        HermiteCoulomb {
            d,
            r: vec![0.0; d * d * d * d],
            f: vec![0.0; d],
        }
    }

    /// Fill `R^n_tuv` for `n + t + u + v <= l`, `l` at most the table's.
    pub(crate) fn fill(&mut self, l: usize, alpha: f64, r: [f64; 3]) {
        let d = l + 1;
        self.d = d;
        let r2 = norm2(r);
        boys(alpha * r2, &mut self.f[..=l]);
        let mut power = 1.0;
        for n in 0..=l {
            self.r[n * d * d * d] = power * self.f[n];
            power *= -2.0 * alpha;
        }
        self.recur(l, r);
    }

    /// Fill the table with `scale` times the derivatives of `1 / |r|`:
    /// `T^n_000 = scale (-1)^n (2n-1)!! / |r|^(2n+1)` and the same
    /// recurrence, so `T^0_tuv` is `scale` times the `tuv` derivative of
    /// `1 / |r|` in `r`.
    ///
    /// It is what [`HermiteCoulomb::fill`] tends to once `exp(-alpha r²)`
    /// is nothing beside the Boys values, at `scale = sqrt(pi / alpha) / 2`:
    /// there `F_n(x) = (2n-1)!! / (2x)^n * sqrt(pi / x) / 2`. V takes that
    /// scale; the metric takes 1, the table every pair of exponents on a
    /// pair of centers shares, and puts the scale in each shell's strength.
    pub(crate) fn fill_far(&mut self, l: usize, scale: f64, r: [f64; 3]) {
        let d = l + 1;
        self.d = d;
        let r2 = norm2(r);
        let inverse = 1.0 / r2;
        let mut value = scale * inverse.sqrt();
        for n in 0..=l {
            self.r[n * d * d * d] = value;
            value *= -((2 * n + 1) as f64) * inverse;
        }
        self.recur(l, r);
    }

    /// The recurrence up from the seeds `R^n_000`, `n <= l`, at side
    /// `l + 1`.
    fn recur(&mut self, l: usize, r: [f64; 3]) {
        let d = l + 1;
        let at = |n: usize, t: usize, u: usize, v: usize| ((n * d + t) * d + u) * d + v;
        let stride = d * d * d;
        for order in 1..=l {
            for t in 0..=order {
                for u in 0..=order - t {
                    let v = order - t - u;
                    // Lower the first index that is not zero: `one` below
                    // it, and `two` below it when there is one.
                    let (x, count, one, two) = if t > 0 {
                        (r[0], t - 1, at(1, t - 1, u, v), at(1, t.max(2) - 2, u, v))
                    } else if u > 0 {
                        (r[1], u - 1, at(1, t, u - 1, v), at(1, t, u.max(2) - 2, v))
                    } else {
                        (r[2], v - 1, at(1, t, u, v - 1), at(1, t, u, v.max(2) - 2))
                    };
                    let here = at(0, t, u, v);
                    let factor = count as f64;
                    for n in 0..=l - order {
                        let offset = n * stride;
                        self.r[here + offset] =
                            factor.mul_add(self.r[two + offset], x * self.r[one + offset]);
                    }
                }
            }
        }
    }

    /// `R^0_tuv`.
    pub(crate) fn get(&self, t: usize, u: usize, v: usize) -> f64 {
        self.r[(t * self.d + u) * self.d + v]
    }

    /// Every `R^0_tuv` of the last fill as one cube of side `d = l + 1`,
    /// `R^0_tuv` at `(t * d + u) * d + v`; past order `l` it holds what
    /// earlier fills left, so a reader reads `t + u + v <= l` alone.
    pub(crate) fn cube(&self) -> &[f64] {
        &self.r[..self.d * self.d * self.d]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one-center expansion: `x² exp(-a x²) = Λ_0 / (2a) + Λ_2 / (4a²)`,
    /// and `x³` has no even term.
    #[test]
    fn hermite_expansion_of_low_powers() {
        let a = 1.7;
        let mut e = vec![0.0; 16];
        hermite_expansion(3, 0, a, 0.0, 0.0, &mut e);
        assert_eq!(e[0], 1.0);
        assert_eq!(e[4 + 1], 0.5 / a);
        assert!((e[2 * 4] - 0.5 / a).abs() <= 1e-16);
        assert!((e[2 * 4 + 2] - 0.25 / (a * a)).abs() <= 1e-16);
        assert_eq!(e[3 * 4], 0.0);
        assert_eq!(e[3 * 4 + 2], 0.0);
    }
}
