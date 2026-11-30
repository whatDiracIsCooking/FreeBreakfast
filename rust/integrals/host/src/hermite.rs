//! The Hermite Coulomb integrals `R^n_tuv` (Helgaker, "Molecular
//! Electronic-Structure Theory", 9.9.2), the table the metric's two-center
//! integral and V's three-center one both read: [`HermiteCoulomb`], and
//! the bound past which its seeds drop the Boys function's `exp(-x)`:
//! [`is_far`].

use crate::boys::boys;
use crate::shells::norm2;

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
    x >= 40.0 + 4.0 * order as f64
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
}
