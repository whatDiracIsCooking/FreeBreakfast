//! The central-difference stencils, their weights exact rationals over one
//! denominator, and the host accumulate over them.
//!
//! A stencil of derivative order `d` gives
//! `f⁽ᵈ⁾(0) ≈ Σ_k w_k f(k h) / (W hᵈ)` over its offsets `k`, `w_k` its
//! integer numerators and `W` its denominator. Each is exact on a
//! polynomial through the degree its doc names, and no further: its
//! moments `Σ_k w_k kʲ` are `d! W` at `j = d` and 0 at every other `j` up
//! to that degree. A zero weight is left out, so a first or third
//! derivative never evaluates `f(0)`.

#![forbid(unsafe_code)]

/// A central stencil: its offsets with their numerators, ascending, over
/// one denominator, for one derivative order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stencil {
    derivative: i32,
    denominator: i32,
    points: &'static [(i32, i32)],
}

/// The first derivative at five points, exact through degree 4.
pub const FIRST_5: Stencil = Stencil {
    derivative: 1,
    denominator: 12,
    points: &[(-2, 1), (-1, -8), (1, 8), (2, -1)],
};

/// The first derivative at seven points, exact through degree 6.
pub const FIRST_7: Stencil = Stencil {
    derivative: 1,
    denominator: 60,
    points: &[(-3, -1), (-2, 9), (-1, -45), (1, 45), (2, -9), (3, 1)],
};

/// The first derivative at nine points, exact through degree 8.
pub const FIRST_9: Stencil = Stencil {
    derivative: 1,
    denominator: 840,
    points: &[
        (-4, 3),
        (-3, -32),
        (-2, 168),
        (-1, -672),
        (1, 672),
        (2, -168),
        (3, 32),
        (4, -3),
    ],
};

/// The first derivative at eleven points, exact through degree 10.
pub const FIRST_11: Stencil = Stencil {
    derivative: 1,
    denominator: 2520,
    points: &[
        (-5, -2),
        (-4, 25),
        (-3, -150),
        (-2, 600),
        (-1, -2100),
        (1, 2100),
        (2, -600),
        (3, 150),
        (4, -25),
        (5, 2),
    ],
};

/// The second derivative at five points, exact through degree 5.
pub const SECOND_5: Stencil = Stencil {
    derivative: 2,
    denominator: 12,
    points: &[(-2, -1), (-1, 16), (0, -30), (1, 16), (2, -1)],
};

/// The second derivative at seven points, exact through degree 7.
pub const SECOND_7: Stencil = Stencil {
    derivative: 2,
    denominator: 180,
    points: &[
        (-3, 2),
        (-2, -27),
        (-1, 270),
        (0, -490),
        (1, 270),
        (2, -27),
        (3, 2),
    ],
};

/// The third derivative at nine points, exact through degree 8.
pub const THIRD_9: Stencil = Stencil {
    derivative: 3,
    denominator: 240,
    points: &[
        (-4, -7),
        (-3, 72),
        (-2, -338),
        (-1, 488),
        (1, -488),
        (2, 338),
        (3, -72),
        (4, 7),
    ],
};

impl Stencil {
    /// The derivative's order `d`.
    #[must_use]
    pub const fn derivative(&self) -> i32 {
        self.derivative
    }

    /// The denominator `W` every numerator is over.
    #[must_use]
    pub const fn denominator(&self) -> i32 {
        self.denominator
    }

    /// The `(k, w_k)` pairs, `k` ascending, each `w_k` non-zero.
    #[must_use]
    pub const fn points(&self) -> &'static [(i32, i32)] {
        self.points
    }

    /// The derivative of each element of `at`'s value at step `h`:
    /// `Σ_k w_k at(k)` in ascending `k`, each term `w_k` times the element,
    /// then over `W hᵈ`. `at(k)` is the function at `k h`, called once for
    /// each offset in that order.
    ///
    /// ```
    /// use fb_core::stencil::FIRST_5;
    ///
    /// let h = 0.25;
    /// let d = FIRST_5.accumulate(h, |k| {
    ///     let x = f64::from(k) * h;
    ///     [x.powi(3) + 2.0 * x, x * x]
    /// });
    /// assert_eq!(d, [2.0, 0.0]);
    /// ```
    ///
    /// # Panics
    ///
    /// If one evaluation's length is not the first's.
    #[must_use]
    pub fn accumulate<V: AsRef<[f64]>>(&self, h: f64, mut at: impl FnMut(i32) -> V) -> Vec<f64> {
        let mut sum: Vec<f64> = Vec::new();
        for (i, &(k, w)) in self.points.iter().enumerate() {
            let value = at(k);
            let value = value.as_ref();
            if i == 0 {
                sum = vec![0.0; value.len()];
            }
            assert_eq!(
                value.len(),
                sum.len(),
                "the evaluation at offset {k} is not the first's length"
            );
            let w = f64::from(w);
            for (s, v) in sum.iter_mut().zip(value) {
                *s += w * v;
            }
        }
        let scale = f64::from(self.denominator) * h.powi(self.derivative);
        sum.iter_mut().for_each(|s| *s /= scale);
        sum
    }
}

#[cfg(test)]
mod tests;
