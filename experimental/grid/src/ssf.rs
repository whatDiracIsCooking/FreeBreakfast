//! The pair factor of Stratmann, Scuseria and Frisch's partition (Chem.
//! Phys. Lett. 257, 213 (1996)), as PySCF's `gen_grid.get_partition`
//! computes it with `becke_scheme=gen_grid.stratmann`, and its first, second
//! and third derivatives: the counterparts of [`crate::becke::cell`],
//! [`crate::becke_d1::cell_d1`], [`crate::becke_d2::cell_d2`] and
//! [`crate::becke_d3::cell_d3`], on the same Treutler-adjusted coordinate
//! `ν = ν_AB` ([`crate::becke::nu`]).
//!
//! **The function.** With `x = ν / a` and `a = 0.64` ([`A`](crate::ssf::A)),
//!
//! `g(x) = (35 x − 35 x³ + 21 x⁵ − 5 x⁷) / 16` for `|x| < 1`, and
//! `g = ±1` for `±x >= 1`,
//!
//! and the pair factor is `s(ν) = ½ (1 − g(ν / a))` ([`cell`](crate::ssf::cell)), atom A's
//! share of a point against atom B, as PySCF's `.5 * (1 - g)`. `g` is odd,
//! so `s(−ν) = 1 − s(ν)`; the polynomial is evaluated in PySCF's Horner
//! order in `x²`, which keeps `g(−x) = −g(x)` bitwise.
//!
//! **Its derivatives** inside `|x| < 1`. Since
//! `1 − 3x² + 3x⁴ − x⁶ = (1 − x²)³`,
//!
//! - `g'(x) = (35/16)(1 − x²)³`;
//! - `g''(x) = −(105/8) x (1 − x²)²`;
//! - `g'''(x) = −(105/8)(1 − x²)(1 − 5x²)`;
//!
//! and each `ν`-derivative brings a `1/a`, so
//!
//! - `s'(ν) = −(35 / 32a)(1 − x²)³` ([`cell_d1`](crate::ssf::cell_d1));
//! - `s''(ν) = (105 / 16a²) x (1 − x²)²` ([`cell_d2`](crate::ssf::cell_d2));
//! - `s'''(ν) = (105 / 16a³)(1 − x²)(1 − 5x²)` ([`cell_d3`](crate::ssf::cell_d3)).
//!
//! **The smoothness the cubic rests on.** `s'`, `s''` and `s'''` carry the
//! factor `(1 − x²)` to the powers 3, 2 and 1, so all three vanish at
//! `|ν| = a`, where `s` meets the constants 0 and 1 outside: `s` is C³
//! there. The fourth derivative jumps, `g⁗(±1) = −105`, so a fourth-order
//! response would see the seam.
//!
//! **Outside** `|ν| < a` the functions return exactly `0.0` or `1.0` (for
//! `s`, `0.0` at `ν >= a` and `1.0` at `ν <= −a`) and every derivative
//! exactly `0.0`, not a polynomial that rounds to them: a pair at
//! `|ν| >= a` contributes a factor of one or zero and no derivative, which
//! is what a neighbour list may drop it on. The two sides compare against
//! `a` itself, `ν = ±a` falling outside.

/// Stratmann's `a = 0.64`, the half-width in `ν` of the switching region
/// (PySCF's `gen_grid.stratmann`).
pub const A: f64 = 0.64;

/// τ, the default screen of [`Scheme::Ssf`](crate::becke::Scheme::Ssf)'s
/// tiny cell products ([`crate::becke`]'s "The screen"): the smallest of
/// 1e-10, 1e-12 and 1e-14 at which the neighbour lists of `grid_timings`'
/// lattice saturate, `n_max` at 36 atoms at most `n_max` at 24 plus 2
/// (`README.md`'s table, `tests/neighbours.rs`).
pub const SCREEN: f64 = 1e-12;

/// The pair factor `s(ν) = ½ (1 − g(ν / a))`: atom A's share of a point
/// against atom B at the adjusted coordinate `ν = ν_AB` (module doc);
/// `1.0` at `ν <= −a` and `0.0` at `ν >= a`.
pub fn cell(nu: f64) -> f64 {
    if nu <= -A {
        return 1.0;
    }
    if nu >= A {
        return 0.0;
    }
    let x = nu / A;
    let x2 = x * x;
    let g = (1.0 / 16.0) * (x * (35.0 + x2 * (-35.0 + x2 * (21.0 - 5.0 * x2))));
    0.5 * (1.0 - g)
}

/// `ds/dν = −(35 / 32a)(1 − x²)³`, `x = ν / a`, the derivative of [`cell`];
/// `0.0` at `|ν| >= a`.
pub fn cell_d1(nu: f64) -> f64 {
    if nu.abs() >= A {
        return 0.0;
    }
    let x = nu / A;
    let w = 1.0 - x * x;
    -35.0 / (32.0 * A) * (w * w * w)
}

/// `d²s/dν² = (105 / 16a²) x (1 − x²)²`, `x = ν / a`, the second derivative
/// of [`cell`]; `0.0` at `|ν| >= a`.
pub fn cell_d2(nu: f64) -> f64 {
    if nu.abs() >= A {
        return 0.0;
    }
    let x = nu / A;
    let w = 1.0 - x * x;
    105.0 / (16.0 * A * A) * (x * w * w)
}

/// `d³s/dν³ = (105 / 16a³)(1 − x²)(1 − 5x²)`, `x = ν / a`, the third
/// derivative of [`cell`]; `0.0` at `|ν| >= a`.
pub fn cell_d3(nu: f64) -> f64 {
    if nu.abs() >= A {
        return 0.0;
    }
    let x = nu / A;
    let x2 = x * x;
    105.0 / (16.0 * A * A * A) * ((1.0 - x2) * (1.0 - 5.0 * x2))
}
