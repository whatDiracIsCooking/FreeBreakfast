//! The Boys function `F_n(x) = ∫₀¹ t^(2n) exp(-x t²) dt` on the host: the
//! C++ tree's `eval_boys` (`src/integrals/shared/eval_boys.h`) with its
//! coefficients, which every host Coulomb integral starts from. The host DF
//! metric (`fb-integrals-df-metric`) and the host nuclear attraction
//! (`fb-integrals-v-potential-en-host`) call it; it is plain Rust, with no
//! device, no kernel library and no thread of its own.
//!
//! The tables (`boys_series.rs`) are written by `gen_boys_series.py` beside this
//! crate's manifest from the kernels' generated headers,
//! `rust/integrals/kernels/shared/eval_boys_M.h`; re-run it after those are
//! regenerated. They reach order [`MAX_ORDER`], so two shells of `l = 10`.

#![forbid(unsafe_code)]

// The series is Horner by `f64::mul_add`, which is one instruction with the
// FMA target feature and a software call without it. The workspace's
// `.cargo/config.toml` turns the feature on for every member; this refuses a
// build that lost it (cargo run from outside `rust/`, or a RUSTFLAGS in the
// environment, which replaces the file's). rustdoc generates no code and
// reads RUSTDOCFLAGS instead, so a documentation build is exempt.
#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "fma"),
    not(doc),
    not(doctest)
))]
compile_error!(
    "fb-integrals-boys needs the FMA target feature: build from rust/, whose \
     .cargo/config.toml sets it, or add `-C target-feature=+fma` to RUSTFLAGS"
);

mod boys_series;

use std::f64::consts::PI;

use contracts::debug_requires;

/// The highest order [`boys`] reaches: two shells of `l = 10`.
pub const MAX_ORDER: usize = boys_series::MAX_ORDER;

/// From here on `erf(sqrt(x))` rounds to 1, and [`boys`] does not call it.
const ERF_IS_ONE_FROM: f64 = 36.0;

/// The Boys function `F_n(x) = ∫₀¹ t^(2n) exp(-x t²) dt` for every
/// `n < f.len()`, written into `f`: the C++ tree's `eval_boys`
/// (`src/integrals/shared/eval_boys.h`), with its coefficients.
///
/// With `M` the highest order asked for: from `x = M + 8` on,
/// `F_0 = sqrt(pi / x) erf(sqrt(x)) / 2` (the `erf` skipped from `x = 36`,
/// where it is 1) and the upward recurrence
/// `F_(n+1) = ((2n+1) F_n - exp(-x)) / (2x)`. Below,
/// `F_M = exp(-x) S_M(2x)`, `S_M` the Kummer series as a polynomial of
/// fixed degree by Horner (`boys_series.rs`), and the downward recurrence
/// `F_n = (2x F_(n+1) + exp(-x)) / (2n+1)`.
///
/// Horner is `mul_add`, the header's `fma`, so the series is the
/// header's operation for operation.
///
/// ```
/// let mut f = [0.0; 3];
/// fb_integrals_boys::boys(0.0, &mut f);
/// assert_eq!(f, [1.0, 1.0 / 3.0, 1.0 / 5.0]);
/// ```
#[debug_requires(!f.is_empty(), "an order is asked for")]
#[debug_requires(f.len() <= MAX_ORDER + 1, "no order is past MAX_ORDER")]
#[debug_requires(x >= 0.0 && x.is_finite(), "x is finite and not negative")]
pub fn boys(x: f64, f: &mut [f64]) {
    let top = f.len() - 1;
    let e = (-x).exp();
    if x >= (top + 8) as f64 {
        let h = 0.5 / x;
        // erfc(6) is 2e-17: from x = 36 on erf(sqrt(x)) is 1 in a double.
        let erf = if x >= ERF_IS_ONE_FROM {
            1.0
        } else {
            libm::erf(x.sqrt())
        };
        f[0] = 0.5 * (PI / x).sqrt() * erf;
        for n in 1..=top {
            f[n] = ((2 * n - 1) as f64 * f[n - 1] - e) * h;
        }
        return;
    }
    let argument = 2.0 * x;
    let series = boys_series::SERIES[top]
        .iter()
        .fold(0.0, |s: f64, &c| s.mul_add(argument, c));
    f[top] = e * series;
    for n in (0..top).rev() {
        f[n] = (argument * f[n + 1] + e) / (2 * n + 1) as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `F_n(x)` by composite Simpson over `t` in `[0, 1]`: an independent
    /// evaluation, good to about 1e-13 here.
    fn boys_by_quadrature(n: usize, x: f64) -> f64 {
        let steps = 20_000;
        let h = 1.0 / steps as f64;
        let g = |t: f64| t.powi(2 * n as i32) * (-x * t * t).exp();
        let mut sum = g(0.0) + g(1.0);
        for i in 1..steps {
            sum += g(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        sum * h / 3.0
    }

    /// Both branches against quadrature, for every highest order the
    /// tables cover: at zero, inside the series, on either side of that
    /// order's switch at `M + 8`, and far out.
    #[test]
    fn boys_matches_quadrature() {
        for top in 0..=MAX_ORDER {
            let switch = (top + 8) as f64;
            let mut f = vec![0.0; top + 1];
            for x in [
                0.0,
                1e-9,
                0.3,
                2.0,
                0.5 * switch,
                switch - 1e-9,
                switch,
                60.0,
                400.0,
            ] {
                boys(x, &mut f);
                for (n, &got) in f.iter().enumerate() {
                    let want = boys_by_quadrature(n, x);
                    assert!(
                        (got - want).abs() <= 1e-11 * want,
                        "top {top}: F_{n}({x}) = {got:e}, quadrature {want:e}"
                    );
                }
            }
        }
    }

    /// `F_n(0) = 1 / (2n + 1)`.
    #[test]
    fn boys_at_zero_is_exact() {
        let mut f = [0.0; 13];
        boys(0.0, &mut f);
        for (n, &got) in f.iter().enumerate() {
            assert!((got - 1.0 / (2 * n + 1) as f64).abs() <= 1e-16);
        }
    }
}
