//! Becke 88 exchange, unpolarised, and spin-polarised ("Two spin densities",
//! below): a function of `ρ` and `σ = |∇ρ|²`, returning `e`,
//! `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` in closed form, zeros at `ρ <= 0`
//! ([`crate::xc`]). `σ` is a squared gradient, so never negative.
//!
//! The constants are libxc 7.0.0's (`gga_x_b88.c`, `GGA_X_B88`,
//! `β = 0.0042`, `γ = 6`), so its values are met to rounding
//! (`tests/xc_b3lyp.rs`).
//!
//! **The formula.** Becke's is a sum over spins, each channel's
//! `−C ρ_σ^{4/3} − β ρ_σ^{4/3} x² / (1 + γ β x asinh x)` in its own reduced
//! gradient `x = |∇ρ_σ| / ρ_σ^{4/3}`. Closed-shell, `ρ_σ = ρ/2` and
//! `|∇ρ_σ| = √σ/2`, so both channels have
//!
//! `x = 2^{1/3} √σ / ρ^{4/3}`,
//!
//! the first terms sum to Slater's `e_x(ρ)` ([`crate::xc::lda`]), and since
//! `2 (ρ/2)^{4/3} x = √σ`,
//!
//! `e = e_x(ρ) − β √σ x / D`,  `D = 1 + A`,  `A = γ β x asinh x`.
//!
//! **The partials.** With `R = γ β x² / √(1 + x²)`, `x dA/dx = A + R`, so
//!
//! `x d(x/D)/dx = (x/D) (1 − R) / D`.
//!
//! At fixed `σ`, `∂x/∂ρ = −(4/3) x / ρ`; at fixed `ρ`, `∂x/∂σ = x / (2σ)`,
//! and `√σ` adds `1/(2σ)` of its own, `(1 − R)/D + 1 = (2 + A − R)/D`:
//!
//! `vrho = e_x'(ρ) + (4/3) β (√σ/ρ) x (1 − R) / D²`,
//! `vsigma = −β (2^{1/3} / ρ^{4/3}) (2 + A − R) / (2 D²)`
//!
//! (`√σ x / σ = 2^{1/3} / ρ^{4/3}`). `A >= R`, so `vsigma < 0`.
//!
//! **The σ → 0 limit** is Slater's, and no term is a 0/0: every gradient
//! term of `e` and `vrho` is a product with `√σ`, exactly zero, so both are
//! Slater's to the bit, and `vsigma = −β 2^{1/3} / ρ^{4/3}`, its finite
//! limit. Once `ρ^{4/3}` leaves the normal range (`ρ ≲ 2e-231`) no f64
//! holds that limit and it is returned as 0, as PBE's is
//! ([`crate::xc::pbe`], "Far from the nuclei").
//!
//! **Far from the nuclei**, `x > 1`, the forms are taken in `y = 1/x`, which
//! underflows to 0 where `x` overflows. With `L = asinh x`,
//! `P = y + γ β L` (so `D = P/y`) and `q = 1/√(1 + y²)`,
//!
//! `e = e_x − β √σ / P`,
//! `vrho = e_x' + (4/3) β (√σ/ρ) (y − γ β q) / P²`,
//! `vsigma = −β (2y + γ β (L − q)) / (2 √σ P²)`,
//!
//! and `L = ln(1 + √(1 + y²)) + ln x` takes `ln x` as
//! `(ln 2)/3 + (ln σ)/2 − (4/3) ln ρ`, so it is finite at every `ρ > 0` and
//! `σ > 0`. Every value is then finite wherever its magnitude is an f64:
//! `e` and `vsigma` always, and `vrho`, which grows as `√σ/ρ` over a
//! squared logarithm, short of `√σ/ρ` itself overflowing.
//!
//! **The second partials.** With `f = x/D`, `ψ = (1 − R)/D`,
//! `S = (A + R)/D = 1 − ψ` and `T = R (1 + 1/(1 + x²))/D`, `x d/dx` takes `f`
//! to `f ψ`, `A` to `A + R` and `R` to `R (1 + 1/(1 + x²))`, so
//!
//! `(x d/dx)² f = f [ ψ (2ψ − 1) − T ]`,
//!
//! and from `e = e_x − β √σ f(x)`, `ρ∂x/∂ρ = −(4/3) x`, `σ∂x/∂σ = x/2`,
//!
//! `v2rho2 = e_x''(ρ) − β (√σ/ρ²) f [ (16/9)(ψ (2ψ − 1) − T) + (4/3) ψ ]`,
//! `v2rhosigma = (2/3) β (√σ/(ρσ)) f [ 2ψ² − T ]`,
//! `v2sigma2 = (β/4) (√σ/σ²) f [ S (1 + 2ψ) + T ]`.
//!
//! `v2sigma2`'s bracket is `1` minus that of `(x d/dx)² f`, written so that
//! no 1 is subtracted: it is positive, a sum of like signs. At `x <= 1` its
//! `x²` is taken out, `A + R = γβ x² (asinh x / x + 1/√(1 + x²))`, and with
//! `√σ x³ = 2 σ²/ρ⁴`
//!
//! `v2sigma2 = (γβ²/2) B / (ρ⁴ D²)`,
//! `B = (asinh x/x + 1/√(1 + x²)) (1 + 2ψ) + (1 + 1/(1 + x²))/√(1 + x²)`,
//!
//! `4γβ²/ρ⁴` at `σ = 0`,
//!
//! where libxc's own form cancels to nothing. Past `x = 1`, as above in `y`:
//! `f = 1/P`, `ψ = (y − γβ q)/P`, `S = γβ (L + q)/P` and
//! `T = γβ q (1 + y² q²)/P`.
//!
//! **The third partials.** With `c = 1/(1 + x²)` and `U = R (1 + 3c²)/D`,
//! `x d/dx` takes `ψ` to `−T − ψS` and `T` to `U − TS`, so
//!
//! `(x d/dx)³ f = f F₃`,  `F₃ = ψ (6ψ² − 6ψ + 1) − T (6ψ − 2) − U`,
//!
//! and with `F₂ = ψ (2ψ − 1) − T`
//!
//! `v3rho3 = e_x'''(ρ) + (8/27) β (√σ/ρ³) f [ 8 F₃ + 18 F₂ + 9ψ ]`,
//! `v3rho2sigma = −(2/9) β (√σ/(ρ²σ)) f [ 4 F₃ + 7 F₂ + 3ψ ]`,
//! `v3rhosigma2 = −(β/3) (√σ/(ρσ²)) f [ 6ψ²S + T (6ψ − 2) + U ]`,
//! `v3sigma3 = −(β/8) (√σ/σ³) f [ 3S + 6ψS² + T (6S − 1) − U ]`.
//!
//! The last two brackets are `ψ − F₃` and `F₃ − 3F₂ − ψ + 3` with no 1 left
//! to subtract, of orders `x²` and `x⁴`. At `x <= 1`, with `S`, `T` and `U` over
//! `γβx²/D`, `s = asinh x/x + √c`, `t = √c (1 + c)` and `u = √c (1 + 3c²)`, they
//! are `(γβx²/D) [ 6ψ²s + t (6ψ − 2) + u ]` and
//!
//! `(γβx⁴/D) [ (6γβ/D) s (ψs + t) + J ]`,  `J = (3s − t − u)/x²`.
//!
//! `J` is what is left of three terms that cancel at `x = 0`:
//! `J = 3K + c √c (4 + 3c)`, `K = (asinh x/x − √c)/x²`, positive, whose own
//! cancellation near 0 its series `Σ_n binom(−3/2, n) x^{2n}/(2n + 3)` replaces.
//! So at `σ = 0`, where `s = t = 2`, `u = 4` and `J = 8`, `v3rhosigma2 =
//! −16 γβ²/ρ⁵` and `v3sigma3 = −2^{5/3} γβ² (1 + 6γβ)/ρ^{20/3}`. Past `x = 1`,
//! in `y`, `U = γβ q (1 + 3y⁴q⁴)/P`.
//!
//! # Two spin densities
//!
//! Each channel's term is the closed-shell form at `(2ρ_σ, 4σ_σσ)`, halved
//! ([`crate::xc`], the spin scaling): there
//! `x = 2^{1/3} 2|∇ρ_σ| / (2ρ_σ)^{4/3} = |∇ρ_σ|/ρ_σ^{4/3}`, Becke's own. No
//! term is of both, so `vsigma_ab = 0`, and so are the second partials across
//! the channels; `v2sigma2_aa_aa` is `2γβ²/ρ_a⁴` at `σ_aa = 0`.

use std::f64::consts::LN_2;

use super::{Xc, Xc2, Xc3, XcSpin, XcSpin2, lda, or_zero, spin_scaled, spin_scaled_d2};

// gga_x_b88.c, b88_values.
const B88_BETA: f64 = 0.0042;
const B88_GAMMA: f64 = 6.0;

/// Becke 88 exchange, libxc's `GGA_X_B88`; zeros at `rho <= 0`.
pub fn exchange(rho: f64, sigma: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let lda = lda::slater(rho);
    let gb = B88_GAMMA * B88_BETA;
    let c13 = 2f64.cbrt();
    let root = sigma.sqrt();
    // ρ^{4/3}, which may underflow.
    let r43 = rho * rho.cbrt();
    if c13 * root <= r43 {
        // x <= 1; past ρ^{4/3}'s underflow only σ = 0 is here, and x = 0.
        let x = if sigma == 0.0 { 0.0 } else { c13 * root / r43 };
        let a = gb * x * x.asinh();
        let r = gb * x * x / (1.0 + x * x).sqrt();
        let d = 1.0 + a;
        // Past ρ^{4/3}'s underflow, σ = 0's ρ^{−4/3} is no f64 (module doc).
        let vsigma = if r43 < f64::MIN_POSITIVE {
            0.0
        } else {
            -B88_BETA * c13 / r43 * (2.0 + a - r) / (2.0 * d * d)
        };
        Xc {
            e: lda.e - B88_BETA * root * x / d,
            vrho: lda.vrho + 4.0 / 3.0 * B88_BETA * (root / rho) * x * (1.0 - r) / (d * d),
            vsigma,
        }
    } else {
        // x > 1: in y = 1/x < 1; σ > 0 here.
        let y = r43 / (c13 * root);
        let h = (1.0 + y * y).sqrt();
        let l = (1.0 + h).ln() + (LN_2 / 3.0 + 0.5 * sigma.ln() - 4.0 / 3.0 * rho.ln());
        let p = y + gb * l;
        let q = 1.0 / h;
        Xc {
            e: lda.e - B88_BETA * root / p,
            vrho: lda.vrho + 4.0 / 3.0 * B88_BETA * (root / rho) * (y - gb * q) / (p * p),
            vsigma: -B88_BETA * (2.0 * y + gb * (l - q)) / (2.0 * root * p * p),
        }
    }
}

/// [`exchange`] and its second partials; zeros at `rho <= 0`.
pub fn exchange_d2(rho: f64, sigma: f64) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    let gb = B88_GAMMA * B88_BETA;
    let c13 = 2f64.cbrt();
    let root = sigma.sqrt();
    let r43 = rho * rho.cbrt();
    // (ψ (2ψ − 1) − T) 16/9 + (4/3) ψ.
    let bracket = |psi: f64, t: f64| 16.0 / 9.0 * (psi * (2.0 * psi - 1.0) - t) + 4.0 / 3.0 * psi;
    // As in `exchange`: x <= 1, then y = 1/x < 1.
    let (v2rho2, v2rhosigma, v2sigma2) = if c13 * root <= r43 {
        let x = if sigma == 0.0 { 0.0 } else { c13 * root / r43 };
        let h = (1.0 + x * x).sqrt();
        // asinh x / x.
        let l = if x == 0.0 { 1.0 } else { x.asinh() / x };
        let d = 1.0 + gb * x * x * l;
        let psi = (1.0 - gb * x * x / h) / d;
        // T D / (γβ x²).
        let t = (1.0 + 1.0 / (h * h)) / h;
        (
            -B88_BETA * (root / rho * x / rho) / d * bracket(psi, gb * x * x * t / d),
            2.0 / 3.0 * B88_BETA * (2.0 * psi * psi - gb * x * x * t / d) / d * c13 / r43 / rho,
            0.5 * B88_BETA * gb * ((l + 1.0 / h) * (1.0 + 2.0 * psi) + t)
                / (d * d)
                / r43
                / r43
                / r43,
        )
    } else {
        let y = r43 / (c13 * root);
        let h = (1.0 + y * y).sqrt();
        let l = (1.0 + h).ln() + (LN_2 / 3.0 + 0.5 * sigma.ln() - 4.0 / 3.0 * rho.ln());
        let p = y + gb * l;
        let q = 1.0 / h;
        let psi = (y - gb * q) / p;
        let t = gb * q * (1.0 + y * y * q * q) / p;
        (
            -B88_BETA * bracket(psi, t) / p * (root / rho) / rho,
            2.0 / 3.0 * B88_BETA * (2.0 * psi * psi - t) / p / root / rho,
            0.25 * B88_BETA * (gb * (l + q) / p * (1.0 + 2.0 * psi) + t) / p / root / sigma,
        )
    };
    let (_, slater) = lda::slater_d2(rho);
    (
        exchange(rho, sigma),
        Xc2 {
            v2rho2: slater.v2rho2 + or_zero(v2rho2),
            v2rhosigma: or_zero(v2rhosigma),
            v2sigma2: or_zero(v2sigma2),
        },
    )
}

/// `(asinh x/x − 1/√(1 + x²))/x²` from `z = x²`, `l = asinh x/x` and
/// `rc = 1/√(1 + x²)`: by its series below `z = 0.1`, whose 16 terms leave
/// 1e-17 of it, and above by the difference, short of 30 ulps there.
fn third_moment(z: f64, l: f64, rc: f64) -> f64 {
    if z > 0.1 {
        return (l - rc) / z;
    }
    let (mut sum, mut term) = (0.0, 1.0);
    for n in 0..16 {
        let n = f64::from(n);
        sum += term / (2.0 * n + 3.0);
        term *= -z * (2.0 * n + 3.0) / (2.0 * n + 2.0);
    }
    sum
}

/// [`exchange_d2`] and the third partials; zeros at `rho <= 0`.
pub fn exchange_d3(rho: f64, sigma: f64) -> (Xc, Xc2, Xc3) {
    if rho <= 0.0 {
        return <(Xc, Xc2, Xc3)>::default();
    }
    let gb = B88_GAMMA * B88_BETA;
    let c13 = 2f64.cbrt();
    let root = sigma.sqrt();
    let r43 = rho * rho.cbrt();
    // The module doc's brackets of v3rho3 and v3rho2sigma, from ψ, T and U.
    let brackets = |psi: f64, t: f64, u: f64| {
        let f2 = psi * (2.0 * psi - 1.0) - t;
        let f3 = psi * (6.0 * psi * (psi - 1.0) + 1.0) - t * (6.0 * psi - 2.0) - u;
        (
            8.0 / 27.0 * (8.0 * f3 + 18.0 * f2 + 9.0 * psi),
            2.0 / 9.0 * (4.0 * f3 + 7.0 * f2 + 3.0 * psi),
        )
    };
    // As in `exchange`: x <= 1, then y = 1/x < 1.
    let (v3rho3, v3rho2sigma, v3rhosigma2, v3sigma3) = if c13 * root <= r43 {
        let x = if sigma == 0.0 { 0.0 } else { c13 * root / r43 };
        let z = x * x;
        let c = 1.0 / (1.0 + z);
        let rc = c.sqrt();
        let l = if x == 0.0 { 1.0 } else { x.asinh() / x };
        let d = 1.0 + gb * z * l;
        let psi = (1.0 - gb * z * rc) / d;
        // S, T and U over γβx²/D.
        let (s, t, u) = (l + rc, rc * (1.0 + c), rc * (1.0 + 3.0 * c * c));
        let gbz = gb * z / d;
        let (three, two) = brackets(psi, gbz * t, gbz * u);
        let j = 3.0 * third_moment(z, l, rc) + c * rc * (4.0 + 3.0 * c);
        // f √σ and its quotients by σ, by x = 2^{1/3} √σ/ρ^{4/3}.
        (
            B88_BETA * (root / rho * x / rho) / d * three / rho,
            -B88_BETA * c13 / d * two / r43 / rho / rho,
            -B88_BETA * 2.0 / 3.0 * gb * (6.0 * psi * psi * s + t * (6.0 * psi - 2.0) + u)
                / (d * d)
                / r43
                / r43
                / r43
                / rho,
            -B88_BETA * 2.0 * c13 * c13 / 8.0 * gb * (6.0 * gb / d * s * (psi * s + t) + j)
                / (d * d)
                / r43
                / r43
                / r43
                / r43
                / r43,
        )
    } else {
        let y = r43 / (c13 * root);
        let h = (1.0 + y * y).sqrt();
        let l = (1.0 + h).ln() + (LN_2 / 3.0 + 0.5 * sigma.ln() - 4.0 / 3.0 * rho.ln());
        let p = y + gb * l;
        let q = 1.0 / h;
        let c = y * y * q * q;
        let psi = (y - gb * q) / p;
        let s = gb * (l + q) / p;
        let t = gb * q * (1.0 + c) / p;
        let u = gb * q * (1.0 + 3.0 * c * c) / p;
        let (three, two) = brackets(psi, t, u);
        (
            B88_BETA * three / p * (root / rho) / rho / rho,
            -B88_BETA * two / p / root / rho / rho,
            -B88_BETA / 3.0 * (6.0 * psi * psi * s + t * (6.0 * psi - 2.0) + u)
                / p
                / root
                / sigma
                / rho,
            -B88_BETA / 8.0 * (3.0 * s + 6.0 * psi * s * s + t * (6.0 * s - 1.0) - u)
                / p
                / root
                / sigma
                / sigma,
        )
    };
    let (_, _, slater) = lda::slater_d3(rho);
    let (xc, xc2) = exchange_d2(rho, sigma);
    (
        xc,
        xc2,
        Xc3 {
            v3rho3: or_zero(slater.v3rho3 + or_zero(v3rho3)),
            v3rho2sigma: or_zero(v3rho2sigma),
            v3rhosigma2: or_zero(v3rhosigma2),
            v3sigma3: or_zero(v3sigma3),
        },
    )
}

/// [`exchange`], spin-polarised, at a point [`super::Functional::eval_spin`]
/// has emptied the channels of.
pub(crate) fn exchange_spin(rho: [f64; 2], sigma: [f64; 3]) -> XcSpin {
    spin_scaled(rho, sigma, exchange)
}

/// [`exchange_spin`] and its second partials.
pub(crate) fn exchange_spin_d2(rho: [f64; 2], sigma: [f64; 3]) -> (XcSpin, XcSpin2) {
    spin_scaled_d2(rho, sigma, exchange_d2)
}
