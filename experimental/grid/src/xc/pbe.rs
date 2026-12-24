//! PBE exchange and correlation, unpolarised: each a function of `ρ` and
//! `σ = |∇ρ|²`, returning `e`, `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` in
//! closed form, zeros at `ρ <= 0` ([`crate::xc`]). `σ` is a squared
//! gradient, so never negative.
//!
//! The constants are libxc 7.0.0's, cited by its source file, so its
//! values are met to rounding (`tests/xc_pbe.rs`).
//!
//! **Exchange** (`gga_x_pbe.c`, `GGA_X_PBE`, `κ = 0.8040`,
//! `μ = 0.2195149727645171`). Over Slater's `e_x(ρ)` ([`crate::xc::lda`]),
//! with the squared reduced gradient
//!
//! `x = s² = c_x σ / ρ^{8/3}`,  `c_x = 1 / (4 (3π²)^{2/3})`,
//!
//! `e = e_x(ρ) F(x)`,  `F(x) = 1 + κ μ x / (κ + μ x)`
//! (`= 1 + κ − κ / (1 + μ x / κ)`, written so that `F(0) = 1` exactly),
//! `F'(x) = μ κ² / (κ + μ x)²`, and since `∂x/∂ρ = −(8/3) x / ρ` and
//! `∂x/∂σ = c_x / ρ^{8/3}`,
//!
//! `vrho = e_x'(ρ) F − (8/3) e_x F'(x) x / ρ`,
//! `vsigma = e_x F'(x) c_x / ρ^{8/3}`.
//!
//! **Correlation** (`gga_c_pbe.c`, `GGA_C_PBE`,
//! `β = 0.06672455060314922`, `γ = (1 − ln 2)/π²`, φ = 1). Over the
//! modified PW92's `ε(ρ)` (libxc's `LDA_C_PW_MOD`, [`crate::xc::lda::pw92_mod`],
//! whose `A = 0.0310907` is the one `gga_c_pbe.c` takes), with the squared reduced gradient
//! `y = t² = σ / (4 k_s² ρ²)`, `k_s² = 4 k_F / π`, `k_F = (3π² ρ)^{1/3}`,
//!
//! `y = c_c σ / ρ^{7/3}`,  `c_c = π / (16 (3π²)^{1/3})`,
//!
//! `e = ρ (ε + H)`,  `H = γ ln(1 + g)`,  `g = (β/γ) y N / D`,
//! `N = 1 + A y`,  `D = 1 + A y + A² y²`,  `A = (β/γ) / (exp(−ε/γ) − 1)`.
//!
//! The partials of `y N / D` reduce to
//! `∂(yN/D)/∂y = (1 + 2Ay) / D²` and `∂(yN/D)/∂A = −A y³ (2 + A y) / D²`,
//! and `dA/dε = A² exp(−ε/γ) / β`, so with `H_y = β (1 + 2Ay) / ((1 + g) D²)`
//! and `H_A = −β A y³ (2 + A y) / ((1 + g) D²)`,
//!
//! `vrho = ε + ρ ε'(ρ) + H − (7/3) y H_y + ρ H_A (dA/dε) ε'(ρ)`,
//! `vsigma = ρ H_y c_c / ρ^{7/3}`.
//!
//! **The σ → 0 limit** is the LDA's, and no term is a 0/0: `x` and `y`
//! enter only polynomially and in `ln(1 + g)`, never divided by, so at
//! `σ = 0` `F = 1`, `H = 0` and every gradient term of `vrho` is a product
//! with `x` or `y`, exactly zero; `e` and `vrho` are Slater's and the
//! modified PW92's to the bit, and `vsigma` its finite limit.
//!
//! **Far from the nuclei** every value is finite at every `ρ > 0` and
//! `σ >= 0` (`tests/xc_pbe.rs`), with no density threshold: the forms
//! above are evaluated in variables that stay in `[0, 1]`, so no power of
//! `ρ` or `σ` overflows and none is divided by once it underflows.
//!
//! - Exchange takes `w = κ / (μ x)` once `μ x > κ`:
//!   `F = 1 + κ − κ w / (1 + w)`, `F' x = κ w / (1 + w)²`, and
//!   `vsigma = e_x F' x / σ`.
//! - Correlation takes `q = (β/γ) / A = expm1(−ε/γ)`, which is 0, not
//!   `A = ∞`, where `ε` rounds to 0 (ρ ≲ 1e-28), and `t = A y`;
//!   `H = γ ln_1p(g)`, `g = q t (1 + t) / D`, `D = 1 + t + t²`, and
//!   `H_A dA/dε = −t³ (2 + t) (1 + q) / ((1 + g) D²)`. Once `t > 1` it takes
//!   `u = 1/t`, `D_u = 1 + u + u²`: `g = q (1 + u) / D_u`,
//!   `y H_y = γ q u² (2 + u) / ((1 + g) D_u²)`,
//!   `H_A dA/dε = −(1 + 2u)(1 + q) / ((1 + g) D_u²)` and
//!   `vsigma = ρ y H_y / σ`. As `ρ → 0` at fixed `σ > 0` (and as `σ → ∞`)
//!   `x, t → ∞`, so `w, u → 0`, and these are the limits there.
//! - At `σ = 0` each part's `vsigma` is its finite limit, a constant times
//!   `ρ^{−4/3}`, which no f64 holds once `ρ^{4/3}` leaves the normal range
//!   (`ρ ≲ 2e-231`). There it is returned as 0: such a `σ` is a
//!   `|∇ρ|²` that underflowed (any gradient of so small a density does), and
//!   a decaying density's true `x` and `t` there are large, where `vsigma`
//!   is about 0.

use std::f64::consts::{LN_2, PI};

use fb_core::error_handling::{Error, Result};

use super::{Xc, Xc2, lda};

// gga_x_pbe.c, PBE's own parameters.
const PBE_KAPPA: f64 = 0.8040;
const PBE_MU: f64 = 0.2195149727645171;

// gga_c_pbe.c, PBE's own parameters (BB = 1).
const PBE_BETA: f64 = 0.06672455060314922;
const PBE_GAMMA: f64 = (1.0 - LN_2) / (PI * PI);

/// PBE exchange, libxc's `GGA_X_PBE`; zeros at `rho <= 0`.
pub fn exchange(rho: f64, sigma: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let lda = lda::slater(rho);
    let c_x = 1.0 / (4.0 * (3.0 * PI * PI).powf(2.0 / 3.0));
    let r13 = rho.cbrt();
    // ρ^{4/3}, and ρ^{8/3} as its square; either may underflow.
    let r43 = rho * r13;
    let r83 = r43 * r43;
    // μ x <= κ, written so that no product with σ underflows.
    let x_max = PBE_KAPPA / (PBE_MU * c_x);
    if sigma <= x_max * r83 {
        // `x = c_x σ / ρ^{8/3}` is at most κ/μ; past
        // ρ^{8/3}'s underflow only σ = 0 is here, and x = 0.
        let x = if sigma == 0.0 { 0.0 } else { c_x * sigma / r83 };
        let den = PBE_KAPPA + PBE_MU * x;
        let f = 1.0 + PBE_KAPPA * PBE_MU * x / den;
        let df = PBE_MU * PBE_KAPPA * PBE_KAPPA / (den * den);
        // vsigma = e_x F' c_x / ρ^{8/3} = (e_x / ρ^{4/3}) F' c_x / ρ^{4/3}:
        // past ρ^{4/3}'s underflow, σ = 0's ρ^{−4/3} is no f64 (module doc).
        let vsigma = if r43 < f64::MIN_POSITIVE {
            0.0
        } else {
            lda.e / r43 * df * c_x / r43
        };
        Xc {
            e: lda.e * f,
            vrho: lda.vrho * f - 8.0 / 3.0 * lda.e * df * x / rho,
            vsigma,
        }
    } else {
        // μ x > κ: in `w = κ / (μ x) < 1`, which underflows to 0 where x
        // overflows. F = 1 + κ − κ w / (1 + w), F' x = κ w / (1 + w)².
        // ρ^{8/3}/σ as (ρ^{4/3}/σ) ρ^{4/3}, which is finite here and
        // underflows only where w does.
        let w = r43 / sigma * r43 * x_max;
        let f = 1.0 + PBE_KAPPA - PBE_KAPPA * w / (1.0 + w);
        let dfx = PBE_KAPPA * w / ((1.0 + w) * (1.0 + w));
        Xc {
            e: lda.e * f,
            vrho: lda.vrho * f - 8.0 / 3.0 * lda.e * dfx / rho,
            // ∂x/∂σ = x / σ.
            vsigma: lda.e / sigma * dfx,
        }
    }
}

/// PBE correlation, libxc's `GGA_C_PBE`, over PW92; zeros at `rho <= 0`.
pub fn correlation(rho: f64, sigma: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let (eps, deps) = lda::pw92_eps(rho, lda::PW_MOD_A);
    let c_c = PI / (16.0 * (3.0 * PI * PI).cbrt());
    let r13 = rho.cbrt();
    // ρ^{4/3} and ρ^{7/3}; either may underflow.
    let r43 = rho * r13;
    let r73 = rho * r43;
    let bg = PBE_BETA / PBE_GAMMA;
    // q = (β/γ) / A = exp(−ε/γ) − 1 >= 0, 0 where ε rounds to 0.
    let q = (-eps / PBE_GAMMA).exp_m1();
    // (H, y H_y, H_A dA/dε, vsigma = ρ H_y ∂y/∂σ).
    // t <= 1, written so that no product with σ underflows.
    let (h, yhy, hada, vsigma) = if sigma <= q * r73 / (bg * c_c) {
        // t = A y <= 1; past ρ^{7/3}'s underflow (or at q = 0) only σ = 0
        // is here, and y = t = 0.
        let (y, t) = if sigma == 0.0 {
            (0.0, 0.0)
        } else {
            let y = c_c * sigma / r73;
            (y, bg / q * y)
        };
        let d = 1.0 + t + t * t;
        let g = bg * y * (1.0 + t) / d;
        let pre = PBE_BETA / ((1.0 + g) * d * d);
        let h_y = pre * (1.0 + 2.0 * t);
        // ρ H_y c_c / ρ^{7/3} = H_y c_c / ρ^{4/3}: past ρ^{4/3}'s
        // underflow, σ = 0's ρ^{−4/3} is no f64 (module doc).
        let vsigma = if r43 < f64::MIN_POSITIVE {
            0.0
        } else {
            h_y * c_c / r43
        };
        let hada = -t * t * t * (2.0 + t) * (1.0 + q) / ((1.0 + g) * d * d);
        (PBE_GAMMA * g.ln_1p(), y * h_y, hada, vsigma)
    } else {
        // t > 1: in `u = 1/t = q / ((β/γ) y) < 1`, which underflows to 0
        // where y overflows; σ > 0 here.
        // ρ^{7/3}/σ as (ρ^{4/3}/σ) ρ, which is finite here and
        // underflows only where u does.
        let u = q * (r43 / sigma * rho) / (bg * c_c);
        let d = 1.0 + u + u * u;
        let g = q * (1.0 + u) / d;
        let den = (1.0 + g) * d * d;
        let yhy = PBE_GAMMA * q * u * u * (2.0 + u) / den;
        let hada = -(1.0 + 2.0 * u) * (1.0 + q) / den;
        // ∂y/∂σ = y / σ, and ρ / σ is finite wherever t > 1.
        (PBE_GAMMA * g.ln_1p(), yhy, hada, rho / sigma * yhy)
    };
    Xc {
        e: rho * (eps + h),
        vrho: (eps + rho * deps) + h - 7.0 / 3.0 * yhy + rho * hada * deps,
        vsigma,
    }
}

/// [`exchange`] and its second partials.
///
/// # Errors
///
/// [`Unsupported`](fb_core::error_handling::ErrorKind::Unsupported) at every
/// point: they are not written.
pub fn exchange_d2(_rho: f64, _sigma: f64) -> Result<(Xc, Xc2)> {
    Err(Error::unsupported(
        "fb_grid::xc::pbe: PBE exchange's second partials (GGA_X_PBE) are not written",
    ))
}

/// [`correlation`] and its second partials.
///
/// # Errors
///
/// [`Unsupported`](fb_core::error_handling::ErrorKind::Unsupported) at every
/// point: they are not written.
pub fn correlation_d2(_rho: f64, _sigma: f64) -> Result<(Xc, Xc2)> {
    Err(Error::unsupported(
        "fb_grid::xc::pbe: PBE correlation's second partials (GGA_C_PBE) are not written",
    ))
}
