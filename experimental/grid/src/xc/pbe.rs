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

use std::f64::consts::{LN_2, PI};

use super::{Xc, lda};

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
    // ρ^{8/3} = ρ² ρ^{2/3}.
    let r13 = rho.cbrt();
    let dx_dsigma = c_x / (rho * rho * r13 * r13);
    let x = sigma * dx_dsigma;
    let den = PBE_KAPPA + PBE_MU * x;
    let f = 1.0 + PBE_KAPPA * PBE_MU * x / den;
    let df = PBE_MU * PBE_KAPPA * PBE_KAPPA / (den * den);
    Xc {
        e: lda.e * f,
        vrho: lda.vrho * f - 8.0 / 3.0 * lda.e * df * x / rho,
        vsigma: lda.e * df * dx_dsigma,
    }
}

/// PBE correlation, libxc's `GGA_C_PBE`, over PW92; zeros at `rho <= 0`.
pub fn correlation(rho: f64, sigma: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let (eps, deps) = lda::pw92_eps(rho, lda::PW_MOD_A);
    let c_c = PI / (16.0 * (3.0 * PI * PI).cbrt());
    // ρ^{7/3} = ρ² ρ^{1/3}.
    let dy_dsigma = c_c / (rho * rho * rho.cbrt());
    let y = sigma * dy_dsigma;
    let bg = PBE_BETA / PBE_GAMMA;
    let ex = (-eps / PBE_GAMMA).exp();
    let a = bg / (ex - 1.0);
    let ay = a * y;
    let d = 1.0 + ay + ay * ay;
    let g = bg * y * (1.0 + ay) / d;
    let h = PBE_GAMMA * (1.0 + g).ln();
    let pre = PBE_BETA / ((1.0 + g) * d * d);
    let h_y = pre * (1.0 + 2.0 * ay);
    let h_a = -pre * a * y * y * y * (2.0 + ay);
    let da_deps = a * a * ex / PBE_BETA;
    Xc {
        e: rho * (eps + h),
        vrho: (eps + rho * deps) + h - 7.0 / 3.0 * y * h_y + rho * h_a * da_deps * deps,
        vsigma: rho * h_y * dy_dsigma,
    }
}
