//! r2SCAN exchange, unpolarised: a function of `ρ`, `σ = |∇ρ|²` and `τ`,
//! returning `e` and its three first partials in closed form
//! ([`crate::xc`]). It is given `ρ > 0`, `τ >= 0` and `0 <= σ <= 8ρτ`
//! ([`crate::xc`], "A meta-GGA").
//!
//! The constants are libxc 7.0.0's, cited by its source file, so its values
//! are met to rounding (`tests/xc_r2scan.rs`).
//!
//! **The iso-orbital indicator**, with `τ_W = σ/(8ρ)`,
//! `τ_unif = (3/10)(3π²)^{2/3} ρ^{5/3}` and `η = 0.001`:
//!
//! `α = (τ − τ_W)/Q`,  `Q = τ_unif + η τ_W`,
//! `ρ∂α/∂ρ = [ (1 + ηα) τ_W − (5/3) α τ_unif ]/Q`,
//! `∂α/∂σ = −(1 + ηα)/(8ρQ)`,  `∂α/∂τ = 1/Q`.
//!
//! **The switch** from `f(0) = 1` through `f(1) = 0`: rSCAN's polynomial
//! `f(α) = Σ_i c_i α^i`, of degree 7, up to `α = 2.5`, and
//! `f = −d exp(c₂/(1 − α))` past it. `α >= 0`, so libxc's third branch is
//! never taken.
//!
//! **Exchange** (`mgga_x_r2scan.c`, `MGGA_X_R2SCAN`, `c₂ = 0.8`,
//! `d = 1.24`, `k₁ = 0.065`, `d_p = 0.361`, `h₀ = 1.174`, `a₁ = 4.9479`,
//! `μ = 10/81`). In `p = s² = c_x σ/ρ^{8/3}`, `c_x = 1/(4 (3π²)^{2/3})`, and
//! over Slater's `e_x(ρ)` ([`crate::xc::lda`]),
//!
//! `e = e_x F`,  `F = g [ h₁ + f(α)(h₀ − h₁) ]`,
//! `g = 1 − exp(−a₁ p^{−1/4})`,  `h₁ = 1 + k₁ y/(k₁ + y)`,
//! `y = [ μ + C exp(−p²/d_p⁴) ] p`,
//! `C = −(20/27 + 5η/3)(1 − h₀) Σ_i (i + 1) c_i`.
//!
//! With `F_p` at fixed `α`, `g' = −(a₁/4) p^{−5/4} exp(−a₁ p^{−1/4})`, which is
//! 0 with every derivative at `p = 0`, and `F_α = g f'(α)(h₀ − h₁)`,
//!
//! `vrho = e_x'(ρ) F + (e_x/ρ) [ F_α ρ∂α/∂ρ − (8/3) p F_p ]`,
//! `vsigma = e_x [ F_p c_x/ρ^{8/3} + F_α ∂α/∂σ ]`,  `vtau = e_x F_α/Q`.

use std::f64::consts::PI;

use super::{XcTau, lda};

/// mgga_x_r2scan.c's η, and mgga_c_r2scan.c's.
const ETA: f64 = 0.001;
/// Their `dp2`.
const DP2: f64 = 0.361;

// mgga_x_r2scan.c, and mgga_x_scan.mpl's constants.
const X_C2: f64 = 0.8;
const X_D: f64 = 1.24;
const X_K1: f64 = 0.065;
const X_H0: f64 = 1.174;
const X_A1: f64 = 4.9479;
const MU_GE: f64 = 10.0 / 81.0;

/// mgga_x_rscan.mpl's switch, `c_0` first.
const X_SWITCH: [f64; 8] = [
    1.0,
    -0.667,
    -0.4445555,
    -0.663086601049,
    1.451297044490,
    -0.887998041597,
    0.234528941479,
    -0.023185843322,
];

/// The point's `p = s²` and `α`, and `α`'s partials (the module doc).
struct Point {
    p: f64,
    /// `p/σ`.
    p_s: f64,
    alpha: f64,
    /// `ρ∂α/∂ρ`, `∂α/∂σ` and `∂α/∂τ`.
    dalpha: [f64; 3],
}

impl Point {
    fn new(rho: f64, sigma: f64, tau: f64) -> Self {
        let k_f2 = (3.0 * PI * PI).powf(2.0 / 3.0);
        let r53 = rho * rho.cbrt() * rho.cbrt();
        let p_s = 1.0 / (4.0 * k_f2 * rho * r53);
        let (unif, w) = (0.3 * k_f2 * r53, sigma / (8.0 * rho));
        let per_q = 1.0 / (unif + ETA * w);
        let alpha = (tau - w) * per_q;
        let of_w = 1.0 + ETA * alpha;
        Point {
            p: p_s * sigma,
            p_s,
            alpha,
            dalpha: [
                (of_w * w - 5.0 / 3.0 * alpha * unif) * per_q,
                -of_w * per_q / (8.0 * rho),
                per_q,
            ],
        }
    }
}

/// The switch `f(α)` and `f'(α)` at `alpha >= 0`, of the polynomial's
/// coefficients and the tail's `c₂` and `d`.
fn switch(alpha: f64, polynomial: [f64; 8], c2: f64, d: f64) -> (f64, f64) {
    if alpha <= 2.5 {
        polynomial
            .into_iter()
            .rev()
            .fold((0.0, 0.0), |(f, df), c| (f * alpha + c, df * alpha + f))
    } else {
        let u = 1.0 / (1.0 - alpha);
        let f = -d * (c2 * u).exp();
        (f, f * c2 * u * u)
    }
}

/// r2SCAN exchange, libxc's `MGGA_X_R2SCAN`.
pub(crate) fn exchange(rho: f64, sigma: f64, tau: f64) -> XcTau {
    let lda = lda::slater(rho);
    let Point {
        p,
        p_s,
        alpha,
        dalpha,
    } = Point::new(rho, sigma, tau);
    let (f, df) = switch(alpha, X_SWITCH, X_C2, X_D);

    let slope: f64 = (1..).zip(X_SWITCH).map(|(n, c)| f64::from(n) * c).sum();
    let c = -(20.0 / 27.0 + ETA * 5.0 / 3.0) * (1.0 - X_H0) * slope;
    let pp = p * p / DP2.powi(4);
    let damped = c * (-pp).exp();
    let y = (damped + MU_GE) * p;
    let dy = damped * (1.0 - 2.0 * pp) + MU_GE;
    let h1 = 1.0 + X_K1 * y / (X_K1 + y);
    let dh1 = (X_K1 / (X_K1 + y)).powi(2) * dy;

    // g and p g': exp(−t) t → 0 as t = a₁ p^{−1/4} → ∞.
    let t = X_A1 / p.sqrt().sqrt();
    let decay = (-t).exp();
    let g = 1.0 - decay;
    let dg = if decay == 0.0 {
        0.0
    } else {
        -0.25 * t * decay / p
    };
    let inner = h1 + f * (X_H0 - h1);
    let fp = dg * inner + g * (1.0 - f) * dh1;
    let fa = g * df * (X_H0 - h1);
    XcTau {
        e: lda.e * g * inner,
        vrho: lda.vrho * g * inner + lda.e / rho * (fa * dalpha[0] - 8.0 / 3.0 * p * fp),
        vsigma: lda.e * (fp * p_s + fa * dalpha[1]),
        vtau: lda.e * fa * dalpha[2],
    }
}
