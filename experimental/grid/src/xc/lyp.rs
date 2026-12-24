//! Lee-Yang-Parr correlation, closed-shell: a function of `ρ` and
//! `σ = |∇ρ|²`, returning `e`, `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` in
//! closed form, zeros at `ρ <= 0` ([`crate::xc`]). `σ` is a squared
//! gradient, so never negative.
//!
//! The constants are libxc 7.0.0's (`gga_c_lyp.c`, `GGA_C_LYP`,
//! `a = 0.04918`, `b = 0.132`, `c = 0.2533`, `d = 0.349`), so its values are
//! met to rounding (`tests/xc_b3lyp.rs`).
//!
//! **The closed-shell form.** libxc's `gga_c_lyp.mpl` is Miehlich's form of
//! LYP, the Laplacian integrated away by parts, for two spin densities. In
//!
//! `r = ρ^{−1/3}`,  `h = 1/(1 + d r)`,  `E = exp(−c r)`,  `δ = c r + d r h`,
//!
//! and `C_F = (3/10) (3π²)^{2/3}`, put `ρ_α = ρ_β = ρ/2` and
//! `∇ρ_α = ∇ρ_β = ∇ρ/2` there. Its terms in `X = σ / ρ^{8/3}` are
//! `(1 + 7δ)/72`, `(45 − δ)/144`, `(δ − 11)/144` and `−15/72`, whose sum is
//! `(3 + 7δ)/72`, and its kinetic term is `−C_F`, so
//!
//! `e = −a ρ h (1 + b C_F E) + (a b / 72) σ r⁵ E h (3 + 7δ)`,
//!
//! where `ρ X = σ r⁵`: linear in `σ`, and at `σ = 0` the local
//! Colle-Salvetti part `−a ρ h (1 + b C_F E)` to the bit.
//!
//! **The partials.** `ρ ∂/∂ρ = −(1/3) r d/dr`, and with `τ = d r h`
//! (`= 1 − h`), `r h' = −τ h`, `r E' = −c r E`, so `r (E h)' = −δ E h`, and
//! `r δ' = c r + τ h = δ − τ²`. Then
//!
//! `vrho = −a h [1 + τ/3 + b C_F E (1 + δ/3)]
//!         − (a b / 216) σ r⁸ E h [(5 − δ)(3 + 7δ) + 7 (δ − τ²)]`,
//! `vsigma = (a b / 72) r⁵ E h (3 + 7δ)`.
//!
//! The two parts of `e` have opposite signs, so `e` crosses zero as `σ`
//! grows, at a reduced gradient `s` of 2.4 at `ρ = 1e3`, 1.9 at `ρ = 1` and
//! 8.4 at `ρ = 1e-4`.
//!
//! **Far from the nuclei** every value is finite at every `ρ > 0` and
//! `σ >= 0`: `r` is at most 6e107, and `E` underflows to 0 at
//! `c r ≈ 745` (`ρ ≈ 4e-11`), long before `r⁵` or `r⁸` overflows. Past it the
//! gradient terms are returned as 0, and so is `vsigma`: `r⁵ E` is there
//! below 1e-305. `vsigma`'s σ → 0 limit is its value at every `σ`.
//!
//! **The second partials.** `v2sigma2 = 0`, `e` being linear in `σ`. With
//! `r τ' = τ − τ²` as well, `r d/dr` takes `h (1 + τ/3)` to
//! `−(2/3) h τ (1 + τ)` and `E h (1 + δ/3)` to `−E h (2δ + δ² + τ²)/3`, and
//! the gradient term's bracket `S = (5 − δ)(3 + 7δ) + 7 (δ − τ²)` to
//! `S' = (δ − τ²)(39 − 14δ) − 14τ² (1 − τ)`, so
//!
//! `v2rho2 = −(a h/(9ρ)) [ 2τ (1 + τ) + b C_F E (2δ + δ² + τ²) ]
//!         + (a b/648) σ r¹¹ E h [ (8 − δ) S + S' ]`,
//! `v2rhosigma = −(a b/216) r⁸ E h S`.
//!
//! The local part is a sum of like signs. `S` and `(8 − δ) S + S'` are
//! polynomials in `δ` and `τ` that change sign as `r` grows. Past `E`'s
//! underflow the gradient terms are 0, `r¹¹ E` being there below 1e-280.

use std::f64::consts::PI;

use super::{Xc, Xc2, XcSpin, XcSpin2, or_zero, unsupported};

// gga_c_lyp.c, lyp_values.
const LYP_A: f64 = 0.04918;
const LYP_B: f64 = 0.132;
const LYP_C: f64 = 0.2533;
const LYP_D: f64 = 0.349;

/// Lee-Yang-Parr correlation, libxc's `GGA_C_LYP`; zeros at `rho <= 0`.
pub fn correlation(rho: f64, sigma: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let c_f = 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0);
    let r = 1.0 / rho.cbrt();
    let h = 1.0 / (1.0 + LYP_D * r);
    let tau = LYP_D * r * h;
    let delta = LYP_C * r + tau;
    let ex = (-LYP_C * r).exp();
    let local = LYP_B * c_f * ex;
    let mut out = Xc {
        e: -LYP_A * rho * h * (1.0 + local),
        vrho: -LYP_A * h * (1.0 + tau / 3.0 + local * (1.0 + delta / 3.0)),
        vsigma: 0.0,
    };
    // E = 0 is c r > 745, where r⁵ E is no f64 (module doc); r⁸ may overflow.
    if ex > 0.0 {
        let r3 = r * r * r;
        // (a b / 72) r⁵ E h.
        let w = LYP_A * LYP_B / 72.0 * (r3 * r * r) * ex * h;
        out.vsigma = w * (3.0 + 7.0 * delta);
        out.e += sigma * out.vsigma;
        let slope = (5.0 - delta) * (3.0 + 7.0 * delta) + 7.0 * (delta - tau * tau);
        out.vrho -= sigma * (w * r3 / 3.0 * slope);
    }
    out
}

/// [`correlation`] and its second partials; zeros at `rho <= 0`.
pub fn correlation_d2(rho: f64, sigma: f64) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    let c_f = 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0);
    let r = 1.0 / rho.cbrt();
    let h = 1.0 / (1.0 + LYP_D * r);
    let tau = LYP_D * r * h;
    let delta = LYP_C * r + tau;
    let ex = (-LYP_C * r).exp();
    let local = 2.0 * tau * (1.0 + tau) + LYP_B * c_f * ex * (delta * (2.0 + delta) + tau * tau);
    let mut second = Xc2 {
        v2rho2: -LYP_A * h * local / 9.0 / rho,
        ..Xc2::default()
    };
    // As in `correlation`: past E's underflow r¹¹ may overflow.
    if ex > 0.0 {
        let r3 = r * r * r;
        let w = LYP_A * LYP_B / 216.0 * (r3 * r3 * r * r) * ex * h;
        let tt = delta - tau * tau;
        let slope = (5.0 - delta) * (3.0 + 7.0 * delta) + 7.0 * tt;
        let dslope = tt * (39.0 - 14.0 * delta) - 14.0 * tau * tau * (1.0 - tau);
        second.v2rhosigma = -w * slope;
        second.v2rho2 += or_zero(sigma * (w * r3 / 3.0 * ((8.0 - delta) * slope + dslope)));
    }
    (correlation(rho, sigma), second)
}

/// [`correlation`], spin-polarised, at a point [`super::Functional::eval_spin`]
/// has emptied the channels of.
pub(crate) fn correlation_spin(_rho: [f64; 2], _sigma: [f64; 3]) -> XcSpin {
    unsupported("spin-polarised LYP correlation")
}

/// [`correlation_spin`] and its second partials.
pub(crate) fn correlation_spin_d2(_rho: [f64; 2], _sigma: [f64; 3]) -> (XcSpin, XcSpin2) {
    unsupported("spin-polarised LYP correlation's second partials")
}
