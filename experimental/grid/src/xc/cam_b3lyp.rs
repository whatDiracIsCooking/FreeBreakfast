//! CAM-B3LYP's semilocal part, libxc's `HYB_GGA_XC_CAM_B3LYP`, unpolarised:
//! a function of `ρ` and `σ = |∇ρ|²`, returning `e`, `vrho = ∂e/∂ρ` and
//! `vsigma = ∂e/∂σ` in closed form, zeros at `ρ <= 0` ([`crate::xc`]). First
//! partials alone.
//!
//! **The functional** splits `1/r` into `erfc(ω r)/r`, the short range, and
//! `erf(ω r)/r`, the long, at `ω = 0.33` bohr⁻¹. The exact exchange is 0.19 of
//! the first and 0.65 of the second, so 0.19 of the whole
//! ([`crate::xc::Functional::exact_exchange`]) and 0.46 more of the long
//! ([`crate::xc::Functional::long_range`]). Becke 88 is the rest of both:
//!
//! `e = 0.35 e_B88 + 0.46 e_B88^sr + 0.19 e_VWN5 + 0.81 e_LYP`.
//!
//! (libxc states the fractions the other way about, `alpha = 0.65` of the
//! whole and `beta = −0.46` of the short range; its values are met to
//! rounding, `tests/xc_cam_b3lyp.rs`.)
//!
//! **The short range** ([`attenuate`](crate::xc::cam_b3lyp::attenuate), for Becke 88 libxc's `GGA_X_ITYH`) is Iikura,
//! Tsuneda, Yanai and Hirao's: a full-range closed-shell exchange `e(ρ, σ)`
//! times the factor by which `erfc(ω r)/r` cuts the uniform gas's exchange,
//! taken at the Fermi momentum of a gas that would have `e`. With
//!
//! `t² = 9π ρ² / (4 ω² (−e))`,
//!
//! `k_F/ω` for Slater's `e`,
//!
//! `e_sr = e A(t)`,
//! `A = 1 − (4/3) [ √π erf(t)/t + (b − ½)/t² − b/(2t⁴) ]`, `b = exp(−t²) − 1`.
//!
//! **The partials.** `ln t² = 2 ln ρ − ln(−e)` plus a constant, so with
//! `G = t A'(t)` and `H = A − G/2`
//!
//! `vrho_sr = vrho H + (e/ρ) G`,  `vsigma_sr = vsigma H`,
//!
//! `G = (4/3) [ √π erf(t)/t − (2 − b)/t² − 2b/t⁴ ]`,
//! `H = 1 − 2 [ √π erf(t)/t + (b − 1)/t² − b/t⁴ ]`.
//!
//! **Small `t`**, a dilute gas or a steep gradient: `A → t²/9`,
//! `G → 2t²/9` and `H → t⁴/60`, and the closed forms cancel to nothing. Below
//! `t = 2` their series are taken,
//!
//! `A = 2 Σ_{n≥1} (−1)^{n+1} t^{2n} / ((2n + 1) (n + 2)!)`,
//!
//! each term of `G` being `2n` and of `H` `1 − n` times `A`'s. At `t = 2` the
//! series' terms are at most 1.1 and the closed forms' 1.8, and `A`, `G` and
//! `H` are 0.28, 0.35 and 0.10: both forms hold a few tens of ulps at the
//! join, with no step between them.
//!
//! **`erf`** is needed at `t >= 2` alone, where `1 − erfc(t)` with `erfc` by
//! its continued fraction is accurate to an ulp.

use std::f64::consts::PI;

use super::{Xc, b88, lda, lyp};

/// `ω`, bohr⁻¹, where CAM-B3LYP splits `1/r`.
pub(crate) const OMEGA: f64 = 0.33;
/// The fraction of exact exchange at every range.
pub(crate) const EXACT: f64 = 0.19;
/// The fraction more at the long range.
pub(crate) const LONG_RANGE: f64 = 0.46;

/// CAM-B3LYP's semilocal part, libxc's `HYB_GGA_XC_CAM_B3LYP`: no exact
/// exchange. Zeros at `rho <= 0`.
pub fn semilocal(rho: f64, sigma: f64) -> Xc {
    let b88 = b88::exchange(rho, sigma);
    (1.0 - EXACT - LONG_RANGE) * b88
        + LONG_RANGE * attenuate(b88, rho, OMEGA)
        + 0.19 * lda::vwn5(rho)
        + 0.81 * lyp::correlation(rho, sigma)
}

/// The part of `erfc(omega r)/r` in the closed-shell exchange `full` at `rho`
/// (the module doc), Becke 88's libxc's `GGA_X_ITYH`; zeros where `full.e` is
/// 0.
pub fn attenuate(full: Xc, rho: f64, omega: f64) -> Xc {
    if full.e == 0.0 {
        return Xc::default();
    }
    // ρ (ρ/−e), as ρ² may underflow where t² does not.
    let t2 = 9.0 * PI / (4.0 * omega * omega) * rho * (rho / -full.e);
    let [a, g, h] = factors(t2);
    Xc {
        e: full.e * a,
        // With a steep gradient at a vanishing ρ Becke 88's vrho and e/ρ
        // overflow, and only where t² has underflowed.
        vrho: if h == 0.0 { 0.0 } else { full.vrho * h } + full.e * g / rho,
        vsigma: full.vsigma * h,
    }
}

/// `[A, G, H]` at `t²` (the module doc).
fn factors(t2: f64) -> [f64; 3] {
    if t2 < 4.0 {
        // t^{2n}/(n + 2)! falls below an ulp of the sum by n = 32 at t = 2.
        let mut power = 1.0;
        let mut sums = [0.0; 3];
        for n in 1..=32 {
            let n = f64::from(n);
            power *= -t2 / (n + 2.0);
            // (−1)^{n+1} 2 t^{2n} / ((2n + 1) (n + 2)!), the 2! in the 2.
            let term = -power / (2.0 * n + 1.0);
            sums[0] += term;
            sums[1] += 2.0 * n * term;
            sums[2] += (1.0 - n) * term;
        }
        return sums;
    }
    let t = t2.sqrt();
    let b = (-t2).exp_m1();
    let p = PI.sqrt() * (1.0 - erfc(t)) / t;
    let t4 = t2 * t2;
    [
        1.0 - 4.0 / 3.0 * (p + (b - 0.5) / t2 - b / (2.0 * t4)),
        4.0 / 3.0 * (p - (2.0 - b) / t2 - 2.0 * b / t4),
        1.0 - 2.0 * (p + (b - 1.0) / t2 - b / t4),
    ]
}

/// `erfc(t)` at `t >= 2`, by Laplace's continued fraction
/// `exp(−t²)/√π / (t + ½/(t + 1/(t + (3/2)/(t + …))))`; 0 past `t = 6`, where
/// it is below an ulp of 1.
fn erfc(t: f64) -> f64 {
    if t > 6.0 {
        return 0.0;
    }
    let tail = (1..=60)
        .rev()
        .fold(t, |tail, k| t + 0.5 * f64::from(k) / tail);
    (-t * t).exp() / (PI.sqrt() * tail)
}
