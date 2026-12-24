//! The local-density functionals, unpolarised: each a function of `ρ` alone,
//! so `vsigma`, `v2rhosigma` and `v2sigma2` are 0. Each returns zeros at
//! `ρ <= 0` ([`crate::xc`]).
//!
//! Correlation is written in the Wigner-Seitz radius
//! `r_s = (3 / (4π ρ))^{1/3}`, whose `dr_s/dρ = −r_s / (3ρ)`, so a
//! functional `e = ρ ε(r_s)` has
//!
//! `vrho = ε + ρ dε/dρ = ε − (r_s/3) dε/dr_s`,
//! `v2rho2 = −(r_s/(3ρ)) d vrho/dr_s = (r_s/(9ρ)) (r_s d²ε/dr_s² − 2 dε/dr_s)`.
//!
//! The constants are libxc 7.0.0's, cited by its source file, so its
//! values are met to rounding (`tests/xc_lda.rs`).
//!
//! **Slater exchange** (`lda_x.c`, `LDA_X`, α = 1):
//!
//! `e = −(3/4) (3/π)^{1/3} ρ^{4/3}`,  `vrho = (4/3) e / ρ`,
//! `v2rho2 = −(1/3) (3/π)^{1/3} ρ^{−2/3}`.
//!
//! **VWN5 correlation** (`lda_c_vwn.c`, `LDA_C_VWN`, the paramagnetic
//! fit). With `x = √r_s`, `X(x) = x² + b x + c`, `Q = √(4c − b²)`,
//!
//! `ε = A [ ln(x²/X(x)) + (2b/Q) atan(Q/(2x + b))
//!      − (b x₀ / X(x₀)) ( ln((x − x₀)²/X(x)) + (2(b + 2x₀)/Q) atan(Q/(2x + b)) ) ]`,
//!
//! `A = 0.0310907`, `b = 3.72744`, `c = 12.9352`, `x₀ = −0.10498`. Since
//! `d/dx atan(Q/(2x + b)) = −2Q / ((2x + b)² + Q²)`,
//!
//! `dε/dx = A [ 2/x − (2x + b)/X − 4b/((2x + b)² + Q²)
//!         − (b x₀ / X(x₀)) ( 2/(x − x₀) − (2x + b)/X − 4(b + 2x₀)/((2x + b)² + Q²) ) ]`,
//!
//! and `dε/dr_s = (dε/dx) / (2x)`. The second derivative starts from the
//! same slope over one denominator: `(2x + b)² + Q² = 4X`, and
//! `X − (x − x₀)(x + x₀ + b) = X(x₀)`, so the three terms of each bracket sum
//! to `2c/(x X)` and to `2X(x₀)/((x − x₀) X)`, and
//!
//! `dε/dx = (2A/X) [ c/x − b x₀/(x − x₀) ]`,
//! `d²ε/dx² = −(2A/X) [ c/x² − b x₀/(x − x₀)² ] − ((2x + b)/X) dε/dx`,
//! `v2rho2 = (x/(36ρ)) (x d²ε/dx² − 5 dε/dx)`.
//!
//! `b x₀ < 0 < x − x₀` in both fits, so every term of `v2rho2` is negative
//! and none cancels at any `ρ`.
//!
//! **VWN's RPA parametrisation** (`lda_c_vwn_rpa.c`, `LDA_C_VWN_RPA`, the
//! paramagnetic fit to the random-phase energies): VWN5's form and `A`,
//! `b = 13.0720`, `c = 42.7198`, `x₀ = −0.409286`. Its `Q² = 4c − b²` is
//! 2.0e-3, so the subtraction leaves `Q` about 5 digits short of an f64's;
//! `(2/Q) atan(Q/(2x + b))` depends on `Q` only through
//! `Q²/(3 (2x + b)²) < 4e-6` relative, and `Q²` in the derivative is beside
//! `(2x + b)² > 170`, so neither carries the loss.
//!
//! **PW92 correlation** (`lda_c_pw.c`, `LDA_C_PW`, the paramagnetic
//! `G(r_s; A, α₁, β₁..β₄)` with `p = 1`):
//!
//! `ε = −2A (1 + α₁ r_s) ln(1 + 1/D)`,
//! `D = 2A (β₁ r_s^{1/2} + β₂ r_s + β₃ r_s^{3/2} + β₄ r_s²)`,
//!
//! `A = 0.031091`, `α₁ = 0.21370`, `β = (7.5957, 3.5876, 1.6382, 0.49294)`;
//! with `D' = 2A (β₁/(2 r_s^{1/2}) + β₂ + (3/2) β₃ r_s^{1/2} + 2β₄ r_s)`,
//!
//! `dε/dr_s = −2A α₁ ln(1 + 1/D) + 2A (1 + α₁ r_s) D' / (D (D + 1))`.
//!
//! With `L = ln(1 + 1/D)`, `L' = −(D'/D)/(D + 1)`,
//! `D'' = 2A (−β₁/(4 r_s^{3/2}) + (3/4) β₃/r_s^{1/2} + 2β₄)`,
//!
//! `L'' = [ (D'/D)² (2D + 1)/(D + 1) − D''/D ] / (D + 1)`,
//! `d²ε/dr_s² = −2A [ 2α₁ L' + (1 + α₁ r_s) L'' ]`,
//!
//! taken as `r_s dε/dr_s` and `r_s² d²ε/dr_s²`, whose `r_s D'/D` and
//! `r_s² D''/D` stay of order 1 at every `ρ`.
//!
//! **PW92, modified** (`lda_c_pw.c`, `LDA_C_PW_MOD`): the same `G` with
//! `A = 0.0310907`, the digits PBE correlation (`gga_c_pbe.c`) builds on;
//! [`pw92_mod`](crate::xc::lda::pw92_mod) is it, and `pw92_eps` (crate-visible) its `ε` and
//! `ρ`-derivative at either `A`.

use std::f64::consts::PI;

use super::{Xc, Xc2};

/// The Wigner-Seitz radius of a density, `(3 / (4π ρ))^{1/3}`.
fn wigner_seitz(rho: f64) -> f64 {
    (3.0 / (4.0 * PI * rho)).cbrt()
}

/// `e = ρ ε` and its `vrho` from `ε(r_s)` and `dε/dr_s`.
fn from_rs(rho: f64, eps: f64, deps_drs: f64, rs: f64) -> Xc {
    Xc {
        e: rho * eps,
        vrho: eps - rs / 3.0 * deps_drs,
        vsigma: 0.0,
    }
}

/// An LDA's value with its one second partial.
fn with_v2rho2(xc: Xc, v2rho2: f64) -> (Xc, Xc2) {
    (
        xc,
        Xc2 {
            v2rho2,
            ..Xc2::default()
        },
    )
}

/// Slater exchange, libxc's `LDA_X`; zeros at `rho <= 0`.
pub fn slater(rho: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    // lda_x.c: e = −(3/4) (3/π)^{1/3} ρ^{4/3}.
    let cx = 0.75 * (3.0 / PI).cbrt();
    let e = -cx * rho * rho.cbrt();
    Xc {
        e,
        vrho: 4.0 / 3.0 * e / rho,
        vsigma: 0.0,
    }
}

/// [`slater`] and its second partial; zeros at `rho <= 0`.
pub fn slater_d2(rho: f64) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    // Not vrho / (3ρ): e = ρ^{4/3} underflows (ρ ≲ 1e-243) where ρ^{−2/3}
    // does not overflow.
    let cx = 0.75 * (3.0 / PI).cbrt();
    let r13 = rho.cbrt();
    with_v2rho2(slater(rho), -4.0 / 9.0 * cx / (r13 * r13))
}

// vwn.mpl, the paramagnetic A of both fits.
const VWN_A: f64 = 0.0310907;

// lda_c_vwn.c, the paramagnetic (b, c, x₀) of VWN5's fit.
const VWN5_FIT: [f64; 3] = [3.72744, 12.9352, -0.10498];

// lda_c_vwn_rpa.c, the paramagnetic (b, c, x₀) of the RPA fit.
const VWN_RPA_FIT: [f64; 3] = [13.0720, 42.7198, -0.409286];

/// VWN5 correlation, libxc's `LDA_C_VWN`; zeros at `rho <= 0`.
pub fn vwn5(rho: f64) -> Xc {
    vwn_at(rho, VWN5_FIT)
}

/// VWN's RPA parametrisation, libxc's `LDA_C_VWN_RPA`, B3LYP's local
/// correlation; zeros at `rho <= 0`.
pub fn vwn_rpa(rho: f64) -> Xc {
    vwn_at(rho, VWN_RPA_FIT)
}

/// [`vwn5`] and its second partial; zeros at `rho <= 0`.
pub fn vwn5_d2(rho: f64) -> (Xc, Xc2) {
    vwn_d2_at(rho, VWN5_FIT)
}

/// [`vwn_rpa`] and its second partial; zeros at `rho <= 0`.
pub fn vwn_rpa_d2(rho: f64) -> (Xc, Xc2) {
    vwn_d2_at(rho, VWN_RPA_FIT)
}

/// VWN's form at one fit's `(b, c, x₀)`; zeros at `rho <= 0`.
fn vwn_at(rho: f64, [b, c, x0]: [f64; 3]) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let a = VWN_A;
    let rs = wigner_seitz(rho);
    let x = rs.sqrt();
    let big_x = x * x + b * x + c;
    let big_x0 = x0 * x0 + b * x0 + c;
    let q = (4.0 * c - b * b).sqrt();
    let t = 2.0 * x + b;
    let atan = (q / t).atan();
    let k = b * x0 / big_x0;
    let eps = a
        * ((x * x / big_x).ln() + 2.0 * b / q * atan
            - k * (((x - x0) * (x - x0) / big_x).ln() + 2.0 * (b + 2.0 * x0) / q * atan));
    let s = t * t + q * q;
    let deps_dx = a
        * (2.0 / x
            - t / big_x
            - 4.0 * b / s
            - k * (2.0 / (x - x0) - t / big_x - 4.0 * (b + 2.0 * x0) / s));
    from_rs(rho, eps, deps_dx / (2.0 * x), rs)
}

/// [`vwn_at`] and its second partial; zeros at `rho <= 0`.
fn vwn_d2_at(rho: f64, fit: [f64; 3]) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    let [b, c, x0] = fit;
    let x = wigner_seitz(rho).sqrt();
    let big_x = x * x + b * x + c;
    let pre = 2.0 * VWN_A / big_x;
    let deps = pre * (c / x - b * x0 / (x - x0));
    let d2eps =
        -pre * (c / (x * x) - b * x0 / ((x - x0) * (x - x0))) - (2.0 * x + b) / big_x * deps;
    // Divided by ρ last: x / ρ alone overflows at ρ ≲ 1e-264.
    with_v2rho2(
        vwn_at(rho, fit),
        x * (x * d2eps - 5.0 * deps) / (36.0 * rho),
    )
}

// lda_c_pw.c, LDA_C_PW's paramagnetic column (pp = 1), and LDA_C_PW_MOD's
// A (its other parameters are LDA_C_PW's).
const PW_A: f64 = 0.031091;
pub(crate) const PW_MOD_A: f64 = 0.0310907;
const PW_ALPHA1: f64 = 0.21370;
const PW_BETA: [f64; 4] = [7.5957, 3.5876, 1.6382, 0.49294];

/// PW92's paramagnetic `ε_c(r_s)` and `dε_c/dr_s` at the fit's `A` (`pw_a`).
fn pw92_rs(rs: f64, pw_a: f64) -> (f64, f64) {
    let [b1, b2, b3, b4] = PW_BETA;
    let r12 = rs.sqrt();
    let d = 2.0 * pw_a * (b1 * r12 + b2 * rs + b3 * rs * r12 + b4 * rs * rs);
    let dd = 2.0 * pw_a * (b1 / (2.0 * r12) + b2 + 1.5 * b3 * r12 + 2.0 * b4 * rs);
    // libxc's own form, log(1 + 1/D), not ln_1p(1/D): at ρ = 1e-8
    // (D ≈ 3e3) the two differ by libxc's rounding, 1.5e-13 relative, and
    // PBE correlation, built on this ε, meets libxc's PBE the closer.
    let log = (1.0 + 1.0 / d).ln();
    let pre = 1.0 + PW_ALPHA1 * rs;
    let eps = -2.0 * pw_a * pre * log;
    let deps = -2.0 * pw_a * PW_ALPHA1 * log + 2.0 * pw_a * pre * (dd / d) / (d + 1.0);
    (eps, deps)
}

/// PW92's paramagnetic `r_s dε_c/dr_s` and `r_s² d²ε_c/dr_s²` at the fit's
/// `A` (`pw_a`).
fn pw92_rs_d2(rs: f64, pw_a: f64) -> (f64, f64) {
    let [b1, b2, b3, b4] = PW_BETA;
    let r12 = rs.sqrt();
    let terms = [b1 * r12, b2 * rs, b3 * rs * r12, b4 * rs * rs];
    // 2A Σ_i c_i β_i r_s^{i/2}: D, r_s D' and r_s² D''.
    let sum = |c: [f64; 4]| {
        2.0 * pw_a * (c[0] * terms[0] + c[1] * terms[1] + c[2] * terms[2] + c[3] * terms[3])
    };
    let d = sum([1.0; 4]);
    let slope = sum([0.5, 1.0, 1.5, 2.0]) / d;
    let curve = sum([-0.25, 0.0, 0.75, 2.0]) / d;
    // ln_1p, unlike `pw92_rs`: right where 1 + 1/D rounds to 1.
    let log = (1.0 / d).ln_1p();
    let dlog = -slope / (d + 1.0);
    let d2log = (slope * slope * ((2.0 * d + 1.0) / (d + 1.0)) - curve) / (d + 1.0);
    let linear = PW_ALPHA1 * rs;
    (
        -2.0 * pw_a * (linear * log + (1.0 + linear) * dlog),
        -2.0 * pw_a * (2.0 * linear * dlog + (1.0 + linear) * d2log),
    )
}

/// PW92's `ε_c` per particle and its `∂ε_c/∂ρ` at `rho > 0` and the
/// fit's `A` (`pw_a`, `PW_MOD_A` for the pieces PBE correlation is built on).
pub(crate) fn pw92_eps(rho: f64, pw_a: f64) -> (f64, f64) {
    let rs = wigner_seitz(rho);
    let (eps, deps_drs) = pw92_rs(rs, pw_a);
    (eps, -rs / 3.0 * (deps_drs / rho))
}

/// PW92 correlation, libxc's `LDA_C_PW`; zeros at `rho <= 0`.
pub fn pw92(rho: f64) -> Xc {
    pw92_at(rho, PW_A)
}

/// [`pw92`] and its second partial; zeros at `rho <= 0`.
pub fn pw92_d2(rho: f64) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    let (deps, d2eps) = pw92_rs_d2(wigner_seitz(rho), PW_A);
    with_v2rho2(pw92(rho), (d2eps - 2.0 * deps) / (9.0 * rho))
}

/// PW92's `ε_c` and its `ρ∂/∂ρ` and `(ρ∂/∂ρ)²` at `rho > 0` and the fit's
/// `A` (`pw_a`). Its `ε` is by `ln_1p`, so nonzero at every `ρ`, unlike
/// [`pw92_eps`]'s, which rounds to 0 at `ρ ≲ 1e-28`.
pub(crate) fn pw92_log_partials(rho: f64, pw_a: f64) -> (f64, f64, f64) {
    let rs = wigner_seitz(rho);
    let [b1, b2, b3, b4] = PW_BETA;
    let r12 = rs.sqrt();
    let d = 2.0 * pw_a * (b1 * r12 + b2 * rs + b3 * rs * r12 + b4 * rs * rs);
    let eps = -2.0 * pw_a * (1.0 + PW_ALPHA1 * rs) * (1.0 / d).ln_1p();
    // ρ∂/∂ρ = −(1/3) r_s∂/∂r_s.
    let (deps, d2eps) = pw92_rs_d2(rs, pw_a);
    (eps, -deps / 3.0, (deps + d2eps) / 9.0)
}

/// Modified PW92 correlation, libxc's `LDA_C_PW_MOD`, the LDA PBE
/// correlation reduces to at `σ = 0`; zeros at `rho <= 0`.
pub fn pw92_mod(rho: f64) -> Xc {
    pw92_at(rho, PW_MOD_A)
}

/// PW92 at the fit's `A`; zeros at `rho <= 0`.
fn pw92_at(rho: f64, pw_a: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let (eps, deps_drho) = pw92_eps(rho, pw_a);
    Xc {
        e: rho * eps,
        vrho: eps + rho * deps_drho,
        vsigma: 0.0,
    }
}
