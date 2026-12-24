//! The local-density functionals, unpolarised, each a function of `ρ` alone,
//! and spin-polarised ("Two spin densities", below), of `ρ_a` and `ρ_b`: so
//! `vsigma` and every higher partial in `σ` are 0. Each returns zeros at
//! `ρ <= 0` ([`crate::xc`]).
//!
//! Correlation is written in the Wigner-Seitz radius
//! `r_s = (3 / (4π ρ))^{1/3}`, whose `dr_s/dρ = −r_s / (3ρ)`, so a
//! functional `e = ρ ε(r_s)` has
//!
//! `vrho = ε + ρ dε/dρ = ε − (r_s/3) dε/dr_s`,
//! `v2rho2 = −(r_s/(3ρ)) d vrho/dr_s = (r_s/(9ρ)) (r_s d²ε/dr_s² − 2 dε/dr_s)`,
//!
//! and with `∂_l = ρ∂/∂ρ = −(1/3) r_s d/dr_s`, `v2rho2 = (∂_l + ∂_l²) ε / ρ` and
//!
//! `v3rho3 = (∂_l³ − ∂_l) ε / ρ²`,
//!
//! whose two terms never cancel: `−∂_l ε > 0`, and `∂_l³ ε` is at most a ninth
//! of `∂_l ε` as `ρ → 0`, where `ε ∝ ρ^{1/3}`, and nothing beside it as
//! `ρ → ∞`, where `ε` goes as `ln ρ`.
//!
//! The constants are libxc 7.0.0's, cited by its source file, so its
//! values are met to rounding (`tests/xc_lda.rs`).
//!
//! **Slater exchange** (`lda_x.c`, `LDA_X`, α = 1):
//!
//! `e = −(3/4) (3/π)^{1/3} ρ^{4/3}`,  `vrho = (4/3) e / ρ`,
//! `v2rho2 = −(1/3) (3/π)^{1/3} ρ^{−2/3}`, `v3rho3 = (2/9) (3/π)^{1/3} ρ^{−5/3}`.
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
//! and none cancels at any `ρ`. The third derivative is taken in
//! `θ = x d/dx = −6 ∂_l`. With `W = c − b x₀ x/(x − x₀)` and
//! `m = θ ln X = x (2x + b)/X`,
//!
//! `θε = (2A/X) W`,  `v3rho3 = (36 θε − θ³ε) / (216 ρ²)`,
//! `θ³ε = (2A/X) [ θ²W − 2m θW + (m² − θm) W ]`,
//! `θW = b x₀² x/(x − x₀)²`,  `θ²W = −b x₀² x (x + x₀)/(x − x₀)³`,
//! `θm = x (4x + b)/X − m²`.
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
//! `r_s² D''/D` stay of order 1 at every `ρ`. The third derivative is taken in
//! `θ = r_s d/dr_s = −3 ∂_l`, under which each term of `D` is its own multiple:
//! with `c_n = θⁿD/D`, `v = D/(D + 1)`, and `L_n = θⁿL`,
//!
//! `L₁ = −c₁/(D + 1)`,  `L₂ = [ (1 + v) c₁² − c₂ ] / (D + 1)`,
//! `L₃ = [ 3 (1 + v) c₁c₂ − c₃ − 2 (1 + v + v²) c₁³ ] / (D + 1)`,
//! `θε = −2A [ α₁r_s L + (1 + α₁r_s) L₁ ]`,
//! `θ³ε = −2A [ α₁r_s (L + 3L₁ + 3L₂) + (1 + α₁r_s) L₃ ]`,
//! `v3rho3 = (9 θε − θ³ε) / (27 ρ²)`.
//!
//! **PW92, modified** (`lda_c_pw.c`, `LDA_C_PW_MOD`): the same `G` with
//! `A = 0.0310907`, the digits PBE correlation (`gga_c_pbe.c`) builds on;
//! [`pw92_mod`](crate::xc::lda::pw92_mod) is it, and `pw92_eps` (crate-visible) its `ε` and
//! `ρ`-derivative at either `A`.
//!
//! # Two spin densities
//!
//! **Slater exchange** is its closed-shell form at `2ρ_a` and `2ρ_b`
//! ([`crate::xc`], the spin scaling).
//!
//! **Correlation** is `e = ρ ε(r_s, ζ)` in `ρ = ρ_a + ρ_b` and
//! `ζ = (ρ_a − ρ_b)/ρ`, interpolated between fits in `r_s` by
//!
//! `f(ζ) = [ (1 + ζ)^{4/3} + (1 − ζ)^{4/3} − 2 ] / (2^{4/3} − 2)`,
//! `f(0) = 0`, `f(1) = 1`. With `ε_P` the paramagnetic fit (the closed-shell
//! `ε` above), `ε_F` the ferromagnetic one and `α` the spin stiffness's, each
//! of its functional's form with parameters of its own,
//!
//! - VWN5: `ε = ε_P + f (1 − ζ⁴) α/f''(0) + f ζ⁴ (ε_F − ε_P)`, with
//!   `f''(0) = 4 / (9 (2^{1/3} − 1))`;
//! - PW92 the same, `α = −G(r_s; A, α₁, β)` of the third column, with
//!   `f''(0)` rounded to 1.709921 in `LDA_C_PW` and exact in `LDA_C_PW_MOD`;
//! - VWN_RPA: `ε = ε_P + f (ε_F − ε_P)`, no stiffness.
//!
//! Since `ρ∂ζ/∂ρ_a = 1 − ζ` and `ρ∂ζ/∂ρ_b = −(1 + ζ)`,
//!
//! `vrho_a = ε + ρ∂ε/∂ρ + (1 − ζ) ∂ε/∂ζ`,
//! `vrho_b = ε + ρ∂ε/∂ρ − (1 + ζ) ∂ε/∂ζ`,
//!
//! `ρ∂ε/∂ρ = −(r_s/3) ∂ε/∂r_s` at fixed `ζ`, and `∂ε/∂ζ` from
//! `f' = (4/3) [ (1 + ζ)^{1/3} − (1 − ζ)^{1/3} ] / (2^{4/3} − 2)`,
//! `(f ζ⁴)' = 4ζ³ f + ζ⁴ f'` and `(f (1 − ζ⁴))' = f' (1 − ζ⁴) − 4ζ³ f`.
//! `1 ± ζ` are taken as `2ρ_a/ρ` and `2ρ_b/ρ`, so a small channel's keeps its
//! digits, and `1 − ζ⁴ = (1 + ζ)(1 − ζ)(1 + ζ²)`. At `ζ = ±1` every term is
//! finite, `f'` included, and is the limit. At `ρ_a = ρ_b`, `f = f' = 0` and
//! `ζ = 0` exactly, so what is left is the closed-shell form.
//!
//! **The second partials.** With `l = ln ρ`, subscripts partials in `l` and
//! `ζ`, `ρ∂/∂ρ_a = ∂_l + (1 − ζ)∂_ζ` and `ρ∂/∂ρ_b = ∂_l − (1 + ζ)∂_ζ` applied
//! to `vrho_a` and `vrho_b` leave no `ε_ζ`:
//!
//! `ρ v2rho2_aa = ε_l + ε_ll + 2(1 − ζ) ε_lζ + (1 − ζ)² ε_ζζ`,
//! `ρ v2rho2_ab = ε_l + ε_ll − 2ζ ε_lζ − (1 + ζ)(1 − ζ) ε_ζζ`,
//! `ρ v2rho2_bb = ε_l + ε_ll − 2(1 + ζ) ε_lζ + (1 + ζ)² ε_ζζ`.
//!
//! `ε_l` and `ε_ll` are the interpolation of each fit's own,
//! `∂_l = −(1/3) r_s∂/∂r_s = −(1/6) x∂/∂x`; `ε_lζ` and `ε_ζζ` take the
//! weights' derivatives, with
//!
//! `f'' = (4/9) [ (1 + ζ)^{−2/3} + (1 − ζ)^{−2/3} ] / (2^{4/3} − 2)`,
//! `(f ζ⁴)'' = 12ζ² f + 8ζ³ f' + ζ⁴ f''`,
//! `(f (1 − ζ⁴))'' = f'' (1 − ζ⁴) − 8ζ³ f' − 12ζ² f`.
//!
//! At `ζ = 0` the `ε_ζζ` of `v2rho2_aa + v2rho2_ab` cancels, and half the sum
//! is the closed-shell `v2rho2`. At `ζ = 1`, `f''` diverges as
//! `(1 − ζ)^{−2/3}`: `v2rho2_aa` and `v2rho2_ab` have it times `(1 − ζ)²` and
//! `1 − ζ`, whose limit is 0, and `v2rho2_bb` diverges with it, so with the
//! power taken as 0 the first two are the limits and the last is libxc's
//! convention ([`crate::xc`], an empty channel). Slater's are
//! `2 v2rho2(2ρ_a)`, 0 and `2 v2rho2(2ρ_b)`, an empty channel's 0.
//!
//! PBE correlation is built on the modified PW92's `ε` and its partials in
//! `ln ρ` and `ζ`: `pw92_mod_spin_eps` (crate-visible) of a `Polarization`,
//! and `pw92_mod_spin_eps_d2` with the second ones.

use std::f64::consts::PI;

use super::{Xc, Xc2, Xc3, XcSpin, XcSpin2, occupied, or_zero, spin_scaled};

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

/// An LDA's value and second partial with its one third partial,
/// `ρ² v3rho3 = scaled`.
fn with_v3rho3((xc, xc2): (Xc, Xc2), rho: f64, scaled: f64) -> (Xc, Xc2, Xc3) {
    (
        xc,
        xc2,
        Xc3 {
            // Divided by ρ twice: ρ² underflows where the quotient is an f64.
            v3rho3: or_zero(scaled / rho / rho),
            ..Xc3::default()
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

/// [`slater_d2`] and its third partial; zeros at `rho <= 0`.
pub fn slater_d3(rho: f64) -> (Xc, Xc2, Xc3) {
    if rho <= 0.0 {
        return <(Xc, Xc2, Xc3)>::default();
    }
    let cx = 0.75 * (3.0 / PI).cbrt();
    with_v3rho3(slater_d2(rho), rho, 8.0 / 27.0 * cx * rho.cbrt())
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

/// [`vwn5_d2`] and its third partial; zeros at `rho <= 0`.
pub fn vwn5_d3(rho: f64) -> (Xc, Xc2, Xc3) {
    vwn_d3_at(rho, VWN5_FIT)
}

/// [`vwn_rpa_d2`] and its third partial; zeros at `rho <= 0`.
pub fn vwn_rpa_d3(rho: f64) -> (Xc, Xc2, Xc3) {
    vwn_d3_at(rho, VWN_RPA_FIT)
}

/// VWN's form at one fit's `(b, c, x₀)`; zeros at `rho <= 0`.
fn vwn_at(rho: f64, fit: [f64; 3]) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let rs = wigner_seitz(rho);
    let (eps, deps_drs) = vwn_rs(rs, VWN_A, fit);
    from_rs(rho, eps, deps_drs, rs)
}

/// VWN's form at `r_s`, its `ε` and `dε/dr_s`, at one fit's `A` and
/// `(b, c, x₀)`.
fn vwn_rs(rs: f64, a: f64, [b, c, x0]: [f64; 3]) -> (f64, f64) {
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
    (eps, deps_dx / (2.0 * x))
}

/// VWN's `dε/dx` and `d²ε/dx²` at `x = √r_s` and one fit's `A` and
/// `(b, c, x₀)`.
fn vwn_x_d2(x: f64, a: f64, [b, c, x0]: [f64; 3]) -> (f64, f64) {
    let big_x = x * x + b * x + c;
    let pre = 2.0 * a / big_x;
    let deps = pre * (c / x - b * x0 / (x - x0));
    let d2eps =
        -pre * (c / (x * x) - b * x0 / ((x - x0) * (x - x0))) - (2.0 * x + b) / big_x * deps;
    (deps, d2eps)
}

/// VWN's `ε` and its `ρ∂/∂ρ` and `(ρ∂/∂ρ)²` at `r_s` and one fit's `A` and
/// `(b, c, x₀)`.
fn vwn_log_partials(rs: f64, a: f64, fit: [f64; 3]) -> [f64; 3] {
    let x = rs.sqrt();
    let (deps, d2eps) = vwn_x_d2(x, a, fit);
    // ρ∂/∂ρ = −(1/6) x∂/∂x.
    [
        vwn_rs(rs, a, fit).0,
        -x * deps / 6.0,
        x * (x * d2eps + deps) / 36.0,
    ]
}

/// [`vwn_at`] and its second partial; zeros at `rho <= 0`.
fn vwn_d2_at(rho: f64, fit: [f64; 3]) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    let x = wigner_seitz(rho).sqrt();
    let (deps, d2eps) = vwn_x_d2(x, VWN_A, fit);
    // Divided by ρ last: x / ρ alone overflows at ρ ≲ 1e-264.
    with_v2rho2(
        vwn_at(rho, fit),
        x * (x * d2eps - 5.0 * deps) / (36.0 * rho),
    )
}

/// [`vwn_d2_at`] and its third partial; zeros at `rho <= 0`.
fn vwn_d3_at(rho: f64, fit: [f64; 3]) -> (Xc, Xc2, Xc3) {
    if rho <= 0.0 {
        return <(Xc, Xc2, Xc3)>::default();
    }
    let [b, c, x0] = fit;
    let x = wigner_seitz(rho).sqrt();
    let big_x = x * x + b * x + c;
    let from = x - x0;
    // The module doc's W, θW and θ²W, and m and θm.
    let w = c - b * x0 * x / from;
    let dw = b * x0 * x0 * x / (from * from);
    let d2w = -dw * (x + x0) / from;
    let m = x * (2.0 * x + b) / big_x;
    let dm = x * (4.0 * x + b) / big_x - m * m;
    let third = d2w - 2.0 * m * dw + (m * m - dm) * w;
    let scaled = 2.0 * VWN_A / big_x * (36.0 * w - third) / 216.0;
    with_v3rho3(vwn_d2_at(rho, fit), rho, scaled)
}

// lda_c_pw.c, LDA_C_PW's paramagnetic column (pp = 1), and LDA_C_PW_MOD's
// A (its other parameters are LDA_C_PW's).
const PW_A: f64 = 0.031091;
pub(crate) const PW_MOD_A: f64 = 0.0310907;
const PW_ALPHA1: f64 = 0.21370;
const PW_BETA: [f64; 4] = [7.5957, 3.5876, 1.6382, 0.49294];

/// One column of PW92's `G(r_s; A, α₁, β₁..β₄)`.
#[derive(Clone, Copy)]
struct PwFit {
    a: f64,
    alpha1: f64,
    beta: [f64; 4],
}

/// The paramagnetic column at its `A`.
const fn pw_paramagnetic(a: f64) -> PwFit {
    PwFit {
        a,
        alpha1: PW_ALPHA1,
        beta: PW_BETA,
    }
}

/// PW92's `G(r_s)` and `dG/dr_s` of one column.
fn pw92_rs(rs: f64, fit: PwFit) -> (f64, f64) {
    let pw_a = fit.a;
    let [b1, b2, b3, b4] = fit.beta;
    let r12 = rs.sqrt();
    let d = 2.0 * pw_a * (b1 * r12 + b2 * rs + b3 * rs * r12 + b4 * rs * rs);
    let dd = 2.0 * pw_a * (b1 / (2.0 * r12) + b2 + 1.5 * b3 * r12 + 2.0 * b4 * rs);
    // libxc's own form, log(1 + 1/D), not ln_1p(1/D): at ρ = 1e-8
    // (D ≈ 3e3) the two differ by libxc's rounding, 1.5e-13 relative, and
    // PBE correlation, built on this ε, meets libxc's PBE the closer.
    let log = (1.0 + 1.0 / d).ln();
    let pre = 1.0 + fit.alpha1 * rs;
    let eps = -2.0 * pw_a * pre * log;
    let deps = -2.0 * pw_a * fit.alpha1 * log + 2.0 * pw_a * pre * (dd / d) / (d + 1.0);
    (eps, deps)
}

/// PW92's `r_s dG/dr_s` and `r_s² d²G/dr_s²` of one column.
fn pw92_rs_d2(rs: f64, fit: PwFit) -> (f64, f64) {
    let pw_a = fit.a;
    let [b1, b2, b3, b4] = fit.beta;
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
    let linear = fit.alpha1 * rs;
    (
        -2.0 * pw_a * (linear * log + (1.0 + linear) * dlog),
        -2.0 * pw_a * (2.0 * linear * dlog + (1.0 + linear) * d2log),
    )
}

/// PW92's `(r_s d/dr_s)³ G` of one column.
fn pw92_theta3(rs: f64, fit: PwFit) -> f64 {
    let [b1, b2, b3, b4] = fit.beta;
    let r12 = rs.sqrt();
    let terms = [b1 * r12, b2 * rs, b3 * rs * r12, b4 * rs * rs].map(|t| 2.0 * fit.a * t);
    let d: f64 = terms.iter().sum();
    // c_n = θⁿD/D, D's terms going as r_s^{1/2}, ..., r_s².
    let c = |n: i32| {
        let power = |i: usize| (0.5 * (i + 1) as f64).powi(n);
        (0..4).map(|i| power(i) * terms[i]).sum::<f64>() / d
    };
    let (c1, c2, c3) = (c(1), c(2), c(3));
    let v = d / (d + 1.0);
    let l = (1.0 / d).ln_1p();
    let l1 = -c1 / (d + 1.0);
    let l2 = ((1.0 + v) * c1 * c1 - c2) / (d + 1.0);
    let l3 = (3.0 * (1.0 + v) * c1 * c2 - c3 - 2.0 * (1.0 + v + v * v) * c1 * c1 * c1) / (d + 1.0);
    let linear = fit.alpha1 * rs;
    -2.0 * fit.a * (linear * (l + 3.0 * (l1 + l2)) + (1.0 + linear) * l3)
}

/// PW92's `ε_c` per particle and its `∂ε_c/∂ρ` at `rho > 0` and the
/// fit's `A` (`pw_a`, `PW_MOD_A` for the pieces PBE correlation is built on).
pub(crate) fn pw92_eps(rho: f64, pw_a: f64) -> (f64, f64) {
    let rs = wigner_seitz(rho);
    let (eps, deps_drs) = pw92_rs(rs, pw_paramagnetic(pw_a));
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
    let (deps, d2eps) = pw92_rs_d2(wigner_seitz(rho), pw_paramagnetic(PW_A));
    with_v2rho2(pw92(rho), (d2eps - 2.0 * deps) / (9.0 * rho))
}

/// [`pw92_d2`] and its third partial; zeros at `rho <= 0`.
pub fn pw92_d3(rho: f64) -> (Xc, Xc2, Xc3) {
    pw92_d3_at(rho, PW_A, pw92_d2(rho))
}

/// [`pw92_mod`] and its second and third partials; zeros at `rho <= 0`.
pub fn pw92_mod_d3(rho: f64) -> (Xc, Xc2, Xc3) {
    if rho <= 0.0 {
        return <(Xc, Xc2, Xc3)>::default();
    }
    let (_, deps, d2eps) = pw92_log_partials(rho, PW_MOD_A);
    let second = with_v2rho2(pw92_mod(rho), (deps + d2eps) / rho);
    pw92_d3_at(rho, PW_MOD_A, second)
}

/// PW92's `second` value and partial at the fit's `A` with the third; zeros at
/// `rho <= 0`.
fn pw92_d3_at(rho: f64, pw_a: f64, second: (Xc, Xc2)) -> (Xc, Xc2, Xc3) {
    if rho <= 0.0 {
        return <(Xc, Xc2, Xc3)>::default();
    }
    let rs = wigner_seitz(rho);
    let fit = pw_paramagnetic(pw_a);
    let scaled = (9.0 * pw92_rs_d2(rs, fit).0 - pw92_theta3(rs, fit)) / 27.0;
    with_v3rho3(second, rho, scaled)
}

/// PW92's `ε_c` and its `ρ∂/∂ρ` and `(ρ∂/∂ρ)²` at `rho > 0` and the fit's
/// `A` (`pw_a`). Its `ε` is by `ln_1p`, so nonzero at every `ρ`, unlike
/// [`pw92_eps`]'s, which rounds to 0 at `ρ ≲ 1e-28`.
pub(crate) fn pw92_log_partials(rho: f64, pw_a: f64) -> (f64, f64, f64) {
    let [eps, deps, d2eps] = pw92_fit_log_partials(wigner_seitz(rho), pw_paramagnetic(pw_a));
    (eps, deps, d2eps)
}

/// [`pw92_log_partials`]' three with `(ρ∂/∂ρ)³ ε_c`.
pub(crate) fn pw92_log_partials_d3(rho: f64, pw_a: f64) -> [f64; 4] {
    let (rs, fit) = (wigner_seitz(rho), pw_paramagnetic(pw_a));
    let [eps, deps, d2eps] = pw92_fit_log_partials(rs, fit);
    [eps, deps, d2eps, -pw92_theta3(rs, fit) / 27.0]
}

/// [`pw92_log_partials`] of one column's `G`, at `r_s`.
fn pw92_fit_log_partials(rs: f64, fit: PwFit) -> [f64; 3] {
    let pw_a = fit.a;
    let [b1, b2, b3, b4] = fit.beta;
    let r12 = rs.sqrt();
    let d = 2.0 * pw_a * (b1 * r12 + b2 * rs + b3 * rs * r12 + b4 * rs * rs);
    let eps = -2.0 * pw_a * (1.0 + fit.alpha1 * rs) * (1.0 / d).ln_1p();
    // ρ∂/∂ρ = −(1/3) r_s∂/∂r_s.
    let (deps, d2eps) = pw92_rs_d2(rs, fit);
    [eps, -deps / 3.0, (deps + d2eps) / 9.0]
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

/// A point's two spin densities as `ρ` and `ζ`.
#[derive(Clone, Copy)]
pub(crate) struct Polarization {
    /// `ρ_a + ρ_b`.
    pub(crate) rho: f64,
    /// `ζ = (ρ_a − ρ_b)/ρ`.
    pub(crate) zeta: f64,
    /// `1 + ζ = 2ρ_a/ρ`.
    pub(crate) up: f64,
    /// `1 − ζ = 2ρ_b/ρ`.
    pub(crate) down: f64,
}

impl Polarization {
    /// Of densities at or above 0, not both 0.
    pub(crate) fn new([a, b]: [f64; 2]) -> Self {
        let rho = a + b;
        Polarization {
            rho,
            zeta: (a - b) / rho,
            up: 2.0 * (a / rho),
            down: 2.0 * (b / rho),
        }
    }
}

/// A correlation energy per particle `ε(ρ, ζ)` and its first partials, in the
/// variables the chain rule takes ([`Polarization`]):
/// `ρ∂/∂ρ_a = ρ∂/∂ρ + (1 − ζ) ∂/∂ζ`, `ρ∂/∂ρ_b = ρ∂/∂ρ − (1 + ζ) ∂/∂ζ`.
#[derive(Clone, Copy)]
pub(crate) struct SpinEps {
    /// `ε`.
    pub(crate) eps: f64,
    /// `ρ ∂ε/∂ρ` at fixed `ζ`.
    pub(crate) rho_drho: f64,
    /// `∂ε/∂ζ` at fixed `ρ`.
    pub(crate) dzeta: f64,
}

impl SpinEps {
    /// `e = ρ ε` and its partials.
    fn xc(self, p: Polarization) -> XcSpin {
        let common = self.eps + self.rho_drho;
        XcSpin {
            e: p.rho * self.eps,
            vrho: [common + p.down * self.dzeta, common - p.up * self.dzeta],
            vsigma: [0.0; 3],
        }
    }
}

/// [`SpinEps`] with its second partials.
#[derive(Clone, Copy)]
pub(crate) struct SpinEps2 {
    /// `ε` and its first partials.
    pub(crate) first: SpinEps,
    /// `(ρ∂/∂ρ)² ε` at fixed `ζ`.
    pub(crate) rho_drho2: f64,
    /// `ρ ∂²ε/∂ρ∂ζ`.
    pub(crate) rho_drho_dzeta: f64,
    /// `∂²ε/∂ζ²` at fixed `ρ`; at `ζ = ±1`, where it diverges, without the
    /// empty channel's power (the module doc).
    pub(crate) dzeta2: f64,
}

impl SpinEps2 {
    /// The second partials of `e = ρ ε`.
    pub(crate) fn xc2(self, p: Polarization) -> XcSpin2 {
        let common = self.first.rho_drho + self.rho_drho2;
        let (mixed, curve) = (self.rho_drho_dzeta, self.dzeta2);
        XcSpin2 {
            v2rho2: [
                common + 2.0 * p.down * mixed + p.down * p.down * curve,
                common - 2.0 * p.zeta * mixed - p.up * p.down * curve,
                common - 2.0 * p.up * mixed + p.up * p.up * curve,
            ]
            .map(|v| v / p.rho),
            ..XcSpin2::default()
        }
    }
}

/// `f(ζ)` and `f'(ζ)`.
fn f_zeta(p: Polarization) -> (f64, f64) {
    let (up, down) = (p.up.cbrt(), p.down.cbrt());
    let norm = 2.0 * 2f64.cbrt() - 2.0;
    (
        (p.up * up + p.down * down - 2.0) / norm,
        4.0 / 3.0 * (up - down) / norm,
    )
}

/// `f''(ζ)`, an empty channel's power 0.
fn f_zeta_d2(p: Polarization) -> f64 {
    let power = |x: f64| {
        let r = x.cbrt();
        if r == 0.0 { 0.0 } else { 1.0 / (r * r) }
    };
    4.0 / 9.0 * (power(p.up) + power(p.down)) / (2.0 * 2f64.cbrt() - 2.0)
}

/// `ε_P + w_F (ε_F − ε_P) + w_α α`, of the fits' `(ε, dε/dr_s)` and the
/// weights' `(w, dw/dζ)`.
fn interpolated(
    rs: f64,
    para: (f64, f64),
    ferro: ((f64, f64), (f64, f64)),
    stiff: ((f64, f64), (f64, f64)),
) -> SpinEps {
    let ((wf, dwf), (ef, def)) = ferro;
    let ((wa, dwa), (ea, dea)) = stiff;
    let deps_drs = para.1 + wf * (def - para.1) + wa * dea;
    SpinEps {
        eps: para.0 + wf * (ef - para.0) + wa * ea,
        rho_drho: -rs / 3.0 * deps_drs,
        dzeta: dwf * (ef - para.0) + dwa * ea,
    }
}

/// [`interpolated`] with its second partials, of the fits'
/// `(ε, ρ∂ε/∂ρ, (ρ∂/∂ρ)² ε)` and the weights' `(w, dw/dζ, d²w/dζ²)`.
fn interpolated_d2(
    para: [f64; 3],
    ([wf, dwf, d2wf], ferro): ([f64; 3], [f64; 3]),
    ([wa, dwa, d2wa], alpha): ([f64; 3], [f64; 3]),
) -> SpinEps2 {
    // One weight pair's sum, over the fits' k-th partial in ln ρ.
    let sum = |wf: f64, wa: f64, k: usize| wf * (ferro[k] - para[k]) + wa * alpha[k];
    SpinEps2 {
        first: SpinEps {
            eps: para[0] + sum(wf, wa, 0),
            rho_drho: para[1] + sum(wf, wa, 1),
            dzeta: sum(dwf, dwa, 0),
        },
        rho_drho2: para[2] + sum(wf, wa, 2),
        rho_drho_dzeta: sum(dwf, dwa, 1),
        dzeta2: sum(d2wf, d2wa, 0),
    }
}

/// The weights `f ζ⁴` and `f (1 − ζ⁴)/f''(0)`, VWN5's and PW92's, each with
/// its `d/dζ`.
fn stiffness_weights(p: Polarization, fpp: f64) -> [(f64, f64); 2] {
    let (f, df) = f_zeta(p);
    let z3 = p.zeta * p.zeta * p.zeta;
    let z4 = z3 * p.zeta;
    let rest = p.up * p.down * (1.0 + p.zeta * p.zeta);
    [
        (f * z4, 4.0 * z3 * f + z4 * df),
        (f * rest / fpp, (df * rest - 4.0 * z3 * f) / fpp),
    ]
}

/// [`interpolated`] with [`stiffness_weights`].
fn stiffness_interpolated(
    p: Polarization,
    rs: f64,
    [para, ferro, alpha]: [(f64, f64); 3],
    fpp: f64,
) -> SpinEps {
    let [wf, wa] = stiffness_weights(p, fpp);
    interpolated(rs, para, (wf, ferro), (wa, alpha))
}

/// [`interpolated_d2`] with [`stiffness_weights`].
fn stiffness_interpolated_d2(
    p: Polarization,
    [para, ferro, alpha]: [[f64; 3]; 3],
    fpp: f64,
) -> SpinEps2 {
    let [(wf, dwf), (wa, dwa)] = stiffness_weights(p, fpp);
    let ((f, df), d2f) = (f_zeta(p), f_zeta_d2(p));
    let z2 = p.zeta * p.zeta;
    // (f ζ⁴)'' less ζ⁴ f''.
    let bend = 12.0 * z2 * f + 8.0 * z2 * p.zeta * df;
    let d2wf = bend + z2 * z2 * d2f;
    let d2wa = (d2f * (p.up * p.down * (1.0 + z2)) - bend) / fpp;
    interpolated_d2(para, ([wf, dwf, d2wf], ferro), ([wa, dwa, d2wa], alpha))
}

/// [`slater`], spin-polarised.
pub(crate) fn slater_spin(rho: [f64; 2]) -> XcSpin {
    spin_scaled(rho, [0.0; 3], |rho, _| slater(rho))
}

/// [`slater_spin`] and its second partials.
pub(crate) fn slater_spin_d2(rho: [f64; 2]) -> (XcSpin, XcSpin2) {
    let [aa, bb] = rho.map(|r| 2.0 * slater_d2(2.0 * r).1.v2rho2);
    (
        slater_spin(rho),
        XcSpin2 {
            v2rho2: [aa, 0.0, bb],
            ..XcSpin2::default()
        },
    )
}

/// `f''(0) = 4 / (9 (2^{1/3} − 1))`, lda_c_pw.c's `fz20` of `LDA_C_PW_MOD`.
const FPP: f64 = 1.709920934161365617563962776245;

// lda_c_pw.c, LDA_C_PW's rounded fz20.
const PW_FPP: f64 = 1.709921;

// vwn.mpl, the ferromagnetic A of both fits and the stiffness's of VWN5's.
const VWN_A_FERRO: f64 = 0.01554535;
const VWN_A_STIFF: f64 = -1.0 / (6.0 * PI * PI);

// lda_c_vwn.c, VWN5's ferromagnetic and stiffness (b, c, x₀).
const VWN5_FERRO: [f64; 3] = [7.06042, 18.0578, -0.32500];
const VWN5_STIFF: [f64; 3] = [1.13107, 13.0045, -0.0047584];

// lda_c_vwn_rpa.c, the ferromagnetic (b, c, x₀) of the RPA fit.
const VWN_RPA_FERRO: [f64; 3] = [20.1231, 101.578, -0.743294];

/// [`vwn5`], spin-polarised.
pub(crate) fn vwn5_spin(rho: [f64; 2]) -> XcSpin {
    let p = Polarization::new(rho);
    let rs = wigner_seitz(p.rho);
    let fits = [
        vwn_rs(rs, VWN_A, VWN5_FIT),
        vwn_rs(rs, VWN_A_FERRO, VWN5_FERRO),
        vwn_rs(rs, VWN_A_STIFF, VWN5_STIFF),
    ];
    stiffness_interpolated(p, rs, fits, FPP).xc(p)
}

/// [`vwn5_spin`] and its second partials.
pub(crate) fn vwn5_spin_d2(rho: [f64; 2]) -> (XcSpin, XcSpin2) {
    let p = Polarization::new(rho);
    let rs = wigner_seitz(p.rho);
    let fits = [
        vwn_log_partials(rs, VWN_A, VWN5_FIT),
        vwn_log_partials(rs, VWN_A_FERRO, VWN5_FERRO),
        vwn_log_partials(rs, VWN_A_STIFF, VWN5_STIFF),
    ];
    let eps = stiffness_interpolated_d2(p, fits, FPP);
    (vwn5_spin(rho), eps.xc2(p))
}

/// [`vwn_rpa`], spin-polarised.
pub(crate) fn vwn_rpa_spin(rho: [f64; 2]) -> XcSpin {
    let p = Polarization::new(rho);
    let rs = wigner_seitz(p.rho);
    let para = vwn_rs(rs, VWN_A, VWN_RPA_FIT);
    let ferro = vwn_rs(rs, VWN_A_FERRO, VWN_RPA_FERRO);
    let none = ((0.0, 0.0), (0.0, 0.0));
    interpolated(rs, para, (f_zeta(p), ferro), none).xc(p)
}

/// [`vwn_rpa_spin`] and its second partials.
pub(crate) fn vwn_rpa_spin_d2(rho: [f64; 2]) -> (XcSpin, XcSpin2) {
    let p = Polarization::new(rho);
    let rs = wigner_seitz(p.rho);
    let para = vwn_log_partials(rs, VWN_A, VWN_RPA_FIT);
    let ferro = vwn_log_partials(rs, VWN_A_FERRO, VWN_RPA_FERRO);
    let (f, df) = f_zeta(p);
    let none = ([0.0; 3], [0.0; 3]);
    let eps = interpolated_d2(para, ([f, df, f_zeta_d2(p)], ferro), none);
    (vwn_rpa_spin(rho), eps.xc2(p))
}

/// lda_c_pw.c's three columns (paramagnetic, ferromagnetic, stiffness) at
/// their `A`, the one parameter `LDA_C_PW` and `LDA_C_PW_MOD` differ in
/// beside `f''(0)`.
const fn pw_fits([para, ferro, stiff]: [f64; 3]) -> [PwFit; 3] {
    [
        pw_paramagnetic(para),
        PwFit {
            a: ferro,
            alpha1: 0.20548,
            beta: [14.1189, 6.1977, 3.3662, 0.62517],
        },
        PwFit {
            a: stiff,
            alpha1: 0.11125,
            beta: [10.357, 3.6231, 0.88026, 0.49671],
        },
    ]
}

const PW_FITS: [PwFit; 3] = pw_fits([PW_A, 0.015545, 0.016887]);
const PW_MOD_FITS: [PwFit; 3] = pw_fits([PW_MOD_A, 0.01554535, 0.0168869]);

/// PW92's `ε(ρ, ζ)` at its fits and `f''(0)`.
fn pw92_spin_eps(p: Polarization, fits: [PwFit; 3], fpp: f64) -> SpinEps {
    let rs = wigner_seitz(p.rho);
    let [para, ferro, stiff] = fits.map(|fit| pw92_rs(rs, fit));
    // α = −G.
    stiffness_interpolated(p, rs, [para, ferro, (-stiff.0, -stiff.1)], fpp)
}

/// [`pw92_spin_eps`] with its second partials, its `ε` by `ln_1p` as
/// [`pw92_log_partials`]'s.
fn pw92_spin_eps_d2(p: Polarization, fits: [PwFit; 3], fpp: f64) -> SpinEps2 {
    let rs = wigner_seitz(p.rho);
    let [para, ferro, stiff] = fits.map(|fit| pw92_fit_log_partials(rs, fit));
    // α = −G.
    stiffness_interpolated_d2(p, [para, ferro, stiff.map(|v| -v)], fpp)
}

/// The modified PW92's `ε_c(ρ, ζ)` with its partials, the pieces
/// spin-polarised PBE correlation is built on; at `ζ = 0` `pw92_eps`'s at
/// `PW_MOD_A`.
pub(crate) fn pw92_mod_spin_eps(p: Polarization) -> SpinEps {
    pw92_spin_eps(p, PW_MOD_FITS, FPP)
}

/// [`pw92_mod_spin_eps`] with its second partials; at `ζ = 0`
/// [`pw92_log_partials`]' at `PW_MOD_A`.
pub(crate) fn pw92_mod_spin_eps_d2(p: Polarization) -> SpinEps2 {
    pw92_spin_eps_d2(p, PW_MOD_FITS, FPP)
}

/// [`pw92`], spin-polarised.
pub(crate) fn pw92_spin(rho: [f64; 2]) -> XcSpin {
    let p = Polarization::new(rho);
    pw92_spin_eps(p, PW_FITS, PW_FPP).xc(p)
}

/// [`pw92_spin`] and its second partials.
pub(crate) fn pw92_spin_d2(rho: [f64; 2]) -> (XcSpin, XcSpin2) {
    let p = Polarization::new(rho);
    let eps = pw92_spin_eps_d2(p, PW_FITS, PW_FPP);
    (pw92_spin(rho), eps.xc2(p))
}

/// [`pw92_mod`], spin-polarised, the LDA that spin-polarised PBE correlation
/// reduces to at `σ = 0`. A channel at or below 0 is empty; zeros when both
/// are.
pub fn pw92_mod_spin(rho: [f64; 2]) -> XcSpin {
    let Some((rho, _)) = occupied(rho, [0.0; 3]) else {
        return XcSpin::default();
    };
    let p = Polarization::new(rho);
    pw92_mod_spin_eps(p).xc(p)
}

/// [`pw92_mod_spin`] and its second partials.
pub fn pw92_mod_spin_d2(rho: [f64; 2]) -> (XcSpin, XcSpin2) {
    let Some((rho, _)) = occupied(rho, [0.0; 3]) else {
        return <(XcSpin, XcSpin2)>::default();
    };
    let p = Polarization::new(rho);
    (pw92_mod_spin(rho), pw92_mod_spin_eps_d2(p).xc2(p))
}
