//! PBE exchange and correlation, unpolarised, and spin-polarised ("Two spin
//! densities", below): each a function of `ρ` and `σ = |∇ρ|²`, returning
//! `e`, `vrho = ∂e/∂ρ` and `vsigma = ∂e/∂σ` in closed form, zeros at
//! `ρ <= 0` ([`crate::xc`]). `σ` is a squared gradient, so never negative.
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
//!
//! **The second partials of exchange.** With `ρ∂x/∂ρ = −(8/3) x`,
//! `σ∂x/∂σ = x`, `P₁ = x F'` and `P₂ = x² F''`,
//! `F'' = −2μ²κ² / (κ + μ x)³`,
//!
//! `v2rho2 = (e_x/ρ²) [ (4/9) F + (8/3) P₁ + (64/9) P₂ ]`,
//! `v2rhosigma = −(e_x/(ρσ)) [ (4/3) P₁ + (8/3) P₂ ]`,
//! `v2sigma2 = (e_x/σ²) P₂`,
//!
//! where `P₂ = −2κ w / (1 + w)³` once `μ x > κ`, and at `μ x <= κ` the
//! `1/σ` of the last two is taken into `x/σ = c_x/ρ^{8/3}`, so that they have
//! their limits at `σ = 0`.
//!
//! **The second partials of correlation** are written so that `ε + H` never
//! cancels, as it does at large `t`, where `H → −ε`. With `a = −ε/γ`,
//! `q = e^a − 1`, `t = A y = (β/γ) y / q` and `G = t (1 + t)/D`,
//! `e = γ ρ M` in one function `M = ln((1 + q G)/(1 + q))` of `a` and
//! `η = ln y`. As `G − 1 = −1/D`, its first two orders are sums of
//! like-signed terms, but for `M_ηη`'s two, whose sign does change: with
//! `g = q G`,
//!
//! - `M_η = q t (1 + 2t) / (D² (1 + g))`,
//! - `M_a = −[ (1 + 2t + 3t²)/D² + M_η (1 + g) ] / (1 + g)`,
//! - `M_ηη = [ q t (1 + 3t − 3t² − 4t³)/D³ − q² t⁴ S/D⁴ ] / (1 + g)²`,
//!   `S = 4 + 7t + 4t²`,
//! - `M_ηa = (1 + q) [ 6t³ (1 + t)/D³ + q t⁴ S/D⁴ ] / (1 + g)²`,
//! - `M_aa = −(1 + q) [ 6t³ (1 + t)/(q D³) + t³ (4 + 13t + 16t² + 9t³)/D⁴
//!   + q t⁴ S/D⁴ ] / (1 + g)²`,
//! - `M_ηη − M_η = −[ 6q t³ (1 + t)/D³
//!   + q² t² (1 + 4t + 10t² + 12t³ + 6t⁴)/D⁴ ] / (1 + g)²`.
//!
//! With `a₁ = ρ∂a/∂ρ` and `a₂ = (ρ∂/∂ρ)² a` from PW92's own second
//! derivative ([`crate::xc::lda`]) and `ρ∂η/∂ρ = −7/3`, `σ∂η/∂σ = 1`,
//!
//! `v2rho2 = (γ/ρ) [ (49/9) M_ηη − (7/3) M_η − (14/3) a₁ M_ηa + a₁² M_aa
//!          + (a₁ + a₂) M_a ]`,
//! `v2rhosigma = (γ/σ) [ M_η − (7/3) M_ηη + a₁ M_ηa ]`,
//! `v2sigma2 = (γρ/σ²) (M_ηη − M_η)`.
//!
//! At `t <= 1` each `1/σ` is taken into `q t/σ = (β/γ) c_c/ρ^{7/3}`, a factor
//! of every term, so `σ = 0` is no 0/0. Once `t > 1` the forms are taken in
//! `u = 1/t`, where every one is `u²` times a polynomial in `u` over a power
//! of `D_u`. `1/q` occurs only as `t/q` and as `u/q = 1/((β/γ) y)`, and here
//! `ε` is taken by `ln_1p`, so `q > 0` at every `ρ`.
//!
//! **The third partials of exchange**, with `P₃ = x³ F'''`,
//! `F''' = 6μ³κ² / (κ + μ x)⁴`:
//!
//! `v3rho3 = −(e_x/(27 ρ³)) [ 8 F + 272 P₁ + 1344 P₂ + 512 P₃ ]`,
//! `v3rho2sigma = (4 e_x/(9 ρ²σ)) [ 7 P₁ + 38 P₂ + 16 P₃ ]`,
//! `v3rhosigma2 = −(4 e_x/(3 ρσ²)) [ 3 P₂ + 2 P₃ ]`,
//! `v3sigma3 = (e_x/σ³) P₃`,
//!
//! where `P₃ = 6κ w / (1 + w)⁴` once `μ x > κ`, and below it each `1/σ` is
//! taken into `x/σ` as above.
//!
//! **The third partials of correlation.** With `a₃ = (ρ∂/∂ρ)³ a`,
//!
//! `v3rho3 = (γ/ρ²) [ −(343/27) M_ηηη + (49/3) a₁ M_ηηa − 7 a₁² M_ηaa
//!          + a₁³ M_aaa + 3 a₁a₂ M_aa − 7 a₂ M_ηa + (a₃ − a₁) M_a + (7/3) M_η ]`,
//! `v3rho2sigma = (γ/(ρσ)) [ (49/9) M_ηηη − (14/3) a₁ M_ηηa + a₁² M_ηaa
//!          + (a₁ + a₂) M_ηa − (7/3) M_ηη ]`,
//! `v3rhosigma2 = (γ/σ²) [ C₂ + a₁ (M_ηηa − M_ηa) − (7/3) (C₃ + 2 C₂) ]`,
//! `v3sigma3 = (γρ/σ³) C₃`,
//! `C₂ = M_ηη − M_η`,  `C₃ = M_ηηη − 3 M_ηη + 2 M_η`.
//!
//! In `q` and `t`, `∂/∂η = t ∂/∂t` and
//! `∂/∂a = (1 + q) (∂/∂q − (t/q) ∂/∂t)`, so a derivative of `M` of order `n`,
//! `m` of them in `a`, is
//!
//! `(1 + q) Σ_ij c_ij q^i t^j / [ q^m ((1 + g) D²)^n ]`
//!
//! (without the `1 + q` at `m = 0`, and in `M_a`, where it does not divide).
//! The integers `c_ij` are tabulated, each combination with its own, so that
//! what cancels between its terms cancels in the integers: `C₂` starts at `t²`,
//! `C₃` at `t³`, and none reaches `t^{4n − 1}`, the terms that `H → −ε` leaves
//! at large `t` gone. The `q^m` goes into the `a_k` beside it, `a_k/q` being of
//! order 1. At `t <= 1` each `1/σ` takes a factor of `t`,
//! `t/σ = (β/γ) c_c/(q ρ^{7/3})`; past it, over `t^{4n}`, the same integers are
//! a polynomial in `u = 1/t` over `((1 + g) D_u²)^n`, `u²` its lowest power.
//!
//! # Two spin densities
//!
//! **Exchange** is its closed-shell form at `(2ρ_a, 4σ_aa)` and at
//! `(2ρ_b, 4σ_bb)` ([`crate::xc`], the spin scaling), so each channel has its
//! own `x`, and `vsigma_ab = 0`.
//!
//! **Correlation** (`gga_c_pbe.c`) is a function of `ρ = ρ_a + ρ_b`,
//! `ζ = (ρ_a − ρ_b)/ρ` and the total gradient alone, `σ = σ_aa + 2σ_ab + σ_bb`
//! (at or above 0; below it by rounding is 0). Over the modified PW92's
//! `ε(ρ, ζ)` ([`crate::xc::lda`]) and the spin factor
//!
//! `φ(ζ) = [ (1 + ζ)^{2/3} + (1 − ζ)^{2/3} ] / 2`,
//! `φ'(ζ) = [ (1 + ζ)^{−1/3} − (1 − ζ)^{−1/3} ] / 3`,
//!
//! it is `e = ρ (ε + H)`, `H = γφ³ ln(1 + g)`, with `γ` above replaced by
//! `γφ³` in `q` and `y` divided by `φ²`:
//!
//! `a = −ε/(γφ³)`, `q = e^a − 1`, `y = c_c σ/(φ² ρ^{7/3})`,
//! `t = (β/γ) y / q`, `g = q t (1 + t)/D`.
//!
//! So `e = γφ³ ρ M(a, η)` in the `M` and `η = ln y` of the second partials
//! above, whose `M_η` and `M_a` serve here unchanged. With `κ = φ'/φ`,
//!
//! `ρ∂a/∂ρ = −(ρ∂ε/∂ρ)/(γφ³)`,  `∂a/∂ζ = −(∂ε/∂ζ)/(γφ³) − 3κ a`,
//! `ρ∂η/∂ρ = −7/3`,  `∂η/∂ζ = −2κ`,  `σ∂η/∂σ = 1`,
//!
//! and the partials of `e/ρ` and `e` are
//!
//! `C = e/ρ + ρ∂(e/ρ)/∂ρ = e/ρ − M_a ρ∂ε/∂ρ − (7/3) γφ³ M_η`,
//! `Z = ∂(e/ρ)/∂ζ = −M_a ∂ε/∂ζ + γφ³ κ (3E − 2M_η)`,  `E = M − a M_a`,
//! `vrho_a = C + (1 − ζ) Z`,  `vrho_b = C − (1 + ζ) Z`,
//! `vsigma_aa = vsigma_bb = γφ³ ρ M_η/σ`,  `vsigma_ab = 2 vsigma_aa`.
//!
//! - At `t <= 1`, `M = −a + ln(1 + g)` and `M_a = −1 + L_a` with
//!   `L_a = t³ (2 + t)(1 + q)/((1 + g) D²)`, so `E = ln(1 + g) − a L_a`: no
//!   `a` is subtracted from itself, and `E = 0` at `σ = 0`, where every
//!   value is the LDA's, `κ`'s divergence at `ζ → ±1` with it.
//!   `e/ρ = ε + H` is at least a third of `ε` in magnitude.
//! - Once `t > 1`, where `H → −ε`, `M` is taken whole: `q − g = q/D`, so
//!   `M = −ln(1 + q/(D (1 + g)))`, `1/D = u²/D_u`. `E`'s first term is at
//!   most half its second, so it does not cancel.
//!
//! `1 ± ζ` are `2ρ_a/ρ` and `2ρ_b/ρ`. In an empty channel `(1 − ζ)^{−1/3}` is
//! taken as 0 ([`crate::xc`], "An empty channel"): `vrho_b` diverges with it
//! there at any `σ > 0`, and `vrho_a` has the factor `1 − ζ`. At `ζ = 0`,
//! `φ = 1`, `κ = 0` and `∂ε/∂ζ = 0`, and what is left is the closed-shell
//! form.
//!
//! **The second partials of exchange** scale as the first: `2 v2rho2`,
//! `4 v2rhosigma` and `8 v2sigma2` at `(2ρ_a, 4σ_aa)`, 0 across the channels.
//!
//! **The second partials of correlation.** With subscripts partials of
//! `ψ = e/ρ = W M(a, η)`, `W = γφ³`, in `l = ln ρ` and `ζ`, and of `M`, whose
//! are the second partials' above,
//!
//! `a_l = −ε_l/W`,  `a_ζ = −ε_ζ/W − 3κ a`,  `W a_ll = −ε_ll`,
//! `W a_lζ = −ε_lζ − 3κ W a_l`,
//! `W a_ζζ = −ε_ζζ − 6κ W a_ζ − (3φ''/φ + 6κ²) W a`,
//!
//! and in `ψ`'s the terms in `M_a a_l` and `M_a a_ζ` cancel, and `M` and
//! `a M_a` meet in `E` alone:
//!
//! `ψ_l = −M_a ε_l − (7/3) W M_η`,
//! `ψ_ll = −M_a ε_ll + W [ (49/9) M_ηη − (14/3) a_l M_ηa + a_l² M_aa ]`,
//! `ψ_lζ = −M_a ε_lζ + W [ κ ((14/3) M_ηη − 7 M_η) + a_l a_ζ M_aa
//!        − (2κ a_l + (7/3) a_ζ) M_ηa ]`,
//! `ψ_ζζ = −M_a ε_ζζ + W [ κ² (6E − 10 M_η + 4 M_ηη) + a_ζ² M_aa
//!        − 4κ a_ζ M_ηa + (φ''/φ)(3E − 2M_η) ]`,
//! `φ'' = −[ (1 + ζ)^{−4/3} + (1 − ζ)^{−4/3} ] / 9`.
//!
//! `v2rho2` is `ψ`'s as an LDA's is `ε`'s ([`crate::xc::lda`], "The second
//! partials"), and by the total `σ` alone
//!
//! `v2rhosigma_a = (W/σ) [ M_η − (7/3) M_ηη + a_l M_ηa
//!                + (1 − ζ)(3κ M_η − 2κ M_ηη + a_ζ M_ηa) ]`,
//! `v2sigma2 = −(Wρ/σ²)(M_η − M_ηη)`,
//!
//! `v2rhosigma_b` with `−(1 + ζ)` for `1 − ζ`, times 2 for each `σ_ab` in a
//! partial. The two forms in `t` are the closed shell's, their factor
//! `q t/σ = (β/γ) c_c/(φ² ρ^{7/3})`. In an empty channel every negative power
//! of `1 − ζ` is taken as 0, as `κ`'s is. At `σ > 0` that drops what diverges:
//! from `φ''`, `v2rho2_bb` as `(1 − ζ)^{−4/3}` and `v2rho2_ab` as
//! `(1 − ζ)^{−1/3}`, and from `κ`, `v2rhosigma_b`. In a channel
//! short of empty the first may pass the largest f64, and is then 0
//! ([`crate::xc`]).

use std::f64::consts::{LN_2, PI};

use super::{Xc, Xc2, Xc3, XcSpin, XcSpin2, lda, or_zero, spin_scaled, spin_scaled_d2};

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

/// [`exchange`] and its second partials; zeros at `rho <= 0`.
pub fn exchange_d2(rho: f64, sigma: f64) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    let c_x = 1.0 / (4.0 * (3.0 * PI * PI).powf(2.0 / 3.0));
    // e_x = k ρ^{4/3}, whose power underflows before those below overflow.
    let k = -0.75 * (3.0 / PI).cbrt();
    let r13 = rho.cbrt();
    let r43 = rho * r13;
    let r83 = r43 * r43;
    let x_max = PBE_KAPPA / (PBE_MU * c_x);
    let bracket = |f: f64, p1: f64, p2: f64| 4.0 / 9.0 * f + 8.0 / 3.0 * p1 + 64.0 / 9.0 * p2;
    // As in `exchange`: μ x <= κ, then w = κ / (μ x) < 1.
    let (inner, v2rhosigma, v2sigma2) = if sigma <= x_max * r83 {
        let x = if sigma == 0.0 { 0.0 } else { c_x * sigma / r83 };
        let den = PBE_KAPPA + PBE_MU * x;
        let f = 1.0 + PBE_KAPPA * PBE_MU * x / den;
        let df = PBE_MU * PBE_KAPPA * PBE_KAPPA / (den * den);
        let d2f = -2.0 * PBE_MU * df / den;
        (
            bracket(f, x * df, x * x * d2f),
            -k * (4.0 / 3.0 * df + 8.0 / 3.0 * x * d2f) * c_x / r43 / rho,
            k * d2f * c_x / r43 * c_x / r43 / r43,
        )
    } else {
        let w = r43 / sigma * r43 * x_max;
        let f = 1.0 + PBE_KAPPA - PBE_KAPPA * w / (1.0 + w);
        let p1 = PBE_KAPPA * w / ((1.0 + w) * (1.0 + w));
        let p2 = -2.0 * p1 / (1.0 + w);
        (
            bracket(f, p1, p2),
            -k * r13 * (4.0 / 3.0 * p1 + 8.0 / 3.0 * p2) / sigma,
            k * r43 / sigma * p2 / sigma,
        )
    };
    (
        exchange(rho, sigma),
        Xc2 {
            v2rho2: k * inner / (r13 * r13),
            v2rhosigma: or_zero(v2rhosigma),
            v2sigma2: or_zero(v2sigma2),
        },
    )
}

/// The partials of the module doc's `M(a, η)`, with a factor of `q t` taken
/// out of each in `η` once `t <= 1`.
struct MPartials {
    /// `M_η`, over `q t` at `t <= 1`.
    y: f64,
    /// `M_ηη`, the same.
    yy: f64,
    /// `M_ηa`, the same.
    ya: f64,
    /// `M_a`.
    a: f64,
    /// `M_aa`.
    aa: f64,
    /// `M_η − M_ηη`, over `(q t)²` at `t <= 1`.
    curve: f64,
    /// `D`, or `D_u` past `t = 1`.
    d: f64,
    /// `1 + g`.
    g1: f64,
}

impl MPartials {
    /// At `t <= 1`, from `q` and `q t`.
    fn up_to_one(q: f64, qt: f64) -> Self {
        let t = qt / q;
        let d = 1.0 + t + t * t;
        let (d2, d3, d4) = (d * d, d * d * d, d * d * d * d);
        let g = qt * (1.0 + t) / d;
        let (g1, g2) = (1.0 + g, (1.0 + g) * (1.0 + g));
        let s = 4.0 + t * (7.0 + 4.0 * t);
        // t / q × 6 (1 + t) / D³.
        let tq = t / q * 6.0 * (1.0 + t) / d3;
        let y = (1.0 + 2.0 * t) / (d2 * g1);
        MPartials {
            y,
            yy: ((1.0 + t * (3.0 - t * (3.0 + 4.0 * t))) / d3 - qt * t * t * s / d4) / g2,
            ya: (1.0 + q) * t * (tq + t * t * s / d4) / g2,
            a: -((1.0 + t * (2.0 + 3.0 * t)) / d2 + y * g1 * qt) / g1,
            aa: -(1.0 + q)
                * t
                * t
                * (tq + (t * (4.0 + t * (13.0 + t * (16.0 + 9.0 * t))) + qt * t * s) / d4)
                / g2,
            curve: (tq + (1.0 + t * (4.0 + t * (10.0 + t * (12.0 + 6.0 * t)))) / d4) / g2,
            d,
            g1,
        }
    }

    /// At `t > 1`, from `q` and `v = u/q`, `u = 1/t`.
    fn past_one(q: f64, v: f64) -> Self {
        let u = q * v;
        let d = 1.0 + u + u * u;
        let (d2, d3, d4) = (d * d, d * d * d, d * d * d * d);
        let g = q * (1.0 + u) / d;
        let (g1, g2) = (1.0 + g, (1.0 + g) * (1.0 + g));
        let uu = u * u;
        let s = 4.0 + u * (7.0 + 4.0 * u);
        let six = 6.0 * (1.0 + u) / d3;
        let y = q * uu * (2.0 + u) / (d2 * g1);
        MPartials {
            y,
            yy: q * uu * ((u * (u * (u + 3.0) - 3.0) - 4.0) / d3 - q * s / d4) / g2,
            ya: (1.0 + q) * uu * (six + q * s / d4) / g2,
            a: -(uu * (3.0 + u * (2.0 + u)) / d2 + y * g1) / g1,
            aa: -(1.0 + q)
                * (u * v * six + uu * (9.0 + u * (16.0 + u * (13.0 + 4.0 * u)) + q * s) / d4)
                / g2,
            curve: q * uu * (six + q * (6.0 + u * (12.0 + u * (10.0 + u * (4.0 + u)))) / d4) / g2,
            d,
            g1,
        }
    }
}

/// [`correlation`] and its second partials; zeros at `rho <= 0`.
pub fn correlation_d2(rho: f64, sigma: f64) -> (Xc, Xc2) {
    if rho <= 0.0 {
        return <(Xc, Xc2)>::default();
    }
    let (eps, deps, d2eps) = lda::pw92_log_partials(rho, lda::PW_MOD_A);
    let (a1, a2) = (-deps / PBE_GAMMA, -d2eps / PBE_GAMMA);
    let c_c = PI / (16.0 * (3.0 * PI * PI).cbrt());
    let r43 = rho * rho.cbrt();
    let r73 = rho * r43;
    let bg = PBE_BETA / PBE_GAMMA;
    let q = (-eps / PBE_GAMMA).exp_m1();
    // v2rho2 ρ/γ from (M_η, M_ηη, M_ηa, M_a, M_aa).
    let bracket = |[me, mee, mea, ma, maa]: [f64; 5]| {
        49.0 / 9.0 * mee - 7.0 / 3.0 * me - 14.0 / 3.0 * a1 * mea + a1 * a1 * maa + (a1 + a2) * ma
    };
    let (inner, v2rhosigma, v2sigma2) = if sigma <= q * r73 / (bg * c_c) {
        // t <= 1; past ρ^{7/3}'s underflow only σ = 0 is here, and t = 0.
        let qt = if sigma == 0.0 {
            0.0
        } else {
            bg * (c_c * sigma / r73)
        };
        // qt / σ.
        let slope = bg * c_c / r73;
        let m = MPartials::up_to_one(q, qt);
        (
            bracket([qt * m.y, qt * m.yy, qt * m.ya, m.a, m.aa]),
            PBE_GAMMA * (m.y - 7.0 / 3.0 * m.yy + a1 * m.ya) * slope,
            -PBE_GAMMA * m.curve * rho * slope * slope,
        )
    } else {
        // t > 1: in u = 1/t < 1, and v = u/q; σ > 0 here.
        let m = MPartials::past_one(q, r43 / sigma * rho / (bg * c_c));
        (
            bracket([m.y, m.yy, m.ya, m.a, m.aa]),
            PBE_GAMMA * (m.y - 7.0 / 3.0 * m.yy + a1 * m.ya) / sigma,
            -PBE_GAMMA * (rho / sigma) * m.curve / sigma,
        )
    };
    (
        correlation(rho, sigma),
        Xc2 {
            v2rho2: PBE_GAMMA * inner / rho,
            v2rhosigma: or_zero(v2rhosigma),
            v2sigma2: or_zero(v2sigma2),
        },
    )
}

/// [`exchange_d2`] and the third partials; zeros at `rho <= 0`.
pub fn exchange_d3(rho: f64, sigma: f64) -> (Xc, Xc2, Xc3) {
    if rho <= 0.0 {
        return <(Xc, Xc2, Xc3)>::default();
    }
    let c_x = 1.0 / (4.0 * (3.0 * PI * PI).powf(2.0 / 3.0));
    let k = -0.75 * (3.0 / PI).cbrt();
    let r13 = rho.cbrt();
    let r43 = rho * r13;
    let r83 = r43 * r43;
    let x_max = PBE_KAPPA / (PBE_MU * c_x);
    let bracket = |f: f64, p1: f64, p2: f64, p3: f64| {
        -(8.0 * f + 272.0 * p1 + 1344.0 * p2 + 512.0 * p3) / 27.0
    };
    // As in `exchange`: μ x <= κ, then w = κ / (μ x) < 1.
    let (inner, v3rho2sigma, v3rhosigma2, v3sigma3) = if sigma <= x_max * r83 {
        let x = if sigma == 0.0 { 0.0 } else { c_x * sigma / r83 };
        let den = PBE_KAPPA + PBE_MU * x;
        let f = 1.0 + PBE_KAPPA * PBE_MU * x / den;
        let df = PBE_MU * PBE_KAPPA * PBE_KAPPA / (den * den);
        let d2f = -2.0 * PBE_MU * df / den;
        let d3f = -3.0 * PBE_MU * d2f / den;
        let (xd2, xd3) = (x * d2f, x * d3f);
        (
            bracket(f, x * df, x * xd2, x * x * xd3),
            k * 4.0 / 9.0 * (7.0 * df + 38.0 * xd2 + 16.0 * x * xd3) * c_x / r43 / rho / rho,
            -k * 4.0 / 3.0 * (3.0 * d2f + 2.0 * xd3) * c_x / r43 * c_x / r83 / rho,
            k * d3f * c_x / r43 * c_x / r83 * c_x / r83,
        )
    } else {
        let w = r43 / sigma * r43 * x_max;
        let f = 1.0 + PBE_KAPPA - PBE_KAPPA * w / (1.0 + w);
        let p1 = PBE_KAPPA * w / ((1.0 + w) * (1.0 + w));
        let p2 = -2.0 * p1 / (1.0 + w);
        let p3 = -3.0 * p2 / (1.0 + w);
        (
            bracket(f, p1, p2, p3),
            k * 4.0 / 9.0 * (7.0 * p1 + 38.0 * p2 + 16.0 * p3) / sigma / (r13 * r13),
            -k * r13 * 4.0 / 3.0 * (3.0 * p2 + 2.0 * p3) / sigma / sigma,
            k * r43 / sigma * p3 / sigma / sigma,
        )
    };
    let (xc, xc2) = exchange_d2(rho, sigma);
    (
        xc,
        xc2,
        Xc3 {
            v3rho3: or_zero(k * inner / (r13 * r13) / rho),
            v3rho2sigma: or_zero(v3rho2sigma),
            v3rhosigma2: or_zero(v3rhosigma2),
            v3sigma3: or_zero(v3sigma3),
        },
    )
}

/// A partial of the module doc's `M`, of order `n`, as its integers `c_ij`:
/// for each power `i` of `q`, the lowest power of `t` and the coefficients from
/// there up.
struct Numerator {
    order: i32,
    rows: &'static [(i32, i32, &'static [f64])],
}

/// Named by its derivatives, `E` for `η` and `A` for `a`.
const M_E: Numerator = Numerator {
    order: 1,
    rows: &[(1, 1, &[1.0, 2.0])],
};
const M_A: Numerator = Numerator {
    order: 1,
    rows: &[(1, 0, &[-1.0, -2.0, -3.0]), (2, 1, &[-1.0, -2.0])],
};
const M_EE: Numerator = Numerator {
    order: 2,
    rows: &[
        (1, 1, &[1.0, 4.0, 1.0, -4.0, -7.0, -4.0]),
        (2, 4, &[-4.0, -7.0, -4.0]),
    ],
};
const M_EA: Numerator = Numerator {
    order: 2,
    rows: &[(1, 3, &[6.0, 12.0, 12.0, 6.0]), (2, 4, &[4.0, 7.0, 4.0])],
};
const M_AA: Numerator = Numerator {
    order: 2,
    rows: &[
        (1, 3, &[-6.0, -12.0, -12.0, -6.0]),
        (2, 3, &[-4.0, -13.0, -16.0, -9.0]),
        (3, 4, &[-4.0, -7.0, -4.0]),
    ],
};
/// `C₂`.
const M_C2: Numerator = Numerator {
    order: 2,
    rows: &[
        (1, 3, &[-6.0, -12.0, -12.0, -6.0]),
        (2, 2, &[-1.0, -4.0, -10.0, -12.0, -6.0]),
    ],
};
const M_EEE: Numerator = Numerator {
    order: 3,
    rows: &[
        (
            1,
            1,
            &[1.0, 6.0, -6.0, -48.0, -93.0, -96.0, -42.0, 6.0, 21.0, 8.0],
        ),
        (
            2,
            2,
            &[-1.0, -6.0, -41.0, -100.0, -117.0, -56.0, 20.0, 42.0, 16.0],
        ),
        (3, 5, &[-8.0, -21.0, -14.0, 14.0, 21.0, 8.0]),
    ],
};
const M_EEA: Numerator = Numerator {
    order: 3,
    rows: &[
        (1, 3, &[18.0, 60.0, 90.0, 72.0, 6.0, -36.0, -36.0, -12.0]),
        (2, 4, &[22.0, 63.0, 66.0, 7.0, -54.0, -57.0, -20.0]),
        (3, 5, &[8.0, 21.0, 14.0, -14.0, -21.0, -8.0]),
    ],
};
const M_EAA: Numerator = Numerator {
    order: 3,
    rows: &[
        (1, 3, &[-18.0, -60.0, -90.0, -72.0, -6.0, 36.0, 36.0, 12.0]),
        (
            2,
            3,
            &[-12.0, -66.0, -132.0, -126.0, -18.0, 78.0, 84.0, 30.0],
        ),
        (3, 4, &[-20.0, -69.0, -90.0, -33.0, 54.0, 69.0, 26.0]),
        (4, 5, &[-8.0, -21.0, -14.0, 14.0, 21.0, 8.0]),
    ],
};
const M_AAA: Numerator = Numerator {
    order: 3,
    rows: &[
        (1, 3, &[24.0, 84.0, 144.0, 150.0, 84.0, 18.0, -12.0, -6.0]),
        (
            2,
            3,
            &[30.0, 144.0, 294.0, 342.0, 204.0, 30.0, -48.0, -24.0],
        ),
        (3, 3, &[8.0, 81.0, 222.0, 294.0, 180.0, -12.0, -86.0, -39.0]),
        (4, 4, &[16.0, 72.0, 116.0, 70.0, -39.0, -71.0, -29.0]),
        (5, 5, &[8.0, 21.0, 14.0, -14.0, -21.0, -8.0]),
    ],
};
/// `M_ηηa − M_ηa`.
const M_C2A: Numerator = Numerator {
    order: 3,
    rows: &[
        (1, 3, &[12.0, 36.0, 36.0, -6.0, -72.0, -90.0, -60.0, -18.0]),
        (2, 4, &[12.0, 24.0, -12.0, -90.0, -132.0, -96.0, -30.0]),
        (3, 5, &[4.0, 6.0, -12.0, -40.0, -36.0, -12.0]),
    ],
};
/// `C₃`.
const M_C3: Numerator = Numerator {
    order: 3,
    rows: &[
        (1, 3, &[-6.0, -12.0, 18.0, 84.0, 150.0, 144.0, 84.0, 24.0]),
        (2, 4, &[6.0, 48.0, 156.0, 270.0, 276.0, 168.0, 48.0]),
        (3, 3, &[2.0, 12.0, 36.0, 76.0, 120.0, 132.0, 84.0, 24.0]),
    ],
};

/// A point of the module doc's `(q, t)`, `t` as itself up to 1 and as
/// `u = 1/t` past it.
struct MPoint {
    q: f64,
    /// `t`, or `u`.
    small: f64,
    past_one: bool,
    /// `(1 + g) D²`, or `(1 + g) D_u²`.
    den: f64,
}

impl MPoint {
    fn new(q: f64, small: f64, past_one: bool) -> Self {
        let d = 1.0 + small + small * small;
        // g = q t (1 + t)/D = q (1 + u)/D_u.
        let g = q * (1.0 + small) / d * if past_one { 1.0 } else { small };
        MPoint {
            q,
            small,
            past_one,
            den: (1.0 + g) * d * d,
        }
    }

    /// `Σ_ij c_ij q^i t^j / ((1 + g) D²)^n`, over `t^over` at `t <= 1`.
    fn value(&self, m: &Numerator, over: i32) -> f64 {
        let horner = |low: i32, up: &mut dyn Iterator<Item = &f64>| {
            self.small.powi(low) * up.fold(0.0, |sum, c| sum * self.small + c)
        };
        let rows = m.rows.iter().map(|&(i, low, c)| {
            let in_t = if self.past_one {
                let top = low + c.len() as i32 - 1;
                horner(4 * m.order - top, &mut c.iter())
            } else {
                horner(low - over, &mut c.iter().rev())
            };
            self.q.powi(i) * in_t
        });
        rows.sum::<f64>() / self.den.powi(m.order)
    }
}

/// [`correlation_d2`] and the third partials; zeros at `rho <= 0`.
pub fn correlation_d3(rho: f64, sigma: f64) -> (Xc, Xc2, Xc3) {
    if rho <= 0.0 {
        return <(Xc, Xc2, Xc3)>::default();
    }
    let [eps, logs @ ..] = lda::pw92_log_partials_d3(rho, lda::PW_MOD_A);
    let c_c = PI / (16.0 * (3.0 * PI * PI).cbrt());
    let r43 = rho * rho.cbrt();
    let r73 = rho * r43;
    let bg = PBE_BETA / PBE_GAMMA;
    let q = (-eps / PBE_GAMMA).exp_m1();
    // t <= 1; past ρ^{7/3}'s underflow only σ = 0 is here, and t = 0.
    let past_one = sigma > q * r73 / (bg * c_c);
    let small = if past_one {
        q * (r43 / sigma * rho / (bg * c_c))
    } else if sigma == 0.0 {
        0.0
    } else {
        bg * (c_c * sigma / r73) / q
    };
    let m = MPoint::new(q, small, past_one);
    // The module doc's a₁, a₂, a₃ over q, whose powers the tables carry.
    let [a1, a2, a3] = logs.map(|l| -l / PBE_GAMMA / q);
    let q1 = 1.0 + q;
    let rho3 = -343.0 / 27.0 * m.value(&M_EEE, 0)
        + 7.0 / 3.0 * m.value(&M_E, 0)
        + (a3 - a1) * m.value(&M_A, 0)
        + q1 * (49.0 / 3.0 * a1 * m.value(&M_EEA, 0) - 7.0 * a1 * a1 * m.value(&M_EAA, 0)
            + a1 * a1 * a1 * m.value(&M_AAA, 0)
            + 3.0 * a1 * a2 * m.value(&M_AA, 0)
            - 7.0 * a2 * m.value(&M_EA, 0));
    let rho2sigma = 49.0 / 9.0 * m.value(&M_EEE, 1) - 7.0 / 3.0 * m.value(&M_EE, 1)
        + q1 * (a1 * a1 * m.value(&M_EAA, 1) - 14.0 / 3.0 * a1 * m.value(&M_EEA, 1)
            + (a1 + a2) * m.value(&M_EA, 1));
    let (c2, c3) = (m.value(&M_C2, 2), m.value(&M_C3, 2));
    let rhosigma2 = c2 + q1 * a1 * m.value(&M_C2A, 2) - 7.0 / 3.0 * (c3 + 2.0 * c2);
    let sigma3 = m.value(&M_C3, 3);
    // Each 1/σ, with the factor of t `over` took out at t <= 1.
    let by_sigma = |v: f64| {
        if past_one {
            v / sigma
        } else {
            v * (bg * c_c / r73 / q)
        }
    };
    let (xc, xc2) = correlation_d2(rho, sigma);
    (
        xc,
        xc2,
        Xc3 {
            v3rho3: or_zero(PBE_GAMMA * rho3 / rho / rho),
            v3rho2sigma: or_zero(by_sigma(PBE_GAMMA * rho2sigma) / rho),
            v3rhosigma2: or_zero(by_sigma(by_sigma(PBE_GAMMA * rhosigma2))),
            v3sigma3: or_zero(by_sigma(by_sigma(by_sigma(PBE_GAMMA * sigma3)) * rho)),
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

/// What spin-polarised correlation takes from the densities alone: the LDA
/// it is built on and the spin factor, in the module doc's symbols.
struct SpinBase {
    p: lda::Polarization,
    lda: lda::SpinEps,
    /// `φ`.
    phi: f64,
    /// `κ = φ'/φ`, an empty channel's `(1 − ζ)^{−1/3}` 0.
    kappa: f64,
    /// `γφ³`.
    gamma: f64,
    /// `a = −ε/(γφ³)`.
    a: f64,
    /// `q = e^a − 1`.
    q: f64,
}

impl SpinBase {
    /// Over the LDA's value at `p`.
    fn new(p: lda::Polarization, lda: lda::SpinEps) -> Self {
        let (up, down) = (p.up.cbrt(), p.down.cbrt());
        let inverse = |root: f64| if root > 0.0 { 1.0 / root } else { 0.0 };
        let phi = 0.5 * (up * up + down * down);
        let gamma = PBE_GAMMA * phi * phi * phi;
        let a = -lda.eps / gamma;
        SpinBase {
            p,
            lda,
            phi,
            kappa: (inverse(up) - inverse(down)) / (3.0 * phi),
            gamma,
            a,
            q: a.exp_m1(),
        }
    }
}

/// [`correlation`], spin-polarised, at a point [`super::Functional::eval_spin`]
/// has emptied the channels of.
pub(crate) fn correlation_spin(rho: [f64; 2], [aa, ab, bb]: [f64; 3]) -> XcSpin {
    let p = lda::Polarization::new(rho);
    let SpinBase {
        p,
        lda,
        phi,
        kappa,
        gamma,
        a,
        q,
    } = SpinBase::new(p, lda::pw92_mod_spin_eps(p));
    // Summed so that the two channels may be exchanged to the bit.
    let sigma = (aa + bb + 2.0 * ab).max(0.0);
    let c_c = PI / (16.0 * (3.0 * PI * PI).cbrt());
    let phi2 = phi * phi;
    // ρ^{4/3} and ρ^{7/3}; either may underflow.
    let r43 = p.rho * p.rho.cbrt();
    let r73 = p.rho * r43;
    let bg = PBE_BETA / PBE_GAMMA;
    // e/ρ, M_η, M_a, E and vsigma; as in `correlation`, t <= 1, then
    // u = 1/t < 1.
    let (per_rho, me, ma, excess, vsigma) = if sigma <= q * phi2 * r73 / (bg * c_c) {
        // q t and t; past ρ^{7/3}'s underflow (or at q = 0) only σ = 0 is
        // here.
        let (qt, t) = if sigma == 0.0 {
            (0.0, 0.0)
        } else {
            let qt = bg * (c_c * sigma / r73) / phi2;
            (qt, qt / q)
        };
        let d = 1.0 + t + t * t;
        let g = qt * (1.0 + t) / d;
        let den = (1.0 + g) * d * d;
        // M_η over q t, and L_a.
        let slope = (1.0 + 2.0 * t) / den;
        let la = t * t * t * (2.0 + t) * (1.0 + q) / den;
        let l = g.ln_1p();
        let me = qt * slope;
        // γφ³ ρ (q t/σ) = φ β c_c / ρ^{4/3}; past ρ^{4/3}'s underflow,
        // σ = 0's ρ^{−4/3} is no f64 (module doc).
        let vsigma = if r43 < f64::MIN_POSITIVE {
            0.0
        } else {
            phi * PBE_BETA * slope * c_c / r43
        };
        let ma = -(1.0 + t * (2.0 + 3.0 * t)) / den - me;
        (lda.eps + gamma * l, me, ma, l - a * la, vsigma)
    } else {
        // σ > 0 here.
        let u = q * (r43 / sigma * p.rho) * phi2 / (bg * c_c);
        let d = 1.0 + u + u * u;
        let g = q * (1.0 + u) / d;
        let den = (1.0 + g) * d * d;
        let uu = u * u;
        let me = q * uu * (2.0 + u) / den;
        let ma = -uu * (3.0 + u * (2.0 + u)) / den - me;
        let m = -(q * uu / (d * (1.0 + g))).ln_1p();
        // ρ/σ is finite wherever t > 1.
        (gamma * m, me, ma, m - a * ma, p.rho / sigma * gamma * me)
    };
    let common = per_rho - ma * lda.rho_drho - 7.0 / 3.0 * gamma * me;
    let dzeta = -ma * lda.dzeta + gamma * kappa * (3.0 * excess - 2.0 * me);
    XcSpin {
        e: p.rho * per_rho,
        vrho: [common + p.down * dzeta, common - p.up * dzeta],
        vsigma: [vsigma, 2.0 * vsigma, vsigma],
    }
}

/// [`correlation_spin`] and its second partials.
pub(crate) fn correlation_spin_d2(rho: [f64; 2], sigma: [f64; 3]) -> (XcSpin, XcSpin2) {
    let p = lda::Polarization::new(rho);
    let lda::SpinEps2 {
        first,
        rho_drho2,
        rho_drho_dzeta,
        dzeta2,
    } = lda::pw92_mod_spin_eps_d2(p);
    let SpinBase {
        phi,
        kappa,
        gamma,
        a,
        q,
        ..
    } = SpinBase::new(p, first);
    let [aa, ab, bb] = sigma;
    let total = (aa + bb + 2.0 * ab).max(0.0);
    let c_c = PI / (16.0 * (3.0 * PI * PI).cbrt());
    let phi2 = phi * phi;
    let r43 = p.rho * p.rho.cbrt();
    let r73 = p.rho * r43;
    let bg = PBE_BETA / PBE_GAMMA;
    // a's partials, in l = ln ρ and in ζ.
    let a_l = -first.rho_drho / gamma;
    let a_z = -first.dzeta / gamma - 3.0 * kappa * a;
    // v2rhosigma's sums, σ v2rhosigma_a_aa = γφ³ (both + (1 − ζ) turn), from
    // (M_η, M_ηη, M_ηa).
    let mixed = |y: f64, yy: f64, ya: f64| {
        (
            y - 7.0 / 3.0 * yy + a_l * ya,
            3.0 * kappa * y - 2.0 * kappa * yy + a_z * ya,
        )
    };
    // The partials M_η, M_ηη, M_ηa, M_a and M_aa, E, `mixed` with its factor
    // of 1/σ as a slope over a divisor, and v2sigma2; as in
    // `correlation_d2`, t <= 1, then u = 1/t < 1.
    let ([y, yy, ya, ma, maa], excess, (both, turn), (slope, by), v2sigma2) =
        if total <= q * phi2 * r73 / (bg * c_c) {
            let qt = if total == 0.0 {
                0.0
            } else {
                bg * (c_c * total / r73) / phi2
            };
            let slope = bg * c_c / r73 / phi2;
            let m = MPartials::up_to_one(q, qt);
            let t = qt / q;
            let la = t * t * t * (2.0 + t) * (1.0 + q) / (m.g1 * m.d * m.d);
            (
                [qt * m.y, qt * m.yy, qt * m.ya, m.a, m.aa],
                (qt * (1.0 + t) / m.d).ln_1p() - a * la,
                mixed(m.y, m.yy, m.ya),
                (slope, 1.0),
                -gamma * m.curve * p.rho * slope * slope,
            )
        } else {
            let v = r43 / total * p.rho * phi2 / (bg * c_c);
            let m = MPartials::past_one(q, v);
            let u = q * v;
            (
                [m.y, m.yy, m.ya, m.a, m.aa],
                -(q * u * u / (m.d * m.g1)).ln_1p() - a * m.a,
                mixed(m.y, m.yy, m.ya),
                (1.0, total),
                -gamma * (p.rho / total) * m.curve / total,
            )
        };
    // e/ρ's partials in ln ρ and ζ, but for φ''.
    let k2 = kappa * kappa;
    let per_rho = lda::SpinEps2 {
        first: lda::SpinEps {
            rho_drho: -ma * first.rho_drho - 7.0 / 3.0 * gamma * y,
            ..first
        },
        rho_drho2: -ma * rho_drho2
            + gamma * (49.0 / 9.0 * yy - 14.0 / 3.0 * a_l * ya + a_l * a_l * maa),
        rho_drho_dzeta: -ma * rho_drho_dzeta
            + gamma
                * (kappa * (14.0 / 3.0 * yy - 7.0 * y) + a_l * a_z * maa
                    - (2.0 * kappa * a_l + 7.0 / 3.0 * a_z) * ya),
        dzeta2: -ma * dzeta2
            + gamma
                * (k2 * (6.0 * excess - 10.0 * y + 4.0 * yy) + a_z * a_z * maa
                    - 4.0 * kappa * a_z * ya),
    };
    // φ''s term, γφ² φ'' (3E − 2M_η), into (1 − ζ)², −(1 + ζ)(1 − ζ) and
    // (1 + ζ)². The factors go in one at a time: (1 − ζ)^{−4/3} may overflow.
    let bend = -PBE_GAMMA * phi2 * (3.0 * excess - 2.0 * y) / 9.0;
    let power = |x: f64| {
        let r = x.cbrt();
        if r == 0.0 { 0.0 } else { 1.0 / (r * r) }
    };
    let (of_up, of_down) = (power(p.up), power(p.down));
    let square = |x: f64| bend * (x * of_up) * (x * of_up) + bend * (x * of_down) * (x * of_down);
    let cross = (p.up * of_up) * (p.down * of_up) + (p.up * of_down) * (p.down * of_down);
    let bends = [square(p.down), -bend * cross, square(p.up)];
    let smooth = per_rho.xc2(p).v2rho2;
    // v2rhosigma along σ_aa and σ_bb; along σ_ab it is twice that.
    let up_aa = gamma * (both + p.down * turn) * slope / by;
    let down_aa = gamma * (both - p.up * turn) * slope / by;
    (
        correlation_spin(rho, sigma),
        XcSpin2 {
            v2rho2: std::array::from_fn(|i| or_zero(smooth[i] + bends[i] / p.rho)),
            v2rhosigma: [up_aa, 2.0 * up_aa, up_aa, down_aa, 2.0 * down_aa, down_aa].map(or_zero),
            v2sigma2: [1.0, 2.0, 1.0, 4.0, 2.0, 1.0].map(|w| or_zero(w * v2sigma2)),
        },
    )
}
