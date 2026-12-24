//! r2SCAN exchange and correlation, unpolarised: each a function of `ρ`, `σ = |∇ρ|²` and `τ`,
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
//!
//! **Correlation** (`mgga_c_r2scan.c`, `MGGA_C_R2SCAN`, its switch's own
//! `c_i`, `c₂ = 1.5`, `d = 0.7`), at `ζ = 0`:
//!
//! `e = ρ [ ε₁ + f(α)(ε₀ − ε₁) ]`,  `ε_i = ε_i^L + γ_i ln(1 + w_i (1 − g_i))`,
//! `w_i = exp(−ε_i^L/γ_i) − 1`,  `g_i = (1 + 4 Y_i)^{−1/4}`,
//!
//! - `ε₀`, one orbital's: `ε₀^L = −b₁/(1 + b₂ √r_s + b₃ r_s)`, `γ₀ = b₁`,
//!   `Y₀ = χ_∞ p`;
//! - `ε₁`: `ε₁^L` the modified PW92's ([`crate::xc::lda`]),
//!   `γ₁ = γ = (1 − ln 2)/π²`, and `Y₁ = Y/w₁`,
//!   `Y = (β(ρ)/γ) c_c σ/ρ^{7/3} − K(ρ) p exp(−p²/d_p⁴)`, PBE's `t²`
//!   ([`crate::xc::pbe`]) with
//!   `β = 0.06672455060314922 (1 + 0.1 r_s)/(1 + 0.1778 r_s)`, and
//!   `K = f'(1)/(27γ) [ 20 r_s∂(ε₀^L − ε₁^L)/∂r_s − 45η (ε₀^L − ε₁^L) ]`.
//!
//! `f'(1) = Σ_i i c_i`, as libxc sums it. At large `s` `g_i → 0` and
//! `ε_i → 0`, so `ε_i` is summed as
//!
//! `ε_i = γ_i ln(1 − v_i g_i)`,  `v_i = w_i/(1 + w_i) = 1 − exp(ε_i^L/γ_i)`,
//!
//! in which `ε_i^L` is no term to cancel, and with it
//!
//! `dε_i = [ (1 − v_i) g_i dε_i^L − γ_i v_i dg_i ]/(1 − v_i g_i)`,
//! `dg_i = −g_i dY_i/(1 + 4Y_i)`,
//! `dY₁ = dY/w₁ + Y₁ dε₁^L/(γ v₁)`.
//!
//! With `L = ρ∂/∂ρ = −(1/3) r_s∂/∂r_s`, `P = exp(−p²/d_p⁴) (1 − 2p²/d_p⁴)`,
//! `LK = f'(1)/(27γ) [ −60 L² − 45η L ](ε₀^L − ε₁^L)`,
//!
//! `LY = [ (Lβ)/γ − (7/3) β/γ ] c_c σ/ρ^{7/3} − (LK) p e^{−p²/d_p⁴}
//!      + (8/3) K p P`,
//! `∂Y/∂σ = (β/γ) c_c/ρ^{7/3} − K P p/σ`,
//!
//! and with `D = ε₀ − ε₁`,
//! `vrho = e/ρ + L ε₁ + f L(D) + f' D ρ∂α/∂ρ`,
//! `vsigma = ρ [ ∂ε₁/∂σ + f ∂D/∂σ + f' D ∂α/∂σ ]`,  `vtau = ρ f' D/Q`.

use std::f64::consts::{LN_2, PI};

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

// mgga_c_r2scan.mpl, and mgga_c_scan.mpl's constants.
const C_C2: f64 = 1.5;
const C_D: f64 = 0.7;
const GAMMA: f64 = (1.0 - LN_2) / (PI * PI);
const BETA: [f64; 3] = [0.06672455060314922, 0.1, 0.1778];
const B: [f64; 3] = [0.0285764, 0.0889, 0.125541];
const CHI_INFTY: f64 = 0.12802585262625815;

/// mgga_c_rscan.mpl's switch, `c_0` first.
const C_SWITCH: [f64; 8] = [
    1.0,
    -0.64,
    -0.4352,
    -1.535685604549,
    3.061560252175,
    -1.915710236206,
    0.516884468372,
    -0.051848879792,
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

/// `ε_i` and its derivatives along ρ (`ρ∂/∂ρ`) and σ, from `γ_i`,
/// `ε_i^L` and `ρ∂ε_i^L/∂ρ`, and `Y_i` and its two (the module doc).
fn gradient_corrected(gamma: f64, [eps, deps]: [f64; 2], [y, y_rho, y_s]: [f64; 3]) -> [f64; 3] {
    let v = -(eps / gamma).exp_m1();
    let g = (1.0 + 4.0 * y).powf(-0.25);
    let dg = |dy: f64| -g / (1.0 + 4.0 * y) * dy;
    let left = 1.0 - v * g;
    let along = |deps: f64, dy: f64| ((1.0 - v) * g * deps - gamma * v * dg(dy)) / left;
    [
        gamma * (-v * g).ln_1p(),
        along(deps, y_rho),
        along(0.0, y_s),
    ]
}

/// r2SCAN correlation, libxc's `MGGA_C_R2SCAN`.
pub(crate) fn correlation(rho: f64, sigma: f64, tau: f64) -> XcTau {
    let Point {
        p,
        p_s,
        alpha,
        dalpha,
    } = Point::new(rho, sigma, tau);
    let (f, df) = switch(alpha, C_SWITCH, C_C2, C_D);
    let rs = (3.0 / (4.0 * PI * rho)).cbrt();

    // Each LDA's ε, Lε and L²ε.
    let (eps, deps, d2eps) = lda::pw92_log_partials(rho, lda::PW_MOD_A);
    let (half, whole) = (B[1] * rs.sqrt(), B[2] * rs);
    let den = 1.0 + half + whole;
    let (den1, den2) = (0.5 * half + whole, 0.25 * half + whole);
    let eps0 = -B[0] / den;
    let deps0 = eps0 * den1 / den / 3.0;
    let d2eps0 = -eps0 * (den2 / den - 2.0 * (den1 / den) * (den1 / den)) / 9.0;

    let steep: f64 = (0..).zip(C_SWITCH).map(|(n, c)| f64::from(n) * c).sum();
    let of_k = steep / (27.0 * GAMMA);
    let [d0, d1, d2] = [eps0 - eps, deps0 - deps, d2eps0 - d2eps];
    let k = of_k * (-60.0 * d1 - 45.0 * ETA * d0);
    let k_rho = of_k * (-60.0 * d2 - 45.0 * ETA * d1);
    let [b0, b1, b2] = BETA;
    let bg = b0 * (1.0 + b1 * rs) / (1.0 + b2 * rs) / GAMMA;
    let bg_rho = b0 * (b2 - b1) * rs / ((1.0 + b2 * rs) * (1.0 + b2 * rs)) / GAMMA / 3.0;
    let c_c = PI / (16.0 * (3.0 * PI * PI).cbrt());
    let t_s = c_c / (rho * rho * rho.cbrt());
    let tt = t_s * sigma;
    let pp = p * p / DP2.powi(4);
    let damp = (-pp).exp();
    let slope = damp * (1.0 - 2.0 * pp);
    let y = bg * tt - k * p * damp;
    let y_rho = (bg_rho - 7.0 / 3.0 * bg) * tt - k_rho * p * damp + 8.0 / 3.0 * k * p * slope;
    let y_s = bg * t_s - k * slope * p_s;
    let w = (-eps / GAMMA).exp_m1();
    let v = w / (1.0 + w);
    let y1 = y / w;

    let [e1, e1_rho, e1_s] = gradient_corrected(
        GAMMA,
        [eps, deps],
        [y1, y_rho / w + y1 * deps / (GAMMA * v), y_s / w],
    );
    let [e0, e0_rho, e0_s] = gradient_corrected(
        B[0],
        [eps0, deps0],
        [CHI_INFTY * p, -8.0 / 3.0 * CHI_INFTY * p, CHI_INFTY * p_s],
    );
    let apart = e0 - e1;
    let along = |e1: f64, e0: f64, dalpha: f64| e1 + f * (e0 - e1) + df * apart * dalpha;
    let per_rho = e1 + f * apart;
    XcTau {
        e: rho * per_rho,
        vrho: per_rho + along(e1_rho, e0_rho, dalpha[0]),
        vsigma: rho * along(e1_s, e0_s, dalpha[1]),
        vtau: rho * df * apart * dalpha[2],
    }
}
