//! TPSS exchange and correlation, unpolarised: each a function of `ρ`, `σ = |∇ρ|²` and `τ`,
//! returning `e` and its three first partials in closed form
//! ([`crate::xc`]). It is given `ρ > 0`, `τ >= 0` and `0 <= σ <= 8ρτ`
//! ([`crate::xc`], "A meta-GGA").
//!
//! The constants are libxc 7.0.0's, cited by its source file, so its values
//! are met to rounding (`tests/xc_tpss.rs`).
//!
//! **Exchange** (`mgga_x_tpss.c`, `MGGA_X_TPSS`, `κ = 0.804`, `μ = 0.21951`,
//! `b = 0.40`, `c = 1.59096`, `e = 1.537`, called `h` here, `μ_GE = 10/81`).
//! In
//!
//! `p = s² = c_x σ/ρ^{8/3}`,  `c_x = 1/(4 (3π²)^{2/3})`,
//! `z = τ_W/τ`,  `τ_W = σ/(8ρ)`,
//! `α = (τ − τ_W)/τ_unif`,  `τ_unif = (3/10)(3π²)^{2/3} ρ^{5/3}`,
//!
//! and over Slater's `e_x(ρ)` ([`crate::xc::lda`]),
//!
//! `e = e_x F`,  `F = 1 + κX/(κ + X)`,  `X = N/D`,  `D = (1 + √h p)²`,
//!
//! `N = [μ_GE + c z²/(1 + z²)²] p + (146/2025) q² − (73/405) q r
//!    + (μ_GE²/κ) p² + (18/25) √h μ_GE z² + h μ p³`,
//! `q = (9/20)(α − 1)/√(1 + bα(α − 1)) + (2/3) p`,
//! `r = √[ ((3z/5)² + p²)/2 ]`.
//!
//! **The partials** are one directional derivative of `F`, along a change
//! `(dp, dz, dr, dα)` of the four variables above, taken three times:
//!
//! | | `dp` | `dz` | `dr` | `dα` |
//! | --- | --- | --- | --- | --- |
//! | `∂/∂ρ` | `−(8/3) p/ρ` | `−z/ρ` | `−[(4/3) p² + (9/50) z²]/(rρ)` | `(5/3)(p − α)/ρ` |
//! | `∂/∂σ` | `p/σ` | `z/σ` | `r/σ` | `−(5/3) p/σ` |
//! | `∂/∂τ` | 0 | `−z/τ` | `−(9/50) z²/(rτ)` | `1/τ_unif` |
//!
//! `dq = (9/20)[1 + b(α − 1)/2]/(1 + bα(α − 1))^{3/2} dα + (2/3) dp`.
//!
//! **No term is a 0/0.** `p/σ` and `z/σ` are `c_x/ρ^{8/3}` and `1/(8ρτ)`, and
//! `r`, a square root, is linear in `σ`, so `r/σ` is the root over those two
//! and `vsigma` has its limit at `σ = 0`, where the other two `dr` are 0. At
//! `τ = 0`, where `σ` is 0 too, `z` is taken as 0, as at every other
//! `σ = 0`.
//!
//! **Correlation** (`mgga_c_tpss.c`, `MGGA_C_TPSS`, `d = 2.8`, `C = 0.53`, the
//! unpolarised `C(ζ, ξ)`, and PBE's own `β`). Over PBE correlation
//! ([`crate::xc::pbe`]), as energies per volume: `A = ρ ε(ρ, σ)`, the
//! unpolarised one, and `B = max(A, P)`, `P` what the two spins'
//! `ρ_s ε(ρ_s, 0, σ_ss)` sum to, each spin alone and so fully polarised,
//! twice the spin-polarised form at `ρ_a = ρ/2`, `σ_aa = σ/4`:
//!
//! `R = (1 + C z²) A − (1 + C) z² B`,  `e = R (1 + d z³ R/ρ)`.
//!
//! `B`'s partials are the larger one's, which jump where the two cross. With
//! `G = 1 + 2 d z³ R/ρ = ∂e/∂R`, and at fixed `z`
//!
//! `R_x = (1 + C z²) A_x − (1 + C) z² B_x`,  `x = ρ, σ`,
//! `E_z = 2z [C A − (1 + C) B] G + 3 d z² R²/ρ`,
//!
//! `vrho = R_ρ G − d z³ (R/ρ)² − E_z z/ρ`,
//! `vsigma = R_σ G + E_z z/σ`,  `vtau = −E_z z/τ`.
//!
//! `e` falls to 0 with `1 − z` where `B = A`, and `A` and `P` with `σ`, PBE's
//! `ε + H`; both are taken from the spin-polarised form, in which that sum
//! does not cancel (its module's doc).

use std::f64::consts::PI;

use super::{XcSpin, XcTau, lda, pbe};

// mgga_x_tpss.c, TPSS's own parameters, and util.mpl's MU_GE.
const KAPPA: f64 = 0.804;
const MU: f64 = 0.21951;
const B: f64 = 0.40;
const C: f64 = 1.59096;
const H: f64 = 1.537;
const MU_GE: f64 = 10.0 / 81.0;

// mgga_c_tpss.c, TPSS's own parameters.
const D: f64 = 2.8;
const C0: f64 = 0.53;

/// TPSS exchange, libxc's `MGGA_X_TPSS`.
pub(crate) fn exchange(rho: f64, sigma: f64, tau: f64) -> XcTau {
    let lda = lda::slater(rho);
    let k_f2 = (3.0 * PI * PI).powf(2.0 / 3.0);
    let r23 = rho.cbrt() * rho.cbrt();
    let per_tau = if tau > 0.0 { 1.0 / tau } else { 0.0 };
    let per_unif = 1.0 / (0.3 * k_f2 * rho * r23);
    // p/σ, z/σ and r/σ.
    let (p_s, z_s) = (1.0 / (4.0 * k_f2 * rho * rho * r23), per_tau / (8.0 * rho));
    let r_s = 0.5f64.sqrt() * p_s.hypot(0.6 * z_s);
    let [p, z, r] = [p_s, z_s, r_s].map(|v| v * sigma);
    let alpha = (tau - sigma / (8.0 * rho)) * per_unif;

    let radicand = 1.0 + B * alpha * (alpha - 1.0);
    let q = 0.45 * (alpha - 1.0) / radicand.sqrt() + 2.0 / 3.0 * p;
    let dq_dalpha = 0.45 * (1.0 + 0.5 * B * (alpha - 1.0)) / (radicand * radicand.sqrt());
    let one = 1.0 + z * z;
    let of_p = MU_GE + C * z * z / (one * one);
    let dof_p = 2.0 * C * z * (1.0 - z * z) / (one * one * one);
    let (qq, qr) = (146.0 / 2025.0, 73.0 / 405.0);
    let pp = MU_GE * MU_GE / KAPPA;
    let root_h = H.sqrt();
    let zz = 0.72 * root_h * MU_GE;
    let num = p * (of_p + p * (pp + H * MU * p)) + q * (qq * q - qr * r) + zz * z * z;
    let root_d = 1.0 + root_h * p;
    let x = num / (root_d * root_d);
    let f = 1.0 + KAPPA * x / (KAPPA + x);
    let df_dx = (KAPPA / (KAPPA + x)).powi(2);
    let along = |dp: f64, dz: f64, dr: f64, dalpha: f64| {
        let dq = dq_dalpha * dalpha + 2.0 / 3.0 * dp;
        let dnum = dp * (of_p + p * (2.0 * pp + 3.0 * H * MU * p))
            + dz * (p * dof_p + 2.0 * zz * z)
            + dq * (2.0 * qq * q - qr * r)
            - dr * qr * q;
        df_dx * (dnum / root_d - 2.0 * root_h * x * dp) / root_d
    };
    // 1/r, 0 at σ = 0, where what it multiplies is.
    let per_r = if r > 0.0 { 1.0 / r } else { 0.0 };
    let r_z = 0.18 * z * z * per_r;
    XcTau {
        e: lda.e * f,
        vrho: lda.vrho * f
            + lda.e / rho
                * along(
                    -8.0 / 3.0 * p,
                    -z,
                    -4.0 / 3.0 * p * p * per_r - r_z,
                    5.0 / 3.0 * (p - alpha),
                ),
        vsigma: lda.e * along(p_s, z_s, r_s, -5.0 / 3.0 * p_s),
        vtau: lda.e * along(0.0, -z * per_tau, -r_z * per_tau, per_unif),
    }
}

/// TPSS correlation, libxc's `MGGA_C_TPSS`, over PBE's.
pub(crate) fn correlation(rho: f64, sigma: f64, tau: f64) -> XcTau {
    let per_tau = if tau > 0.0 { 1.0 / tau } else { 0.0 };
    let z_s = per_tau / (8.0 * rho);
    let z = z_s * sigma;
    let (half, quarter) = (0.5 * rho, 0.25 * sigma);
    // Each spin-polarised value as [e, ∂e/∂ρ, ∂e/∂σ] of the total density.
    let both = pbe::correlation_spin([half, half], [quarter; 3]);
    let both = [
        both.e,
        both.vrho[0],
        0.25 * (both.vsigma[0] + both.vsigma[1] + both.vsigma[2]),
    ];
    let XcSpin { e, vrho, vsigma } = pbe::correlation_spin([half, 0.0], [quarter, 0.0, 0.0]);
    let alone = [2.0 * e, vrho[0], 0.5 * vsigma[0]];
    let larger = if alone[0] > both[0] { alone } else { both };
    let zz = z * z;
    let (of_both, of_larger) = (1.0 + C0 * zz, (1.0 + C0) * zz);
    let [r, r_rho, r_sigma] = std::array::from_fn(|i| of_both * both[i] - of_larger * larger[i]);
    let per_rho = r / rho;
    let gain = 1.0 + 2.0 * D * zz * z * per_rho;
    let along_z =
        2.0 * z * (C0 * both[0] - (1.0 + C0) * larger[0]) * gain + 3.0 * D * zz * per_rho * r;
    XcTau {
        e: r * (1.0 + D * zz * z * per_rho),
        vrho: r_rho * gain - D * zz * z * per_rho * per_rho - along_z * z / rho,
        vsigma: r_sigma * gain + along_z * z_s,
        vtau: -along_z * z * per_tau,
    }
}
