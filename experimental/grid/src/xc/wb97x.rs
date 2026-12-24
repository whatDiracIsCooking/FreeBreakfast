//! wB97X's semilocal part, libxc's `HYB_GGA_XC_WB97X`, unpolarised: a
//! function of `ρ` and `σ = |∇ρ|²`, returning `e`, `vrho = ∂e/∂ρ` and
//! `vsigma = ∂e/∂σ` in closed form, zeros at `ρ <= 0` ([`crate::xc`]). First
//! partials alone.
//!
//! **The functional** (Chai and Head-Gordon) takes the exact exchange of
//! `erf(ω r)/r` whole and 0.157706 of the short range's, `ω = 0.3` bohr⁻¹: so
//! 0.157706 at every range ([`crate::xc::Functional::exact_exchange`]) and
//! 0.842294 more at the long ([`crate::xc::Functional::long_range`]). What is
//! left is Becke 97's form, three LDA energy densities, each times a series
//! in the gradient:
//!
//! `e = E_x g_x(u_x) + E_ss g_ss(u_ss) + E_os g_os(u_os)`,
//! `g(u) = Σ_{i=0}^{4} c_i uⁱ`,  `u = γ x² / (1 + γ x²)`,
//! `x² = 2^{2/3} σ / ρ^{8/3}`,
//!
//! `x` each spin channel's own `|∇ρ_σ|/ρ_σ^{4/3}` and, closed-shell, the root
//! mean square of the two that the opposite-spin series takes.
//!
//! - `E_x`: Slater's `e` with its short range alone, by the factor `A(k_F/ω)`
//!   of [`crate::xc::cam_b3lyp`]'s module doc, exact for the uniform gas.
//! - `E_ss`: PW92's `e` of one channel on its own, twice, `2 e_c(ρ/2, 0)`, and
//!   `E_os = e_c(ρ/2, ρ/2) − E_ss` (Stoll's partition). It is PW92 as
//!   published, libxc's `LDA_C_PW` and not `LDA_C_PW_MOD`: the two are 1e-5
//!   apart.
//!
//! **The partials.** `du/d ln(x²) = u (1 − u)`, `∂ ln(x²)/∂ρ = −8/(3ρ)` and
//! `∂ ln(x²)/∂σ = 1/σ`, so each term gives
//!
//! `vrho = E' g − (8/3) (E/ρ) g' u (1 − u)`,  `vsigma = E g' u (1 − u)/σ`,
//!
//! the last `E c_1 γ 2^{2/3}/ρ^{8/3}` at `σ = 0`: returned as 0 once `ρ^{4/3}`
//! leaves the normal range, as Becke 88's is ([`crate::xc::b88`]). `1 − u` is
//! taken as `1/(1 + γ x²)` and `u` as `1/(1 + 1/(γ x²))`, so nothing is
//! subtracted and an overflowing `x²` is `u = 1`.
//!
//! The constants are libxc 7.0.0's external parameters of the functional, and
//! the three `γ` its B97 family's (`tests/xc_wb97x.rs`).

use super::cam_b3lyp::attenuate;
use super::{Xc, lda, or_zero};

/// `ω`, bohr⁻¹, where wB97X splits `1/r`.
pub(crate) const OMEGA: f64 = 0.3;
/// The fraction of exact exchange at every range.
pub(crate) const EXACT: f64 = 0.157706;
/// The fraction more at the long range.
pub(crate) const LONG_RANGE: f64 = 0.842294;

/// One of the functional's three series, `γ` and `c_0` to `c_4`.
struct Series {
    gamma: f64,
    c: [f64; 5],
}

const EXCHANGE: Series = Series {
    gamma: 0.004,
    c: [0.842294, 0.726479, 1.04760, -5.70635, 13.2794],
};
const SAME_SPIN: Series = Series {
    gamma: 0.2,
    c: [1.0, -4.33879, 18.2308, -31.7430, 17.2901],
};
const OPPOSITE_SPIN: Series = Series {
    gamma: 0.006,
    c: [1.0, 2.37031, -11.3995, 6.58405, -3.78132],
};

/// wB97X's semilocal part, libxc's `HYB_GGA_XC_WB97X`: no exact exchange.
/// Zeros at `rho <= 0`.
pub fn semilocal(rho: f64, sigma: f64) -> Xc {
    if rho <= 0.0 {
        return Xc::default();
    }
    let exchange = attenuate(lda::slater(rho), rho, OMEGA);
    let channel = lda::pw92_spin([0.5 * rho, 0.0]);
    let same = Xc {
        e: 2.0 * channel.e,
        vrho: channel.vrho[0],
        vsigma: 0.0,
    };
    let opposite = lda::pw92(rho) + -1.0 * same;
    [
        (exchange, EXCHANGE),
        (same, SAME_SPIN),
        (opposite, OPPOSITE_SPIN),
    ]
    .into_iter()
    .map(|(local, series)| corrected(local, &series, rho, sigma))
    .fold(Xc::default(), |sum, part| sum + part)
}

/// The LDA `local` at `rho` times its series (the module doc).
fn corrected(local: Xc, series: &Series, rho: f64, sigma: f64) -> Xc {
    let c13 = 2f64.cbrt();
    let r43 = rho * rho.cbrt();
    // Past ρ^{4/3}'s underflow x at σ = 0 is still 0.
    let x = if sigma == 0.0 {
        0.0
    } else {
        c13 * sigma.sqrt() / r43
    };
    let y = series.gamma * x * x;
    let u = 1.0 / (1.0 + 1.0 / y);
    let rest = 1.0 / (1.0 + y);
    let (g, dg) = series
        .c
        .iter()
        .rev()
        .fold((0.0, 0.0), |(g, dg), c| (g * u + c, dg * u + g));
    let per_sigma = if sigma > 0.0 {
        local.e * u * rest / sigma
    } else if r43 < f64::MIN_POSITIVE {
        0.0
    } else {
        local.e * series.gamma * c13 * c13 / r43 / r43
    };
    Xc {
        e: local.e * g,
        vrho: local.vrho * g - 8.0 / 3.0 * (local.e / rho) * dg * u * rest,
        vsigma: or_zero(per_sigma * dg),
    }
}
