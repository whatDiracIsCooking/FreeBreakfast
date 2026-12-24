//! `fb_grid::xc::r2scan`'s exchange and correlation against libxc 7.0.0's values
//! (`tests/data/xc_mgga_*_r2scan.npy`, `tests/data/README.md`'s "The
//! meta-GGAs") over the golden's (ρ, s, α) ladder; their three partials against
//! central differences of `e` at the same points.

#[path = "common/xc_mgga.rs"]
mod xc_mgga;

// `five_point` alone, which xc_mgga takes.
#[allow(dead_code)]
mod common;

use fb_grid::xc::Functional;
use xc_mgga::Row;

/// The bar against libxc, 1e-12 of each value (`tests/xc_pbe.rs`'s).
const GOLDEN_REL: f64 = 1e-12;

/// libxc's of exchange and of correlation (`xc.json`).
const X_SIGMA_THRESHOLD: f64 = 2.1544346900318875e-15;
const C_SIGMA_THRESHOLD: f64 = 1e-20;

const FUNCTIONALS: [Functional; 3] = [Functional::R2scanX, Functional::R2scanC, Functional::R2scan];

fn relative(row: &Row) -> [f64; 4] {
    row.values.map(|v| GOLDEN_REL * v.abs())
}

/// Every value to [`GOLDEN_REL`] of itself but `vrho` at `(s, α) = (5, 9/4)`,
/// where it is 0.15 of `e/ρ` and holds the switch's
/// `f'(α) = Σ_i i c_i α^{i−1}`, −0.32 left of terms summing to 295 in
/// magnitude. Each rounded once in libxc's power and once in its product,
/// they enter `vrho` by `(h₀ − h₁) ρ∂α/∂ρ`, 0.11 × 38, so the bar there is
/// that rounding, 5.5e-13 of `|e|/ρ`. (Against the formula at 60 digits libxc
/// is off by up to 1.0e-12 of the value on these rows and this crate by 4e-13.)
#[test]
fn exchange_matches_libxc_over_the_ladder() {
    let rows = xc_mgga::golden("x_r2scan", X_SIGMA_THRESHOLD);
    let rounding = 2.0 * f64::EPSILON * 295.0 * 0.11 * 38.0;
    xc_mgga::check_golden(Functional::R2scanX, &rows, |row| {
        let mut bar = relative(row);
        if (row.s, row.alpha) == (5.0, 2.25) {
            bar[1] = bar[1].max(rounding * row.values[0].abs() / row.rho);
        }
        bar
    });
}

/// `e` is `e_x g h₁` and `e_x g f(α)(h₀ − h₁)`, `|h₀ − h₁| < 0.18` and `f`'s
/// polynomial of terms summing to at most 138 in magnitude, at `α = 9/4`: the
/// scale is 26 of `|e|`.
#[test]
fn exchange_partials_are_central_differences_of_e() {
    let rows = xc_mgga::golden("x_r2scan", X_SIGMA_THRESHOLD);
    let scale = |row: &Row| 26.0 * row.values[0].abs();
    xc_mgga::check_partials(Functional::R2scanX, &rows, scale);
}

/// Every value to [`GOLDEN_REL`] of itself but `vsigma` at `s = 0`, `α > 1`
/// and `ρ <= 1e-7`. There `∂ε₁/∂σ + f ∂(ε₀ − ε₁)/∂σ`, positive, and
/// `f' (ε₀ − ε₁) ∂α/∂σ`, negative, nearly cancel, to 0.002 of either on one
/// row, and each holds PW92's `ε`, which meets libxc's to 1.5e-13 there
/// (`tests/xc_pbe.rs`'s note), so they are held to [`GOLDEN_REL`] of
/// `|e|/σ₁`, `σ₁ = σ` at `s = 1`.
#[test]
fn correlation_matches_libxc_over_the_ladder() {
    let rows = xc_mgga::golden("c_r2scan", C_SIGMA_THRESHOLD);
    xc_mgga::check_golden(Functional::R2scanC, &rows, |row| {
        let mut bar = relative(row);
        if row.s == 0.0 && row.alpha > 1.0 && row.rho < 1.1e-7 {
            bar[2] = GOLDEN_REL * row.values[0].abs() / row.units()[2];
        }
        bar
    });
}

/// `e` is `ρε₁` and `f(α) ρ(ε₀ − ε₁)`, `f`'s polynomial of terms summing to
/// at most 294 in magnitude, at `α = 9/4`: the scale is 295 of the larger of
/// `ρ|ε₀|` and `ρ|ε₁|`, `e` itself at `α = 0` and (`f(1) = 0`) at `α = 1`.
#[test]
fn correlation_partials_are_central_differences_of_e() {
    let rows = xc_mgga::golden("c_r2scan", C_SIGMA_THRESHOLD);
    let scale = |row: &Row| {
        let bound = row.sigma / (8.0 * row.rho);
        // Q, the denominator of α, with η = 0.001.
        let q = row.units()[3] + 0.001 * bound;
        let at = |tau| Functional::R2scanC.eval_tau(row.rho, row.sigma, tau).e;
        295.0 * at(bound).abs().max(at(bound + q).abs())
    };
    xc_mgga::check_partials(Functional::R2scanC, &rows, scale);
}

#[test]
fn r2scan_is_exchange_plus_correlation() {
    for (rho, sigma, tau) in [(1e-6, 1e-16, 1e-9), (0.3, 0.2, 0.7), (42.0, 7.0, 700.0)] {
        let at = |f: Functional| f.eval_tau(rho, sigma, tau);
        let sum = at(Functional::R2scanX) + at(Functional::R2scanC);
        assert_eq!(at(Functional::R2scan), sum);
    }
}

#[test]
fn every_value_is_finite_and_zero_at_no_density() {
    for functional in FUNCTIONALS {
        xc_mgga::check_finite(functional);
    }
}

#[test]
fn only_eval_tau_takes_a_meta_gga() {
    for functional in FUNCTIONALS {
        xc_mgga::check_refusals(functional);
    }
}
