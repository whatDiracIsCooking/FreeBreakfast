//! `fb_grid::xc::tpss`' exchange and correlation against libxc 7.0.0's values
//! (`tests/data/xc_mgga_*_tpss.npy`, `tests/data/README.md`'s "The meta-GGAs")
//! over the golden's (ρ, s, α) ladder; their three partials against central
//! differences of `e` at the same points; `σ` past its bound; and which entry
//! points take a meta-GGA.

#[path = "common/xc_mgga.rs"]
mod xc_mgga;

// `five_point` alone, which xc_mgga takes.
#[allow(dead_code)]
mod common;

use fb_grid::xc::{Functional, Xc, lda};
use xc_mgga::Row;

/// The bar against libxc, 1e-12 of each value (`tests/xc_pbe.rs`'s).
const GOLDEN_REL: f64 = 1e-12;

/// The modified PW92's `A` and `α₁` (`lda.rs`).
const PW_A: f64 = 0.0310907;
const PW_ALPHA1: f64 = 0.21370;

const FUNCTIONALS: [Functional; 3] = [Functional::TpssX, Functional::TpssC, Functional::Tpss];

/// libxc's of both (`xc.json`).
const SIGMA_THRESHOLD: f64 = 1e-20;

fn relative(row: &Row) -> [f64; 4] {
    row.values.map(|v| GOLDEN_REL * v.abs())
}

/// Every value to [`GOLDEN_REL`] of itself but `vtau` at `(s, α) = (0, 1)`,
/// whose exact value is 0: `X` is quadratic in `q` there and `q = 0`. Both
/// sides hold what `α` rounded to leaves, so it is held to [`GOLDEN_REL`] of
/// `|e|/τ_unif`, the scale of `vtau`.
#[test]
fn exchange_matches_libxc_over_the_ladder() {
    let rows = xc_mgga::golden("x_tpss", SIGMA_THRESHOLD);
    xc_mgga::check_golden(Functional::TpssX, &rows, |row| {
        let mut bar = relative(row);
        if (row.s, row.alpha) == (0.0, 1.0) {
            bar[3] = GOLDEN_REL * row.values[0].abs() / row.units()[3];
        }
        bar
    });
}

#[test]
fn exchange_partials_are_central_differences_of_e() {
    let rows = xc_mgga::golden("x_tpss", SIGMA_THRESHOLD);
    let scale = |row: &Row| row.values[0].abs();
    xc_mgga::check_partials(Functional::TpssX, &rows, scale);
}

/// Every value to [`GOLDEN_REL`] of itself but `vtau` where it is 0 or beside
/// it, held to [`GOLDEN_REL`] of `|e|/τ_unif`:
///
/// - `s = 0`: `z = 0`, and 0 exactly. The golden's is libxc's at
///   `sigma_threshold²`, `z³` of it, under 1e-38 of that scale.
/// - `(ρ, s, α) = (1e-5, 1, 3)`: the row beside a sign change, where
///   `E_z`'s two terms, `−2z (…)` and `3d z² R²/ρ`, leave 3.5e-6 of that scale.
#[test]
fn correlation_matches_libxc_over_the_ladder() {
    let rows = xc_mgga::golden("c_tpss", SIGMA_THRESHOLD);
    xc_mgga::check_golden(Functional::TpssC, &rows, |row| {
        let mut bar = relative(row);
        let beside = (row.s, row.alpha) == (1.0, 3.0) && (row.rho / 1e-5 - 1.0).abs() < 1e-9;
        if row.s == 0.0 || beside {
            bar[3] = GOLDEN_REL * row.values[0].abs() / row.units()[3];
        }
        bar
    });
}

/// `e` is summed from `(1 + C z²) A` and `(1 + C) z² B`, neither more than
/// 1.53 of PBE's `|e|` or of the lone spins', the scale, over what is lost in
/// PW92's `ε = −2A (1 + α₁ r_s) ln(1 + x)` below it, whose `1 + x` rounds `x`
/// to `ε_mach/x` of itself: 2000 ulps at ρ = 1e-8. `e` has a kink where those
/// two cross, which is at no row: `P`, less negative, is the larger by a tenth
/// or more, and a stencil moves them by under a hundredth.
#[test]
fn correlation_partials_are_central_differences_of_e() {
    let rows = xc_mgga::golden("c_tpss", SIGMA_THRESHOLD);
    let parts = |rho: f64, sigma: f64| {
        let alone = Functional::PbeC.eval_spin([0.5 * rho, 0.0], [0.25 * sigma, 0.0, 0.0]);
        (Functional::PbeC.eval(rho, sigma).e, 2.0 * alone.e)
    };
    let scale = |row: &Row| {
        let (both, alone) = parts(row.rho, row.sigma);
        let r_s = (0.75 / std::f64::consts::PI / row.rho).cbrt();
        let eps = lda::pw92_mod(row.rho).e / row.rho;
        let x = (-eps / (2.0 * PW_A * (1.0 + PW_ALPHA1 * r_s))).exp_m1();
        1.53 * both.abs().max(alone.abs()) * (1.0 + 1.0 / x)
    };
    for row in &rows {
        let (both, alone) = parts(row.rho, row.sigma);
        assert!(alone > 0.9 * both, "rho {} s {}", row.rho, row.s);
    }
    xc_mgga::check_partials(Functional::TpssC, &rows, scale);
}

#[test]
fn tpss_is_exchange_plus_correlation() {
    for (rho, sigma, tau) in [(1e-6, 1e-16, 1e-9), (0.3, 0.2, 0.7), (42.0, 7.0, 700.0)] {
        let at = |f: Functional| f.eval_tau(rho, sigma, tau);
        let sum = at(Functional::TpssX) + at(Functional::TpssC);
        assert_eq!(at(Functional::Tpss), sum);
    }
}

#[test]
fn every_value_is_finite_and_zero_at_no_density() {
    for functional in FUNCTIONALS {
        xc_mgga::check_finite(functional);
    }
}

/// `σ <= 8ρτ` for any orbitals: a `σ` past it by rounding is taken at it, and
/// a negative `τ` as 0.
#[test]
fn sigma_past_its_bound_is_taken_at_it() {
    for (rho, tau) in [(1e-4, 1e-3), (0.3, 0.2), (42.0, 700.0)] {
        let at = |sigma| Functional::TpssX.eval_tau(rho, sigma, tau);
        let bound = 8.0 * rho * tau;
        assert_eq!(at(bound * (1.0 + 1e-12)), at(bound));
        assert_ne!(at(bound * (1.0 - 1e-3)), at(bound));
    }
    let at = |sigma, tau| Functional::TpssX.eval_tau(0.3, sigma, tau);
    assert_eq!(at(1e-20, -1e-18), at(0.0, 0.0));
}

/// `eval_tau` is `eval` for a functional of no τ, and each of the others
/// refuses a meta-GGA by its name.
#[test]
fn only_eval_tau_takes_a_meta_gga() {
    for functional in [Functional::Pw92, Functional::Pbe, Functional::B3lyp] {
        assert!(!functional.needs_tau());
        let got = functional.eval_tau(0.3, 0.2, 0.7);
        let Xc { e, vrho, vsigma } = functional.eval(0.3, 0.2);
        assert_eq!(xc_mgga::values(got), [e, vrho, vsigma, 0.0]);
    }
    for f in FUNCTIONALS {
        xc_mgga::check_refusals(f);
    }
}
