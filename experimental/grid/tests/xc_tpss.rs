//! `fb_grid::xc::tpss`' exchange against libxc 7.0.0's values
//! (`tests/data/xc_mgga_*_tpss.npy`, `tests/data/README.md`'s "The meta-GGAs")
//! over the golden's (ρ, s, α) ladder; its three partials against central
//! differences of `e` at the same points; `σ` past its bound; and which entry
//! points take a meta-GGA.

#[path = "common/xc_mgga.rs"]
mod xc_mgga;

// `five_point` alone, which xc_mgga takes.
#[allow(dead_code)]
mod common;

use fb_grid::xc::{Functional, Xc};
use xc_mgga::Row;

/// The bar against libxc, 1e-12 of each value (`tests/xc_pbe.rs`'s).
const GOLDEN_REL: f64 = 1e-12;

/// libxc's of it (`xc.json`).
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

#[test]
fn every_value_is_finite_and_zero_at_no_density() {
    xc_mgga::check_finite(Functional::TpssX);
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
    xc_mgga::check_refusals(Functional::TpssX);
}
