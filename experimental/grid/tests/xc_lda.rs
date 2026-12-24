//! `fb_grid::xc::lda`'s Slater, VWN5 and PW92 against libxc 7.0.0's values
//! (`tests/data/xc_lda_*.npy`, `tests/data/README.md`'s `xc` section) over
//! the golden's whole ρ ladder, and each `vrho` against a central
//! difference of its `e` at seeded random densities. The second partials
//! (`Functional::eval2`), of VWN_RPA too, against `tests/data/xc2_lda_*.npy`
//! and against a central difference of `vrho`; the third (`Functional::eval3`)
//! against `tests/data/xc3_lda_*.npy` and a central difference of `v2rho2`.

use std::path::PathBuf;

use fb_grid::xc::{Functional, Xc, Xc2, Xc3, lda};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// The three LDAs and their goldens.
const CASES: [(Functional, &str); 3] = [
    (Functional::Slater, "xc_lda_x.npy"),
    (Functional::Vwn5, "xc_lda_c_vwn.npy"),
    (Functional::Pw92, "xc_lda_c_pw.npy"),
];

/// The bar against libxc: the same closed forms evaluated in another
/// order, so a few ulps of `e` and `vrho` at most. No ladder row loses
/// more to cancellation (the correlation `vrho = ε − (r_s/3) dε/dr_s` is
/// a sum of like-signed terms), so no row carries a bound of its own.
const GOLDEN_REL: f64 = 1e-12;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

#[test]
fn each_lda_matches_libxc_over_the_ladder() {
    for (functional, file) in CASES {
        let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
        let rows = array.shape[0];
        assert_eq!(array.shape[1], 3, "{file}");
        // First axis fastest: column c is data[c * rows..].
        let col = |c: usize| &array.data[c * rows..(c + 1) * rows];
        let (rho, e, vrho) = (col(0), col(1), col(2));
        let mut worst = (0.0f64, 0.0f64);
        for i in 0..rows {
            let got = functional.eval(rho[i], 0.0);
            let (re, rv) = (rel(got.e, e[i]), rel(got.vrho, vrho[i]));
            assert!(
                re <= GOLDEN_REL && rv <= GOLDEN_REL,
                "{file} row {i}, rho {}: e {} vs {} ({re:.1e}), vrho {} vs {} ({rv:.1e})",
                rho[i],
                got.e,
                e[i],
                got.vrho,
                vrho[i]
            );
            assert_eq!(got.vsigma, 0.0);
            worst = (worst.0.max(re), worst.1.max(rv));
        }
        println!(
            "{file}: worst e {:.1e}, vrho {:.1e} over {rows} rows",
            worst.0, worst.1
        );
    }
}

#[test]
fn lda_vwn_is_slater_plus_vwn5() {
    for rho in [1e-6, 0.3, 42.0] {
        let sum = Functional::Slater.eval(rho, 0.0) + Functional::Vwn5.eval(rho, 0.0);
        assert_eq!(Functional::SlaterVwn5.eval(rho, 0.7), sum);
    }
}

#[test]
fn a_density_at_or_below_zero_gives_zeros() {
    for functional in [
        Functional::Slater,
        Functional::Vwn5,
        Functional::Pw92,
        Functional::SlaterVwn5,
    ] {
        for rho in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(functional.eval(rho, 1.0), Xc::default(), "{functional:?}");
        }
    }
}

/// Check (a): `vrho` against `(e(ρ + h) − e(ρ − h)) / 2h`, `h = η ρ`.
///
/// The bar. Truncation is `h² e'''/6`; for a power `e ∝ ρ^p` that is
/// `η² |(p − 1)(p − 2)|/6` relative to `e'`, `η² × 2/54` for Slater's
/// `p = 4/3`, and correlation's `ρ ε(r_s)` sits between the powers 1 and
/// 4/3 over the ladder (ε's logarithm varies slowly in `r_s`), so the same
/// order: about 4e-10 at `η = 1e-4`. Rounding is `ε_mach |e| / h` against
/// `|e'| ~ |e| / ρ`, about `ε_mach / η = 2e-12`. The bar, 1e-8, is twenty
/// times the larger.
const FD_ETA: f64 = 1e-4;
const FD_REL: f64 = 1e-8;

#[test]
fn vrho_is_the_central_difference_of_e() {
    let mut rng = XorShiftRng::seed_from_u64(5590);
    for (functional, _) in CASES {
        let mut worst = 0.0f64;
        for _ in 0..200 {
            // Log-uniform over the ladder's range, 1e-8 to 1e3.
            let rho = 10f64.powf(rng.random_range(-8.0..3.0));
            let h = FD_ETA * rho;
            let fd =
                (functional.eval(rho + h, 0.0).e - functional.eval(rho - h, 0.0).e) / (2.0 * h);
            let got = functional.eval(rho, 0.0).vrho;
            let r = rel(fd, got);
            assert!(
                r <= FD_REL,
                "{functional:?} rho {rho}: vrho {got} vs {fd} ({r:.1e})"
            );
            worst = worst.max(r);
        }
        println!("{functional:?}: worst central difference {worst:.1e}");
    }
}

/// Every LDA and its second partial's golden.
const SECOND: [(Functional, &str); 4] = [
    (Functional::Slater, "xc2_lda_x.npy"),
    (Functional::Vwn5, "xc2_lda_c_vwn.npy"),
    (Functional::Pw92, "xc2_lda_c_pw.npy"),
    (Functional::VwnRpa, "xc2_lda_c_vwn_rpa.npy"),
];

/// `(functional, ρ, v2rho2)` of every row of every LDA's second golden.
fn second_golden() -> Vec<(Functional, f64, f64)> {
    let mut rows = Vec::new();
    for (functional, file) in SECOND {
        let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
        let n = array.shape[0];
        assert_eq!(array.shape[1], 2, "{file}");
        rows.extend((0..n).map(|i| (functional, array.data[i], array.data[n + i])));
    }
    rows
}

fn eval2(functional: Functional, rho: f64) -> (Xc, Xc2) {
    functional.eval2(rho, 0.0)
}

/// [`GOLDEN_REL`], for the same reason: VWN's `v2rho2` is a sum of
/// like-signed terms, and in PW92's `ε'` and `ε''` the terms of each differ
/// by a factor of 2 and of 3/2 where they cancel most, `r_s → ∞`.
#[test]
fn each_v2rho2_matches_libxc_over_the_ladder() {
    let rows = second_golden();
    assert_eq!(rows.len(), 4 * 45);
    for (functional, _) in SECOND {
        let mut worst = 0.0f64;
        for &(_, rho, golden) in rows.iter().filter(|r| r.0 == functional) {
            let got = eval2(functional, rho).1;
            let r = rel(got.v2rho2, golden);
            assert!(
                r <= GOLDEN_REL,
                "{functional:?} rho {rho}: v2rho2 {} vs {golden} ({r:.1e})",
                got.v2rho2
            );
            assert_eq!((got.v2rhosigma, got.v2sigma2), (0.0, 0.0));
            worst = worst.max(r);
        }
        println!("{functional:?}: worst v2rho2 {worst:.1e}");
    }
}

/// The value beside the second partials is `eval`'s to the bit, a sum's
/// second partials are its parts', and a density at or below 0 gives zeros.
#[test]
fn eval2_carries_eval_and_sums() {
    let all = SECOND.map(|(f, _)| f);
    for functional in all.into_iter().chain([Functional::SlaterVwn5]) {
        for rho in [1e-6, 0.3, 42.0] {
            assert_eq!(eval2(functional, rho).0, functional.eval(rho, 0.0));
        }
        for rho in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(eval2(functional, rho), (Xc::default(), Xc2::default()));
        }
    }
    for rho in [1e-6, 0.3, 42.0] {
        let sum = eval2(Functional::Slater, rho).1 + eval2(Functional::Vwn5, rho).1;
        assert_eq!(eval2(Functional::SlaterVwn5, rho).1, sum);
    }
}

/// Check (a), the second partials: `v2rho2` against the five-point central
/// difference of `vrho` at the ladder's densities, step `h = η ρ`.
///
/// The step and the bar, by analysis, an error in `v2rho2`:
///
/// - truncation `h⁴ |vrho⁽⁵⁾| / 30`. `vrho` is a constant plus powers `ρ^q`
///   (`q` = 1/3 for Slater and at low density) and `ln ρ`, correlation's at
///   high density. For `ρ^q`, `0 < q < 1`,
///   `|ρ⁴ vrho⁽⁵⁾ / vrho'| = (1 − q)(2 − q)(3 − q)(4 − q) <= 24`, the
///   logarithm's own ratio, so it is at most `(24/30) η⁴ |v2rho2|`.
/// - rounding `1.5 δ / h` (the weights' absolute sum, 18/12), `δ` the error of
///   `vrho`: a few ulps, taken as 4, of the largest term it sums. That is
///   `|vrho|` for Slater. Correlation's `ε` adds terms its value cancels:
///   VWN's logarithms and arctangents, up to about `A`, and PW92's
///   `2A (1 + α₁ r_s) ln(1 + 1/D)`, whose argument is rounded beside 1. So `δ`
///   has `A (1 + α₁ r_s)` beside `|vrho|`, `A = 0.0311`, `α₁ = 0.2137`.
///
/// `η = 1e-3` is near the least of the sum for Slater, `0.8 η⁴ + 4e-15/η`.
const FD2_ETA: f64 = 1e-3;

#[test]
fn v2rho2_is_the_central_difference_of_vrho() {
    for (functional, _) in SECOND {
        let (mut worst, mut worst_ratio) = (0.0f64, 0.0f64);
        for (_, rho, _) in second_golden().into_iter().filter(|r| r.0 == functional) {
            let h = FD2_ETA * rho;
            let v = |k: f64| functional.eval(rho + k * h, 0.0).vrho;
            let fd = (v(-2.0) - 8.0 * v(-1.0) + 8.0 * v(1.0) - v(2.0)) / (12.0 * h);
            let got = eval2(functional, rho).1.v2rho2;
            let rs = (3.0 / (4.0 * std::f64::consts::PI * rho)).cbrt();
            let terms = match functional {
                Functional::Slater => 0.0,
                _ => 0.0311 * (1.0 + 0.2137 * rs),
            };
            let delta = 4.0 * f64::EPSILON * (v(0.0).abs() + terms);
            let bar = 0.8 * FD2_ETA.powi(4) * got.abs() + 1.5 * delta / h;
            let error = (fd - got).abs();
            assert!(
                error <= bar,
                "{functional:?} rho {rho}: v2rho2 {got} vs {fd}, {error:e} over bar {bar:e}"
            );
            worst = worst.max(error / got.abs());
            worst_ratio = worst_ratio.max(error / bar);
        }
        println!(
            "{functional:?}: worst central difference {worst:.1e} relative, {worst_ratio:.2} of its bar"
        );
    }
}

/// Every second partial is finite and negative at every ρ > 0: each term of
/// Slater's and VWN's is, and PW92's by its `ε`'s two limits. A log ladder
/// over [1e-300, 1e3], 8 to the decade, past the 1e-30 a grid reaches.
#[test]
fn every_second_partial_is_finite_at_every_positive_density() {
    for (functional, _) in SECOND {
        for k in -300 * 8..=3 * 8 {
            let rho = 10f64.powf(f64::from(k) / 8.0);
            let got = eval2(functional, rho).1.v2rho2;
            assert!(
                got.is_finite() && got < 0.0,
                "{functional:?} {rho:e}: {got}"
            );
        }
    }
}

/// Every LDA's third golden, `SECOND`'s order.
const THIRD: [(Functional, &str); 4] = [
    (Functional::Slater, "xc3_lda_x.npy"),
    (Functional::Vwn5, "xc3_lda_c_vwn.npy"),
    (Functional::Pw92, "xc3_lda_c_pw.npy"),
    (Functional::VwnRpa, "xc3_lda_c_vwn_rpa.npy"),
];

/// [`GOLDEN_REL`]: `v3rho3 = (∂_l³ − ∂_l) ε / ρ²`'s two terms do not cancel
/// (`lda.rs`'s module doc). What cancels most is within PW92's `θ³ε` as
/// `r_s → ∞`, whose terms sum to 27 times it, itself a ninth of the other: a
/// few ulps.
#[test]
fn each_v3rho3_matches_libxc_over_the_ladder() {
    for (functional, file) in THIRD {
        let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
        assert_eq!(array.shape, [45, 2], "{file}");
        let (rhos, golden) = array.data.split_at(45);
        let mut worst = 0.0f64;
        for (&rho, &golden) in rhos.iter().zip(golden) {
            let got = functional.eval3(rho, 0.0).2;
            let r = rel(got.v3rho3, golden);
            assert!(
                r <= GOLDEN_REL,
                "{functional:?} rho {rho}: v3rho3 {} vs {golden} ({r:.1e})",
                got.v3rho3
            );
            assert_eq!(
                (got.v3rho2sigma, got.v3rhosigma2, got.v3sigma3),
                (0.0, 0.0, 0.0)
            );
            worst = worst.max(r);
        }
        println!("{functional:?}: worst v3rho3 {worst:.1e}");
    }
}

/// An LDA's value and partials to the third at a density.
type Form = fn(f64) -> (Xc, Xc2, Xc3);

/// Every LDA's third partials, the modified PW92's (no functional of its own)
/// with them.
fn third_forms() -> Vec<(&'static str, Form)> {
    vec![
        ("Slater", |r| Functional::Slater.eval3(r, 0.0)),
        ("Vwn5", |r| Functional::Vwn5.eval3(r, 0.0)),
        ("Pw92", |r| Functional::Pw92.eval3(r, 0.0)),
        ("VwnRpa", |r| Functional::VwnRpa.eval3(r, 0.0)),
        ("pw92_mod", lda::pw92_mod_d3),
    ]
}

/// Check (a), the third partial: `v3rho3` against the five-point central
/// difference of `v2rho2` at the ladder's densities, step `h = η ρ`.
///
/// The bar, by analysis, an error in `v3rho3`:
///
/// - truncation `h⁴ |v2rho2⁽⁵⁾| / 30`. `v2rho2` is powers `ρ^q`, from
///   `q = −1/3` (the second-order term at low density) through Slater's
///   `−2/3` and the high-density logarithm's `−1` to `−4/3`, its next order.
///   `|ρ⁴ f⁽⁵⁾ / f'| = |(q − 1)(q − 2)(q − 3)(q − 4)|` is at most `−4/3`'s, 180:
///   `6 η⁴ |v3rho3|`.
/// - rounding `1.5 δ / h` (the weights' absolute sum, 18/12), `δ` that of
///   `v2rho2`: 4 ε_mach of the terms it sums, at most 5 times it (PW92's
///   `r_s² ε''` as `r_s → ∞`): 20 ε_mach.
#[test]
fn v3rho3_is_the_central_difference_of_v2rho2() {
    let ladder: Vec<f64> = second_golden()[..45].iter().map(|r| r.1).collect();
    for (name, form) in third_forms() {
        let (mut worst, mut worst_ratio) = (0.0f64, 0.0f64);
        for &rho in &ladder {
            let h = FD2_ETA * rho;
            let v = |k: f64| form(rho + k * h).1.v2rho2;
            let fd = (v(-2.0) - 8.0 * v(-1.0) + 8.0 * v(1.0) - v(2.0)) / (12.0 * h);
            let got = form(rho).2.v3rho3;
            let bar =
                6.0 * FD2_ETA.powi(4) * got.abs() + 1.5 * 20.0 * f64::EPSILON * v(0.0).abs() / h;
            let error = (fd - got).abs();
            assert!(
                error <= bar,
                "{name} rho {rho}: v3rho3 {got} vs {fd}, {error:e} over bar {bar:e}"
            );
            worst = worst.max(error / got.abs());
            worst_ratio = worst_ratio.max(error / bar);
        }
        println!(
            "{name}: worst central difference {worst:.1e} relative, {worst_ratio:.2} of its bar"
        );
    }
}

/// The rest of `eval3` is `eval2`, a sum's third partials are its parts', a
/// density at or below 0 gives zeros, and every third partial is finite at
/// every ρ > 0, positive where an f64 holds it (`ρ^{−5/3}` at ρ >= 1e-180).
#[test]
fn eval3_carries_eval2_and_sums_and_is_finite() {
    for functional in THIRD
        .map(|(f, _)| f)
        .into_iter()
        .chain([Functional::SlaterVwn5])
    {
        for k in -300 * 8..=3 * 8 {
            let rho = 10f64.powf(f64::from(k) / 8.0);
            let (xc, xc2, xc3) = functional.eval3(rho, 0.0);
            assert_eq!((xc, xc2), functional.eval2(rho, 0.0));
            assert!(
                xc3.v3rho3.is_finite() && (xc3.v3rho3 > 0.0 || rho < 1e-180),
                "{functional:?} {rho:e}: {xc3:?}"
            );
        }
        for rho in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(functional.eval3(rho, 1.0), Default::default());
        }
    }
    for rho in [1e-6, 0.3, 42.0] {
        let third = |f: Functional| f.eval3(rho, 0.0).2;
        assert_eq!(
            third(Functional::SlaterVwn5),
            third(Functional::Slater) + third(Functional::Vwn5)
        );
        let (xc, xc2, _) = lda::pw92_mod_d3(rho);
        assert_eq!(xc, lda::pw92_mod(rho));
        assert!(rel(xc2.v2rho2, Functional::Pw92.eval2(rho, 0.0).1.v2rho2) < 1e-4);
    }
}
