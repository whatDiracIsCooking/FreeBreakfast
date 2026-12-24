//! `fb_grid::xc::pbe`'s exchange and correlation against libxc 7.0.0's
//! values (`tests/data/xc_gga_*_pbe.npy`, `tests/data/README.md`'s `xc`
//! section) over the golden's whole (ρ, s) ladder; `vrho` and `vsigma`
//! against central differences of `e` at seeded random (ρ, σ); and the
//! σ = 0 limit, Slater plus the modified PW92 PBE correlation builds on. The
//! second partials (`Functional::eval2`) against `tests/data/xc2_gga_*_pbe.npy`
//! and against central differences of `vrho` and `vsigma`; the third
//! (`Functional::eval3`) against `tests/data/xc3_gga_*_pbe.npy` and against
//! central differences of the second.

use std::f64::consts::PI;
use std::path::PathBuf;

use fb_grid::xc::{Functional, Xc, Xc2, Xc3, lda};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// The two parts and their goldens.
const CASES: [(Functional, &str); 2] = [
    (Functional::PbeX, "xc_gga_x_pbe.npy"),
    (Functional::PbeC, "xc_gga_c_pbe.npy"),
];

/// `σ` at reduced gradient `s`: `σ = (2 (3π²)^{1/3} ρ^{4/3} s)²`, the
/// golden's own (`tests/data/README.md`).
fn sigma_at(rho: f64, s: f64) -> f64 {
    let g = 2.0 * (3.0 * PI * PI).cbrt() * rho * rho.cbrt() * s;
    g * g
}

/// The bar against libxc: the same closed forms evaluated in another
/// order, so a few ulps of each part, and PW92's `ε` under the
/// correlation meets libxc's to 1.5e-13 at ρ = 1e-8 (`lda.rs`'s note on
/// its logarithm). Each error is measured against the row's scale, an
/// energy density `E`: `|Δe| / E`, `|Δvrho| / (E/ρ)` and
/// `|Δvsigma| / (E/σ₁)`, with `σ₁ = σ` at `s = 1` (so that `vsigma × σ₁`
/// is an energy density, and the scale is finite at `s = 0`).
///
/// `E` is the row's `|e|`, except in the one region where cancellation
/// costs more: **correlation at large s** (`s > 1`), where
/// `e = ρ (ε + H)` and `H → −ε`, so `e` falls to 5e-5 of `ρ |ε|` at
/// `s = 10` (1/7 at `s = 1`). Each term is computed to a few ulps of
/// `ρ |ε|`, not of their sum, so there `E = ρ |ε|` (the row's `s = 0`
/// `|e|`, which is libxc's `ρ |ε_c|` up to `vsigma × 1e-32`): relative to
/// the row's own `|e|` that bar is `1e-12 × |ε| ρ / |e|`, at most 2.1e-8
/// at `s = 10`. The s = 0 rows store σ = 0 and are libxc's values at
/// `sigma_threshold²` (1e-40, 1e-32), off σ = 0's by `vsigma × σ`, far
/// below the bar, so they are compared at σ = 0.
const GOLDEN_REL: f64 = 1e-12;

/// The largest `s` whose correlation rows are held to their own `|e|`.
const CANCELLATION_S: f64 = 1.0;

#[test]
fn each_part_matches_libxc_over_the_ladder() {
    for (functional, file) in CASES {
        let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
        let rows = array.shape[0];
        assert_eq!(array.shape[1], 5, "{file}");
        let n_s = 21;
        assert_eq!(rows % n_s, 0, "{file}");
        // First axis fastest: column c is data[c * rows..].
        let col = |c: usize| &array.data[c * rows..(c + 1) * rows];
        let (rho, sigma, e, vrho, vsigma) = (col(0), col(1), col(2), col(3), col(4));
        let mut worst = [0.0f64; 3];
        for i in 0..rows {
            // Density-major: row i is s = 0.5 (i mod 21).
            let s = 0.5 * (i % n_s) as f64;
            let cancels = functional == Functional::PbeC && s > CANCELLATION_S;
            let scale = if cancels { e[i - i % n_s] } else { e[i] }.abs();
            let got = functional.eval(rho[i], sigma[i]);
            let errs = [
                (got.e - e[i]).abs() / scale,
                (got.vrho - vrho[i]).abs() / (scale / rho[i]),
                (got.vsigma - vsigma[i]).abs() * sigma_at(rho[i], 1.0) / scale,
            ];
            assert!(
                errs.iter().all(|&r| r <= GOLDEN_REL),
                "{file} row {i}, rho {} s {s}: e {} vs {}, vrho {} vs {}, vsigma {} vs {} \
                 ({:.1e}, {:.1e}, {:.1e})",
                rho[i],
                got.e,
                e[i],
                got.vrho,
                vrho[i],
                got.vsigma,
                vsigma[i],
                errs[0],
                errs[1],
                errs[2]
            );
            for (w, r) in worst.iter_mut().zip(errs) {
                *w = w.max(r);
            }
        }
        println!(
            "{file}: worst e {:.1e}, vrho {:.1e}, vsigma {:.1e} over {rows} rows",
            worst[0], worst[1], worst[2]
        );
    }
}

/// At σ = 0 every gradient term is a product with `x` or `y`, exactly
/// zero (`pbe.rs`'s module doc), so the bar, 1e-14, is met with room:
/// the terms left are Slater's and the modified PW92's, summed in their
/// order. (libxc's PBE correlation is over `LDA_C_PW_MOD`, `A = 0.0310907`,
/// not `LDA_C_PW`'s 0.031091, 6e-6 apart in `ε`.)
#[test]
fn sigma_zero_is_slater_plus_modified_pw92() {
    let mut rng = XorShiftRng::seed_from_u64(55920);
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs();
    for _ in 0..200 {
        let rho = 10f64.powf(rng.random_range(-8.0..3.0));
        let lda = lda::slater(rho) + lda::pw92_mod(rho);
        let got = Functional::Pbe.eval(rho, 0.0);
        assert!(
            rel(got.e, lda.e) <= 1e-14 && rel(got.vrho, lda.vrho) <= 1e-14,
            "rho {rho}: {got:?} vs {lda:?}"
        );
        // Each part's vsigma is its finite limit, and they cancel: libxc's
        // μ is β π²/3 to the digit, PBE's choice that the second-order
        // gradient terms of exchange and correlation cancel at σ → 0.
        let (x, c) = (
            Functional::PbeX.eval(rho, 0.0).vsigma,
            Functional::PbeC.eval(rho, 0.0).vsigma,
        );
        assert!(x.is_finite() && x < 0.0 && c > 0.0, "rho {rho}: {x} {c}");
        assert!(got.vsigma.abs() <= 1e-14 * c, "rho {rho}: {x} + {c}");
    }
}

#[test]
fn pbe_is_exchange_plus_correlation() {
    for (rho, sigma) in [(1e-6, 1e-9), (0.3, 0.2), (42.0, 7.0)] {
        let sum = Functional::PbeX.eval(rho, sigma) + Functional::PbeC.eval(rho, sigma);
        assert_eq!(Functional::Pbe.eval(rho, sigma), sum);
    }
}

#[test]
fn a_density_at_or_below_zero_gives_zeros() {
    for functional in [Functional::PbeX, Functional::PbeC, Functional::Pbe] {
        for rho in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(functional.eval(rho, 1.0), Xc::default(), "{functional:?}");
        }
    }
}

/// Check (a): `vrho` against `(e(ρ + h) − e(ρ − h)) / 2h` at fixed σ,
/// `h = η ρ`, and `vsigma` against the same in σ at fixed ρ, `h = η σ`.
/// Each error is measured against the scale `E` of the golden test:
/// `|e|` for exchange, `ρ |ε_c|` (the modified PW92's `|e|`) for
/// correlation at every `s`, since its `e` cancels at large `s`; vrho's
/// against `E/ρ`, vsigma's against `E/σ`.
///
/// The bars. Truncation is `h² e'''/6`. In ρ at fixed σ each part is a
/// sum of powers of ρ between `ρ^{4/3}` (the LDA) and `ρ^{4/3 − 8/3}`
/// (exchange's `x ∝ ρ^{−8/3}`; correlation's `y ∝ ρ^{−7/3}` under
/// `ρ ε ≈ ρ^{1}`, the same `−4/3`), and a power `p` gives
/// `η² |p (p − 1)(p − 2)|/6` relative to `E/ρ`, at most
/// `(4/3)(7/3)(10/3)/6 η² = 1.7 η²`. In σ, exchange's `F(x)` gives at most
/// `η² max_u u³κ²/(κ + u)⁴ = (27/256) κ η² = 0.09 η²` relative to
/// `E/σ`, and correlation's `ln(1 + g)` in `y` is of the same order.
/// Rounding is `ε_mach E / h` against `E/ρ` (or `E/σ`), `ε_mach/η`,
/// since each part is computed to a few ulps of `E`. At `η = 1e-4`:
/// truncation 1.7e-8, rounding 2e-12; the bar, 1e-7, is six times the
/// larger.
const FD_ETA: f64 = 1e-4;
const FD_REL: f64 = 1e-7;

#[test]
fn partials_are_central_differences_of_e() {
    let mut rng = XorShiftRng::seed_from_u64(5592);
    for (functional, _) in CASES {
        let (mut worst_rho, mut worst_sigma) = (0.0f64, 0.0f64);
        for _ in 0..500 {
            // ρ log-uniform over the ladder's range, 1e-8 to 1e3; s
            // uniform over its 0 to 10, off 0 so that `h = η σ > 0`.
            let rho = 10f64.powf(rng.random_range(-8.0..3.0));
            let s = rng.random_range(0.05..10.0);
            let sigma = sigma_at(rho, s);
            let got = functional.eval(rho, sigma);
            let scale = match functional {
                Functional::PbeX => got.e.abs(),
                _ => lda::pw92_mod(rho).e.abs(),
            };
            let h = FD_ETA * rho;
            let fd =
                (functional.eval(rho + h, sigma).e - functional.eval(rho - h, sigma).e) / (2.0 * h);
            let r_rho = (fd - got.vrho).abs() / (scale / rho);
            let h = FD_ETA * sigma;
            let fd =
                (functional.eval(rho, sigma + h).e - functional.eval(rho, sigma - h).e) / (2.0 * h);
            let r_sigma = (fd - got.vsigma).abs() / (scale / sigma);
            assert!(
                r_rho <= FD_REL && r_sigma <= FD_REL,
                "{functional:?} rho {rho} s {s}: vrho {} ({r_rho:.1e}), vsigma {} ({r_sigma:.1e})",
                got.vrho,
                got.vsigma
            );
            worst_rho = worst_rho.max(r_rho);
            worst_sigma = worst_sigma.max(r_sigma);
        }
        println!(
            "{functional:?}: worst central difference vrho {worst_rho:.1e}, vsigma {worst_sigma:.1e}"
        );
    }
}

/// Every value and second partial is finite at every ρ > 0 and σ >= 0
/// (`pbe.rs`'s module doc, "Far from the nuclei"): a property of the closed forms, so it is
/// checked at each point, no tolerance. ρ runs a log ladder over
/// [1e-300, 1e3], 8 to the decade; σ is 0, `σ(s)` for `s` a log ladder over
/// [1e-3, 1e3] (4 to the decade), and a log ladder of σ itself over
/// [1e-320, 1e300] (one per 5 decades) with f64's smallest σ, 5e-324.
#[test]
fn every_value_is_finite_at_every_positive_density() {
    let mut sigmas = vec![0.0, f64::from_bits(1)];
    sigmas.extend((-3 * 4..=3 * 4).map(|k| f64::from(k) / 4.0));
    let n_s = sigmas.len();
    sigmas.extend((-64..=60).map(|k| 10f64.powi(5 * k)));
    let mut checked = 0;
    for k in -300 * 8..=3 * 8 {
        let rho = 10f64.powf(f64::from(k) / 8.0);
        for (j, &v) in sigmas.iter().enumerate() {
            // Entries 2..n_s are log10 s; the rest are σ.
            let sigma = if (2..n_s).contains(&j) {
                sigma_at(rho, 10f64.powf(v))
            } else {
                v
            };
            for functional in [Functional::PbeX, Functional::PbeC, Functional::Pbe] {
                let (got, second) = eval2(functional, rho, sigma);
                assert!(
                    [got.e, got.vrho, got.vsigma].iter().all(|v| v.is_finite())
                        && partials(second).iter().all(|v| v.is_finite()),
                    "{functional:?} rho {rho:e} sigma {sigma:e}: {got:?} {second:?}"
                );
                checked += 1;
            }
        }
    }
    println!("finite at {checked} (functional, rho, sigma) points");
}

fn eval2(functional: Functional, rho: f64, sigma: f64) -> (Xc, Xc2) {
    functional.eval2(rho, sigma)
}

fn partials(second: Xc2) -> [f64; 3] {
    [second.v2rho2, second.v2rhosigma, second.v2sigma2]
}

const PARTIALS: [&str; 3] = ["v2rho2", "v2rhosigma", "v2sigma2"];

/// The two parts' second goldens, and libxc's `sigma_threshold` for each
/// (`xc2.json`).
const SECOND: [(Functional, &str, f64); 2] = [
    (Functional::PbeX, "xc2_gga_x_pbe.npy", 1e-20),
    (Functional::PbeC, "xc2_gga_c_pbe.npy", 1e-16),
];

/// `(ρ, σ, [v2rho2, v2rhosigma, v2sigma2])` of every row of a golden.
fn second_golden(file: &str) -> Vec<(f64, f64, [f64; 3])> {
    let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
    let n = array.shape[0];
    assert_eq!(array.shape, [45 * 21, 5], "{file}");
    let at = |c: usize, i: usize| array.data[c * n + i];
    (0..n)
        .map(|i| (at(0, i), at(1, i), [at(2, i), at(3, i), at(4, i)]))
        .collect()
}

/// PBE's `γ`, and the modified PW92's `A` and `α₁` (`pbe.rs`, `lda.rs`).
const GAMMA: f64 = (1.0 - std::f64::consts::LN_2) / (PI * PI);
const PW_A: f64 = 0.0310907;
const PW_ALPHA1: f64 = 0.21370;

/// The bar of the second partials against libxc: [`GOLDEN_REL`] of each value
/// itself, but for correlation at two sets of rows, where **libxc's** terms
/// cancel (`pbe.rs`'s do not). The s = 0 rows store σ = 0 and are libxc's
/// values at `sigma_threshold²`, so they are compared there: at ρ = 1e-8
/// `v2sigma2` has already moved 2e-11 by it.
///
/// - **s >= 8**, every density. libxc differentiates `g = (β/γ) y N/D` as the
///   quotient it is. With `t = A y` large, the terms of `∂²g/∂η²`
///   (`η = ln y`), `N''/D`, `2N'D'/D²`, `N D''/D²` and `2N D'²/D³`, go to 2,
///   8, 2 and 8 times `q = (β/γ)/A`, 20 q together, while their sum goes as
///   `4q/t²`. Over `1 + g → 1 + q` and at eight roundings a term (4 ε_mach),
///   that is an error `R = 4 ε_mach × 20 q/(1 + q)` in `∂²H/∂η²` over `γ`,
///   which enters `v2rho2` as `(49/9)(γ/ρ) R`, `v2rhosigma` as
///   `(7/3)(γ/σ) R` and `v2sigma2` as `(γρ/σ²) R`.
/// - **`v2rho2` at two rows, (ρ, s) = (1e-7.75, 1) and (1e-4.25, 0.5)**,
///   beside its sign change in s: 0.30 and 8.6e-4 of its σ = 0 value, the
///   LDA's, which `H`'s part cancels. The terms are held to `GOLDEN_REL`, so
///   the bar is that of the σ = 0 value (3.3e-12 and 1.2e-9 of the row's).
fn second_bar(
    functional: Functional,
    row: (usize, usize),
    golden: &[(f64, f64, [f64; 3])],
) -> [f64; 3] {
    let (k, j) = row;
    let (rho, sigma, value) = golden[21 * k + j];
    let mut bar = value.map(|v| GOLDEN_REL * v.abs());
    if functional == Functional::PbeC && j >= 16 {
        let q = (-lda::pw92_mod(rho).e / rho / GAMMA).exp_m1();
        let r = 4.0 * f64::EPSILON * 20.0 * q / (1.0 + q) * GAMMA;
        let terms = [
            49.0 / 9.0 * r / rho,
            7.0 / 3.0 * r / sigma,
            r * rho / (sigma * sigma),
        ];
        for (b, t) in bar.iter_mut().zip(terms) {
            *b = b.max(t);
        }
    }
    // The ladder is ρ = 10^(k/4 − 8), s = j/2.
    if functional == Functional::PbeC && [(1, 2), (15, 1)].contains(&row) {
        bar[0] = GOLDEN_REL * golden[21 * k].2[0].abs();
    }
    bar
}

#[test]
fn each_part_s_second_partials_match_libxc_over_the_ladder() {
    for (functional, file, sigma_threshold) in SECOND {
        let golden = second_golden(file);
        let (mut worst, mut ratio, mut past) = ([0.0f64; 3], [0.0f64; 3], [0; 3]);
        for (i, &(rho, sigma, value)) in golden.iter().enumerate() {
            let at = sigma.max(sigma_threshold * sigma_threshold);
            let got = partials(eval2(functional, rho, at).1);
            let bar = second_bar(functional, (i / 21, i % 21), &golden);
            for c in 0..3 {
                let error = (got[c] - value[c]).abs();
                assert!(
                    error <= bar[c],
                    "{file} row {i}, rho {rho} s {}: {} {} vs {}, {error:e} over bar {:e}",
                    0.5 * (i % 21) as f64,
                    PARTIALS[c],
                    got[c],
                    value[c],
                    bar[c]
                );
                let rel = error / value[c].abs();
                worst[c] = worst[c].max(rel);
                ratio[c] = ratio[c].max(error / bar[c]);
                past[c] += usize::from(rel > GOLDEN_REL);
            }
        }
        for c in 0..3 {
            println!(
                "{file} {}: worst relative {:.1e}, {:.2} of its bar, {} rows past 1e-12",
                PARTIALS[c], worst[c], ratio[c], past[c]
            );
        }
    }
}

/// Check (a), the second partials, at every ladder point: `v2rho2` against
/// the five-point central difference of `vrho` in ρ, `v2rhosigma` against
/// `vrho`'s in σ and `vsigma`'s in ρ, `v2sigma2` against `vsigma`'s in σ,
/// steps `η ρ` and `η σ` (at σ = 0 the differences in ρ alone).
///
/// Every error is taken as an energy density (times `ρ²`, `ρσ` or `σ²`), and
/// the point's scale is `E`, the sum of the magnitudes of `e`, `ρ vrho`,
/// `σ vsigma` and the three second partials so scaled. The bar, by analysis:
///
/// - truncation `h⁴ |f⁽⁵⁾| / 30`, `f` a first partial. Each part of `e` is a
///   combination of powers of ρ, the steepest `ρ^{−4/3}` (exchange's
///   `x ∝ ρ^{−8/3}` over `ρ^{4/3}`), whose sixth derivative is
///   `|p (p − 1)…(p − 5)| = 1541` of it; correlation's `ρ/t² ∝ ρ^{17/3}` at
///   large `t` gives 289, and σ's powers less. So `(1541/30) η⁴ E`.
/// - rounding `1.5 δ/η` (the weights' absolute sum, 18/12), `δ` that of the
///   first partials: 4 ε_mach of the largest term, `|e|` for exchange and
///   `ρ |ε_c|` for correlation, whose `ε + H` cancels, with beside it
///   `ρ A (1 + α₁ r_s)`, PW92's `ln(1 + 1/D)` being rounded beside 1.
const FD2_ETA: f64 = 1e-3;

#[test]
fn second_partials_are_central_differences_of_the_first() {
    for (functional, file, _) in SECOND {
        let (mut worst, mut worst_ratio) = (0.0f64, 0.0f64);
        for (rho, sigma, _) in second_golden(file) {
            let (value, second) = eval2(functional, rho, sigma);
            let first = |k: f64, l: f64| {
                let xc = functional.eval(rho * (1.0 + k * FD2_ETA), sigma * (1.0 + l * FD2_ETA));
                [xc.vrho * rho, xc.vsigma * sigma]
            };
            // [vrho, vsigma]'s logarithmic difference along (ρ, σ)'s (a, b).
            let difference = |a: f64, b: f64| {
                let at = |k: f64| first(k * a, k * b);
                let (m2, m1, p1, p2) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
                [0, 1].map(|c| (m2[c] - 8.0 * m1[c] + 8.0 * p1[c] - p2[c]) / (12.0 * FD2_ETA))
            };
            let [rr, rs, ss] = [
                second.v2rho2 * rho * rho,
                second.v2rhosigma * rho * sigma,
                second.v2sigma2 * sigma * sigma,
            ];
            let scale = [value.e, value.vrho * rho, value.vsigma * sigma, rr, rs, ss]
                .iter()
                .map(|v| v.abs())
                .sum::<f64>();
            let term = match functional {
                Functional::PbeX => value.e.abs(),
                _ => {
                    let r_s = (3.0 / (4.0 * PI * rho)).cbrt();
                    lda::pw92_mod(rho).e.abs() + rho * PW_A * (1.0 + PW_ALPHA1 * r_s)
                }
            };
            let bar =
                1541.0 / 30.0 * FD2_ETA.powi(4) * scale + 1.5 * 4.0 * f64::EPSILON * term / FD2_ETA;
            let (by_rho, by_sigma) = (difference(1.0, 0.0), difference(0.0, 1.0));
            for (what, got, fd) in [
                ("v2rho2 of vrho", rr, by_rho[0]),
                ("v2rhosigma of vsigma", rs, by_rho[1]),
                ("v2rhosigma of vrho", rs, by_sigma[0]),
                ("v2sigma2 of vsigma", ss, by_sigma[1]),
            ] {
                let error = (got - fd).abs();
                assert!(
                    error <= bar,
                    "{functional:?} rho {rho} sigma {sigma}: {what} {got} vs {fd}, \
                     {error:e} over bar {bar:e}"
                );
                worst = worst.max(error / scale);
                worst_ratio = worst_ratio.max(error / bar);
            }
        }
        println!(
            "{functional:?}: worst central difference {worst:.1e} of E, {worst_ratio:.2} of its bar"
        );
    }
}

/// At σ = 0 `v2rho2` is the LDA's, exchange's and correlation's
/// `v2rhosigma` cancel as their `vsigma` do, and the value is `eval`'s.
#[test]
fn sigma_zero_second_partials_are_the_lda_s() {
    for rho in [1e-20, 1e-6, 0.3, 42.0] {
        let x = eval2(Functional::PbeX, rho, 0.0).1;
        let c = eval2(Functional::PbeC, rho, 0.0).1;
        let slater = Functional::Slater.eval2(rho, 0.0).1;
        assert!((x.v2rho2 - slater.v2rho2).abs() <= 1e-14 * slater.v2rho2.abs());
        assert!((x.v2rhosigma + c.v2rhosigma).abs() <= 1e-14 * x.v2rhosigma.abs());
        for (rho, sigma) in [
            (rho, 0.0),
            (rho, sigma_at(rho, 0.7)),
            (rho, sigma_at(rho, 7.0)),
        ] {
            for f in [Functional::PbeX, Functional::PbeC, Functional::Pbe] {
                assert_eq!(eval2(f, rho, sigma).0, f.eval(rho, sigma), "{f:?}");
            }
        }
    }
    for rho in [0.0, -1e-14, -3.0] {
        assert_eq!(eval2(Functional::Pbe, rho, 1.0), Default::default());
    }
}

/// Exchange scales: at fixed `s` its second partials go as `ρ^{−2/3}`,
/// `ρ^{−7/3}` and `ρ^{−4}`, held to [`GOLDEN_REL`] far below the ladder.
#[test]
fn exchange_second_partials_scale_to_low_density() {
    for s in [0.0, 0.3, 3.0, 30.0] {
        let one = partials(eval2(Functional::PbeX, 1.0, sigma_at(1.0, s)).1);
        for rho in [1e-15f64, 1e-30, 1e-60, 1e-76] {
            let got = partials(eval2(Functional::PbeX, rho, sigma_at(rho, s)).1);
            let r13 = rho.cbrt();
            let scaled = [
                got[0] * r13 * r13,
                got[1] * r13 * rho * rho,
                got[2] * rho * rho * rho * rho,
            ];
            for c in 0..3 {
                assert!(
                    (scaled[c] - one[c]).abs() <= GOLDEN_REL * one[c].abs(),
                    "rho {rho:e} s {s}: {} {} vs {}",
                    PARTIALS[c],
                    scaled[c],
                    one[c]
                );
            }
        }
    }
}

fn thirds(third: Xc3) -> [f64; 4] {
    [
        third.v3rho3,
        third.v3rho2sigma,
        third.v3rhosigma2,
        third.v3sigma3,
    ]
}

const THIRDS: [&str; 4] = ["v3rho3", "v3rho2sigma", "v3rhosigma2", "v3sigma3"];

/// The two parts' third goldens, and libxc's `sigma_threshold` for each
/// (`xc3.json`).
const THIRD: [(Functional, &str, f64); 2] = [
    (Functional::PbeX, "xc3_gga_x_pbe.npy", 1e-20),
    (Functional::PbeC, "xc3_gga_c_pbe.npy", 1e-16),
];

/// `(ρ, σ, [v3rho3, v3rho2sigma, v3rhosigma2, v3sigma3])` of every row of a
/// golden.
fn third_golden(file: &str) -> Vec<(f64, f64, [f64; 4])> {
    let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
    let n = array.shape[0];
    assert_eq!(array.shape, [45 * 21, 6], "{file}");
    let at = |c: usize, i: usize| array.data[c * n + i];
    (0..n)
        .map(|i| (at(0, i), at(1, i), [2, 3, 4, 5].map(|c| at(c, i))))
        .collect()
}

/// Correlation's rows, `(k, j)` of the ladder `ρ = 10^(k/4 − 8)`, `s = j/2`,
/// below s = 5.5 where libxc's terms cancel to more than 1e-12 of a value: at
/// the lowest densities, `t` between 1.1 and 1.8.
const LIBXC_CANCELS: [(usize, usize); 5] = [(0, 5), (1, 4), (1, 5), (2, 5), (3, 5)];

/// The bar of the third partials against libxc: [`GOLDEN_REL`] of each value
/// itself, but for correlation at s >= 5.5 and at [`LIBXC_CANCELS`], where
/// **libxc's** terms cancel, as [`second_bar`] has it for the second ones
/// (`pbe.rs`'s do not: its integers are exact).
///
/// libxc differentiates `g = (β/γ) y N/D` as the quotient it is. With
/// `f = y N`, `y³ ∂³(f/D)/∂y³` is `−3f''D'/D²`, `−3f'D''/D²`, `6f'D'²/D³`,
/// `6f D'D''/D³` and `−6f D'³/D⁴`, which over `q = (β/γ)/A` rise with `t = A y` to
/// 12, 12, 48, 24 and 48, 144 q together, while their sum falls as `1/t²`;
/// `y² ∂²` has 20 q (`second_bar`). At eight roundings a term (4 ε_mach) and over
/// `1 + g`, that is `R₃ = 144 R` and `R₂ = 20 R`, `R = 4 ε_mach γ q/(1 + q)`, and
/// from `ρ∂y/∂ρ = −(7/3) y`, `y∂/∂y = ∂/∂η` and the third partials' own form in
/// `∂/∂η` (`pbe.rs`), they enter
///
/// - `ρ² v3rho3` as `(343/27) R₃ + (343/9) R₂`,
/// - `ρσ v3rho2sigma` as `(49/9) R₃ + 14 R₂`,
/// - `σ² v3rhosigma2` as `(7/3) R₃ + (11/3) R₂`,
/// - `(σ³/ρ) v3sigma3` as `R₃`.
fn third_bar(
    functional: Functional,
    row: (usize, usize),
    (rho, sigma, value): (f64, f64, [f64; 4]),
) -> [f64; 4] {
    let own = value.map(|v| GOLDEN_REL * v.abs());
    if functional != Functional::PbeC || row.1 < 11 && !LIBXC_CANCELS.contains(&row) {
        return own;
    }
    let q = (-lda::pw92_mod(rho).e / rho / GAMMA).exp_m1();
    let r = 4.0 * f64::EPSILON * GAMMA * q / (1.0 + q);
    let (r2, r3) = (20.0 * r, 144.0 * r);
    let terms = [
        (343.0 / 27.0 * r3 + 343.0 / 9.0 * r2) / (rho * rho),
        (49.0 / 9.0 * r3 + 14.0 * r2) / (rho * sigma),
        (7.0 / 3.0 * r3 + 11.0 / 3.0 * r2) / (sigma * sigma),
        r3 * rho / sigma.powi(3),
    ];
    std::array::from_fn(|c| own[c].max(terms[c]))
}

/// The s = 0 rows are libxc's values at `sigma_threshold²`, and are compared
/// there, as the second partials'.
#[test]
fn each_part_s_third_partials_match_libxc_over_the_ladder() {
    for (functional, file, sigma_threshold) in THIRD {
        let (mut worst, mut ratio, mut past) = ([0.0f64; 4], [0.0f64; 4], [0; 4]);
        for (i, row) in third_golden(file).into_iter().enumerate() {
            let (rho, sigma, value) = row;
            let at = sigma.max(sigma_threshold * sigma_threshold);
            let got = thirds(functional.eval3(rho, at).2);
            let bar = third_bar(functional, (i / 21, i % 21), row);
            for c in 0..4 {
                let error = (got[c] - value[c]).abs();
                assert!(
                    error <= bar[c],
                    "{file} row {i}, rho {rho} s {}: {} {} vs {}, {error:e} over bar {:e}",
                    0.5 * (i % 21) as f64,
                    THIRDS[c],
                    got[c],
                    value[c],
                    bar[c]
                );
                let rel = error / value[c].abs();
                worst[c] = worst[c].max(rel);
                ratio[c] = ratio[c].max(error / bar[c]);
                past[c] += usize::from(rel > GOLDEN_REL);
            }
        }
        for c in 0..4 {
            println!(
                "{file} {}: worst relative {:.1e}, {:.2} of its bar, {} rows past 1e-12",
                THIRDS[c], worst[c], ratio[c], past[c]
            );
        }
    }
}

/// Check (a), the third partials, at every ladder point: each against the
/// five-point central difference of each second one it derives from, in ρ and
/// in σ, steps `η ρ` and `η σ` (at σ = 0 the differences in ρ alone).
///
/// The errors, the scale `E` (the third partials' magnitudes with the rest) and
/// the bar are the second partials' ([`FD2_ETA`]), one order up: the truncation
/// is by the seventh derivative of the steepest power, `ρ^{−4/3}`,
/// `1541 × 22/3 = 11301`, so `(11301/30) η⁴ E`; and the rounding `1.5 δ/η` has
/// `δ = 4 ε_mach` of `E`, which holds the second partials' own terms, and of
/// the same LDA term beside it.
#[test]
fn third_partials_are_central_differences_of_the_second() {
    for (functional, file, _) in THIRD {
        let (mut worst, mut worst_ratio) = (0.0f64, 0.0f64);
        for (rho, sigma, _) in third_golden(file) {
            let (value, second, third) = functional.eval3(rho, sigma);
            // [v2rho2, v2rhosigma, v2sigma2]'s logarithmic difference along
            // (ρ, σ)'s (a, b).
            let difference = |a: f64, b: f64| {
                let at = |k: f64| {
                    let r = rho * (1.0 + k * a * FD2_ETA);
                    let g = sigma * (1.0 + k * b * FD2_ETA);
                    let [rr, rs, ss] = partials(functional.eval2(r, g).1);
                    [rr * rho * rho, rs * rho * sigma, ss * sigma * sigma]
                };
                let (m2, m1, p1, p2) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
                [0, 1, 2].map(|c| (m2[c] - 8.0 * m1[c] + 8.0 * p1[c] - p2[c]) / (12.0 * FD2_ETA))
            };
            let [rrr, rrs, rss, sss] = thirds(third);
            let got = [
                rrr * rho.powi(3),
                rrs * rho * rho * sigma,
                rss * rho * sigma * sigma,
                sss * sigma.powi(3),
            ];
            let [rr, rs, ss] = partials(second);
            let scale = [value.e, value.vrho * rho, value.vsigma * sigma]
                .into_iter()
                .chain([rr * rho * rho, rs * rho * sigma, ss * sigma * sigma])
                .chain(got)
                .map(f64::abs)
                .sum::<f64>();
            let term = match functional {
                Functional::PbeX => value.e.abs(),
                _ => {
                    let r_s = (3.0 / (4.0 * PI * rho)).cbrt();
                    lda::pw92_mod(rho).e.abs() + rho * PW_A * (1.0 + PW_ALPHA1 * r_s)
                }
            };
            let bar = 11301.0 / 30.0 * FD2_ETA.powi(4) * scale
                + 1.5 * 4.0 * f64::EPSILON * (scale + term) / FD2_ETA;
            let (by_rho, by_sigma) = (difference(1.0, 0.0), difference(0.0, 1.0));
            for c in 0..3 {
                for (of, by, fd) in [(c, "rho", by_rho[c]), (c + 1, "sigma", by_sigma[c])] {
                    let error = (got[of] - fd).abs();
                    assert!(
                        error <= bar,
                        "{functional:?} rho {rho} sigma {sigma}: {} by {by} {} vs {fd}, \
                         {error:e} over bar {bar:e}",
                        THIRDS[of],
                        got[of]
                    );
                    worst = worst.max(error / scale);
                    worst_ratio = worst_ratio.max(error / bar);
                }
            }
        }
        println!(
            "{functional:?}: worst central difference {worst:.1e} of E, {worst_ratio:.2} of its bar"
        );
    }
}

/// The rest of `eval3` is `eval2`; every third partial is finite over the
/// second ones' points (a coarser ladder of them), an f64's overflow 0; at
/// σ = 0 `v3rho3` is the LDA's; and a density at or below 0 gives zeros.
#[test]
fn eval3_carries_eval2_and_is_finite() {
    for k in -300 * 2..=3 * 2 {
        let rho = 10f64.powf(f64::from(k) / 2.0);
        let of_s = (-3 * 4..=3 * 4).map(|k| sigma_at(rho, 10f64.powf(f64::from(k) / 4.0)));
        let ladder = (-64..=60).map(|k| 10f64.powi(5 * k));
        for sigma in [0.0, f64::from_bits(1)]
            .into_iter()
            .chain(of_s)
            .chain(ladder)
        {
            for functional in [Functional::PbeX, Functional::PbeC, Functional::Pbe] {
                let (xc, xc2, xc3) = functional.eval3(rho, sigma);
                assert_eq!((xc, xc2), functional.eval2(rho, sigma), "{functional:?}");
                assert!(
                    thirds(xc3).iter().all(|v| v.is_finite()),
                    "{functional:?} rho {rho:e} sigma {sigma:e}: {xc3:?}"
                );
            }
        }
    }
    for rho in [1e-20, 1e-6, 0.3, 42.0] {
        let slater = Functional::Slater.eval3(rho, 0.0).2.v3rho3;
        let pw92 = lda::pw92_mod_d3(rho).2.v3rho3;
        for (functional, want) in [(Functional::PbeX, slater), (Functional::PbeC, pw92)] {
            let got = functional.eval3(rho, 0.0).2.v3rho3;
            assert!(
                (got - want).abs() <= 1e-14 * want.abs(),
                "{functional:?} {rho}"
            );
        }
    }
    for rho in [0.0, -1e-14, -3.0] {
        assert_eq!(Functional::Pbe.eval3(rho, 1.0), Default::default());
    }
}

/// Exchange scales: at fixed `s` its third partials go as `ρ^{−5/3}`,
/// `ρ^{−10/3}`, `ρ^{−5}` and `ρ^{−20/3}`, held to [`GOLDEN_REL`] far below the
/// ladder.
#[test]
fn exchange_third_partials_scale_to_low_density() {
    for s in [0.0, 0.3, 3.0, 30.0] {
        let one = thirds(Functional::PbeX.eval3(1.0, sigma_at(1.0, s)).2);
        for rho in [1e-15f64, 1e-30, 1e-45] {
            let got = thirds(Functional::PbeX.eval3(rho, sigma_at(rho, s)).2);
            let r53 = rho * rho.cbrt() * rho.cbrt();
            for c in 0..4 {
                // Each step in σ is ρ^{−5/3} more.
                let scaled = (0..=c).fold(got[c], |v, _| v * r53);
                assert!(
                    (scaled - one[c]).abs() <= GOLDEN_REL * one[c].abs(),
                    "rho {rho:e} s {s}: {} {scaled} vs {}",
                    THIRDS[c],
                    one[c]
                );
            }
        }
    }
}
