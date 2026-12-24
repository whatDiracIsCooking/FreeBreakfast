//! `fb_grid::xc::pbe`'s exchange and correlation against libxc 7.0.0's
//! values (`tests/data/xc_gga_*_pbe.npy`, `tests/data/README.md`'s `xc`
//! section) over the golden's whole (ρ, s) ladder; `vrho` and `vsigma`
//! against central differences of `e` at seeded random (ρ, σ); and the
//! σ = 0 limit, Slater plus the modified PW92 PBE correlation builds on.

use std::f64::consts::PI;
use std::path::PathBuf;

use fb_core::error_handling::ErrorKind;
use fb_grid::xc::{Functional, Xc, lda};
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

/// Every value is finite at every ρ > 0 and σ >= 0 (`pbe.rs`'s module
/// doc, "Far from the nuclei"): a property of the closed forms, so it is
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
                let got = functional.eval(rho, sigma);
                assert!(
                    got.e.is_finite() && got.vrho.is_finite() && got.vsigma.is_finite(),
                    "{functional:?} rho {rho:e} sigma {sigma:e}: {got:?}"
                );
                checked += 1;
            }
        }
    }
    println!("finite at {checked} (functional, rho, sigma) points");
}

/// The second partials are not written: `eval2` says so, naming the part.
#[test]
fn eval2_is_unsupported_by_name() {
    for (functional, part) in [
        (Functional::PbeX, "GGA_X_PBE"),
        (Functional::PbeC, "GGA_C_PBE"),
        (Functional::Pbe, "GGA_X_PBE"),
    ] {
        let error = functional.eval2(0.3, 0.2).expect_err("not written");
        assert_eq!(error.kind, ErrorKind::Unsupported, "{functional:?}");
        assert!(error.to_string().contains(part), "{functional:?}: {error}");
    }
}
