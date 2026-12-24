//! The spin-polarised LDAs (`Functional::eval_spin`, `lda::pw92_mod_spin`)
//! against libxc 7.0.0's polarised values (`tests/data/xc_spin_lda_*.npy`)
//! over the goldens' whole (ρ, ζ) ladder, an empty channel included; `vrho_a`
//! and `vrho_b` against central differences of `e`; and the closed-shell
//! limit.

#[path = "common/xc_spin.rs"]
mod xc_spin;

use std::f64::consts::PI;

use fb_grid::xc::{Functional, Xc, XcSpin, lda};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use xc_spin::{FIRST, Row, closed_shell, difference, first, golden, rel, swapped};

/// An LDA by its two forms, and its golden.
struct Case {
    name: &'static str,
    spin: fn([f64; 2]) -> XcSpin,
    closed: fn(f64) -> Xc,
    golden: fn() -> Vec<Row>,
}

macro_rules! case {
    ($functional:ident, $code:literal) => {
        Case {
            name: stringify!($functional),
            spin: |rho| Functional::$functional.eval_spin(rho, [0.0; 3]),
            closed: |rho| Functional::$functional.eval(rho, 0.0),
            golden: || golden($code),
        }
    };
}

/// Every LDA. libxc has no golden of `LDA_C_PW_MOD` here; its `e` and `vrho`
/// are `GGA_C_PBE`'s at `s = 0`, whose rows hold libxc's values at
/// `σ_aa = σ_bb = sigma_threshold²` = 1e-32: off σ = 0's by `vsigma × σ`,
/// `0.004 ρ^{−4/3} × 2e-32` against `ρ |ε|` = 1.6e-11 at ρ = 1e-8, the
/// largest, so by 3e-13 of it, under the bar. The `ζ = 1` `vrho_b` is not among them ([`is_dropped`]).
const CASES: [Case; 5] = [
    case!(Slater, "lda_x"),
    case!(Vwn5, "lda_c_vwn"),
    case!(VwnRpa, "lda_c_vwn_rpa"),
    case!(Pw92, "lda_c_pw"),
    Case {
        name: "Pw92Mod",
        spin: lda::pw92_mod_spin,
        closed: lda::pw92_mod,
        golden: || {
            golden("gga_c_pbe")
                .into_iter()
                .filter(|row| row.i_s == 0 && row.i_cosine == 0)
                .map(|mut row| {
                    row.first[3..].fill(0.0);
                    row
                })
                .collect()
        },
    },
];

/// Whether column `c` of a row is not its LDA's: `GGA_C_PBE`'s `vrho_b` at an
/// empty beta channel diverges as its spin factor's `(1 − ζ)^{−1/3}` at any
/// σ > 0, libxc's 1e-32 too, and the golden drops the term it is in.
fn is_dropped(case: &Case, row: &Row, c: usize) -> bool {
    case.name == "Pw92Mod" && row.is_empty_beta() && c == 2
}

/// The bar against libxc: the same closed forms in another order, a few ulps
/// of their terms, as `tests/xc_lda.rs`'s. The interpolation adds no
/// cancellation to speak of: it is `ε_P` less at most `ε_P/2`, and
/// `vrho_a = ε + ρ∂ε/∂ρ + (1 − ζ) ∂ε/∂ζ`, whose last term is the one of the
/// other sign, has its `1 − ζ` small where `∂ε/∂ζ` is not.
const GOLDEN_REL: f64 = 1e-12;

#[test]
fn each_lda_matches_libxc_over_the_ladder() {
    for case in &CASES {
        let rows = (case.golden)();
        let densities = if case.name == "Pw92Mod" { 23 } else { 45 };
        assert_eq!(rows.len(), 4 * densities, "{}", case.name);
        let mut worst = [0.0f64; 6];
        for row in &rows {
            let got = first((case.spin)(row.rho));
            for c in 0..6 {
                if is_dropped(case, row, c) {
                    continue;
                }
                let r = rel(got[c], row.first[c]);
                assert!(
                    r <= GOLDEN_REL,
                    "{} {:?}: {} {} vs {} ({r:.1e})",
                    case.name,
                    row.rho,
                    FIRST[c],
                    got[c],
                    row.first[c]
                );
                worst[c] = worst[c].max(r);
            }
        }
        println!(
            "{}: worst e {:.1e}, vrho_a {:.1e}, vrho_b {:.1e} over {} rows",
            case.name,
            worst[0],
            worst[1],
            worst[2],
            rows.len()
        );
    }
}

#[test]
fn lda_vwn_is_slater_plus_vwn5() {
    for rho in [[1e-6, 3e-7], [0.3, 0.0], [20.0, 42.0]] {
        let sum =
            Functional::Slater.eval_spin(rho, [0.0; 3]) + Functional::Vwn5.eval_spin(rho, [0.0; 3]);
        assert_eq!(Functional::SlaterVwn5.eval_spin(rho, [0.7, 0.1, 0.5]), sum);
    }
}

/// The bar, 1e-12 relative: at `ρ_a = ρ_b` the interpolation's `f` and `f'`
/// are 0 exactly, so both sides are the same few roundings of one form.
#[test]
fn equal_spin_densities_give_the_closed_shell() {
    let mut rng = XorShiftRng::seed_from_u64(6272);
    for case in &CASES {
        let mut worst = 0.0f64;
        for _ in 0..200 {
            // Log-uniform over the ladder's range, 1e-8 to 1e3.
            let rho = 10f64.powf(rng.random_range(-8.0..3.0));
            let pairs = closed_shell(rho, 0.0, |r, _| (case.spin)(r), |r, _| (case.closed)(r));
            for (what, got, want) in pairs {
                let r = rel(got, want);
                assert!(
                    r <= 1e-12,
                    "{} rho {rho}: {what} {got} vs {want} ({r:.1e})",
                    case.name
                );
                worst = worst.max(r);
            }
        }
        println!("{}: worst against the closed shell {worst:.1e}", case.name);
    }
}

/// Check (a): `vrho_a` and `vrho_b` against the five-point central difference
/// of `e` at the golden's densities, step `h = η ρ_x` in `ρ_x`. An empty
/// channel has no central difference: its `vrho` is the golden's check alone.
///
/// The bar, by analysis, an error in `vrho_x`, with `E = |e|` of the closed
/// shell at `ρ`:
///
/// - truncation `h⁴ |∂⁵e/∂ρ_x⁵| / 30`. `e` is analytic in `ρ_x` on the disc
///   of radius `R = ρ_x/2` about it, so by Cauchy `|∂⁵e| <= 5! M / R⁵`, `M`
///   its largest modulus there, and the truncation is at most
///   `128 η⁴ M / ρ_x`. On the disc `|ρ| <= 3ρ/2`; the arguments of `ρ_a`
///   and `ρ_b` differ by at most 30°, so `|ζ| <= 1`, and as every coefficient
///   of `f(ζ)`'s power series is positive, `|f| <= f(1) = 1`,
///   `|1 − ζ⁴| <= 2`. `r_s` changes by at most `2^{1/3}` in modulus, over
///   which each fit, between a logarithm and `1/r_s`, no more than doubles.
///   `|ε_F|` and `|α|/f''(0)` being at most `|ε_P|`,
///   `|ε| <= 2 (2|ε_P| + |ε_F| + 2|α|/f''(0)) <= 10 |ε_P|` and `M <= 15 E`.
///   Slater's `M` is `(3/2)^{4/3} e_x < 15 E` as well.
/// - rounding `1.5 δ / h`, `δ` the error of `e`: 4 ulps of the largest term it
///   sums, `E` for Slater and beside it `ρ A (1 + α₁ r_s)` for correlation,
///   whose fits' logarithms cancel (`tests/xc_lda.rs`'s second-partials bar).
///
/// `η = 3e-4` is near the least of the sum for Slater,
/// `1920 η⁴ + 1.3e-15/η`.
const FD_ETA: f64 = 3e-4;

#[test]
fn vrho_is_the_central_difference_of_e() {
    for case in &CASES {
        let (mut worst, mut worst_ratio, mut checked) = (0.0f64, 0.0f64, 0);
        for row in (case.golden)() {
            let rho = row.rho[0] + row.rho[1];
            let energy = (case.closed)(rho).e.abs();
            let rs = (3.0 / (4.0 * PI * rho)).cbrt();
            let terms = match case.name {
                "Slater" => 0.0,
                _ => rho * 0.0311 * (1.0 + 0.2137 * rs),
            };
            let got = (case.spin)(row.rho).vrho;
            for (x, &got) in got.iter().enumerate() {
                if row.rho[x] == 0.0 {
                    continue;
                }
                let h = FD_ETA * row.rho[x];
                let [fd] = difference(row.rho, row.sigma, x, h, |r, _| [(case.spin)(r).e]);
                let bar = 128.0 * FD_ETA.powi(4) * 15.0 * energy / row.rho[x]
                    + 1.5 * 4.0 * f64::EPSILON * (energy + terms) / h;
                let error = (fd - got).abs();
                assert!(
                    error <= bar,
                    "{} {:?} channel {x}: {} vs {fd}, {error:e} over bar {bar:e}",
                    case.name,
                    row.rho,
                    got
                );
                worst = worst.max(error / got.abs());
                worst_ratio = worst_ratio.max(error / bar);
                checked += 1;
            }
        }
        assert_eq!(checked, (case.golden)().len() / 4 * 7, "{}", case.name);
        println!(
            "{}: worst central difference {worst:.1e} relative, {worst_ratio:.2} of its bar",
            case.name
        );
    }
}

/// A channel at or below 0 is empty, both give zeros, and the two channels
/// may be exchanged, to the bit: the forms are symmetric in them term by term.
#[test]
fn channels_empty_and_exchange() {
    for case in &CASES {
        for empty in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!((case.spin)([0.3, empty]), (case.spin)([0.3, 0.0]));
            assert_eq!((case.spin)([empty, 0.3]), (case.spin)([0.0, 0.3]));
            assert_eq!((case.spin)([empty, -1.0]), XcSpin::default());
        }
        for row in (case.golden)() {
            let [a, b] = row.rho;
            assert_eq!((case.spin)([b, a]), swapped((case.spin)([a, b])));
        }
    }
}

/// Every value is finite at every density a grid reaches: each channel over a
/// log ladder of [1e-30, 1e3], 4 to the decade, and empty.
#[test]
fn every_value_is_finite_at_every_positive_density() {
    let ladder: Vec<f64> = (-30 * 4..=3 * 4)
        .map(|k| 10f64.powf(f64::from(k) / 4.0))
        .chain([0.0])
        .collect();
    for case in &CASES {
        for &a in &ladder {
            for &b in &ladder {
                let got = (case.spin)([a, b]);
                assert!(
                    first(got).iter().all(|v| v.is_finite()),
                    "{} {a:e} {b:e}: {got:?}",
                    case.name
                );
            }
        }
    }
}
