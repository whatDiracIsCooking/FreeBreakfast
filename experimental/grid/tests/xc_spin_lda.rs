//! The spin-polarised LDAs (`Functional::eval_spin`, `lda::pw92_mod_spin`)
//! against libxc 7.0.0's polarised values (`tests/data/xc_spin_lda_*.npy`)
//! over the goldens' whole (ρ, ζ) ladder, an empty channel included; `vrho_a`
//! and `vrho_b` against central differences of `e`; and the closed-shell
//! limit. The second partials (`Functional::eval_spin2`,
//! `lda::pw92_mod_spin_d2`) the same way, against central differences of
//! `vrho_a` and `vrho_b`.

#[path = "common/xc_spin.rs"]
mod xc_spin;

use std::f64::consts::PI;

use fb_grid::xc::{Functional, Xc, XcSpin, XcSpin2, lda};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use xc_spin::{
    FIRST, Row, SECOND, closed_shell, difference, first, golden, rel, second, swapped, swapped2,
};

/// An LDA by its two forms, and its golden.
struct Case {
    name: &'static str,
    spin: fn([f64; 2]) -> XcSpin,
    spin2: fn([f64; 2]) -> (XcSpin, XcSpin2),
    closed: fn(f64) -> Xc,
    /// The closed shell's `v2rho2`.
    closed2: fn(f64) -> f64,
    golden: fn() -> Vec<Row>,
}

macro_rules! case {
    ($functional:ident, $code:literal) => {
        Case {
            name: stringify!($functional),
            spin: |rho| Functional::$functional.eval_spin(rho, [0.0; 3]),
            spin2: |rho| Functional::$functional.eval_spin2(rho, [0.0; 3]),
            closed: |rho| Functional::$functional.eval(rho, 0.0),
            closed2: |rho| Functional::$functional.eval2(rho, 0.0).1.v2rho2,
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
        spin2: lda::pw92_mod_spin_d2,
        closed: lda::pw92_mod,
        closed2: |rho| Functional::PbeC.eval2(rho, 0.0).1.v2rho2,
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
        let sum2 = Functional::Slater.eval_spin2(rho, [0.0; 3]).1
            + Functional::Vwn5.eval_spin2(rho, [0.0; 3]).1;
        let got = Functional::SlaterVwn5.eval_spin2(rho, [0.7, 0.1, 0.5]);
        assert_eq!(got, (sum, sum2));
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
            assert_eq!((case.spin2)([0.3, empty]), (case.spin2)([0.3, 0.0]));
            assert_eq!((case.spin2)([empty, 0.3]), (case.spin2)([0.0, 0.3]));
            assert_eq!((case.spin2)([empty, -1.0]), Default::default());
        }
        for row in (case.golden)() {
            let [a, b] = row.rho;
            assert_eq!((case.spin)([b, a]), swapped((case.spin)([a, b])));
            let (xc, xc2) = (case.spin2)([a, b]);
            assert_eq!(xc, (case.spin)([a, b]));
            assert_eq!((case.spin2)([b, a]), (swapped(xc), swapped2(xc2)));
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
                let got = (case.spin2)([a, b]);
                assert!(
                    first(got.0)
                        .into_iter()
                        .chain(second(got.1))
                        .all(f64::is_finite),
                    "{} {a:e} {b:e}: {got:?}",
                    case.name
                );
            }
        }
    }
}

/// The rounding of correlation's `[aa, ab, bb]` `v2rho2`, libxc's the larger
/// and this module's within it, a bound in absolute terms, of the module doc's
/// `ρ v2rho2 = ε_l + ε_ll + c₁ ε_lζ + c₂ ε_ζζ`:
///
/// - a fit's `ε`, `ε_l` and `ε_ll` are each off by at most `δ`. PW92's
///   `2A (1 + α₁ r_s) ln(1 + 1/D)` has its argument rounded beside 1, half an
///   ulp, so by `A (1 + α₁ r_s)` ulps; VWN's logarithms and arctangents are
///   of order `A` and cancel, an ulp of that. Beside either are the few
///   roundings, 4, of `E`, the closed shell's `|ε|`, and those of `1 − ζ`,
///   which libxc takes as a difference: `1/(1 − ζ)` ulps more.
/// - `ε_F` and `α/f''(0)` are off by no more than half and all of `δ`, so with
///   the weights' `(f ζ⁴)' <= 4ζ³ f + f'` and the rest of the module doc's,
///   `ε_l + ε_ll` is off by `2δ`, `ε_lζ` by `(10 ζ³ f + 1.5 f') δ` and
///   `ε_ζζ` by `(2.5 (12 ζ² f + 8 ζ³ f') + 1.5 f'') δ`. VWN_RPA's weight, `f`
///   alone, is within them.
fn rounding(case: &Case, row: &Row) -> [f64; 3] {
    let rho = row.rho[0] + row.rho[1];
    let rs = (3.0 / (4.0 * PI * rho)).cbrt();
    let (z, empty) = (row.zeta(), row.is_empty_beta());
    let (up, down) = (1.0 + z, 1.0 - z);
    let (terms, zeta_ulps) = (
        match case.name {
            "Slater" => return [0.0; 3],
            "Vwn5" | "VwnRpa" => 0.0311,
            _ => 0.0311 * (1.0 + 0.2137 * rs),
        },
        if empty { 0.0 } else { 1.0 / down },
    );
    let energy = (case.closed)(rho).e.abs() / rho;
    let delta = f64::EPSILON * ((4.0 + zeta_ulps) * energy + terms);
    let norm = 2f64.powf(4.0 / 3.0) - 2.0;
    let f = (up.powf(4.0 / 3.0) + down.powf(4.0 / 3.0) - 2.0) / norm;
    let df = 4.0 / 3.0 * (up.cbrt() - down.cbrt()) / norm;
    let power = if empty { 0.0 } else { down.powf(-2.0 / 3.0) };
    let d2f = 4.0 / 9.0 * (up.powf(-2.0 / 3.0) + power) / norm;
    let mixed = 10.0 * z.powi(3) * f + 1.5 * df;
    let curve = 2.5 * (12.0 * z * z * f + 8.0 * z.powi(3) * df) + 1.5 * d2f;
    [
        (2.0 * down, down * down),
        (2.0 * z, up * down),
        (2.0 * up, up * up),
    ]
    .map(|(c1, c2)| (2.0 + c1 * mixed + c2 * curve) * delta / rho)
}

/// The second partials against libxc, `ζ = 1` included, where `v2rho2_bb`
/// holds its convention. The bar is [`GOLDEN_REL`], or [`rounding`] where that
/// is more: `v2rho2_aa` and `v2rho2_bb` are a negative `ε_l + ε_ll` beside a
/// positive `ε_ζζ` and change sign along the ladder, and at the lowest
/// densities libxc's PW92 has lost four digits of its logarithm, so is the one
/// that is off there: in 50 digits its `LDA_C_PW` `v2rho2_aa` at ρ = 3.2e-8,
/// ζ = 0.3 is 1.1e-11 from the closed form.
///
/// `GGA_C_PBE`'s rows are off σ = 0's by the second partials of `vsigma × σ`
/// too. There `vsigma = 0.0043 φ ρ^{−4/3}`, `φ` the mean of `(1 ± ζ)^{2/3}`,
/// so they are `0.0043 σ ρ^{−10/3}` times
/// `(28/9) φ ∓ (14/3)(1 ∓ ζ) φ' + (1 ∓ ζ)² φ''` and the mixed one's like, at
/// most 11 in modulus at the golden's `ζ` (`v2rho2_bb`'s 10.1 at 0.9).
#[test]
fn each_second_partial_matches_libxc_over_the_ladder() {
    for case in &CASES {
        let pbe = case.name == "Pw92Mod";
        let (mut worst, mut worst_ratio, mut looser) = ([0.0f64; 3], 0.0f64, 0);
        for row in &(case.golden)() {
            let got = second((case.spin2)(row.rho).1);
            assert_eq!(got[3..], [0.0; 12]);
            let rho = row.rho[0] + row.rho[1];
            let beside = if pbe {
                11.0 * 0.0043 * 2e-32 * rho.powf(-10.0 / 3.0)
            } else {
                0.0
            };
            let rounding = rounding(case, row);
            for c in 0..3 {
                // GGA_C_PBE's spin factor drops these at an empty channel.
                if pbe && row.is_empty_beta() && c > 0 {
                    continue;
                }
                let want = row.second[c];
                let error = (got[c] - want).abs();
                let r = rel(got[c], want);
                let bar = (GOLDEN_REL * want.abs()).max(rounding[c]) + beside;
                assert!(
                    error <= bar,
                    "{} {:?}: {} {} vs {want} ({r:.1e}), {error:e} over bar {bar:e}",
                    case.name,
                    row.rho,
                    SECOND[c],
                    got[c],
                );
                worst[c] = worst[c].max(r);
                worst_ratio = worst_ratio.max(error / bar.max(f64::MIN_POSITIVE));
                looser += usize::from(r > GOLDEN_REL);
            }
        }
        println!(
            "{}: worst v2rho2 aa {:.1e}, ab {:.1e}, bb {:.1e}, {worst_ratio:.2} of the bar; \
             {looser} past {GOLDEN_REL:.0e}",
            case.name, worst[0], worst[1], worst[2]
        );
    }
}

/// At `ρ_a = ρ_b`, `(v2rho2_aa + v2rho2_ab)/2`, the singlet kernel, is the
/// closed shell's `v2rho2`, and `v2rho2_bb = v2rho2_aa`. The bar is 8 ulps of
/// the two partials summed, a few roundings of each: they hold `±ε_ζζ`, which
/// the sum cancels.
#[test]
fn equal_spin_densities_give_the_closed_shell_kernel() {
    let mut rng = XorShiftRng::seed_from_u64(6277);
    for case in &CASES {
        let mut worst = 0.0f64;
        for _ in 0..200 {
            let rho = 10f64.powf(rng.random_range(-8.0..3.0));
            let [aa, ab, bb] = (case.spin2)([rho / 2.0; 2]).1.v2rho2;
            let want = (case.closed2)(rho);
            let error = ((aa + ab) / 2.0 - want).abs();
            assert!(
                error <= 8.0 * f64::EPSILON * (aa.abs() + ab.abs()),
                "{} rho {rho}: ({aa} + {ab})/2 vs {want}",
                case.name
            );
            assert_eq!(aa, bb, "{} rho {rho}", case.name);
            worst = worst.max(error / want.abs());
        }
        println!("{}: worst against the closed shell {worst:.1e}", case.name);
    }
}

/// Check (a), the second partials: `v2rho2` against the five-point central
/// difference of `vrho_a` and `vrho_b` at the golden's densities, step
/// `h = η ρ_y` in `ρ_y`, so `v2rho2_ab` from both sides. At an empty beta
/// channel `ρ_a` alone steps: `v2rho2_aa`, and `v2rho2_ab` as
/// `∂vrho_b/∂ρ_a`; `v2rho2_bb` there is a convention, the golden's alone.
///
/// The bar, an error in `v2rho2`, on [`vrho_is_the_central_difference_of_e`]'s
/// disc and with its bounds, `E = |ε|` the closed shell's at `ρ`:
///
/// - truncation, by Cauchy, `128 η⁴ M / ρ_y`, `M` the largest modulus on the
///   disc of `vrho_x = ε + ρ∂ε/∂ρ ± (1 ∓ ζ) ∂ε/∂ζ`. `|ε| <= 10 E`, and
///   `ρ∂ε/∂ρ`, a third of a fit or less between its two limits, no more. Since
///   `|1 ∓ ζ| <= 2`, and `f'`, whose power series is positive too, is at most
///   `f'(1) = 3.24` in modulus, `|(f ζ⁴)'| <= 7.3` and
///   `|(f (1 − ζ⁴))'| <= 10.5`: times `|ε_F − ε_P| <= 4 E` and
///   `|α|/f''(0) <= 2 E`, `|∂ε/∂ζ| <= 50 E`. So `M <= 120 E`; Slater's
///   `(4/3) 3^{1/3} E` is within it.
/// - rounding `1.5 δ / h`, `δ` the error of `vrho_x`: 4 ulps of its terms.
///   With `T = E + A (1 + α₁ r_s)` a fit's (`E` for Slater), and at real `ζ`
///   `|(f ζ⁴)'| <= 7.3` and `|(f (1 − ζ⁴))'| <= 4`, they are
///   `2 T + 2 (7.3 × 3/2 T + 4 × 0.6 T)`, `ε_F`'s `A` half of `ε_P`'s and
///   `α`'s, over `f''(0)`, a third: at most `30 T`.
///
/// `η` is the first partials' again, near the least of
/// `1.5e4 η⁴ + 4e-14/η`.
#[test]
fn v2rho2_is_the_central_difference_of_vrho() {
    for case in &CASES {
        let (mut worst, mut worst_ratio, mut checked) = (0.0f64, 0.0f64, 0);
        for row in (case.golden)() {
            let rho = row.rho[0] + row.rho[1];
            let energy = (case.closed)(rho).e.abs() / rho;
            let rs = (3.0 / (4.0 * PI * rho)).cbrt();
            let terms = match case.name {
                "Slater" => 0.0,
                _ => 0.0311 * (1.0 + 0.2137 * rs),
            };
            let [aa, ab, bb] = (case.spin2)(row.rho).1.v2rho2;
            for (y, got) in [[aa, ab], [ab, bb]].into_iter().enumerate() {
                if row.rho[y] == 0.0 {
                    continue;
                }
                let h = FD_ETA * row.rho[y];
                let fd = difference(row.rho, row.sigma, y, h, |r, _| (case.spin)(r).vrho);
                let bar = 128.0 * FD_ETA.powi(4) * 120.0 * energy / row.rho[y]
                    + 1.5 * 4.0 * f64::EPSILON * 30.0 * (energy + terms) / h;
                for x in 0..2 {
                    let error = (fd[x] - got[x]).abs();
                    assert!(
                        error <= bar,
                        "{} {:?} d vrho[{x}]/d rho[{y}]: {} vs {}, {error:e} over bar {bar:e}",
                        case.name,
                        row.rho,
                        got[x],
                        fd[x]
                    );
                    if got[x] != 0.0 {
                        worst = worst.max(error / got[x].abs());
                    }
                    worst_ratio = worst_ratio.max(error / bar);
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, (case.golden)().len() / 4 * 14, "{}", case.name);
        println!(
            "{}: worst central difference {worst:.1e} relative, {worst_ratio:.2} of its bar",
            case.name
        );
    }
}
