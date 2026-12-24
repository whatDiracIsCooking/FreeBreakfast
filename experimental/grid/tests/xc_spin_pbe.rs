//! Spin-polarised PBE and Becke 88 (`Functional::eval_spin`) against libxc
//! 7.0.0's polarised values (`tests/data/xc_spin_gga_*.npy`) over the goldens'
//! whole (ρ, ζ, s, cosine) ladder, an empty channel included; the five first
//! partials against central differences of `e`; the closed-shell limit; and
//! the σ = 0 limit, the LDAs'.

#[path = "common/xc_spin.rs"]
mod xc_spin;

use std::f64::consts::{LN_2, PI};

use fb_grid::xc::{Functional, XcSpin, lda};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use xc_spin::{FIRST, closed_shell, difference, first, golden, rel, swapped};

/// The three functionals and their goldens.
const CASES: [(Functional, &str); 3] = [
    (Functional::PbeX, "gga_x_pbe"),
    (Functional::PbeC, "gga_c_pbe"),
    (Functional::B88, "gga_x_b88"),
];

/// PBE's `β` and `γ` (`pbe.rs`).
const BETA: f64 = 0.06672455060314922;
const GAMMA: f64 = (1.0 - LN_2) / (PI * PI);

/// The total gradient's square.
fn total([aa, ab, bb]: [f64; 3]) -> f64 {
    (aa + bb + 2.0 * ab).max(0.0)
}

/// The bar of each value against another evaluation of the same closed form,
/// 1e-12 of the value itself, but for the rows of [`cancellation`].
const REL: f64 = 1e-12;

/// The rounding of `gga_c_pbe.c`'s form (and of `pbe::correlation`'s, the
/// same) by [`FIRST`] where its terms cancel, `t > 1` (`pbe.rs`), 0 elsewhere:
/// there `H → −ε`, and `pbe::correlation_spin`'s own terms do not. Four
/// roundings (4 ε_mach) of each term, with `W = γφ³`, `q = exp(−ε/W) − 1` and
/// `κ = φ'/φ`:
///
/// - `ε` and `H = W ln(1 + g)`, `g → q`: `|ε|`, and `W` for the `1` that `q`
///   is rounded beside. So `e` has `ρ (|ε| + W)`.
/// - `W ∂ln(1 + g)/∂ln y`, `g` the quotient `q t (1 + t)/D`: its two terms go
///   to `2q` each over `1 + q` while their sum goes as `2q/t²`, so
///   `K = 4 W q/(1 + q)`. It enters `vsigma_aa` as `ρ/σ`, `vsigma_ab` as
///   twice that, and `vrho_x` through `ρ∂ln y/∂ρ_x`, `7/3 + 2|κ|(1 ± ζ)` at
///   most.
/// - in `vrho_x` also `H`'s explicit `φ³`, `3|κ|(1 ± ζ)` of `e/ρ`'s terms,
///   and the LDA's own `vrho_x`, which `∂H/∂ε → −1` takes back.
fn cancellation(rho: [f64; 2], sigma: [f64; 3]) -> [f64; 6] {
    let n = rho[0] + rho[1];
    let [up, down] = rho.map(|r| 2.0 * r / n);
    let phi = 0.5 * (up.cbrt().powi(2) + down.cbrt().powi(2));
    let inverse = |v: f64| if v > 0.0 { 1.0 / v.cbrt() } else { 0.0 };
    let kappa = (inverse(up) - inverse(down)).abs() / (3.0 * phi);
    let w = GAMMA * phi.powi(3);
    let lda = lda::pw92_mod_spin(rho);
    let eps = (lda.e / n).abs();
    let q = (eps / w).exp_m1();
    let sigma = total(sigma);
    let y = PI / (16.0 * (3.0 * PI * PI).cbrt()) * sigma / (phi * phi * n.powf(7.0 / 3.0));
    if BETA / GAMMA * y <= q {
        return [0.0; 6];
    }
    let u = 4.0 * f64::EPSILON;
    let k = 4.0 * w * q / (1.0 + q);
    let vrho = |x: usize, other: f64| {
        let turn = kappa * other;
        (eps + w) * (1.0 + 3.0 * turn) + k * (7.0 / 3.0 + 2.0 * turn) + lda.vrho[x].abs()
    };
    let vsigma = k * n / sigma;
    [
        n * (eps + w),
        vrho(0, down),
        vrho(1, up),
        vsigma,
        2.0 * vsigma,
        vsigma,
    ]
    .map(|v| u * v)
}

#[test]
fn each_part_matches_libxc_over_the_ladder() {
    for (functional, code) in CASES {
        let rows = golden(code);
        assert_eq!(rows.len(), 23 * 210, "{code}");
        let (mut worst, mut ratio, mut past) = ([0.0f64; 6], [0.0f64; 6], [0; 6]);
        for row in &rows {
            let got = first(functional.eval_spin(row.rho, row.sigma));
            let looser = match functional {
                Functional::PbeC => cancellation(row.rho, row.sigma),
                _ => [0.0; 6],
            };
            for c in 0..6 {
                let want = row.first[c];
                let bar = (REL * want.abs()).max(looser[c]);
                let error = (got[c] - want).abs();
                assert!(
                    error <= bar,
                    "{code} row {}, {:?} s {} cosine {}: {} {} vs {want}, {error:e} over bar {bar:e}",
                    row.index,
                    row.rho,
                    row.s(),
                    row.i_cosine,
                    FIRST[c],
                    got[c]
                );
                worst[c] = worst[c].max(rel(got[c], want));
                past[c] += usize::from(rel(got[c], want) > REL);
                if bar > 0.0 {
                    ratio[c] = ratio[c].max(error / bar);
                }
            }
        }
        for c in 0..6 {
            println!(
                "{code} {}: worst relative {:.1e}, {:.2} of its bar, {} of {} rows past 1e-12",
                FIRST[c],
                worst[c],
                ratio[c],
                past[c],
                rows.len()
            );
        }
    }
}

#[test]
fn pbe_is_exchange_plus_correlation() {
    for (rho, sigma) in [
        ([1e-6, 3e-7], [1e-9, -2e-10, 4e-10]),
        ([0.3, 0.0], [0.2, 0.0, 0.0]),
        ([20.0, 42.0], [7.0, 1.0, 5.0]),
    ] {
        let sum = Functional::PbeX.eval_spin(rho, sigma) + Functional::PbeC.eval_spin(rho, sigma);
        assert_eq!(Functional::Pbe.eval_spin(rho, sigma), sum);
    }
}

/// `σ` at reduced gradient `s`: `σ = (2 (3π²)^{1/3} ρ^{4/3} s)²`.
fn sigma_at(rho: f64, s: f64) -> f64 {
    let g = 2.0 * (3.0 * PI * PI).cbrt() * rho * rho.cbrt() * s;
    g * g
}

/// The bar, [`REL`], but where the closed-shell correlation's own terms
/// cancel ([`cancellation`], whose `vsigma` by the chain rule is one of
/// `vsigma_aa`).
#[test]
fn equal_spin_densities_give_the_closed_shell() {
    let mut rng = XorShiftRng::seed_from_u64(6275);
    for (functional, code) in CASES {
        let (mut worst, mut ratio) = (0.0f64, 0.0f64);
        for i in 0..500 {
            // Log-uniform over the ladder's range, 1e-8 to 1e3; s over 0 to 10.
            let rho = 10f64.powf(rng.random_range(-8.0..3.0));
            let s = if i % 10 == 0 {
                0.0
            } else {
                rng.random_range(0.0..10.0)
            };
            let sigma = sigma_at(rho, s);
            let looser = match functional {
                Functional::PbeC => cancellation([rho / 2.0; 2], [sigma / 4.0; 3]),
                _ => [0.0; 6],
            };
            let pairs = closed_shell(
                rho,
                sigma,
                |r, s| functional.eval_spin(r, s),
                |r, s| functional.eval(r, s),
            );
            for (c, (what, got, want)) in pairs.into_iter().enumerate() {
                let bar = (REL * want.abs()).max(looser[c]);
                let error = (got - want).abs();
                assert!(
                    error <= bar,
                    "{code} rho {rho} s {s}: {what} {got} vs {want}, {error:e} over bar {bar:e}"
                );
                worst = worst.max(rel(got, want));
                ratio = ratio.max(error / bar);
            }
        }
        println!("{code}: worst against the closed shell {worst:.1e}, {ratio:.2} of its bar");
    }
}

/// At σ = 0 every gradient term is a product with it, exactly zero, so `e` and
/// `vrho` are the LDA's: exchange's to the bit, correlation's in the order its
/// terms are summed, 1e-14; down to a channel 1e-30 of the other, where `κ`
/// is 1e10.
#[test]
fn sigma_zero_is_the_lda() {
    let mut rng = XorShiftRng::seed_from_u64(62750);
    for _ in 0..500 {
        let rho = 10f64.powf(rng.random_range(-8.0..3.0));
        let minor = 10f64.powf(rng.random_range(-30.0..0.0));
        for rho in [[rho, rho * minor], [rho * minor, rho], [rho, 0.0]] {
            let slater = Functional::Slater.eval_spin(rho, [0.0; 3]);
            for exchange in [Functional::PbeX, Functional::B88] {
                let got = exchange.eval_spin(rho, [0.0; 3]);
                assert_eq!((got.e, got.vrho), (slater.e, slater.vrho), "{rho:?}");
            }
            let got = first(Functional::PbeC.eval_spin(rho, [0.0; 3]));
            let want = first(lda::pw92_mod_spin(rho));
            for c in 0..3 {
                assert!(
                    rel(got[c], want[c]) <= 1e-14,
                    "{rho:?}: {} {} vs {}",
                    FIRST[c],
                    got[c],
                    want[c]
                );
            }
        }
    }
}

/// Check (a): each first partial against the five-point central difference
/// of `e` at every golden row, step `h = η x` in a variable of scale `x`:
/// `ρ_a`, `ρ_b`; exchange's own `σ_aa` and `σ_bb`; and for correlation, a
/// function of the total `σ` alone, `σ` in `σ_aa` and `σ_bb` and `σ/2` in
/// `σ_ab`, which moves it twice as far. A variable at 0 (an empty channel's,
/// a row's `σ`, or correlation's where opposite gradients cancel to rounding)
/// has no central difference.
///
/// The bar, by analysis, an error in the partial, with `E` the row's scale:
/// `|e|` for exchange and `ρ |ε_P|` (the closed-shell modified PW92's `|e|`)
/// for correlation, whose `ε + H` cancels.
///
/// - truncation `h⁴ |f⁽⁵⁾| / 30`. `e` is analytic in the variable on the disc
///   of radius `R = x/2` about it, so by Cauchy `|f⁽⁵⁾| <= 5! M / R⁵`, `M`
///   its largest modulus there, and the truncation is at most
///   `128 η⁴ M / x`, with `M <= 5E`:
///   - exchange: on the disc the arguments of `ρ_x` and `σ_xx` are at most
///     30°, of PBE's `x ∝ σ/ρ^{8/3}` and B88's `x asinh x` at most 80°, so no
///     denominator `κ + μx` or `1 + A` vanishes and each is at least as large
///     as either term. PBE's `|F| <= 1 + κ`, `M <= (3/2)^{4/3} (1 + κ) E`. In
///     B88 `|x|` changes by `λ` between `(2/3)^{4/3}` and `2^{4/3}`, and
///     `|x/D|` by at most `λ + 1/(cos 40° min(λ, 1))`, below 4; `e`'s two
///     terms have one sign.
///   - correlation: `|H| <= |ε|`, so `|e| <= E` at real points; over each
///     row's circles, evaluated in complex arithmetic (512 points), `|e|` is
///     at most `1.35 E`, and its mean is the centre's value to 1e-13, so
///     no singularity is inside.
/// - rounding `1.5 δ / h`, `δ` the error of `e`: 4 ulps of its largest terms,
///   `E` and for correlation beside it `ρ A (1 + α₁ r_s)`, whose fit's
///   logarithm cancels (`tests/xc_spin_lda.rs`), and of `σ`, a sum that
///   may cancel, `vsigma_aa (σ_aa + σ_bb + 2|σ_ab|)`.
///
/// `η = 3e-4` is near the least of the sum, `640 η⁴ + 1.3e-15/η`.
const FD_ETA: f64 = 3e-4;

#[test]
fn partials_are_central_differences_of_e() {
    for (functional, code) in CASES {
        let correlation = functional == Functional::PbeC;
        let (mut worst, mut checked) = ([0.0f64; 5], [0; 5]);
        for row in golden(code) {
            let rho = row.rho[0] + row.rho[1];
            let value = functional.eval_spin(row.rho, row.sigma);
            let got = first(value);
            let [aa, ab, bb] = row.sigma;
            let sum = aa + bb + 2.0 * ab.abs();
            let (energy, terms, scales) = if correlation {
                let rs = (3.0 / (4.0 * PI * rho)).cbrt();
                let sigma = total(row.sigma);
                let sigma = if sigma <= 1e-10 * sum { 0.0 } else { sigma };
                (
                    lda::pw92_mod(rho).e.abs(),
                    rho * 0.0311 * (1.0 + 0.2137 * rs) + got[3].abs() * sum,
                    [sigma, 0.5 * sigma, sigma],
                )
            } else {
                assert_eq!(value.vsigma[1], 0.0);
                (value.e.abs(), 0.0, [aa, 0.0, bb])
            };
            for (v, x) in row.rho.into_iter().chain(scales).enumerate() {
                // An empty channel's gradient is 0 whatever is passed.
                if x == 0.0 || (row.is_empty_beta() && [1, 3, 4].contains(&v)) {
                    continue;
                }
                let h = FD_ETA * x;
                let [fd] = difference(row.rho, row.sigma, v, h, |r, s| {
                    [functional.eval_spin(r, s).e]
                });
                let bar = 640.0 * FD_ETA.powi(4) * energy / x
                    + 1.5 * 4.0 * f64::EPSILON * (energy + terms) / h;
                let error = (fd - got[v + 1]).abs();
                assert!(
                    error <= bar,
                    "{code} row {}, {:?} {:?}: {} {} vs {fd}, {error:e} over bar {bar:e}",
                    row.index,
                    row.rho,
                    row.sigma,
                    FIRST[v + 1],
                    got[v + 1]
                );
                worst[v] = worst[v].max(error / bar);
                checked[v] += 1;
            }
        }
        // 23 densities of 189 rows at ζ < 1 and 21 at ζ = 1; σ = 0 in one s
        // of 21, and correlation's in a third of ζ = 0's rows.
        let (all, polarised) = (23 * 210, 23 * 189);
        let expected = if correlation {
            let s = 23 * (20 * 3 * 3 - 20);
            [all, polarised, s + 23 * 20, s, s]
        } else {
            [all, polarised, 23 * 200, 0, 23 * 180]
        };
        assert_eq!(checked, expected, "{code}");
        println!("{code}: worst central differences over their bars {worst:.2?}");
    }
}

/// A channel at or below 0 is empty, its gradient with it, both give zeros,
/// and the two channels may be exchanged, to the bit.
#[test]
fn channels_empty_and_exchange() {
    for (functional, code) in CASES {
        let at = |rho, sigma| functional.eval_spin(rho, sigma);
        for empty in [0.0, -0.0, -1e-14, -3.0] {
            let one = at([0.3, 0.0], [0.2, 0.0, 0.0]);
            assert_eq!(at([0.3, empty], [0.2, 0.1, 0.7]), one, "{code}");
            assert_eq!(at([empty, 0.3], [0.7, 0.1, 0.2]), swapped(one), "{code}");
            assert_eq!(at([empty, -1.0], [0.7, 0.1, 0.2]), XcSpin::default());
        }
        for row in golden(code) {
            let ([a, b], [aa, ab, bb]) = (row.rho, row.sigma);
            assert_eq!(
                at([b, a], [bb, ab, aa]),
                swapped(at([a, b], [aa, ab, bb])),
                "{code} row {}",
                row.index
            );
        }
    }
}

/// Every value is finite at every density and gradient (`pbe.rs`'s and
/// `b88.rs`'s module docs, "Far from the nuclei"): each channel over a log
/// ladder of [1e-300, 1e3], one per 3 decades, and empty; its σ at `s` of 0
/// and a ladder of [1e-3, 1e3], and σ itself from f64's smallest to 1e10
/// (B88's `vrho` grows as `√σ/ρ`, 1e305 there); the gradients parallel,
/// perpendicular and opposite.
#[test]
fn every_value_is_finite_at_every_positive_density() {
    let densities: Vec<f64> = (-100..=1).map(|k| 10f64.powi(3 * k)).chain([0.0]).collect();
    let channel = |rho: f64, j: usize| match j {
        0 => 0.0,
        1..=7 => sigma_at(rho, 10f64.powi(j as i32 - 4)),
        _ => [f64::from_bits(1), 1e-300, 1e-150, 1e-20, 1.0, 1e10][j - 8],
    };
    let mut checked = 0;
    for &a in &densities {
        for &b in &densities {
            for j in 0..14 {
                for (aa, bb) in [
                    (channel(a, j), channel(b, j)),
                    (channel(a, j), 0.0),
                    (0.0, channel(b, j)),
                ] {
                    for cosine in [1.0, 0.0, -1.0] {
                        let sigma = [aa, cosine * (aa.sqrt() * bb.sqrt()), bb];
                        for (functional, code) in CASES {
                            let got = functional.eval_spin([a, b], sigma);
                            assert!(
                                first(got).iter().all(|v| v.is_finite()),
                                "{code} {a:e} {b:e} {sigma:?}: {got:?}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    println!("finite at {checked} (functional, rho, sigma) points");
}
