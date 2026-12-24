//! Spin-polarised PBE and Becke 88 (`Functional::eval_spin`) against libxc
//! 7.0.0's polarised values (`tests/data/xc_spin_gga_*.npy`) over the goldens'
//! whole (ρ, ζ, s, cosine) ladder, an empty channel included; the five first
//! partials against central differences of `e`; the closed-shell limit; and
//! the σ = 0 limit, the LDAs'. The fifteen second partials
//! (`Functional::eval_spin2`) against the same goldens, against central
//! differences of the first, each mixed one from both sides, and in the
//! closed-shell limit against `Functional::eval2`.

#[path = "common/xc_spin.rs"]
mod xc_spin;

use std::f64::consts::{LN_2, PI};

use fb_grid::xc::{Functional, XcSpin, lda};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use xc_spin::{
    FIRST, Row, SECOND, closed_shell, difference, first, golden, rel, second, swapped, swapped2,
};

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
        let sum2 =
            Functional::PbeX.eval_spin2(rho, sigma).1 + Functional::PbeC.eval_spin2(rho, sigma).1;
        assert_eq!(Functional::Pbe.eval_spin2(rho, sigma), (sum, sum2));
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
/// is 1e10. So is `v2rho2`, correlation's to the bit.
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
                let got = exchange.eval_spin2(rho, [0.0; 3]).1.v2rho2;
                let want = Functional::Slater.eval_spin2(rho, [0.0; 3]).1.v2rho2;
                for c in 0..3 {
                    assert!(rel(got[c], want[c]) <= 1e-14, "{rho:?}: {got:?} {want:?}");
                }
            }
            let got = first(Functional::PbeC.eval_spin(rho, [0.0; 3]));
            assert_eq!(
                Functional::PbeC.eval_spin2(rho, [0.0; 3]).1.v2rho2,
                lda::pw92_mod_spin_d2(rho).1.v2rho2,
                "{rho:?}"
            );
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
        let at2 = |rho, sigma| functional.eval_spin2(rho, sigma);
        for empty in [0.0, -0.0, -1e-14, -3.0] {
            let one = at([0.3, 0.0], [0.2, 0.0, 0.0]);
            assert_eq!(at([0.3, empty], [0.2, 0.1, 0.7]), one, "{code}");
            assert_eq!(at([empty, 0.3], [0.7, 0.1, 0.2]), swapped(one), "{code}");
            assert_eq!(at([empty, -1.0], [0.7, 0.1, 0.2]), XcSpin::default());
            let one = at2([0.3, 0.0], [0.2, 0.0, 0.0]);
            let other = (swapped(one.0), swapped2(one.1));
            assert_eq!(at2([0.3, empty], [0.2, 0.1, 0.7]), one, "{code}");
            assert_eq!(at2([empty, 0.3], [0.7, 0.1, 0.2]), other, "{code}");
            assert_eq!(at2([empty, -1.0], [0.7, 0.1, 0.2]), Default::default());
        }
        for row in golden(code) {
            let ([a, b], [aa, ab, bb]) = (row.rho, row.sigma);
            assert_eq!(
                at([b, a], [bb, ab, aa]),
                swapped(at([a, b], [aa, ab, bb])),
                "{code} row {}",
                row.index
            );
            let (xc, xc2) = at2([a, b], [aa, ab, bb]);
            assert_eq!(xc, at([a, b], [aa, ab, bb]), "{code} row {}", row.index);
            assert_eq!(
                at2([b, a], [bb, ab, aa]),
                (swapped(xc), swapped2(xc2)),
                "{code} row {}",
                row.index
            );
        }
    }
}

/// Every value and second partial is finite at every density and gradient (`pbe.rs`'s and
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
                            let got = functional.eval_spin2([a, b], sigma);
                            assert!(
                                first(got.0)
                                    .iter()
                                    .chain(&second(got.1))
                                    .all(|v| v.is_finite()),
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

/// The rounding of `gga_c_pbe.c`'s second partials by [`SECOND`], a bound in
/// absolute terms: [`cancellation`] for the chain rule through `(a, η, ζ)`
/// taken as libxc takes it, of `ψ = ε + W h`, `h = ln(1 + g)` a quotient's,
/// where `pbe.rs` sums `M = h − a` in terms that do not cancel. It is each
/// term's size, the subscripts' partials in magnitude, times one relative
/// rounding `r`:
///
/// - `r = ε_mach (4 + 1/(1 − ζ) + A (1 + α₁ r_s)/E)`: four roundings a term;
///   `1 − ζ` taken as a difference; and PW92's logarithm, its argument
///   rounded beside 1 (`tests/xc_spin_lda.rs`'s `rounding`), whose error is
///   relative to `E = |ε|`, the closed shell's, and passes into `a`, `q` and
///   `t` at order 1.
/// - `ε`, `ε_l` and `ε_ll` are at most `E`, `ε_ζ` and `ε_lζ`
///   `(10 ζ³ f + 1.5 f') E`, `ε_ζζ` `(2.5 (12 ζ² f + 8 ζ³ f') + 1.5 f'') E`
///   (the same place).
/// - `g = q G(t)`, `G = t (1 + t)/D`: the terms of the quotient's first and
///   second derivative in `ln t` are at most 4 and 20 together
///   (`tests/xc_pbe.rs`'s `second_bar`), and as every one has a factor `t`,
///   4 and 20 times `m = min(t, 1)`. With `q_a = 1 + q`,
///   `t_a = −t (1 + q)/q` and `p = (1 + q)/(1 + g)`,
///   `h_η: 4 q m/(1 + g)`,  `h_ηη: 20 q m/(1 + g) + h_η²`,
///   `h_a: 5 p m`,  `h_ηa: 24 p m + h_η h_a`,
///   `h_aa: 5 p m + 24 p m (1 + q)/q + h_a²`,
///   where a product's two factors are one of these sizes and the value
///   itself (`h_a <= 1`).
fn cancellation2(row: &Row, sigma: [f64; 3]) -> [f64; 15] {
    let n = row.rho[0] + row.rho[1];
    let [up, down] = row.rho.map(|r| 2.0 * r / n);
    let z = row.zeta();
    let power = |x: f64, p: f64| if x > 0.0 { x.powf(p) } else { 0.0 };
    let pair = |p: f64| (power(up, p), power(down, p));
    let ((u43, d43), (u13, d13)) = (pair(4.0 / 3.0), pair(1.0 / 3.0));
    let ((u23, d23), (um13, dm13)) = (pair(2.0 / 3.0), pair(-1.0 / 3.0));
    let ((um23, dm23), (um43, dm43)) = (pair(-2.0 / 3.0), pair(-4.0 / 3.0));
    // The LDA's sizes and r.
    let eps = lda::pw92_mod(n).e.abs() / n;
    let rs = (3.0 / (4.0 * PI * n)).cbrt();
    let r = f64::EPSILON * (4.0 + power(down, -1.0) + 0.0311 * (1.0 + 0.2137 * rs) / eps);
    let norm = 2f64.powf(4.0 / 3.0) - 2.0;
    let f = (u43 + d43 - 2.0) / norm;
    let df = 4.0 / 3.0 * (u13 - d13) / norm;
    let d2f = 4.0 / 9.0 * (um23 + dm23) / norm;
    let eps_z = (10.0 * z.powi(3) * f + 1.5 * df) * eps;
    let eps_zz = (2.5 * (12.0 * z * z * f + 8.0 * z.powi(3) * df) + 1.5 * d2f) * eps;
    // The spin factor's.
    let phi = 0.5 * (u23 + d23);
    let k = (um13 - dm13).abs() / (3.0 * phi);
    let bend = (um43 + dm43) / (9.0 * phi);
    let w = GAMMA * phi.powi(3);
    // a's.
    let a = eps / w;
    let az = eps_z / w + 3.0 * k * a;
    let alz = eps_z / w + 3.0 * k * a;
    let azz = eps_zz / w + 6.0 * k * az + (3.0 * bend + 6.0 * k * k) * a;
    // h's.
    let q = (-lda::pw92_mod_spin(row.rho).e / n / w).exp_m1();
    let sigma = total(sigma);
    let y = PI / (16.0 * (3.0 * PI * PI).cbrt()) * sigma / (phi * phi * n.powf(7.0 / 3.0));
    let t = BETA / GAMMA * y / q;
    let d = 1.0 + t + t * t;
    let g1 = 1.0 + q * t * (1.0 + t) / d;
    let (m, p) = (t.min(1.0), (1.0 + q) / g1);
    let value = q * t * (1.0 + 2.0 * t) / (d * d * g1);
    let h = g1.ln() + (g1 - 1.0) / g1;
    let hy = 4.0 * q * m / g1;
    let hyy = 20.0 * q * m / g1 + hy * value;
    let ha = 5.0 * p * m;
    let hya = 24.0 * p * m + hy + ha * value;
    let haa = ha + 24.0 * p * m * (1.0 + q) / q + ha;
    // e/ρ's.
    let l = eps + w * (ha * a + 7.0 / 3.0 * hy);
    let ll = eps + w * (haa * a * a + 14.0 / 3.0 * hya * a + 49.0 / 9.0 * hyy + ha * a);
    let lz = eps_z
        + w * (3.0 * k * (ha * a + 7.0 / 3.0 * hy)
            + haa * a * az
            + hya * (2.0 * k * a + 7.0 / 3.0 * az)
            + 14.0 / 3.0 * k * hyy
            + ha * alz);
    let zz = eps_zz
        + w * ((3.0 * bend + 6.0 * k * k) * h
            + 6.0 * k * (ha * az + 2.0 * k * hy)
            + haa * az * az
            + 4.0 * k * hya * az
            + 4.0 * k * k * hyy
            + ha * azz
            + (2.0 * bend + 6.0 * k * k) * hy);
    let both = hy + 7.0 / 3.0 * hyy + a * hya;
    let turn = 3.0 * k * hy + 2.0 * k * hyy + az * hya;
    let over = |v: f64, by: f64| if sigma > 0.0 { v / by } else { 0.0 };
    let by_a = over(w * (both + down * turn), sigma);
    let by_b = over(w * (both + up * turn), sigma);
    let curve = over(w * n * (hyy + hy), sigma * sigma);
    [
        (l + ll + 2.0 * down * lz + down * down * zz) / n,
        (l + ll + 2.0 * z * lz + up * down * zz) / n,
        (l + ll + 2.0 * up * lz + up * up * zz) / n,
        by_a,
        2.0 * by_a,
        by_a,
        by_b,
        2.0 * by_b,
        by_b,
        curve,
        2.0 * curve,
        curve,
        4.0 * curve,
        2.0 * curve,
        curve,
    ]
    .map(|v| r * v)
}

/// The bar is [`REL`] of each value itself, or for correlation
/// [`cancellation2`] where that is more. The s = 0 rows are compared at σ = 0,
/// Becke 88's limit (`tests/data/README.md`), but for correlation's at the σ
/// they hold, a total of twice `sigma_threshold²` (1e-32).
#[test]
fn each_second_partial_matches_libxc_over_the_ladder() {
    for (functional, code) in CASES {
        let rows = golden(code);
        let (mut worst, mut ratio, mut past) = ([0.0f64; 15], [0.0f64; 15], [0; 15]);
        for row in &rows {
            let sigma = match (functional, row.i_s, row.is_empty_beta()) {
                (Functional::PbeC, 0, false) => [1e-32, 0.0, 1e-32],
                (Functional::PbeC, 0, true) => [2e-32, 0.0, 0.0],
                _ => row.sigma,
            };
            let got = second(functional.eval_spin2(row.rho, sigma).1);
            let looser = match functional {
                Functional::PbeC => cancellation2(row, sigma),
                _ => [0.0; 15],
            };
            for c in 0..15 {
                let want = row.second[c];
                let bar = (REL * want.abs()).max(looser[c]);
                let error = (got[c] - want).abs();
                assert!(
                    error <= bar,
                    "{code} row {}, {:?} s {} cosine {}: {} {} vs {want}, {error:e} over bar {bar:e}",
                    row.index,
                    row.rho,
                    row.s(),
                    row.i_cosine,
                    SECOND[c],
                    got[c]
                );
                worst[c] = worst[c].max(rel(got[c], want));
                past[c] += usize::from(rel(got[c], want) > REL);
                if bar > 0.0 {
                    ratio[c] = ratio[c].max(error / bar);
                }
            }
        }
        for c in 0..15 {
            println!(
                "{code} {}: worst relative {:.1e}, {:.2} of its bar, {} of {} rows past 1e-12",
                SECOND[c],
                worst[c],
                ratio[c],
                past[c],
                rows.len()
            );
        }
    }
}

/// Check (a), the second partials: every one against the five-point central
/// difference of a first partial at every golden row, each mixed one from
/// both sides, 25 `(∂e/∂v, y)` pairs, with the steps `h = η y` and the
/// variables' scales of [`partials_are_central_differences_of_e`]. A pair of
/// an empty channel's variable has none, and at `σ = 0` only `ρ_a` and `ρ_b`
/// are stepped.
///
/// The bar, an error in the second partial, with that test's `E`, exchange's
/// that of the channel of `v`:
///
/// - truncation `h⁴ |∂⁵f/∂y⁵| / 30`, `f = ∂e/∂v`. `e` is analytic on the
///   bidisc of radii `v/4` and `y/4` (`x/2` in all where `v` and `y` are one
///   variable, or both move the total `σ`), so by Cauchy
///   `|f| <= 4 M / v` there and the truncation is at most
///   `(120/30) 4⁵ × 4 η⁴ M / (v y)`, `M <= 5E` `e`'s modulus on the bidisc:
///   exchange's arguments and moduli are within that test's disc, and
///   correlation's `|e|`, evaluated as there (48 × 48 points a pair), is at
///   most `1.35 E` with the centre's value for its mean. At `σ = 0`, `f =
///   vsigma_v` is in `ρ` a power `ρ^{−4/3}`, by `φ` for correlation: `|f|`
///   itself stands for `E/v`, its `128 × 4` below the 81920 taken.
/// - rounding `1.5 δ / h`, `δ` 4 ulps of `f`'s terms. Exchange's are at most
///   `4 E/v` (`vrho`'s, `(4/3 + 8/3) E/ρ`). Correlation's LDA terms are
///   `30 T`, `T` that test's `E` and logarithm (`tests/xc_spin_lda.rs`'s
///   `v2rho2_is_the_central_difference_of_vrho`), and the spin factor's
///   `γφ³ κ (1 ± ζ)(3E_M − 2M_η)`, `κ (1 ± ζ) <= 1` at the golden's `ζ` and
///   the module's `E_M` and `M_η` at most `|a|`, `5 T`: `40 T/v` with
///   the rest. The stepped argument is itself rounded, half an ulp of `y`,
///   which `y` times the second partial takes to `f`.
///
/// `η = 1.5e-4` is near the least of the sum, `8.2e4 η⁴ + 5e-14/η`, for
/// correlation.
const FD2_ETA: f64 = 1.5e-4;

/// [`SECOND`]'s place of the second partial in variables `v` and `y` of
/// `ρ_a, ρ_b, σ_aa, σ_ab, σ_bb`.
const PLACE: [[usize; 5]; 5] = [
    [0, 1, 3, 4, 5],
    [1, 2, 6, 7, 8],
    [3, 6, 9, 10, 11],
    [4, 7, 10, 12, 13],
    [5, 8, 11, 13, 14],
];

#[test]
fn second_partials_are_central_differences_of_the_first() {
    for (functional, code) in CASES {
        let correlation = functional == Functional::PbeC;
        let (mut worst, mut checked) = ([0.0f64; 15], [0; 15]);
        for row in golden(code) {
            let rho = row.rho[0] + row.rho[1];
            let (value, xc2) = functional.eval_spin2(row.rho, row.sigma);
            let (value, got) = (first(value), second(xc2));
            let [aa, ab, bb] = row.sigma;
            // E by the variable's channel, and the scales of σ.
            let (energies, terms, scales) = if correlation {
                let rs = (3.0 / (4.0 * PI * rho)).cbrt();
                let sigma = total(row.sigma);
                let sigma = if sigma <= 1e-10 * (aa + bb + 2.0 * ab.abs()) {
                    0.0
                } else {
                    sigma
                };
                let energy = lda::pw92_mod(rho).e.abs();
                let fit = rho * 0.0311 * (1.0 + 0.2137 * rs);
                (
                    [energy; 5],
                    40.0 * (energy + fit),
                    [sigma, 0.5 * sigma, sigma],
                )
            } else {
                let a = functional.eval_spin([row.rho[0], 0.0], [aa, 0.0, 0.0]).e;
                let b = functional.eval_spin([0.0, row.rho[1]], [0.0, 0.0, bb]).e;
                ([a, b, a, 0.0, b].map(f64::abs), 0.0, [aa, 0.0, bb])
            };
            let x = [row.rho[0], row.rho[1], scales[0], scales[1], scales[2]];
            let empty = |v: usize| row.is_empty_beta() && [1, 3, 4].contains(&v);
            for y in 0..5 {
                if x[y] == 0.0 || empty(y) {
                    continue;
                }
                let h = FD2_ETA * x[y];
                let fd = difference(row.rho, row.sigma, y, h, |r, s| {
                    first(functional.eval_spin(r, s))
                });
                for v in (0..5).filter(|&v| !empty(v)) {
                    let c = PLACE[v][y];
                    // f's scale and its terms'.
                    let (size, rounded) = if x[v] == 0.0 {
                        let f = value[v + 1].abs();
                        (f, 40.0 * f)
                    } else {
                        let size = energies[v] / x[v];
                        (size, (4.0 * size).max(terms / x[v]))
                    };
                    let argument = 0.5 * f64::EPSILON * got[c].abs() * x[y];
                    let bar = 81920.0 * FD2_ETA.powi(4) * size / x[y]
                        + 1.5 * (4.0 * f64::EPSILON * rounded + argument) / h;
                    let error = (fd[v + 1] - got[c]).abs();
                    assert!(
                        error <= bar,
                        "{code} row {}, {:?} {:?}: {} by {y} of {v}, {} vs {}, \
                         {error:e} over bar {bar:e}",
                        row.index,
                        row.rho,
                        row.sigma,
                        SECOND[c],
                        got[c],
                        fd[v + 1]
                    );
                    if bar > 0.0 {
                        worst[c] = worst[c].max(error / bar);
                    }
                    checked[c] += 1;
                }
            }
        }
        // By the first partials' counts of each variable's rows; a mixed
        // partial by both of its variables.
        let (all, polarised) = (23 * 210, 23 * 189);
        let [s_aa, s_ab, s_bb] = if correlation {
            let s = 23 * (20 * 3 * 3 - 20);
            [s + 23 * 20, s, s]
        } else {
            [23 * 200, 0, 23 * 180]
        };
        // Of σ_aa's rows, those that are not at ζ = 1.
        let s_a = s_aa - 23 * 20;
        let expected = [
            all,
            2 * polarised,
            polarised,
            all + s_aa,
            polarised + s_ab,
            polarised + s_bb,
            polarised + s_a,
            polarised + s_ab,
            polarised + s_bb,
            s_aa,
            s_a + s_ab,
            s_a + s_bb,
            s_ab,
            s_ab + s_bb,
            s_bb,
        ];
        assert_eq!(checked, expected, "{code}");
        println!("{code}: worst central differences over their bars {worst:.2?}");
    }
}

/// At `ρ_a = ρ_b` and `σ_aa = σ_ab = σ_bb` the singlet combinations, the
/// second partials along `δρ_a = δρ_b = δρ/2` and `δσ_xy = δσ/4`, are the
/// closed shell's: `(v2rho2_aa + v2rho2_ab)/2`, the sum of `v2rhosigma` over 8
/// and that of `v2sigma2`, its three mixed ones twice, over 16. The bar is
/// [`REL`], or 16 ulps of the partials summed, a few roundings of each: they
/// hold `±ψ_ζζ`, which the sum cancels.
#[test]
fn equal_spin_densities_give_the_closed_shell_kernel() {
    let mut rng = XorShiftRng::seed_from_u64(6279);
    for (functional, code) in CASES {
        let mut worst = [0.0f64; 3];
        for i in 0..500 {
            let rho = 10f64.powf(rng.random_range(-8.0..3.0));
            let s = if i % 10 == 0 {
                0.0
            } else {
                rng.random_range(0.0..10.0)
            };
            let sigma = sigma_at(rho, s);
            let (_, got) = functional.eval_spin2([rho / 2.0; 2], [sigma / 4.0; 3]);
            let (_, want) = functional.eval2(rho, sigma);
            let [aa, ab, bb] = got.v2rho2;
            assert_eq!(aa, bb, "{code} rho {rho} s {s}");
            let magnitudes = |v: &[f64]| v.iter().map(|v| v.abs()).sum::<f64>();
            let ss = got.v2sigma2;
            for (c, (got, terms, want)) in [
                ((aa + ab) / 2.0, aa.abs() + ab.abs(), want.v2rho2),
                (
                    got.v2rhosigma.iter().sum::<f64>() / 8.0,
                    magnitudes(&got.v2rhosigma) / 8.0,
                    want.v2rhosigma,
                ),
                (
                    (ss[0] + ss[3] + ss[5] + 2.0 * (ss[1] + ss[2] + ss[4])) / 16.0,
                    magnitudes(&ss) / 8.0,
                    want.v2sigma2,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let error = (got - want).abs();
                let bar = (REL * want.abs()).max(16.0 * f64::EPSILON * terms);
                assert!(
                    error <= bar,
                    "{code} rho {rho} s {s}: {c}, {got} vs {want}, {error:e} over bar {bar:e}"
                );
                worst[c] = worst[c].max(error / bar);
            }
        }
        println!("{code}: worst against the closed shell, over the bar {worst:.2?}");
    }
}
