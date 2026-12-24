//! Spin-polarised LYP and B3LYP's semilocal sum (`Functional::eval_spin`,
//! `Functional::eval_spin2`)
//! against libxc 7.0.0's polarised values (`tests/data/xc_spin_*.npy`) over
//! the goldens' whole ladder, an empty channel included; LYP's five first
//! partials against central differences of `e`, and its `vrho_b` at an empty
//! channel against a one-sided one, and its fifteen second ones against those of
//! the first; the closed-shell limit; and every value finite at every density.

#[path = "common/xc_spin.rs"]
mod xc_spin;

use std::f64::consts::PI;

use fb_grid::xc::Functional;
use xc_spin::{
    FIRST, Row, SECOND, closed_shell, difference, first, golden, rel, second, swapped, swapped2,
};

const CASES: [(Functional, &str); 2] =
    [(Functional::Lyp, "gga_c_lyp"), (Functional::B3lyp, "b3lyp")];

/// B3LYP's parts at their coefficients.
const PARTS: [(f64, Functional); 4] = [
    (0.08, Functional::Slater),
    (0.72, Functional::B88),
    (0.19, Functional::VwnRpa),
    (0.81, Functional::Lyp),
];

/// `|∇ρ_x|²` at a channel's own reduced gradient `s` (the goldens').
fn sigma_at(rho: f64, s: f64) -> f64 {
    let g = 2.0 * (6.0 * PI * PI).cbrt() * rho * rho.cbrt() * s;
    g * g
}

/// LYP's constants, `gga_c_lyp.c`'s.
const LYP: [f64; 4] = [0.04918, 0.132, 0.2533, 0.349];

/// One term of LYP's `e` in Miehlich's form as published, unlike `lyp.rs`'s:
/// `c ρ_a^i ρ_b^j ρ^{−q} δ^n h E^m`, `c` holding its `σ`.
#[derive(Clone, Copy)]
struct Term {
    c: f64,
    power: [f64; 2],
    q: f64,
    n: i32,
    decays: bool,
}

/// What a term's magnitude is taken at: a bound on each factor's.
#[derive(Clone, Copy)]
struct Bounds {
    rho: [f64; 2],
    /// `ρ^{−1/3}`.
    r: f64,
    delta: f64,
    h: f64,
    ex: f64,
}

impl Bounds {
    /// The factors themselves.
    fn at([a, b]: [f64; 2]) -> Self {
        let [_, _, c, d] = LYP;
        let r = (a + b).cbrt().recip();
        let h = (1.0 + d * r).recip();
        Bounds {
            rho: [a, b],
            r,
            delta: c * r + d * r * h,
            h,
            ex: (-c * r).exp(),
        }
    }

    /// Their largest moduli on the disc `|ρ_x' − ρ_x| <= ρ_x/2` of channel
    /// `x`. There `|ρ'|` is within `ρ ± ρ_x/2` and `|arg ρ'| <= 30°`, so
    /// `r' = ρ'^{−1/3}` has a real part of at least `cos 10° (ρ + ρ_x/2)^{−1/3}`,
    /// which bounds `|1 + d r'|` from below and `|E'|` from above.
    fn on_disc(rho: [f64; 2], x: usize) -> Self {
        let [_, _, c, d] = LYP;
        let (total, half) = (rho[0] + rho[1], rho[x] / 2.0);
        let r = (total - half).cbrt().recip();
        let real = (PI / 18.0).cos() * (total + half).cbrt().recip();
        let h = (1.0 + d * real).recip();
        let mut rho = rho;
        rho[x] += half;
        Bounds {
            rho,
            r,
            delta: c * r + d * r * h,
            h,
            ex: (-c * real).exp(),
        }
    }
}

impl Term {
    /// The factors in `ρ` alone, `ρ^{−q} δ^n h E^m`.
    fn radial(&self, b: &Bounds) -> f64 {
        b.r.powf(3.0 * self.q) * b.delta.powi(self.n) * b.h * if self.decays { b.ex } else { 1.0 }
    }

    /// A bound on `|∂ ln/∂ ln ρ|` of [`Term::radial`]: `−q` of the power, at
    /// most `n/3` of `δ^n` (`ρδ' = −(δ − τ²)/3`) and at most `(δ + 1)/3` of
    /// `h E^m`.
    fn slope(&self, b: &Bounds) -> f64 {
        self.q + f64::from(self.n) / 3.0 + (b.delta + 1.0) / 3.0
    }

    /// A bound on `ρ² |∂²/∂ρ²|` of [`Term::radial`], over it. With
    /// `θ = ρ∂/∂ρ` and `L = θ ln`, it is `|L² − L + θL|`, and `θL` is at most
    /// `2n/9` of `δ^n` (`θδ/δ` and `θ²δ/δ` are within a third and a ninth) and
    /// `(δ + 1)/9` of `h E^m`.
    fn curve(&self, b: &Bounds) -> f64 {
        let slope = self.slope(b);
        slope * (slope + 1.0) + 2.0 * f64::from(self.n) / 9.0 + (b.delta + 1.0) / 9.0
    }

    /// `|∂^k (ρ_a^i ρ_b^j)|`, `k` derivatives in each channel.
    fn densities(&self, b: &Bounds, k: [i32; 2]) -> f64 {
        [0, 1]
            .map(|x| {
                let falling: f64 = (0..k[x]).map(|m| self.power[x] - f64::from(m)).product();
                if falling == 0.0 {
                    0.0
                } else {
                    falling.abs() * b.rho[x].powf(self.power[x] - f64::from(k[x]))
                }
            })
            .iter()
            .product()
    }

    /// A bound on the term's partial along `channels`, none, one or two, by
    /// the product rule, its parts' magnitudes added.
    fn magnitude(&self, b: &Bounds, channels: &[usize]) -> f64 {
        let along = |xs: &[usize]| {
            self.densities(
                b,
                [0, 1].map(|c| xs.iter().map(|&x| i32::from(x == c)).sum()),
            )
        };
        let inverse = b.r.powi(3);
        let slope = self.slope(b) * inverse;
        let parts = match *channels {
            [] => along(&[]),
            [x] => along(&[x]) + along(&[]) * slope,
            [x, y] => {
                along(&[x, y])
                    + (along(&[x]) + along(&[y])) * slope
                    + along(&[]) * self.curve(b) * inverse * inverse
            }
            _ => panic!("two density partials at most"),
        };
        self.c.abs() * parts * self.radial(b)
    }
}

/// The terms, the [`LOCAL`] ones first.
fn terms([aa, ab, bb]: [f64; 3]) -> Vec<Term> {
    let [a, b, _, _] = LYP;
    let k = 2f64.powf(11.0 / 3.0) * b * 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0);
    let term = |c: f64, i: f64, j: f64, q: f64, n: i32| Term {
        c,
        power: [i, j],
        q,
        n,
        decays: true,
    };
    let w = 11.0 / 3.0;
    let mut out = vec![Term {
        decays: false,
        ..term(-4.0 * a, 1.0, 1.0, 1.0, 0)
    }];
    out.push(term(-a * k, w, 1.0, w, 0));
    out.push(term(-a * k, 1.0, w, w, 0));
    out.push(term(4.0 / 3.0 * a * b * ab, 0.0, 0.0, w - 2.0, 0));
    out.push(term(-47.0 / 9.0 * a * b * ab, 1.0, 1.0, w, 0));
    out.push(term(7.0 / 9.0 * a * b * ab, 1.0, 1.0, w, 1));
    for (sigma, own) in [(aa, 0), (bb, 1)] {
        // `own` powers of the σ's channel's density, `other` of the other's.
        let mut push = |c: f64, own_power: f64, other: f64, q: f64, n: i32| {
            let (i, j) = if own == 0 {
                (own_power, other)
            } else {
                (other, own_power)
            };
            out.push(term(c * a * b * sigma, i, j, q, n));
        };
        push(1.0, 0.0, 2.0, w, 0);
        push(-1.0 / 9.0, 1.0, 1.0, w, 0);
        push(-11.0 / 9.0, 2.0, 1.0, w + 1.0, 0);
        push(3.0 / 9.0, 1.0, 1.0, w, 1);
        push(1.0 / 9.0, 2.0, 1.0, w + 1.0, 1);
    }
    out
}

/// How many of [`terms`] hold no `σ`.
const LOCAL: usize = 3;

/// The sum of the terms' magnitudes in a partial of LYP's `e`, by its
/// `variables` (0 and 1 the densities, 2 to 4 the `σ`; none, `e` itself): what
/// a rounding is relative to where they cancel. `e` is linear in the `σ`, so
/// one of them leaves its own terms at `σ = 1`, and two leave nothing.
fn magnitude(b: &Bounds, sigma: [f64; 3], variables: &[usize]) -> f64 {
    let (channels, sigmas): (Vec<_>, Vec<_>) = variables.iter().partition(|&&v| v < 2);
    let sum = |terms: &[Term]| terms.iter().map(|t| t.magnitude(b, &channels)).sum();
    match sigmas[..] {
        [] => sum(&terms(sigma)),
        [k] => {
            let mut one = [0.0; 3];
            one[k - 2] = 1.0;
            sum(&terms(one)[LOCAL..])
        }
        _ => 0.0,
    }
}

/// The rounding of a value of LYP's, over [`magnitude`], for `order` partials
/// in the densities. In ε: `r` holds under 2 (the sum of the densities, a cube
/// root, a division), so `r⁸`, the most of `e` and its first partials, 16;
/// `h`, the coefficients and the products about 10 more; and `E` its
/// argument's own, `c r` times the 3 of `c r`. A second partial takes `r¹¹`, 6
/// more.
fn rounding(rho: [f64; 2], order: usize) -> f64 {
    let powers = if order < 2 { 30.0 } else { 36.0 };
    (powers + 3.0 * LYP[2] / (rho[0] + rho[1]).cbrt()) * f64::EPSILON
}

/// The bar against libxc, relative to each value itself: `tests/xc_b3lyp.rs`'s,
/// the same closed form in another order.
const GOLDEN_REL: f64 = 1e-12;

/// The rows, `(functional, column, i_rho, i_zeta, i_s, i_cosine)`, where the
/// terms cancel to under a hundredth and an ulp of theirs is many of the value:
/// LYP's local part against its gradient's in `e`, and the parts of the sum.
/// The bar there is the terms', not the value's ([`bar_where_it_cancels`]).
const CANCELS: [(Functional, usize, [usize; 4]); 17] = [
    (Functional::Lyp, 0, [9, 2, 19, 2]),
    (Functional::Lyp, 0, [12, 2, 13, 0]),
    (Functional::Lyp, 0, [12, 2, 14, 0]),
    (Functional::Lyp, 0, [12, 2, 15, 0]),
    (Functional::Lyp, 0, [15, 1, 4, 0]),
    (Functional::Lyp, 1, [11, 2, 5, 2]),
    (Functional::Lyp, 1, [12, 2, 6, 0]),
    (Functional::Lyp, 1, [21, 1, 13, 0]),
    (Functional::B3lyp, 1, [13, 2, 18, 2]),
    (Functional::B3lyp, 2, [16, 1, 8, 2]),
    (Functional::B3lyp, 2, [20, 1, 14, 2]),
    (Functional::B3lyp, 3, [16, 0, 18, 0]),
    (Functional::B3lyp, 3, [16, 0, 18, 1]),
    (Functional::B3lyp, 3, [16, 0, 18, 2]),
    (Functional::B3lyp, 5, [16, 0, 18, 0]),
    (Functional::B3lyp, 5, [16, 0, 18, 1]),
    (Functional::B3lyp, 5, [16, 0, 18, 2]),
];

fn cancels(functional: Functional, column: usize, row: &Row) -> bool {
    let at = [row.i_rho, row.i_zeta, row.i_s, row.i_cosine];
    CANCELS.contains(&(functional, column, at))
}

/// The magnitude `M` of what a [`CANCELS`] row's value sums, and its bar.
/// LYP's: its terms', and the [`rounding`] of two evaluations, ours and
/// libxc's. The sum's: its parts', each held to [`GOLDEN_REL`] of itself, so
/// the sum to `GOLDEN_REL Σ_i |c_i v_i|`.
fn bar_where_it_cancels(functional: Functional, column: usize, row: &Row) -> (f64, f64) {
    if functional == Functional::Lyp {
        let variables: Vec<_> = column.checked_sub(1).into_iter().collect();
        let m = magnitude(&Bounds::at(row.rho), row.sigma, &variables);
        (m, 2.0 * rounding(row.rho, 1) * m)
    } else {
        let m = PARTS
            .iter()
            .map(|(c, f)| (c * first(f.eval_spin(row.rho, row.sigma))[column]).abs())
            .sum();
        (m, GOLDEN_REL * m)
    }
}

/// At ζ = 1 too, `GGA_C_LYP`'s limits among them (`tests/data/README.md`,
/// "`xc_spin`"). The s = 0 rows are compared at σ = 0, their values libxc's at
/// its `sigma_threshold²`, 1e-37 and under: off by `vsigma` of it, under 1e-16
/// of `e`.
#[test]
fn lyp_and_the_sum_match_libxc_over_the_ladder() {
    for (functional, code) in CASES {
        let (mut worst, mut loosest, mut named) = ([0.0f64; 6], 0.0f64, 0);
        for row in golden(code) {
            let got = first(functional.eval_spin(row.rho, row.sigma));
            for c in 0..6 {
                let error = (got[c] - row.first[c]).abs();
                let what = || {
                    format!(
                        "{code} row {} rho {:?} s {} cosine {}: {} {} vs {}",
                        row.index,
                        row.rho,
                        row.s(),
                        row.i_cosine,
                        FIRST[c],
                        got[c],
                        row.first[c]
                    )
                };
                if cancels(functional, c, &row) {
                    let (m, bar) = bar_where_it_cancels(functional, c, &row);
                    assert!(
                        row.first[c].abs() <= 0.01 * m,
                        "{} is no cancellation",
                        what()
                    );
                    assert!(error <= bar, "{}: {error:e} over bar {bar:e}", what());
                    loosest = loosest.max(error / bar);
                    named += 1;
                } else {
                    let r = rel(got[c], row.first[c]);
                    assert!(r <= GOLDEN_REL, "{} ({r:.1e})", what());
                    worst[c] = worst[c].max(r);
                }
            }
        }
        let rows = CANCELS.iter().filter(|(f, ..)| *f == functional).count();
        assert_eq!(named, rows, "{code}: every named row is a row");
        let worst = worst.map(|w| format!("{w:.1e}")).join(", ");
        println!("{code}: worst by column {worst}; {loosest:.2} of its bar at {named} named");
    }
}

#[test]
fn b3lyp_is_its_parts_at_the_closed_shells_coefficients() {
    for (rho, sigma) in [
        ([1e-6, 3e-7], [1e-9, -1e-10, 2e-10]),
        ([0.3, 0.0], [0.2, 0.0, 0.0]),
        ([20.0, 42.0], [7.0, 1.0, 3.0]),
    ] {
        let sum = PARTS
            .iter()
            .map(|&(c, f)| c * f.eval_spin(rho, sigma))
            .reduce(|a, b| a + b);
        assert_eq!(Some(Functional::B3lyp.eval_spin(rho, sigma)), sum);
        let sum = PARTS
            .iter()
            .map(|&(c, f)| c * f.eval_spin2(rho, sigma).1)
            .reduce(|a, b| a + b);
        assert_eq!(Some(Functional::B3lyp.eval_spin2(rho, sigma).1), sum);
    }
}

/// The bar, 1e-12 relative to each closed-shell value, over the goldens' (ρ, s)
/// ladder: at `ρ_a = ρ_b` the fractions are 1/2 exactly.
#[test]
fn equal_spin_densities_give_the_closed_shell() {
    for (functional, code) in CASES {
        let mut worst = 0.0f64;
        for row in golden(code) {
            if row.i_zeta != 0 || row.i_cosine != 0 {
                continue;
            }
            let (rho, sigma) = (2.0 * row.rho[0], 4.0 * row.sigma[0]);
            for (what, got, want) in closed_shell(
                rho,
                sigma,
                |r, s| functional.eval_spin(r, s),
                |r, s| functional.eval(r, s),
            ) {
                let r = rel(got, want);
                assert!(
                    r <= 1e-12,
                    "{code} rho {rho} s {}: {what} {got} vs {want} ({r:.1e})",
                    row.s()
                );
                worst = worst.max(r);
            }
        }
        println!("{code}: worst against the closed shell {worst:.1e}");
    }
}

/// Check (a): LYP's five first partials against the five-point central
/// difference of `e`, at every row with two channels. The sum's are its parts'
/// ([`b3lyp_is_its_parts_at_the_closed_shells_coefficients`]).
///
/// The bars, by analysis, with `M(...)` the magnitudes of `e`'s terms summed
/// ([`magnitude`]):
///
/// - in `ρ_x`, `h = η ρ_x`: `e` is analytic on the disc of radius `ρ_x/2`, so
///   by Cauchy `|∂⁵e| <= 5! M_disc / (ρ_x/2)⁵` and the truncation `h⁴|∂⁵e|/30`
///   is at most `128 η⁴ M_disc / ρ_x`, `M_disc` the terms' at the factors'
///   largest moduli ([`Bounds::on_disc`]). `η = 3e-4` balances the two errors.
/// - in a `σ`, no truncation at all, `e` being linear: `h` is a tenth of the
///   variable's own scale and the bar is rounding alone.
/// - rounding `1.5 δ/h`, `δ` [`rounding`] of `M` at the outermost point; a
///   step of `2η` in a density moves `M` by under 2 parts in 100, which `1.6`
///   in place of 1.5 covers.
const FD_ETA: f64 = 3e-4;

#[test]
fn lyps_partials_are_central_differences_of_e() {
    let e = |rho, sigma| [Functional::Lyp.eval_spin(rho, sigma).e];
    let (mut worst, mut tightest, mut checked) = ([0.0f64; 5], [f64::INFINITY; 5], 0);
    for row in golden("gga_c_lyp") {
        if row.is_empty_beta() {
            continue;
        }
        let (rho, sigma) = (row.rho, row.sigma);
        let got = first(Functional::Lyp.eval_spin(rho, sigma));
        let one = rho.map(|r| sigma_at(r, 1.0));
        let scales = [
            sigma[0] + one[0],
            (sigma[0] * sigma[2]).sqrt() + (one[0] * one[1]).sqrt(),
            sigma[2] + one[1],
        ];
        for variable in 0..5 {
            let (h, truncation, m) = if variable < 2 {
                let disc = Bounds::on_disc(rho, variable);
                let m_disc = magnitude(&disc, sigma, &[]);
                (
                    FD_ETA * rho[variable],
                    128.0 * FD_ETA.powi(4) * m_disc / rho[variable],
                    magnitude(&Bounds::at(rho), sigma, &[]),
                )
            } else {
                let h = 0.1 * scales[variable - 2];
                let mut outer = sigma.map(f64::abs);
                outer[variable - 2] += 2.0 * h;
                (h, 0.0, magnitude(&Bounds::at(rho), outer, &[]))
            };
            let [fd] = difference(rho, sigma, variable, h, e);
            let bar = truncation + 1.6 * rounding(rho, 1) * m / h;
            let error = (fd - got[variable + 1]).abs();
            assert!(
                error <= bar,
                "row {} rho {rho:?} sigma {sigma:?}: {} {} vs {fd}, {error:e} over bar {bar:e}",
                row.index,
                FIRST[variable + 1],
                got[variable + 1]
            );
            worst[variable] = worst[variable].max(error / bar);
            tightest[variable] = tightest[variable].min(bar / got[variable + 1].abs());
            checked += 1;
        }
    }
    assert_eq!(checked, 23 * 3 * 21 * 3 * 5);
    let tightest = tightest.map(|b| format!("{b:.1e}")).join(", ");
    println!("LYP: worst central difference {worst:.2?} of its bar; tightest bar {tightest}");
}

/// The limit at an empty channel: LYP's `e` vanishes there, so `vrho_b` is the
/// limit of `e(ρ_a, ρ_b)/ρ_b`. With `ρ_b = η ρ_a` its error is, by the terms of
/// `e` over `ρ_b`: of those linear in `ρ_b`, `η` times the slope of their
/// factors in `ρ`; of the higher powers, the whole; and the rounding of `e`.
#[test]
fn lyps_vrho_b_at_an_empty_channel_is_the_limit() {
    const ETA: f64 = 1e-8;
    let mut worst = 0.0f64;
    for row in golden("gga_c_lyp").iter().filter(|r| r.is_empty_beta()) {
        let limit = Functional::Lyp.eval_spin(row.rho, row.sigma);
        assert_eq!((limit.e, limit.vrho[0], limit.vsigma[0]), (0.0, 0.0, 0.0));
        let near = [row.rho[0], ETA * row.rho[0]];
        let slope = Functional::Lyp.eval_spin(near, row.sigma).e / near[1];
        let at = Bounds::at(near);
        let bar: f64 = terms(row.sigma)
            .iter()
            .map(|t| {
                let remainder = if t.power[1] == 1.0 {
                    ETA * t.slope(&at)
                } else {
                    1.0
                };
                t.magnitude(&at, &[]) / near[1] * (remainder + 2.0 * rounding(near, 1))
            })
            .sum();
        let error = (slope - limit.vrho[1]).abs();
        assert!(
            error <= bar,
            "rho_a {} s {}: {} vs {slope}, {error:e} over bar {bar:e}",
            row.rho[0],
            row.s(),
            limit.vrho[1]
        );
        worst = worst.max(error / bar);
    }
    println!("LYP: vrho_b at an empty channel, worst {worst:.2} of its bar");
}

/// A channel at or below 0 is empty, both give zeros, and the two channels may
/// be exchanged, to the bit: the forms are symmetric in them term by term.
#[test]
fn channels_empty_and_exchange() {
    let sigma = [0.2, 0.1, 0.3];
    for (functional, code) in CASES {
        for empty in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(
                functional.eval_spin2([0.3, empty], sigma),
                functional.eval_spin2([0.3, 0.0], [0.2, 0.0, 0.0])
            );
            assert_eq!(
                functional.eval_spin2([empty, 0.3], sigma),
                functional.eval_spin2([0.0, 0.3], [0.0, 0.0, 0.3])
            );
            assert_eq!(
                functional.eval_spin2([empty, -1.0], sigma),
                Default::default()
            );
        }
        for row in golden(code) {
            let ([a, b], [aa, ab, bb]) = (row.rho, row.sigma);
            let (xc, xc2) = functional.eval_spin2([a, b], [aa, ab, bb]);
            assert_eq!(xc, functional.eval_spin([a, b], [aa, ab, bb]));
            assert_eq!(
                functional.eval_spin2([b, a], [bb, ab, aa]),
                (swapped(xc), swapped2(xc2)),
                "{code} row {}",
                row.index
            );
        }
    }
}

/// Every value is finite at every pair of densities, each channel over the
/// decades of [1e-300, 1e3] and empty, at σ = 0 and at reduced gradients to 1e3:
/// a property of the closed forms, past `exp(−c ρ^{−1/3})`'s underflow too.
#[test]
fn every_value_is_finite_at_every_positive_density() {
    let ladder: Vec<f64> = (-300..=3).map(|k| 10f64.powi(k)).chain([0.0]).collect();
    for (functional, code) in CASES {
        for &a in &ladder {
            for &b in &ladder {
                for s in [0.0, 1.0, 1e3] {
                    let (aa, bb) = (sigma_at(a, s), sigma_at(b, s));
                    let sigma = [aa, -(aa * bb).sqrt(), bb];
                    let got = functional.eval_spin2([a, b], sigma);
                    let mut values = first(got.0).into_iter().chain(second(got.1));
                    assert!(
                        values.all(f64::is_finite),
                        "{code} {a:e} {b:e} s {s}: {got:?}"
                    );
                }
            }
        }
    }
}

/// The variables a second partial, by [`SECOND`], is in: 0 and 1 the
/// densities, 2 to 4 the `σ`.
const VARIABLES: [[usize; 2]; 15] = [
    [0, 0],
    [0, 1],
    [1, 1],
    [0, 2],
    [0, 3],
    [0, 4],
    [1, 2],
    [1, 3],
    [1, 4],
    [2, 2],
    [2, 3],
    [2, 4],
    [3, 3],
    [3, 4],
    [4, 4],
];

/// The rows, `(functional, column of v2rho2, row numbers)`, where the terms of
/// a second partial, or the parts of the sum's, cancel to under a tenth. Both
/// functionals' `v2rho2` change sign along `s`; no other column has one.
const CANCELS2: [(Functional, usize, &[usize]); 5] = [
    (Functional::Lyp, 2, &[2330, 2419, 4001]),
    (
        Functional::Lyp,
        0,
        &[
            2653, 2661, 2667, 2670, 2673, 2676, 2679, 2688, 2691, 2697, 2700, 2703, 2860, 4211,
        ],
    ),
    (
        Functional::B3lyp,
        0,
        &[
            99, 100, 101, 180, 181, 182, 208, 306, 307, 308, 387, 388, 389, 417, 594, 595, 596,
            723, 724, 725, 801, 802, 803, 835, 1044, 1350, 1351, 1352, 1560, 1635, 1636, 1637,
            1770, 1842, 1843, 1844, 1882, 2461, 2685, 2688, 2691, 2697, 2703, 2953, 3141, 3771,
            4401, 4611,
        ],
    ),
    (Functional::B3lyp, 2, &[714, 715, 716, 2072, 2953]),
    (Functional::B3lyp, 1, &[2773]),
];

fn cancels2(functional: Functional, column: usize, row: &Row) -> bool {
    CANCELS2
        .iter()
        .any(|(f, c, rows)| (*f, *c) == (functional, column) && rows.contains(&row.index))
}

/// [`bar_where_it_cancels`], of a second partial: LYP's terms' magnitude and
/// the [`rounding`] of two evaluations, and the sum's from its parts', LYP's
/// own cancellation among them where it is a [`CANCELS2`] row too.
fn second_bar(functional: Functional, column: usize, row: &Row) -> (f64, f64) {
    match functional {
        Functional::B3lyp => PARTS
            .iter()
            .map(|&(c, f)| {
                let (m, bar) = second_bar(f, column, row);
                (c * m, c * bar)
            })
            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1)),
        Functional::Lyp if cancels2(functional, column, row) => {
            let m = magnitude(&Bounds::at(row.rho), row.sigma, &VARIABLES[column]);
            (m, 2.0 * rounding(row.rho, 2) * m)
        }
        _ => {
            let m = second(functional.eval_spin2(row.rho, row.sigma).1)[column].abs();
            (m, GOLDEN_REL * m)
        }
    }
}

/// At ζ = 1 too, and at the s = 0 rows as the first partials'
/// ([`lyp_and_the_sum_match_libxc_over_the_ladder`]). The bar is [`GOLDEN_REL`]
/// of each value itself, but at the [`CANCELS2`] rows, where it is
/// [`second_bar`]'s.
#[test]
fn second_partials_match_libxc_over_the_ladder() {
    for (functional, code) in CASES {
        let (mut worst, mut loosest, mut named) = ([0.0f64; 15], 0.0f64, 0);
        for row in golden(code) {
            let got = second(functional.eval_spin2(row.rho, row.sigma).1);
            for c in 0..15 {
                let error = (got[c] - row.second[c]).abs();
                let what = || {
                    format!(
                        "{code} row {} rho {:?} s {} cosine {}: {} {} vs {}",
                        row.index,
                        row.rho,
                        row.s(),
                        row.i_cosine,
                        SECOND[c],
                        got[c],
                        row.second[c]
                    )
                };
                if cancels2(functional, c, &row) {
                    let (m, bar) = second_bar(functional, c, &row);
                    assert!(
                        row.second[c].abs() <= 0.1 * m,
                        "{} is no cancellation of {m:e}",
                        what()
                    );
                    assert!(error <= bar, "{}: {error:e} over bar {bar:e}", what());
                    loosest = loosest.max(error / bar);
                    named += 1;
                } else {
                    let r = rel(got[c], row.second[c]);
                    assert!(r <= GOLDEN_REL, "{} ({r:.1e})", what());
                    worst[c] = worst[c].max(r);
                }
            }
        }
        let rows: usize = CANCELS2
            .iter()
            .filter(|(f, ..)| *f == functional)
            .map(|(.., rows)| rows.len())
            .sum();
        assert_eq!(named, rows, "{code}: every named row is a row");
        let worst = worst.map(|w| format!("{w:.1e}")).join(", ");
        println!("{code}: worst by column {worst}; {loosest:.2} of its bar at {named} named");
    }
}

/// Check (a), the second partials: LYP's fifteen, each against the five-point
/// central difference of a first partial, a mixed one's of both its first
/// partials, so the 25 of five first partials in five variables. At an empty
/// beta channel `ρ_a` and `σ_aa` alone step; the partials that leaves out are
/// limits the golden holds. The sum's are its parts'
/// ([`b3lyp_is_its_parts_at_the_closed_shells_coefficients`]).
///
/// The bars are [`lyps_partials_are_central_differences_of_e`]'s, a first
/// partial in the place of `e` and its own terms' [`magnitude`] in the place of
/// `M`: a first partial is analytic on the same disc, on which the factors'
/// logarithmic slopes keep their bounds (there `|d r h| <= 1` and `|h| <= 1`,
/// `r` having a positive real part), and still linear in each `σ`.
#[test]
fn lyps_second_partials_are_central_differences_of_the_first() {
    let of = |rho, sigma| -> [f64; 5] {
        let [_, partials @ ..] = first(Functional::Lyp.eval_spin(rho, sigma));
        partials
    };
    let (mut worst, mut checked) = ([0.0f64; 15], [0; 15]);
    for row in golden("gga_c_lyp") {
        let (rho, sigma) = (row.rho, row.sigma);
        let got = second(Functional::Lyp.eval_spin2(rho, sigma).1);
        let one = rho.map(|r| sigma_at(r, 1.0));
        let scales = [
            sigma[0] + one[0],
            (sigma[0] * sigma[2]).sqrt() + (one[0] * one[1]).sqrt(),
            sigma[2] + one[1],
        ];
        let steps: &[usize] = if row.is_empty_beta() {
            &[0, 2]
        } else {
            &[0, 1, 2, 3, 4]
        };
        for &y in steps {
            let mut outer = sigma.map(f64::abs);
            let h = if y < 2 {
                FD_ETA * rho[y]
            } else {
                let h = 0.1 * scales[y - 2];
                outer[y - 2] += 2.0 * h;
                h
            };
            let fd = difference(rho, sigma, y, h, of);
            for (x, fd) in fd.into_iter().enumerate() {
                let c = VARIABLES
                    .iter()
                    .position(|v| *v == [x.min(y), x.max(y)])
                    .expect("every pair is a second partial");
                let truncation = if y < 2 {
                    let disc = Bounds::on_disc(rho, y);
                    128.0 * FD_ETA.powi(4) * magnitude(&disc, sigma, &[x]) / rho[y]
                } else {
                    0.0
                };
                let m = magnitude(&Bounds::at(rho), outer, &[x]);
                let bar = truncation + 1.6 * rounding(rho, 1) * m / h;
                let error = (fd - got[c]).abs();
                assert!(
                    error <= bar,
                    "row {} rho {rho:?} sigma {sigma:?}: {} {} vs {fd}, d {} in {y}, \
                     {error:e} over bar {bar:e}",
                    row.index,
                    SECOND[c],
                    got[c],
                    FIRST[x + 1],
                );
                if error > 0.0 {
                    worst[c] = worst[c].max(error / bar);
                }
                checked[c] += 1;
            }
        }
        assert_eq!(got[9..], [0.0; 6], "e is linear in the sigmas");
    }
    assert_eq!(checked.iter().sum::<usize>(), 23 * 21 * (3 * 3 * 25 + 10));
    // One difference of a diagonal one, two of a mixed one.
    let interior = 23 * 21 * 9;
    for (c, [x, y]) in VARIABLES.into_iter().enumerate() {
        assert!(checked[c] >= interior * if x == y { 1 } else { 2 });
    }
    println!("LYP: worst central difference {worst:.2?} of its bar");
}

/// The closed-shell limit of the second partials, the singlet kernel: with
/// `ρ_a = ρ_b = ρ/2` and each `σ` a quarter of the total one, by the chain rule
/// `v2rho2 = (aa + ab)/2`, `v2rhosigma` the sum of a channel's three over 4, and
/// `v2sigma2` the sum of the nine over 16.
///
/// The bar is rounding, the partials' own cancellation in the sum included.
/// LYP's: [`rounding`] of the terms' [`magnitude`] in every partial summed and
/// of the closed shell's, no more. The other parts of the sum: 8 ulps of the
/// partials summed, `tests/xc_spin_lda.rs`'s bar.
#[test]
fn equal_spin_densities_give_the_closed_shells_second_partials() {
    // Each combination's partials, by [`SECOND`], and their weights.
    let combinations: [&[(usize, f64)]; 3] = [
        &[(0, 0.5), (1, 0.5)],
        &[(3, 0.25), (4, 0.25), (5, 0.25)],
        &[
            (9, 0.0625),
            (10, 0.125),
            (11, 0.125),
            (12, 0.0625),
            (13, 0.125),
            (14, 0.0625),
        ],
    ];
    for (functional, code) in CASES {
        let mut worst = [0.0f64; 3];
        for row in golden(code) {
            if row.i_zeta != 0 || row.i_cosine != 0 {
                continue;
            }
            let (rho, sigma) = (2.0 * row.rho[0], 4.0 * row.sigma[0]);
            let (rhos, sigmas) = ([rho / 2.0; 2], [sigma / 4.0; 3]);
            let got = second(functional.eval_spin2(rhos, sigmas).1);
            let closed = functional.eval2(rho, sigma).1;
            let want = [closed.v2rho2, closed.v2rhosigma, closed.v2sigma2];
            let bar = |f: Functional, combination: &[(usize, f64)]| -> f64 {
                let of = second(f.eval_spin2(rhos, sigmas).1);
                combination
                    .iter()
                    .map(|&(c, weight)| {
                        weight
                            * if f == Functional::Lyp {
                                let m = magnitude(&Bounds::at(rhos), sigmas, &VARIABLES[c]);
                                2.0 * rounding(rhos, 2) * m
                            } else {
                                8.0 * f64::EPSILON * of[c].abs()
                            }
                    })
                    .sum()
            };
            for (k, combination) in combinations.into_iter().enumerate() {
                let sum: f64 = combination.iter().map(|&(c, w)| w * got[c]).sum();
                let bar = if functional == Functional::B3lyp {
                    PARTS.iter().map(|&(c, f)| c * bar(f, combination)).sum()
                } else {
                    bar(functional, combination)
                };
                let error = (sum - want[k]).abs();
                assert!(
                    error <= bar,
                    "{code} rho {rho} s {}: combination {k}, {sum} vs {}, {error:e} over bar {bar:e}",
                    row.s(),
                    want[k]
                );
                if error > 0.0 {
                    worst[k] = worst[k].max(error / bar);
                }
            }
        }
        println!("{code}: worst against the closed shell {worst:.3?} of its bar");
    }
}
