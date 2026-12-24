//! Spin-polarised LYP and B3LYP's semilocal sum (`Functional::eval_spin`)
//! against libxc 7.0.0's polarised values (`tests/data/xc_spin_*.npy`) over
//! the goldens' whole ladder, an empty channel included; LYP's five first
//! partials against central differences of `e`, and its `vrho_b` at an empty
//! channel against a one-sided one; the closed-shell limit; and every value
//! finite at every density.

#[path = "common/xc_spin.rs"]
mod xc_spin;

use std::f64::consts::PI;

use fb_grid::xc::{Functional, XcSpin};
use xc_spin::{FIRST, Row, closed_shell, difference, first, golden, rel, swapped};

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
    fn magnitude(&self, b: &Bounds) -> f64 {
        self.c.abs()
            * b.rho[0].powf(self.power[0])
            * b.rho[1].powf(self.power[1])
            * b.r.powf(3.0 * self.q)
            * b.delta.powi(self.n)
            * b.h
            * if self.decays { b.ex } else { 1.0 }
    }

    /// A bound on `|∂ ln/∂ ln ρ|` of the factors in `ρ` alone: `−q` of the
    /// power, at most `n/3` of `δ^n` (`ρδ' = −(δ − τ²)/3`) and at most
    /// `(δ + 1)/3` of `h E^m`.
    fn slope(&self, b: &Bounds) -> f64 {
        self.q + f64::from(self.n) / 3.0 + (b.delta + 1.0) / 3.0
    }
}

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

/// The sum of the terms' magnitudes in LYP's `e`, or in its `vrho` of a
/// channel by the product rule: what a rounding is relative to where they
/// cancel.
fn magnitude(rho: [f64; 2], sigma: [f64; 3], channel: Option<usize>) -> f64 {
    let at = Bounds::at(rho);
    terms(sigma)
        .iter()
        .map(|t| {
            t.magnitude(&at)
                * channel.map_or(1.0, |x| {
                    t.power[x] / rho[x] + t.slope(&at) / (rho[0] + rho[1])
                })
        })
        .sum()
}

/// The rounding of LYP's `e` or `vrho`, over [`magnitude`]. In ε: `r` holds
/// under 2 (the sum of the densities, a cube root, a division), so `r⁸` 16;
/// `h`, the coefficients and the products about 10 more; and `E` its
/// argument's own, `c r` times the 3 of `c r`.
fn rounding(rho: [f64; 2]) -> f64 {
    (30.0 + 3.0 * LYP[2] / (rho[0] + rho[1]).cbrt()) * f64::EPSILON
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
        let m = magnitude(row.rho, row.sigma, column.checked_sub(1));
        (m, 2.0 * rounding(row.rho) * m)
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
                let m_disc: f64 = terms(sigma).iter().map(|t| t.magnitude(&disc)).sum();
                (
                    FD_ETA * rho[variable],
                    128.0 * FD_ETA.powi(4) * m_disc / rho[variable],
                    magnitude(rho, sigma, None),
                )
            } else {
                let h = 0.1 * scales[variable - 2];
                let mut outer = sigma.map(f64::abs);
                outer[variable - 2] += 2.0 * h;
                (h, 0.0, magnitude(rho, outer, None))
            };
            let [fd] = difference(rho, sigma, variable, h, e);
            let bar = truncation + 1.6 * rounding(rho) * m / h;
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
                t.magnitude(&at) / near[1] * (remainder + 2.0 * rounding(near))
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
                functional.eval_spin([0.3, empty], sigma),
                functional.eval_spin([0.3, 0.0], [0.2, 0.0, 0.0])
            );
            assert_eq!(
                functional.eval_spin([empty, 0.3], sigma),
                functional.eval_spin([0.0, 0.3], [0.0, 0.0, 0.3])
            );
            assert_eq!(
                functional.eval_spin([empty, -1.0], sigma),
                XcSpin::default()
            );
        }
        for row in golden(code) {
            let ([a, b], [aa, ab, bb]) = (row.rho, row.sigma);
            assert_eq!(
                functional.eval_spin([b, a], [bb, ab, aa]),
                swapped(functional.eval_spin([a, b], [aa, ab, bb])),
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
                    let got = functional.eval_spin([a, b], sigma);
                    assert!(
                        first(got).iter().all(|v| v.is_finite()),
                        "{code} {a:e} {b:e} s {s}: {got:?}"
                    );
                }
            }
        }
    }
}
