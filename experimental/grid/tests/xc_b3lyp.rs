//! B3LYP's parts and their sum, `fb_grid::xc`'s Becke 88, Lee-Yang-Parr and
//! VWN_RPA, against libxc 7.0.0's values (`tests/data/xc_*.npy`,
//! `tests/data/README.md`'s `xc` section) over the golden's whole (ρ, s)
//! ladder; `vrho` and `vsigma` against central differences of `e` at seeded
//! random (ρ, σ); the σ = 0 limits; and every value finite at every ρ > 0. The
//! second partials (`Functional::eval2`) against `tests/data/xc2_*.npy` and
//! against central differences of `vrho` and `vsigma`; the third
//! (`Functional::eval3`) against `tests/data/xc3_*.npy`, against central
//! differences of the second, and B88's near σ = 0 against its power series.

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

/// The three parts and their sum, and their goldens.
const CASES: [(Functional, &str); 4] = [
    (Functional::B88, "xc_gga_x_b88.npy"),
    (Functional::Lyp, "xc_gga_c_lyp.npy"),
    (Functional::VwnRpa, "xc_lda_c_vwn_rpa.npy"),
    (Functional::B3lyp, "xc_b3lyp.npy"),
];

/// `σ` at reduced gradient `s`: `σ = (2 (3π²)^{1/3} ρ^{4/3} s)²`, the
/// golden's own (`tests/data/README.md`).
fn sigma_at(rho: f64, s: f64) -> f64 {
    let g = 2.0 * (3.0 * PI * PI).cbrt() * rho * rho.cbrt() * s;
    g * g
}

/// The bar against libxc, `tests/xc_pbe.rs`'s: the same closed forms
/// evaluated in another order, so a few ulps of each value's terms. Here
/// every `e`, `vrho` and `vsigma` is held to it relative to **itself**: no
/// row needs `xc_pbe.rs`'s wider scale for a cancelling correlation.
///
/// - LYP's `e` and the sum's cross zero as σ grows, where an ulp of the
///   terms is many of the value. The ladder is fixed, and its row nearest a
///   zero keeps 2.7e-3 of its terms' magnitude ([`scale`]) for LYP (ρ = 3.2,
///   s = 2) and 1.1e-3 for the sum (ρ = 0.01, s = 9): the bar there is still
///   12 and 5 ulps of the terms.
/// - LYP's `exp(−c ρ^{−1/3})` carries its argument's relative rounding times
///   the argument, `c ρ^{−1/3} = 118` at ρ = 1e-8: 118 ulps, 2.6e-14, of
///   `vsigma`.
/// - The s = 0 rows are libxc's values at `sigma_threshold²` (1e-40, 5e-38),
///   off σ = 0's by the order of `σ/ρ^{8/3}`, at most 1e-16 (at ρ = 1e-8).
const GOLDEN_REL: f64 = 1e-12;

#[test]
fn each_part_and_the_sum_match_libxc_over_the_ladder() {
    for (functional, file) in CASES {
        let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
        let rows = array.shape[0];
        // First axis fastest: column c is data[c * rows..].
        let col = |c: usize| &array.data[c * rows..(c + 1) * rows];
        let zeros = vec![0.0; rows];
        let (rho, sigma, e, vrho, vsigma) = if functional == Functional::VwnRpa {
            assert_eq!(array.shape[1], 3, "{file}");
            (col(0), &zeros[..], col(1), col(2), &zeros[..])
        } else {
            assert_eq!(array.shape[1], 5, "{file}");
            (col(0), col(1), col(2), col(3), col(4))
        };
        let mut worst = [0.0f64; 3];
        for i in 0..rows {
            let got = functional.eval(rho[i], sigma[i]);
            let pairs = [(got.e, e[i]), (got.vrho, vrho[i]), (got.vsigma, vsigma[i])];
            for (w, (name, (a, b))) in worst
                .iter_mut()
                .zip(["e", "vrho", "vsigma"].iter().zip(pairs))
            {
                assert!(
                    (a - b).abs() <= GOLDEN_REL * b.abs(),
                    "{file} row {i}, rho {} sigma {}: {name} {a} vs {b} ({:.1e})",
                    rho[i],
                    sigma[i],
                    (a - b).abs() / b.abs()
                );
                if b != 0.0 {
                    *w = w.max((a - b).abs() / b.abs());
                }
            }
        }
        println!(
            "{file}: worst e {:.1e}, vrho {:.1e}, vsigma {:.1e} over {rows} rows",
            worst[0], worst[1], worst[2]
        );
    }
}

/// The energy density a central difference is measured against: the
/// magnitudes of the terms `e` sums, since LYP's two parts have opposite
/// signs and `e` crosses zero. LYP's are its σ = 0 value and its linear
/// rest; the sum's are its components'.
fn scale(functional: Functional, rho: f64, sigma: f64) -> f64 {
    let e = |f: Functional, sigma: f64| f.eval(rho, sigma).e;
    match functional {
        Functional::Lyp => {
            let local = e(functional, 0.0);
            local.abs() + (e(functional, sigma) - local).abs()
        }
        Functional::B3lyp => {
            0.08 * e(Functional::Slater, 0.0).abs()
                + 0.72 * scale(Functional::B88, rho, sigma)
                + 0.19 * scale(Functional::VwnRpa, rho, sigma)
                + 0.81 * scale(Functional::Lyp, rho, sigma)
        }
        _ => e(functional, sigma).abs(),
    }
}

/// Check (a), as `tests/xc_pbe.rs`'s: `vrho` against
/// `(e(ρ + h) − e(ρ − h)) / 2h` at fixed σ, `h = η ρ`, and `vsigma` against
/// the same in σ at fixed ρ, `h = η σ`, with `E` ([`scale`]) the measure:
/// `vrho`'s error against `E/ρ`, `vsigma`'s against `E/σ`.
///
/// The bars. Truncation is `h² e'''/6`, so `η² T` with
/// `T = |ρ³ ∂³e/∂ρ³| / (6E)`, or the same in σ. From the closed forms'
/// third derivatives, over ρ in [1e-8, 1e3] and s in [0.05, 10]:
///
/// | part | T in ρ | T in σ |
/// | --- | --- | --- |
/// | Slater | 0.05 | 0 |
/// | B88 | 0.07 | 0.05 |
/// | VWN_RPA | 0.04 | 0 |
/// | LYP | 2.7 | 0, linear in σ |
///
/// (LYP's is its `σ r⁵` term's, at ρ = 26, where `e ∝ ρ^{−5/3}`: a power `p`
/// gives `|p (p − 1)(p − 2)|/6 = 2.7`.) The sum's `E` is its parts', so its
/// `T` is at most the largest of theirs. Rounding is a few ulps of `E` over
/// `h`, a few `ε_mach/η = 2e-12`. At `η = 1e-4` truncation is 2.7e-8 in ρ and
/// 5e-10 in σ; the bars are four times each.
const FD_ETA: f64 = 1e-4;
const FD_REL_RHO: f64 = 1.1e-7;
const FD_REL_SIGMA: f64 = 2e-9;

#[test]
fn partials_are_central_differences_of_e() {
    let mut rng = XorShiftRng::seed_from_u64(5883);
    for (functional, _) in CASES {
        let (mut worst_rho, mut worst_sigma) = (0.0f64, 0.0f64);
        for _ in 0..500 {
            // ρ log-uniform over the ladder's range, 1e-8 to 1e3; s
            // uniform over its 0 to 10, off 0 so that `h = η σ > 0`.
            let rho = 10f64.powf(rng.random_range(-8.0..3.0));
            let s = rng.random_range(0.05..10.0);
            let sigma = sigma_at(rho, s);
            let got = functional.eval(rho, sigma);
            let scale = scale(functional, rho, sigma);
            let h = FD_ETA * rho;
            let fd =
                (functional.eval(rho + h, sigma).e - functional.eval(rho - h, sigma).e) / (2.0 * h);
            let r_rho = (fd - got.vrho).abs() / (scale / rho);
            let h = FD_ETA * sigma;
            let fd =
                (functional.eval(rho, sigma + h).e - functional.eval(rho, sigma - h).e) / (2.0 * h);
            let r_sigma = (fd - got.vsigma).abs() / (scale / sigma);
            assert!(
                r_rho <= FD_REL_RHO && r_sigma <= FD_REL_SIGMA,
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

/// The σ = 0 limits' bar: two orders of one closed form, a few ulps each.
const LIMIT_REL: f64 = 1e-14;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= LIMIT_REL * b.abs()
}

/// B88 at σ = 0 is Slater to the bit (every gradient term of `e` and `vrho`
/// is a product with `√σ`), and its `vsigma` the gradient expansion's
/// `−β 2^{1/3} / ρ^{4/3}`, β = 0.0042.
#[test]
fn b88_at_sigma_zero_is_slater() {
    let mut rng = XorShiftRng::seed_from_u64(58830);
    for _ in 0..200 {
        let rho = 10f64.powf(rng.random_range(-8.0..3.0));
        let (got, slater) = (Functional::B88.eval(rho, 0.0), lda::slater(rho));
        assert_eq!((got.e, got.vrho), (slater.e, slater.vrho), "rho {rho}");
        let limit = -0.0042 * 2f64.cbrt() * rho.powf(-4.0 / 3.0);
        assert!(close(got.vsigma, limit), "rho {rho}: {got:?} vs {limit}");
    }
}

/// LYP at σ = 0 is Colle and Salvetti's local part. In `u = ρ^{1/3}`,
/// `e = −a u⁴ N / (u + d)`, `N = 1 + b C_F exp(−c/u)`, and `vrho` is its
/// `(de/du) / (3u²)`, the quotient rule's, neither spelled as `lyp.rs` does.
/// `vsigma` is one value at every σ, `e` being linear in it.
#[test]
fn lyp_at_sigma_zero_is_its_local_part() {
    let (a, b, c, d) = (0.04918, 0.132, 0.2533, 0.349);
    let c_f = 0.3 * (3.0 * PI * PI).powf(2.0 / 3.0);
    let mut rng = XorShiftRng::seed_from_u64(58831);
    for _ in 0..200 {
        let rho = 10f64.powf(rng.random_range(-8.0..3.0));
        let u = rho.cbrt();
        let decay = b * c_f * (-c / u).exp();
        let (n, dn) = (1.0 + decay, decay * c / (u * u));
        let e = -a * u.powi(4) * n / (u + d);
        let de = -a * ((4.0 * u.powi(3) * n + u.powi(4) * dn) - u.powi(4) * n / (u + d)) / (u + d);
        let vrho = de / (3.0 * u * u);
        let got = Functional::Lyp.eval(rho, 0.0);
        assert!(
            close(got.e, e) && close(got.vrho, vrho),
            "rho {rho}: {got:?} vs {e}, {vrho}"
        );
        assert!(got.vsigma > 0.0, "rho {rho}: {got:?}");
        assert_eq!(
            got.vsigma,
            Functional::Lyp.eval(rho, sigma_at(rho, 3.0)).vsigma
        );
    }
}

/// `eval` is the semilocal sum, and the rest of B3LYP's exchange, 0.2, is
/// `exact_exchange`'s, which every other functional has none of.
#[test]
fn b3lyp_is_its_semilocal_sum_and_a_fifth_of_exact_exchange() {
    for (rho, sigma) in [(1e-6, 1e-9), (0.3, 0.2), (42.0, 7.0)] {
        let sum = 0.08 * Functional::Slater.eval(rho, sigma)
            + 0.72 * Functional::B88.eval(rho, sigma)
            + 0.19 * Functional::VwnRpa.eval(rho, sigma)
            + 0.81 * Functional::Lyp.eval(rho, sigma);
        assert_eq!(Functional::B3lyp.eval(rho, sigma), sum);
    }
    assert_eq!(Functional::B3lyp.exact_exchange(), 0.2);
    for functional in [
        Functional::Slater,
        Functional::Vwn5,
        Functional::Pw92,
        Functional::SlaterVwn5,
        Functional::PbeX,
        Functional::PbeC,
        Functional::Pbe,
        Functional::B88,
        Functional::Lyp,
        Functional::VwnRpa,
    ] {
        assert_eq!(functional.exact_exchange(), 0.0, "{functional:?}");
    }
}

#[test]
fn a_density_at_or_below_zero_gives_zeros() {
    for (functional, _) in CASES {
        for rho in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(functional.eval(rho, 1.0), Xc::default(), "{functional:?}");
        }
    }
}

/// Every value and second partial is finite at every ρ > 0 and σ >= 0 (`b88.rs`'s and
/// `lyp.rs`'s module docs, "Far from the nuclei") over `tests/xc_pbe.rs`'s
/// ladder: a property of the closed forms, so no tolerance. The one
/// exception is B88's `vrho`, and so the sum's, which grows as `√σ/ρ` (over a
/// squared logarithm): where that passes 1e300 the value itself may be no
/// f64, and it is only held not to be a NaN. No such point has σ = σ(s). (A
/// second partial past the largest f64 is returned as 0, `xc.rs`.)
#[test]
fn every_value_is_finite_at_every_positive_density() {
    let mut sigmas = vec![0.0, f64::from_bits(1)];
    sigmas.extend((-3 * 4..=3 * 4).map(|k| f64::from(k) / 4.0));
    let n_s = sigmas.len();
    sigmas.extend((-64..=60).map(|k| 10f64.powi(5 * k)));
    let (mut checked, mut past) = (0, 0);
    for k in -300 * 8..=3 * 8 {
        let rho = 10f64.powf(f64::from(k) / 8.0);
        for (j, &v) in sigmas.iter().enumerate() {
            // Entries 2..n_s are log10 s; the rest are σ.
            let physical = (2..n_s).contains(&j);
            let sigma = if physical {
                sigma_at(rho, 10f64.powf(v))
            } else {
                v
            };
            for (functional, _) in CASES {
                let (got, second) = functional.eval2(rho, sigma);
                assert!(
                    partials(second).iter().all(|v| v.is_finite()),
                    "{functional:?} rho {rho:e} sigma {sigma:e}: {second:?}"
                );
                let vrho_overflows = matches!(functional, Functional::B88 | Functional::B3lyp)
                    && sigma.sqrt() / rho > 1e300;
                assert!(
                    got.e.is_finite()
                        && got.vsigma.is_finite()
                        && (got.vrho.is_finite() || vrho_overflows && !got.vrho.is_nan()),
                    "{functional:?} rho {rho:e} sigma {sigma:e}: {got:?}"
                );
                assert!(!(vrho_overflows && physical), "rho {rho:e}");
                checked += 1;
                past += usize::from(vrho_overflows);
            }
        }
    }
    println!("finite at {checked} (functional, rho, sigma) points, vrho past 1e300 at {past}");
}

fn partials(second: Xc2) -> [f64; 3] {
    [second.v2rho2, second.v2rhosigma, second.v2sigma2]
}

const PARTIALS: [&str; 3] = ["v2rho2", "v2rhosigma", "v2sigma2"];

/// The two GGA parts and the sum, and their second goldens (VWN_RPA's is
/// `tests/xc_lda.rs`'s).
const SECOND: [(Functional, &str); 3] = [
    (Functional::B88, "xc2_gga_x_b88.npy"),
    (Functional::Lyp, "xc2_gga_c_lyp.npy"),
    (Functional::B3lyp, "xc2_b3lyp.npy"),
];

/// B3LYP's parts at their coefficients; any other functional alone.
fn components(functional: Functional) -> Vec<(f64, Functional)> {
    match functional {
        Functional::B3lyp => vec![
            (0.08, Functional::Slater),
            (0.72, Functional::B88),
            (0.19, Functional::VwnRpa),
            (0.81, Functional::Lyp),
        ],
        _ => vec![(1.0, functional)],
    }
}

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

/// The rows, `(k, j)` of the ladder `ρ = 10^(k/4 − 8)`, `s = j/2`, where the
/// sum's `v2rho2` crosses zero in s, its exchange and its LYP cancelling:
/// (ρ, s) = (1e-4.75, 10) and (1e-3.5, 6.5), 2.2e-3 and 1.2e-2 of the s = 0
/// value.
const SUM_CANCELS: [(usize, usize); 2] = [(13, 20), (18, 13)];

/// The bar is [`GOLDEN_REL`] of each value itself, but for the sum's `v2rho2`
/// at [`SUM_CANCELS`]: each part is held to `GOLDEN_REL` of itself, so there
/// the sum is held to `GOLDEN_REL Σ_i |c_i v_i|`, its parts' bars together.
///
/// The s = 0 rows are compared at σ = 0: `v2sigma2` of B88 and the sum is the
/// limit there (`tests/data/README.md`), and libxc's others, at its
/// `sigma_threshold²`, are within 1e-16 of it.
#[test]
fn second_partials_match_libxc_over_the_ladder() {
    for (functional, file) in SECOND {
        let (mut worst, mut ratio, mut past) = ([0.0f64; 3], [0.0f64; 3], [0; 3]);
        for (i, (rho, sigma, value)) in second_golden(file).into_iter().enumerate() {
            let got = partials(functional.eval2(rho, sigma).1);
            let mut bar = value.map(|v| GOLDEN_REL * v.abs());
            if functional == Functional::B3lyp && SUM_CANCELS.contains(&(i / 21, i % 21)) {
                bar[0] = GOLDEN_REL
                    * components(functional)
                        .iter()
                        .map(|(c, f)| (c * f.eval2(rho, sigma).1.v2rho2).abs())
                        .sum::<f64>();
            }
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
                if value[c] != 0.0 {
                    let rel = error / value[c].abs();
                    worst[c] = worst[c].max(rel);
                    ratio[c] = ratio[c].max(error / bar[c]);
                    past[c] += usize::from(rel > GOLDEN_REL);
                }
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

/// Check (a), the second partials, at every ladder point, as
/// `tests/xc_pbe.rs`'s: `v2rho2` against the five-point central difference of
/// `vrho` in ρ, `v2rhosigma` against `vrho`'s in σ and `vsigma`'s in ρ,
/// `v2sigma2` against `vsigma`'s in σ, steps `η ρ` and `η σ` (at σ = 0 the
/// differences in ρ alone).
///
/// Every error is taken as an energy density (times `ρ²`, `ρσ` or `σ²`), and
/// the point's scale is `E`, the sum over the functional's parts of the
/// magnitudes of `e`, `ρ vrho`, `σ vsigma` and the three second partials so
/// scaled. The bar, by analysis:
///
/// - truncation `h⁴ |f⁽⁵⁾| / 30`, `f` a first partial. The steepest power of ρ
///   is LYP's gradient term's, `σ ρ^{−5/3}`, whose sixth derivative is
///   `(5/3)(8/3)…(20/3) = 2873` of it (B88's `√σ x ∝ ρ^{−4/3}` gives 1541,
///   Slater and VWN_RPA under 3, σ's powers less): `(2873/30) η⁴ E`.
/// - rounding `1.5 δ/η` (the weights' absolute sum, 18/12), `δ` that of the
///   first partials: 4 ε_mach of `E`, LYP's `exp(−c r)` adding its argument's,
///   `c r` ε_mach with `c = 0.2533`, `r = ρ^{−1/3}`, and VWN_RPA's logarithms,
///   which cancel to less than the `A = 0.0311` they are multiples of,
///   4 ε_mach `ρ A`.
const FD2_ETA: f64 = 1e-3;

#[test]
fn second_partials_are_central_differences_of_the_first() {
    for (functional, file) in SECOND {
        let (mut worst, mut worst_ratio) = (0.0f64, 0.0f64);
        for (rho, sigma, _) in second_golden(file) {
            let scaled = |f: Functional| {
                let (value, second) = f.eval2(rho, sigma);
                let first = [value.e, value.vrho * rho, value.vsigma * sigma];
                let second = [
                    second.v2rho2 * rho * rho,
                    second.v2rhosigma * rho * sigma,
                    second.v2sigma2 * sigma * sigma,
                ];
                (first, second)
            };
            let scale: f64 = components(functional)
                .iter()
                .map(|&(c, f)| {
                    let (first, second) = scaled(f);
                    c * first.iter().chain(&second).map(|v| v.abs()).sum::<f64>()
                })
                .sum();
            // [vrho, vsigma]'s logarithmic difference along (ρ, σ)'s (a, b).
            let difference = |a: f64, b: f64| {
                let at = |k: f64| {
                    let xc = functional.eval(
                        rho * (1.0 + k * a * FD2_ETA),
                        sigma * (1.0 + k * b * FD2_ETA),
                    );
                    [xc.vrho * rho, xc.vsigma * sigma]
                };
                let (m2, m1, p1, p2) = (at(-2.0), at(-1.0), at(1.0), at(2.0));
                [0, 1].map(|c| (m2[c] - 8.0 * m1[c] + 8.0 * p1[c] - p2[c]) / (12.0 * FD2_ETA))
            };
            let mut delta = 4.0 * scale;
            if functional != Functional::B88 {
                delta += 0.2533 / rho.cbrt() * scale;
            }
            if functional == Functional::B3lyp {
                delta += 4.0 * 0.19 * 0.0311 * rho;
            }
            let bar =
                2873.0 / 30.0 * FD2_ETA.powi(4) * scale + 1.5 * f64::EPSILON * delta / FD2_ETA;
            let (by_rho, by_sigma) = (difference(1.0, 0.0), difference(0.0, 1.0));
            let [rr, rs, ss] = scaled(functional).1;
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

/// `eval2`'s value is `eval`'s, the sum's second partials are its parts' at
/// `eval`'s coefficients, and a density at or below 0 gives zeros.
#[test]
fn eval2_carries_eval_and_sums() {
    for (rho, sigma) in [(1e-6, 1e-9), (0.3, 0.2), (0.3, 0.0), (42.0, 7.0)] {
        for (functional, _) in SECOND {
            assert_eq!(functional.eval2(rho, sigma).0, functional.eval(rho, sigma));
        }
        let part = |c: f64, f: Functional| c * f.eval2(rho, sigma).1;
        let sum = part(0.08, Functional::Slater)
            + part(0.72, Functional::B88)
            + part(0.19, Functional::VwnRpa)
            + part(0.81, Functional::Lyp);
        assert_eq!(Functional::B3lyp.eval2(rho, sigma).1, sum);
    }
    for (functional, _) in SECOND {
        for rho in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(functional.eval2(rho, 1.0), Default::default());
        }
    }
}

/// B88 scales: at fixed `s` its second partials go as `ρ^{−2/3}`, `ρ^{−7/3}`
/// and `ρ^{−4}`, held to [`GOLDEN_REL`] far below the ladder; and at σ = 0
/// `v2rho2` is Slater's and `v2sigma2` is `4 γ β² / ρ⁴`.
#[test]
fn b88_second_partials_scale_to_low_density() {
    for s in [0.0, 1e-9, 0.1, 0.3, 3.0, 30.0] {
        let one = partials(Functional::B88.eval2(1.0, sigma_at(1.0, s)).1);
        for rho in [1e-15f64, 1e-30, 1e-60, 1e-76] {
            let got = partials(Functional::B88.eval2(rho, sigma_at(rho, s)).1);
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
    let limit = Functional::B88.eval2(1.0, 0.0).1;
    assert_eq!(limit.v2rho2, Functional::Slater.eval2(1.0, 0.0).1.v2rho2);
    assert!(close(limit.v2sigma2, 4.0 * 6.0 * 0.0042 * 0.0042));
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

/// The two GGA parts and the sum, and their third goldens (VWN_RPA's is
/// `tests/xc_lda.rs`'s).
const THIRD: [(Functional, &str); 3] = [
    (Functional::B88, "xc3_gga_x_b88.npy"),
    (Functional::Lyp, "xc3_gga_c_lyp.npy"),
    (Functional::B3lyp, "xc3_b3lyp.npy"),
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

/// As [`SUM_CANCELS`], the rows `(k, j)` and the column where one of the sum's
/// third partials crosses zero in s: `v3rho3` at (ρ, s) = (1e-4, 8),
/// (1e-3.75, 6) and (1e-3.5, 8), `v3rho2sigma` at (1e-4, 8.5) and
/// (1e-3.75, 8.5).
const SUM_CANCELS_THIRD: [(usize, usize, usize); 5] = [
    (16, 16, 0),
    (17, 12, 0),
    (18, 16, 0),
    (16, 17, 1),
    (17, 17, 1),
];

/// The bar is [`GOLDEN_REL`] of each value itself, but for the sum's at
/// [`SUM_CANCELS_THIRD`], where it is `GOLDEN_REL Σ_i |c_i v_i|`, its parts' bars
/// together. The s = 0 rows are compared at σ = 0, where B88's and the sum's
/// `v3rhosigma2` and `v3sigma3` are the limits (`tests/data/README.md`).
#[test]
fn third_partials_match_libxc_over_the_ladder() {
    for (functional, file) in THIRD {
        let (mut worst, mut ratio, mut past) = ([0.0f64; 4], [0.0f64; 4], [0; 4]);
        for (i, (rho, sigma, value)) in third_golden(file).into_iter().enumerate() {
            let got = thirds(functional.eval3(rho, sigma).2);
            for c in 0..4 {
                let mut scale = value[c].abs();
                if functional == Functional::B3lyp
                    && SUM_CANCELS_THIRD.contains(&(i / 21, i % 21, c))
                {
                    scale = components(functional)
                        .iter()
                        .map(|(w, f)| (w * thirds(f.eval3(rho, sigma).2)[c]).abs())
                        .sum::<f64>();
                }
                let (error, bar) = ((got[c] - value[c]).abs(), GOLDEN_REL * scale);
                assert!(
                    error <= bar,
                    "{file} row {i}, rho {rho} s {}: {} {} vs {}, {error:e} over bar {bar:e}",
                    0.5 * (i % 21) as f64,
                    THIRDS[c],
                    got[c],
                    value[c],
                );
                if value[c] != 0.0 {
                    let rel = error / value[c].abs();
                    worst[c] = worst[c].max(rel);
                    ratio[c] = ratio[c].max(error / bar);
                    past[c] += usize::from(rel > GOLDEN_REL);
                }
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
/// the bar are the second partials' ([`FD2_ETA`]), one order up: the
/// truncation is by the seventh derivative of `ρ^{−5/3}`,
/// `2873 × 23/3 = 22026`, so `(22026/30) η⁴ E`, and the rounding is the same,
/// the second partials' own terms now in `E`.
#[test]
fn third_partials_are_central_differences_of_the_second() {
    for (functional, file) in THIRD {
        let (mut worst, mut worst_ratio) = (0.0f64, 0.0f64);
        for (rho, sigma, _) in third_golden(file) {
            // Every partial as an energy density: below the third, and the third.
            let scaled = |f: Functional| {
                let (value, second, third) = f.eval3(rho, sigma);
                let [rr, rs, ss] = partials(second);
                let [rrr, rrs, rss, sss] = thirds(third);
                (
                    [
                        value.e,
                        value.vrho * rho,
                        value.vsigma * sigma,
                        rr * rho * rho,
                        rs * rho * sigma,
                        ss * sigma * sigma,
                    ],
                    [
                        rrr * rho.powi(3),
                        rrs * rho * rho * sigma,
                        rss * rho * sigma * sigma,
                        sss * sigma.powi(3),
                    ],
                )
            };
            let scale: f64 = components(functional)
                .iter()
                .map(|&(c, f)| {
                    let (lower, third) = scaled(f);
                    c * lower.iter().chain(&third).map(|v| v.abs()).sum::<f64>()
                })
                .sum();
            // The second partials' logarithmic difference along (ρ, σ)'s (a, b).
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
            let mut delta = 4.0 * scale;
            if functional != Functional::B88 {
                delta += 0.2533 / rho.cbrt() * scale;
            }
            if functional == Functional::B3lyp {
                delta += 4.0 * 0.19 * 0.0311 * rho;
            }
            let bar =
                22026.0 / 30.0 * FD2_ETA.powi(4) * scale + 1.5 * f64::EPSILON * delta / FD2_ETA;
            let got = scaled(functional).1;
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

/// B88's third partials at `x <= 1`, which the ladder (x = 0, then 3.9 and up)
/// does not reach, against the power series of `e` in `z = x² = 2^{2/3} σ/ρ^{8/3}`,
///
/// `e = e_x − β 2^{1/3} (σ/ρ^{4/3}) Σ_n g_n z^n`,
/// `1/Σ_n g_n z^n = 1 + γβ z Σ_n a_n z^n`,  `asinh x/x = Σ_n a_n z^n`,
///
/// differentiated term by term. It converges at `z < 1`: the largest z here is
/// 0.64, where `0.64^100 = 4e-20` is what its 100 terms leave, times a
/// polynomial in n and `g_n`, about 1e3. The terms fall from the first, so the sum
/// keeps all but tens of ulps: [`GOLDEN_REL`]. The points are both sides of
/// `third_moment`'s switch at z = 0.1.
#[test]
fn b88_third_partials_near_sigma_zero_are_its_power_series() {
    const N: usize = 100;
    let (beta, gb) = (0.0042, 6.0 * 0.0042);
    // binom(−1/2, n)/(2n + 1).
    let mut binomial = 1.0;
    let a: Vec<f64> = (0..N)
        .map(|n| {
            let n = n as f64;
            let term = binomial / (2.0 * n + 1.0);
            binomial *= -(2.0 * n + 1.0) / (2.0 * n + 2.0);
            term
        })
        .collect();
    let mut g = vec![1.0];
    for n in 1..N {
        g.push(-gb * (0..n).map(|k| a[k] * g[n - 1 - k]).sum::<f64>());
    }
    for rho in [1e-6f64, 0.3, 42.0] {
        for x in [1e-9f64, 1e-3, 0.05, 0.31, 0.32, 0.6, 0.8] {
            let sigma = (x / 2f64.cbrt() * rho * rho.cbrt()).powi(2);
            let mut want = [Functional::Slater.eval3(rho, 0.0).2.v3rho3, 0.0, 0.0, 0.0];
            for (n, g) in g.iter().enumerate() {
                let m = n as f64 + 1.0;
                let p = -(4.0 + 8.0 * n as f64) / 3.0;
                // The term, a constant times σ^m ρ^p.
                let c =
                    -beta * 2f64.cbrt() * g * x.powi(2 * n as i32) * sigma / rho.powf(4.0 / 3.0);
                want[0] += c * p * (p - 1.0) * (p - 2.0) / rho.powi(3);
                want[1] += c * p * (p - 1.0) * m / (rho * rho * sigma);
                want[2] += c * p * m * (m - 1.0) / (rho * sigma * sigma);
                want[3] += c * m * (m - 1.0) * (m - 2.0) / sigma.powi(3);
            }
            let got = thirds(Functional::B88.eval3(rho, sigma).2);
            for c in 0..4 {
                assert!(
                    (got[c] - want[c]).abs() <= GOLDEN_REL * want[c].abs(),
                    "rho {rho} x {x}: {} {} vs {}",
                    THIRDS[c],
                    got[c],
                    want[c]
                );
            }
        }
    }
}

/// The rest of `eval3` is `eval2`, the sum's third partials are its parts' at
/// `eval`'s coefficients, a density at or below 0 gives zeros, and every third
/// partial is finite over a coarser ladder of the second ones' points, an f64's
/// overflow 0.
#[test]
fn eval3_carries_eval2_and_sums_and_is_finite() {
    for k in -300 * 2..=3 * 2 {
        let rho = 10f64.powf(f64::from(k) / 2.0);
        let of_s = (-3 * 4..=3 * 4).map(|k| sigma_at(rho, 10f64.powf(f64::from(k) / 4.0)));
        let ladder = (-64..=60).map(|k| 10f64.powi(5 * k));
        for sigma in [0.0, f64::from_bits(1)]
            .into_iter()
            .chain(of_s)
            .chain(ladder)
        {
            for (functional, _) in THIRD {
                let (xc, xc2, xc3) = functional.eval3(rho, sigma);
                assert_eq!((xc, xc2), functional.eval2(rho, sigma), "{functional:?}");
                assert!(
                    thirds(xc3).iter().all(|v| v.is_finite()),
                    "{functional:?} rho {rho:e} sigma {sigma:e}: {xc3:?}"
                );
            }
        }
    }
    for (rho, sigma) in [(1e-6, 1e-9), (0.3, 0.2), (0.3, 0.0), (42.0, 7.0)] {
        let part = |c: f64, f: Functional| c * f.eval3(rho, sigma).2;
        let sum = part(0.08, Functional::Slater)
            + part(0.72, Functional::B88)
            + part(0.19, Functional::VwnRpa)
            + part(0.81, Functional::Lyp);
        assert_eq!(Functional::B3lyp.eval3(rho, sigma).2, sum);
    }
    for (functional, _) in THIRD {
        for rho in [0.0, -1e-14, -3.0] {
            assert_eq!(functional.eval3(rho, 1.0), Default::default());
        }
    }
}
