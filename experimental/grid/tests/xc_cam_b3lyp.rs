//! CAM-B3LYP's semilocal part (`fb_grid::xc::cam_b3lyp`) and its attenuated
//! Becke 88 against libxc 7.0.0's values (`tests/data/xc_rsh_*.npy`,
//! `tests/data/README.md`'s `xc` section) over the golden's whole (ρ, s)
//! ladder; `vrho` and `vsigma` against central differences of `e` at the
//! ladder's points; no step where the attenuation's series meets its closed
//! form; and every value finite at every ρ > 0.

use std::f64::consts::PI;
use std::path::PathBuf;

use fb_grid::xc::{Functional, Xc, cam_b3lyp};
use serde_json::Value;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

/// The two functionals: the sum, and Becke 88's short range alone.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    Sum,
    ShortRange,
}

const CASES: [(Case, &str); 2] = [
    (Case::Sum, "xc_rsh_cam_b3lyp.npy"),
    (Case::ShortRange, "xc_rsh_gga_x_ityh.npy"),
];

const OMEGA: f64 = 0.33;

fn short_range_b88(rho: f64, sigma: f64) -> Xc {
    cam_b3lyp::attenuate(Functional::B88.eval(rho, sigma), rho, OMEGA)
}

fn eval(case: Case, rho: f64, sigma: f64) -> Xc {
    match case {
        Case::Sum => Functional::CamB3lyp.eval(rho, sigma),
        Case::ShortRange => short_range_b88(rho, sigma),
    }
}

/// `(ρ, σ, [e, vrho, vsigma])` of every row of a golden.
fn golden(file: &str) -> Vec<(f64, f64, [f64; 3])> {
    let array = fb_io::npy::read_npy(&data(file)).expect("the golden reads");
    let n = array.shape[0];
    assert_eq!(array.shape, [45 * 21, 5], "{file}");
    let at = |c: usize, i: usize| array.data[c * n + i];
    (0..n)
        .map(|i| (at(0, i), at(1, i), [at(2, i), at(3, i), at(4, i)]))
        .collect()
}

/// The four parts of the sum and their coefficients, at one point.
fn parts(rho: f64, sigma: f64) -> [Xc; 4] {
    [
        0.35 * Functional::B88.eval(rho, sigma),
        0.46 * short_range_b88(rho, sigma),
        0.19 * Functional::Vwn5.eval(rho, sigma),
        0.81 * Functional::Lyp.eval(rho, sigma),
    ]
}

/// The bar against libxc, `tests/xc_pbe.rs`'s: a few ulps of each value's
/// terms.
///
/// **The short range's** `e` and `vrho` are held to their own values, and
/// `vsigma` to `|vsigma_B88| A` (`cam_b3lyp.rs`'s module doc): libxc takes it
/// as `vsigma_B88 (A − G/2)`, `t²/9 − t²/9` to first order, which at ρ = 1e-8
/// keeps 6e-5 of its terms, where 1e-12 of the value is a quarter of an ulp of
/// them. `H`'s own series here has no such difference
/// (`the_short_range_s_vsigma_is_accurate_in_a_dilute_gas`).
///
/// **The sum's** terms are its parts', `Σ_i |c_i v_i|` over the four
/// ([`parts`]): exchange and correlation cancel in it, and one `vsigma` of the
/// ladder (ρ = 5.6, s = 9.5) keeps 1e-3 of its terms. Every other value is within
/// the bar of itself.
const GOLDEN_REL: f64 = 1e-12;

#[test]
fn the_sum_and_its_short_range_match_libxc_over_the_ladder() {
    let values = |xc: Xc| [xc.e, xc.vrho, xc.vsigma];
    for (case, file) in CASES {
        let mut worst = [0.0f64; 3];
        let mut of_itself = [0.0f64; 3];
        let mut past = 0;
        for (rho, sigma, expected) in golden(file) {
            let got = values(eval(case, rho, sigma));
            let parts = parts(rho, sigma).map(values);
            for k in 0..3 {
                let (a, b) = (got[k], expected[k]);
                let terms = match case {
                    Case::ShortRange if k == 2 => {
                        let full = Functional::B88.eval(rho, sigma);
                        (full.vsigma * (got[0] / full.e)).abs()
                    }
                    Case::ShortRange => b.abs(),
                    Case::Sum => parts.iter().map(|p| p[k].abs()).sum(),
                };
                let r = (a - b).abs() / terms;
                assert!(
                    r <= GOLDEN_REL,
                    "{file} rho {rho} sigma {sigma}: {} {a} vs {b} ({r:.1e})",
                    ["e", "vrho", "vsigma"][k]
                );
                worst[k] = worst[k].max(r);
                let own = (a - b).abs() / b.abs();
                of_itself[k] = of_itself[k].max(own);
                past += usize::from(own > GOLDEN_REL);
            }
        }
        println!(
            "{file}: worst of the terms {:?}, of the value itself {:?}, \
             {past} values past the bar of themselves",
            worst.map(|r| format!("{r:.1e}")),
            of_itself.map(|r| format!("{r:.1e}")),
        );
    }
}

/// Where libxc's `vsigma` loses digits this one does not: at ρ = 1e-8 and
/// σ = 0, `t = k_F/ω = 0.02`, it is
/// `−β 2^{1/3} ρ^{−4/3} (t⁴/60) (1 − (2/7) t² + t⁴/18 − (2/231) t⁶)`, the next
/// term 3e-17 of it.
#[test]
fn the_short_range_s_vsigma_is_accurate_in_a_dilute_gas() {
    let rho = 1e-8;
    let t2 = ((3.0 * PI * PI * rho).cbrt() / OMEGA).powi(2);
    let series = 1.0 - t2 * (2.0 / 7.0 - t2 * (1.0 / 18.0 - t2 * 2.0 / 231.0));
    let full = -0.0042 * 2f64.cbrt() / (rho * rho.cbrt());
    let expected = full * t2 * t2 / 60.0 * series;
    let got = short_range_b88(rho, 0.0).vsigma;
    let r = ((got - expected) / expected).abs();
    println!("vsigma at rho {rho}: {r:.1e} off its series");
    assert!(r <= 1e-14, "{got} vs {expected}");
}

/// The fractions are the golden header's, in the other convention: libxc's
/// `alpha` is of the whole of exact exchange and its `beta` of the short range,
/// so the short range has `alpha + beta` and the long `−beta` more.
#[test]
fn the_exact_exchange_is_the_headers() {
    let text = std::fs::read_to_string(data("xc.json")).expect("the header reads");
    let header: Value = serde_json::from_str(&text).expect("the header is JSON");
    let case = &header["rsh"]["functionals"][0];
    assert_eq!(case["code"], "HYB_GGA_XC_CAM_B3LYP");
    let [omega, alpha, beta] =
        ["omega", "alpha", "beta"].map(|k| case[k].as_f64().expect("a number"));
    let (own_omega, long) = Functional::CamB3lyp.long_range().expect("range-separated");
    assert_eq!((own_omega, long), (omega, -beta));
    let short = Functional::CamB3lyp.exact_exchange();
    assert!((short - (alpha + beta)).abs() <= f64::EPSILON);
    assert_eq!(Functional::B3lyp.long_range(), None);
}

/// The magnitude of the terms `e` is summed from: an exchange's `|e|`, and
/// LYP's two parts apart (`tests/xc_b3lyp.rs`'s `scale`), since its `e`
/// crosses zero.
fn scale(case: Case, rho: f64, sigma: f64) -> f64 {
    let e = |f: Functional, sigma: f64| f.eval(rho, sigma).e;
    let short = eval(Case::ShortRange, rho, sigma).e.abs();
    match case {
        Case::ShortRange => short,
        Case::Sum => {
            let local = e(Functional::Lyp, 0.0);
            0.35 * e(Functional::B88, sigma).abs()
                + 0.46 * short
                + 0.19 * e(Functional::Vwn5, 0.0).abs()
                + 0.81 * (local.abs() + (e(Functional::Lyp, sigma) - local).abs())
        }
    }
}

/// Check (a): `vrho` against `(e(ρ + h) − e(ρ − h)) / 2h`, `h = η ρ`, and
/// `vsigma` against the same in σ, with the terms' magnitude `E` ([`scale`])
/// the measure, `E/ρ` and `E/σ`.
///
/// The bars are `tests/xc_b3lyp.rs`'s. Truncation is `η² T`,
/// `T = |x³ ∂³e/∂x³| / (6E)`: the short range's, by the closed form's third
/// derivative over the ladder, is at most 0.19 in ρ (at ρ = 0.03, s = 9.5) and
/// 0.05 in σ, B88's 0.07 and 0.05, VWN5's 0.04 and 0 and LYP's 2.7 and 0. The
/// sum's is at most the largest of its parts'. Rounding is tens of ulps of `E`
/// over `h`, `1e-11` of the measure. At `η = 1e-4` truncation is 2.7e-8 and
/// 5e-10; the bars are four times each, the short range's in ρ four times
/// 1.9e-9.
const FD_ETA: f64 = 1e-4;
const FD_REL_RHO: f64 = 1.1e-7;
const FD_REL_RHO_SHORT: f64 = 8e-9;
const FD_REL_SIGMA: f64 = 2e-9;

#[test]
fn partials_are_central_differences_of_e_at_the_ladder() {
    for (case, file) in CASES {
        let bar_rho = match case {
            Case::Sum => FD_REL_RHO,
            Case::ShortRange => FD_REL_RHO_SHORT,
        };
        let (mut worst_rho, mut worst_sigma) = (0.0f64, 0.0f64);
        for (rho, sigma, _) in golden(file) {
            let got = eval(case, rho, sigma);
            let scale = scale(case, rho, sigma);
            let h = FD_ETA * rho;
            let fd = (eval(case, rho + h, sigma).e - eval(case, rho - h, sigma).e) / (2.0 * h);
            let r_rho = (fd - got.vrho).abs() / (scale / rho);
            // At σ = 0 there is no step to take.
            let r_sigma = if sigma == 0.0 {
                0.0
            } else {
                let h = FD_ETA * sigma;
                let fd = (eval(case, rho, sigma + h).e - eval(case, rho, sigma - h).e) / (2.0 * h);
                (fd - got.vsigma).abs() / (scale / sigma)
            };
            assert!(
                r_rho <= bar_rho && r_sigma <= FD_REL_SIGMA,
                "{case:?} rho {rho} sigma {sigma}: {got:?} ({r_rho:.1e}, {r_sigma:.1e})"
            );
            worst_rho = worst_rho.max(r_rho);
            worst_sigma = worst_sigma.max(r_sigma);
        }
        println!(
            "{case:?}: worst central difference vrho {worst_rho:.1e}, vsigma {worst_sigma:.1e}"
        );
    }
}

/// The series and the closed form meet at `t = 2`. At σ = 0 `t = k_F/ω`, so
/// ρ there is `(2ω)³/(3π²)`; either side of it, a relative 1e-14 apart, every
/// value is the same but for its own change over that step (at most a few
/// times 1e-14, each being about a power of ρ under 3) and rounding.
#[test]
fn the_series_meets_the_closed_form_without_a_step() {
    let join = (2.0 * OMEGA).powi(3) / (3.0 * PI * PI);
    let [below, above] = [1.0 - 1e-14, 1.0 + 1e-14].map(|f| short_range_b88(join * f, 0.0));
    for (a, b) in [
        (below.e, above.e),
        (below.vrho, above.vrho),
        (below.vsigma, above.vsigma),
    ] {
        let r = (a - b).abs() / b.abs();
        println!("across t = 2: {r:.1e}");
        assert!(r <= 1e-13, "{below:?} vs {above:?}");
    }
}

#[test]
fn a_density_at_or_below_zero_gives_zeros() {
    for (case, _) in CASES {
        for rho in [0.0, -0.0, -1e-14, -3.0] {
            assert_eq!(eval(case, rho, 1.0), Xc::default(), "{case:?}");
        }
    }
}

/// Every value is finite over `tests/xc_b3lyp.rs`'s ladder of ρ and σ, but
/// the sum's `vrho` where B88's own passes the largest f64, which is held not
/// to be a NaN.
#[test]
fn every_value_is_finite_at_every_positive_density() {
    let mut sigmas = vec![0.0, f64::from_bits(1)];
    sigmas.extend((-64..=60).map(|k| 10f64.powi(5 * k)));
    for k in -300 * 4..=3 * 4 {
        let rho = 10f64.powf(f64::from(k) / 4.0);
        let g = 2.0 * (3.0 * PI * PI).cbrt() * rho * rho.cbrt();
        let physical = (-12..=12).map(|j| (g * 10f64.powf(f64::from(j) / 4.0)).powi(2));
        for sigma in sigmas.iter().copied().chain(physical) {
            for (case, _) in CASES {
                let got = eval(case, rho, sigma);
                let vrho_overflows = case == Case::Sum && sigma.sqrt() / rho > 1e300;
                assert!(
                    got.e.is_finite()
                        && got.vsigma.is_finite()
                        && (got.vrho.is_finite() || vrho_overflows && !got.vrho.is_nan()),
                    "{case:?} rho {rho:e} sigma {sigma:e}: {got:?}"
                );
            }
        }
    }
}
