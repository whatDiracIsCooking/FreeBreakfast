//! wB97X's semilocal part (`fb_grid::xc::wb97x`) against libxc 7.0.0's values
//! (`tests/data/xc_rsh_wb97x.npy`, `tests/data/README.md`'s `xc` section) over
//! the golden's whole (ρ, s) ladder; `vrho` and `vsigma` against central
//! differences of `e` at the ladder's points; the σ = 0 limit; and every value
//! finite at every ρ > 0.

use std::f64::consts::PI;
use std::path::PathBuf;

use fb_grid::xc::{Functional, Xc, cam_b3lyp, lda};
use serde_json::Value;

fn data(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file)
}

const FILE: &str = "xc_rsh_wb97x.npy";

/// `(ρ, σ, [e, vrho, vsigma])` of every row of the golden.
fn golden() -> Vec<(f64, f64, [f64; 3])> {
    let array = fb_io::npy::read_npy(&data(FILE)).expect("the golden reads");
    let n = array.shape[0];
    assert_eq!(array.shape, [45 * 21, 5]);
    let at = |c: usize, i: usize| array.data[c * n + i];
    (0..n)
        .map(|i| (at(0, i), at(1, i), [at(2, i), at(3, i), at(4, i)]))
        .collect()
}

/// The golden header's case.
fn header() -> Value {
    let text = std::fs::read_to_string(data("xc.json")).expect("the header reads");
    let header: Value = serde_json::from_str(&text).expect("the header is JSON");
    let case = header["rsh"]["functionals"][1].clone();
    assert_eq!(case["code"], "HYB_GGA_XC_WB97X");
    case
}

/// The magnitude `E` of the terms `e` is summed from, `Σ |E_k c_i uⁱ|` over
/// the three energy densities and their series, by the header's constants.
struct Scale {
    /// `γ` and the five `|c_i|` of the exchange, same- and opposite-spin series.
    series: [(f64, [f64; 5]); 3],
}

impl Scale {
    fn new() -> Self {
        let case = header();
        let c = |name: &str| -> [f64; 5] {
            std::array::from_fn(|i| {
                case["parameters"][format!("{name}{i}")]
                    .as_f64()
                    .expect("a number")
                    .abs()
            })
        };
        Scale {
            series: [(0.004, c("cx")), (0.2, c("css")), (0.006, c("cos"))],
        }
    }

    fn at(&self, rho: f64, sigma: f64) -> f64 {
        let short = cam_b3lyp::attenuate(lda::slater(rho), rho, 0.3).e;
        let same = 2.0 * Functional::Pw92.eval_spin([0.5 * rho, 0.0], [0.0; 3]).e;
        let opposite = lda::pw92(rho).e - same;
        let x2 = 4f64.cbrt() * sigma / rho.powf(8.0 / 3.0);
        self.series
            .iter()
            .zip([short, same, opposite])
            .map(|((gamma, c), local)| {
                let u = gamma * x2 / (1.0 + gamma * x2);
                let sum: f64 = c.iter().rev().fold(0.0, |sum, c| sum * u + c);
                sum * local.abs()
            })
            .sum()
    }
}

/// The bar against libxc, `tests/xc_pbe.rs`'s 1e-12, of an energy density `E`,
/// `|Δe|/E`, `|Δvrho|/(E/ρ)` and `|Δvsigma|/(E/σ₁)`, `σ₁ = σ` at `s = 1`.
///
/// `E` is the magnitude of the terms ([`Scale`]) and not the row's `|e|`: the
/// series alternate, with coefficients to 32, and the three parts have both
/// signs, so `e` crosses zero as σ grows. The ladder's row nearest a zero
/// (ρ = 10^−3.5, s = 2) keeps 1.5e-4 of its terms, where a single ulp of them
/// is 1.5e-12 of the value: no evaluation order holds 1e-12 of `|e|` there.
const GOLDEN_REL: f64 = 1e-12;

#[test]
fn it_matches_libxc_over_the_ladder() {
    let scales = Scale::new();
    let mut worst = [0.0f64; 3];
    let mut of_itself = [0.0f64; 3];
    for (rho, sigma, expected) in golden() {
        let got = Functional::Wb97x.eval(rho, sigma);
        let scale = scales.at(rho, sigma);
        let g = 2.0 * (3.0 * PI * PI).cbrt() * rho * rho.cbrt();
        let units = [scale, scale / rho, scale / (g * g)];
        let values = [got.e, got.vrho, got.vsigma];
        for k in 0..3 {
            let error = (values[k] - expected[k]).abs();
            worst[k] = worst[k].max(error / units[k]);
            of_itself[k] = of_itself[k].max(error / expected[k].abs());
            assert!(
                error <= GOLDEN_REL * units[k],
                "rho {rho} sigma {sigma}: {} {} vs {} ({:.1e})",
                ["e", "vrho", "vsigma"][k],
                values[k],
                expected[k],
                error / units[k]
            );
        }
    }
    println!(
        "worst of the terms {:?}, of the value itself {:?}",
        worst.map(|r| format!("{r:.1e}")),
        of_itself.map(|r| format!("{r:.1e}")),
    );
}

/// The fractions are the header's, in the other convention: libxc's `alpha`
/// is of the whole of exact exchange and its `beta` of the short range.
#[test]
fn the_exact_exchange_is_the_headers() {
    let case = header();
    let [omega, alpha, beta] =
        ["omega", "alpha", "beta"].map(|k| case[k].as_f64().expect("a number"));
    let (own_omega, long) = Functional::Wb97x.long_range().expect("range-separated");
    assert_eq!((own_omega, long), (omega, -beta));
    let short = Functional::Wb97x.exact_exchange();
    assert!((short - (alpha + beta)).abs() <= f64::EPSILON);
}

/// Check (a): `vrho` against `(e(ρ + h) − e(ρ − h)) / 2h`, `h = η ρ`, and
/// `vsigma` against the same in σ, with the terms' magnitude `E` ([`Scale`])
/// the measure, `E/ρ` and `E/σ`.
///
/// The bars. Truncation is `η² T`, `T = |x³ ∂³e/∂x³| / (6E)`: over the
/// ladder's points the closed form's third derivative puts it at 1.35 in ρ
/// (ρ = 1e3, s = 1.5) and 0.081 in σ, so 1.4e-8 and 8.1e-10 at `η = 1e-4`.
/// Rounding is a few ulps of `E` over `h`, a few 2e-12. The bars are four
/// times the truncation.
const FD_ETA: f64 = 1e-4;
const FD_REL_RHO: f64 = 5.4e-8;
const FD_REL_SIGMA: f64 = 3.3e-9;

#[test]
fn partials_are_central_differences_of_e_at_the_ladder() {
    let eval = |rho, sigma| Functional::Wb97x.eval(rho, sigma);
    let scales = Scale::new();
    let (mut worst_rho, mut worst_sigma) = (0.0f64, 0.0f64);
    for (rho, sigma, _) in golden() {
        let got = eval(rho, sigma);
        let scale = scales.at(rho, sigma);
        let h = FD_ETA * rho;
        let fd = (eval(rho + h, sigma).e - eval(rho - h, sigma).e) / (2.0 * h);
        let r_rho = (fd - got.vrho).abs() / (scale / rho);
        // At σ = 0 there is no step to take.
        let r_sigma = if sigma == 0.0 {
            0.0
        } else {
            let h = FD_ETA * sigma;
            let fd = (eval(rho, sigma + h).e - eval(rho, sigma - h).e) / (2.0 * h);
            (fd - got.vsigma).abs() / (scale / sigma)
        };
        assert!(
            r_rho <= FD_REL_RHO && r_sigma <= FD_REL_SIGMA,
            "rho {rho} sigma {sigma}: {got:?} ({r_rho:.1e}, {r_sigma:.1e})"
        );
        worst_rho = worst_rho.max(r_rho);
        worst_sigma = worst_sigma.max(r_sigma);
    }
    println!("worst central difference vrho {worst_rho:.1e}, vsigma {worst_sigma:.1e}");
}

/// `vsigma` has two spellings, one at σ = 0 and one past it, and they meet:
/// at the ladder's densities its value at `x² = 1e-16` is the limit's but for
/// a relative few 1e-16 of change and rounding.
#[test]
fn vsigma_at_zero_is_its_limit() {
    for k in -8..=3 {
        let rho = 10f64.powi(k);
        let sigma = 1e-16 * rho.powf(8.0 / 3.0);
        let [at, near] = [0.0, sigma].map(|s| Functional::Wb97x.eval(rho, s).vsigma);
        assert!(
            (at - near).abs() <= 1e-13 * at.abs(),
            "rho {rho}: {at} vs {near}"
        );
    }
}

#[test]
fn a_density_at_or_below_zero_gives_zeros() {
    for rho in [0.0, -0.0, -1e-14, -3.0] {
        assert_eq!(Functional::Wb97x.eval(rho, 1.0), Xc::default());
    }
}

/// Every value is finite over `tests/xc_b3lyp.rs`'s ladder of ρ and σ: the
/// gradient's factor is bounded, so none has an exception.
#[test]
fn every_value_is_finite_at_every_positive_density() {
    let mut sigmas = vec![0.0, f64::from_bits(1)];
    sigmas.extend((-64..=60).map(|k| 10f64.powi(5 * k)));
    for k in -300 * 4..=3 * 4 {
        let rho = 10f64.powf(f64::from(k) / 4.0);
        let g = 2.0 * (3.0 * PI * PI).cbrt() * rho * rho.cbrt();
        let physical = (-12..=12).map(|j| (g * 10f64.powf(f64::from(j) / 4.0)).powi(2));
        for sigma in sigmas.iter().copied().chain(physical) {
            let got = Functional::Wb97x.eval(rho, sigma);
            assert!(
                [got.e, got.vrho, got.vsigma].iter().all(|v| v.is_finite()),
                "rho {rho:e} sigma {sigma:e}: {got:?}"
            );
        }
    }
}
