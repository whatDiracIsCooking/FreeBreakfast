//! `fb_grid::ssf`: each derivative against a central difference of the one
//! below at seeded random `ν`, the seam at `|ν| = a`, the constants outside
//! it, and the pair rule `s(ν) + s(−ν) = 1`.

use fb_grid::ssf::{A, cell, cell_d1, cell_d2, cell_d3};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// The function and its three derivatives, in order.
const ORDERS: [fn(f64) -> f64; 4] = [cell, cell_d1, cell_d2, cell_d3];

/// `B_k`, a bound on the k-th derivative's magnitude and on its rounding's
/// scale over `|ν| < a`: the k-th derivative written as a polynomial in
/// `x = ν / a` with every coefficient made positive, at `x = 1` (module
/// doc): `s = ½ − (35x − 35x³ + 21x⁵ − 5x⁷) / 32` gives `½ + 96/32`;
/// `s' = −(35/32a)(1 − x²)³` gives `(35/32a) 8`; `s'' = (105/16a²) x
/// (1 − x²)²` gives `(105/16a²) 4`; `s''' = (105/16a³)(1 − 6x² + 5x⁴)`
/// gives `(105/16a³) 12`; and `s⁗ = (105/16a⁴)(−12x + 20x³)` gives
/// `(105/16a⁴) 32`.
fn bounds() -> [f64; 5] {
    [
        0.5 + 96.0 / 32.0,
        35.0 / (32.0 * A) * 8.0,
        105.0 / (16.0 * A * A) * 4.0,
        105.0 / (16.0 * A.powi(3)) * 12.0,
        105.0 / (16.0 * A.powi(4)) * 32.0,
    ]
}

/// The rounding of one evaluation of the k-th derivative, `16 ε B_k`:
/// Horner's bound, `γ_{2n} Σ |c_i| |x|^i` for a degree-n polynomial
/// (Higham, *Accuracy and Stability of Numerical Algorithms*, §5.1), with
/// `2n ≤ 14` rounded up to 16 to take in `x = ν / a` and the constant
/// factor.
fn evaluation(k: usize) -> f64 {
    16.0 * f64::EPSILON * bounds()[k]
}

/// Seeded random `ν` in `(lo, hi)`.
fn sample(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    (0..n).map(|_| rng.random_range(lo..hi)).collect()
}

/// Each derivative equals the nine-point central difference of the one
/// below, `Σ_{j=1..4} c_j (f(ν + jh) − f(ν − jh)) / h` with
/// `c = (4/5, −1/5, 4/105, −1/280)`, at seeded random `ν` in
/// `(−a + 4h, a − 4h)`, so the stencil stays inside the polynomial piece.
///
/// The stencil, the step and the bar, by analysis. A `2m + 1`-point central
/// first difference is exact for polynomials of degree `2m`; each order is
/// a polynomial in `ν` of degree at most 7, so the nine-point one (m = 4)
/// has no truncation and the error is rounding alone, which falls as `1/h`:
/// the step is as large as keeps the stencil inside, `h = 2⁻⁷` (exact in
/// binary), leaving all but `4h / a` ≈ 5% of the interval. For order k
/// against the stencil of order k − 1, the rounding of each sample is
/// `δ = 16 ε B_{k−1}` ([`evaluation`]) plus the rounding of the argument
/// `ν ± jh`, at most `ε a / 2`, times the slope, `B_k`; the stencil weighs
/// the samples by `Σ |c_j| · 2 = 25/12` over h; and the derivative itself
/// rounds by `16 ε B_k`. The bar is the sum,
/// `(25/12) (16 ε B_{k−1} + ε a B_k / 2) / h + 16 ε B_k`, on every point;
/// the stencil's own few flops on the differences are below it.
#[test]
fn derivatives_match_central_difference() {
    let h = 2f64.powi(-7);
    let c = [4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0];
    let nus = sample(5433, 4096, -A + 4.0 * h, A - 4.0 * h);
    let b = bounds();
    for k in 1..4 {
        let (below, f) = (ORDERS[k - 1], ORDERS[k]);
        let sample_rounding = evaluation(k - 1) + f64::EPSILON * A / 2.0 * b[k];
        let bar = 25.0 / 12.0 * sample_rounding / h + evaluation(k);
        let mut worst = 0.0f64;
        for &nu in &nus {
            let fd = (1..=4)
                .map(|j| {
                    let t = j as f64 * h;
                    c[j - 1] * (below(nu + t) - below(nu - t))
                })
                .sum::<f64>()
                / h;
            worst = worst.max((f(nu) - fd).abs());
        }
        assert!(
            worst <= bar,
            "order {k}: worst |s⁽ᵏ⁾ − fd| = {worst:e} over bar {bar:e}"
        );
    }
}

/// At the nearest `ν` inside `±a`, `s'`, `s''` and `s'''` are zero to
/// rounding and `s` is 0 at `+a`, 1 at `−a`. That `ν` is within `ε a` of
/// the seam, where the order-k value is exactly its limit, so the value
/// there is at most `ε a B_{k+1}` (the slope times the distance) plus its
/// rounding, `16 ε B_k` ([`evaluation`]); that sum is the bar.
#[test]
fn seam_is_reached_from_inside() {
    let b = bounds();
    let below_a = f64::from_bits(A.to_bits() - 1);
    for (nu, limit) in [(below_a, 0.0), (-below_a, 1.0)] {
        for (k, f) in ORDERS.iter().enumerate() {
            let target = if k == 0 { limit } else { 0.0 };
            let bar = f64::EPSILON * A * b[k + 1] + evaluation(k);
            let off = (f(nu) - target).abs();
            assert!(
                off <= bar,
                "order {k} at ν = {nu:e}: |value − {target}| = {off:e} over bar {bar:e}"
            );
        }
    }
}

/// For `|ν| >= a` the four values are exactly `0.0` or `1.0` and `0.0`,
/// bitwise (positive zeros): at `±a` itself, the next `f64` past each, far
/// out, at infinity, and at seeded random `|ν|` in `[a, 8)`.
#[test]
fn outside_is_exact() {
    let past_a = f64::from_bits(A.to_bits() + 1);
    let mut magnitudes = vec![A, past_a, 1.0, 1e300, f64::INFINITY];
    magnitudes.extend(sample(54330, 1024, A, 8.0));
    for m in magnitudes {
        for (nu, s) in [(m, 0.0f64), (-m, 1.0f64)] {
            assert_eq!(cell(nu).to_bits(), s.to_bits(), "s({nu:e})");
            for (k, f) in ORDERS.iter().enumerate().skip(1) {
                assert_eq!(f(nu).to_bits(), 0.0f64.to_bits(), "order {k} at ν = {nu:e}");
            }
        }
    }
}

/// `s(ν) + s(−ν) = 1` to 1e-16 at seeded random `ν` in `(−a, a)`; by
/// analysis it is exactly 1, which is what is asserted. `g` is odd and
/// evaluated in Horner form in `x²`, so `g(−x) = −g(x)` bitwise, and the
/// halvings are exact, so the sum is `½ (fl(1 − g) + fl(1 + g))`. At
/// `|g| >= ½` one of the two is exact (Sterbenz) and the other is off by at
/// most `2⁻⁵³`; below it, the one in `[½, 1)` is off by at most `2⁻⁵⁴` and
/// the one in `[1, 3/2)` by at most `2⁻⁵³`, and both errors are the same
/// fractional part of g below `2⁻⁵³` with opposite signs, so they add to a
/// multiple of `2⁻⁵³`, at most one. Either way the exact sum is within
/// `2⁻⁵⁴` of 1, which rounds to 1 (below 1 a tie, to the even 1).
#[test]
fn pair_rule_holds() {
    for nu in sample(54331, 4096, -A, A) {
        let sum = cell(nu) + cell(-nu);
        assert!(
            sum == 1.0,
            "ν = {nu:e}: |s(ν) + s(−ν) − 1| = {:e}",
            (sum - 1.0).abs()
        );
    }
}
