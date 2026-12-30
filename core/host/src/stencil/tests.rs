#![expect(clippy::cast_sign_loss, reason = "test sizes are literals")]

use super::*;

use crate::testing::Seeded;

/// `Σ_k w_k kʲ`, exact in integers.
fn moment(s: &Stencil, j: u32) -> i128 {
    s.points()
        .iter()
        .map(|&(k, w)| i128::from(w) * i128::from(k).pow(j))
        .sum()
}

/// `d!`.
fn factorial(d: i32) -> i128 {
    (1..=i128::from(d)).product()
}

/// That `s`'s moments are its derivative's through `degree` and not at
/// `degree + 1`, exactly; that its offsets ascend, its weights are
/// non-zero and it is central (`w_−k = (−1)ᵈ w_k`); and that its
/// accumulate differentiates a seeded polynomial of `degree` to rounding.
fn holds(s: &Stencil, degree: u32, seed: u64) {
    let d = s.derivative();
    for j in 0..=degree {
        let want = if j == d.unsigned_abs() {
            factorial(d) * i128::from(s.denominator())
        } else {
            0
        };
        assert_eq!(moment(s, j), want, "moment {j}");
    }
    assert_ne!(moment(s, degree + 1), 0, "exact past degree {degree}");
    let points = s.points();
    assert!(points.windows(2).all(|p| p[0].0 < p[1].0), "ascending");
    assert!(points.iter().all(|&(_, w)| w != 0), "a zero weight");
    let sign = if d % 2 == 0 { 1 } else { -1 };
    for &(k, w) in points {
        let mirror = points.iter().find(|p| p.0 == -k).expect("central");
        assert_eq!(mirror.1, sign * w, "offset {k}");
    }

    // p(x) = Σ_j c_j xʲ at seeded c_j, its d-th derivative at 0 d! c_d.
    let c = Seeded::splitmix64(seed).uniform(degree as usize + 1);
    let p = |x: f64| c.iter().rev().fold(0.0, |acc, cj| acc * x + cj);
    let h = 0.125;
    let got = s.accumulate(h, |k| [p(f64::from(k) * h)])[0];
    let want = factorial(d) as f64 * c[d as usize];
    let scale: f64 = s
        .points()
        .iter()
        .map(|&(_, w)| f64::from(w.abs()))
        .sum::<f64>()
        / (f64::from(s.denominator()) * h.powi(d));
    // |c_j| ≤ 1 and |x| ≤ 5 h, so |p| ≤ 1 / (1 − 5 h) < 3 and Horner's
    // evaluation is off by under 2 (degree + 1) ε of that; the sum adds
    // a rounding a term, and its weights' absolute sum over W hᵈ scales
    // them all.
    let terms = f64::from(degree + 1) + points.len() as f64;
    let bar = 8.0 * f64::EPSILON * terms * scale;
    assert!(
        (got - want).abs() <= bar,
        "{got:e} against {want:e}, past {bar:.1e}"
    );
}

#[test]
fn first_5_is_exact_through_degree_4() {
    holds(&FIRST_5, 4, 0x5105);
}

#[test]
fn first_7_is_exact_through_degree_6() {
    holds(&FIRST_7, 6, 0x5107);
}

#[test]
fn first_9_is_exact_through_degree_8() {
    holds(&FIRST_9, 8, 0x5109);
}

#[test]
fn first_11_is_exact_through_degree_10() {
    holds(&FIRST_11, 10, 0x5111);
}

#[test]
fn second_5_is_exact_through_degree_5() {
    holds(&SECOND_5, 5, 0x5205);
}

#[test]
fn second_7_is_exact_through_degree_7() {
    holds(&SECOND_7, 7, 0x5207);
}

#[test]
fn third_9_is_exact_through_degree_8() {
    holds(&THIRD_9, 8, 0x5309);
}

/// The accumulate is `mrpt/gpu/src/nevpt2/lagrangian.rs`' order: the
/// numerators times the values in ascending offset, then over `W h`.
#[test]
fn the_accumulate_sums_in_ascending_offset_then_divides() {
    let f = Seeded::splitmix64(0x5001).uniform(4 * 3);
    let h = 1e-3;
    let at = |k: i32| {
        let i = [-2, -1, 1, 2].iter().position(|&o| o == k).unwrap();
        f[3 * i..3 * i + 3].to_vec()
    };
    let got = FIRST_5.accumulate(h, at);
    let want: Vec<f64> = (0..3)
        .map(|e| {
            let mut s = 0.0;
            for (i, w) in [1.0, -8.0, 8.0, -1.0].iter().enumerate() {
                s += w * f[3 * i + e];
            }
            s / (12.0 * h)
        })
        .collect();
    assert_eq!(crate::testing::bits(&got), crate::testing::bits(&want));
}
