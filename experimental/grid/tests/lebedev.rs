//! `fb_grid::lebedev` against its definition: each rule integrates the
//! spherical harmonics through its degree exactly, and the rules are
//! PySCF's `LEBEDEV_ORDER`.

use fb_core::error_handling::ErrorKind;
use fb_grid::lebedev::{ORDERS, rule};

/// PySCF 2.14.0's `pyscf.dft.LebedevGrid.LEBEDEV_ORDER`, degree to point
/// count, copied from its source without its `0: 1` entry (one point at
/// the origin, which `lebedev` does not carry).
const LEBEDEV_ORDER: [(u32, usize); 32] = [
    (3, 6),
    (5, 14),
    (7, 26),
    (9, 38),
    (11, 50),
    (13, 74),
    (15, 86),
    (17, 110),
    (19, 146),
    (21, 170),
    (23, 194),
    (25, 230),
    (27, 266),
    (29, 302),
    (31, 350),
    (35, 434),
    (41, 590),
    (47, 770),
    (53, 974),
    (59, 1202),
    (65, 1454),
    (71, 1730),
    (77, 2030),
    (83, 2354),
    (89, 2702),
    (95, 3074),
    (101, 3470),
    (107, 3890),
    (113, 4334),
    (119, 4802),
    (125, 5294),
    (131, 5810),
];

#[test]
fn the_orders_are_pyscfs() {
    assert_eq!(ORDERS, LEBEDEV_ORDER);
    for (_, n) in ORDERS {
        let r = rule(n).unwrap();
        assert_eq!(r.directions.len(), n);
        assert_eq!(r.weights.len(), n);
    }
}

#[test]
fn a_count_the_table_does_not_hold_is_an_error() {
    for n in [0, 1, 7, 51, 5809, 5811, 6000] {
        let e = rule(n).unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidConfig, "{n} points");
    }
}

/// Every point is a unit vector, to the rounding of a square root and a
/// three-term sum.
#[test]
fn the_points_are_on_the_sphere() {
    for (_, n) in ORDERS {
        for p in rule(n).unwrap().directions {
            let norm2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            assert!((norm2 - 1.0).abs() <= 1e-15, "{n} points: |r|² = {norm2}");
        }
    }
}

/// Every Schmidt semi-normalised real harmonic `S_lm` with
/// `l <= lmax` at the unit vector `p`, `S_lm = √(4π/(2l+1)) Y_lm` for the
/// orthonormal real `Y_lm`, so `|S_lm| <= 1` on the sphere; `out[l²+l+m]`,
/// `m` from `-l` to `l`, `S_{l,-m}` the `sin mφ` one.
///
/// The recurrence is in `z` alone over `Q_lm = P̄_lm / sin^m θ`, `P̄_lm`
/// the associated Legendre function normalised so that `P̄_lm e^{imφ}` is
/// orthonormal, and `sin^m θ e^{imφ} = (x + iy)^m`:
/// `Q_mm = √((2m+1)/2m) Q_{m-1,m-1}`, `Q_{m+1,m} = √(2m+3) z Q_mm`,
/// `Q_lm = a_lm (z Q_{l-1,m} − b_lm Q_{l-2,m})` with
/// `a_lm = √((4l²−1)/(l²−m²))` and `b_lm = √(((l−1)²−m²)/(4(l−1)²−1))`,
/// from `Q_00 = 1/√(4π)`.
fn schmidt_harmonics(p: [f64; 3], lmax: usize, out: &mut [f64]) {
    let [x, y, z] = p;
    let four_pi = 4.0 * std::f64::consts::PI;
    // (x + iy)^m, m = 0 ..= lmax.
    let mut re = 1.0;
    let mut im = 0.0;
    let mut qmm = 1.0 / four_pi.sqrt();
    for m in 0..=lmax {
        if m > 0 {
            qmm *= ((2 * m + 1) as f64 / (2 * m) as f64).sqrt();
            (re, im) = (re * x - im * y, re * y + im * x);
        }
        let mut q_prev = 0.0;
        let mut q = qmm;
        for l in m..=lmax {
            if l == m + 1 {
                (q_prev, q) = (q, (2.0 * m as f64 + 3.0).sqrt() * z * q);
            } else if l > m + 1 {
                let (lf, mf) = (l as f64, m as f64);
                let a = ((4.0 * lf * lf - 1.0) / (lf * lf - mf * mf)).sqrt();
                let b = (((lf - 1.0) * (lf - 1.0) - mf * mf)
                    / (4.0 * (lf - 1.0) * (lf - 1.0) - 1.0))
                    .sqrt();
                (q_prev, q) = (q, a * (z * q - b * q_prev));
            }
            let scale = (four_pi / (2 * l + 1) as f64).sqrt();
            let centre = l * l + l;
            if m == 0 {
                out[centre] = scale * q;
            } else {
                let s = scale * std::f64::consts::SQRT_2 * q;
                out[centre + m] = s * re;
                out[centre - m] = s * im;
            }
        }
    }
}

/// Each rule's `Σ wᵢ S_lm(rᵢ)` is the mean of `S_lm` over the sphere:
/// 1 for `S_00` and 0 for every other `l <= degree`.
///
/// The bar is rounding alone: a sum of at most 5810 terms `wᵢ S_lm(rᵢ)`,
/// each of magnitude at most `|wᵢ| <= 1` and good to about 1e-16, is good
/// to about 5810 × 1e-16 < 1e-12 at worst and to about √5810 × 1e-16 ≈
/// 1e-14 typically, so 1e-13 absolute passes a rule that is exact and fails
/// one whose orbit is mistranscribed in any digit that matters.
#[test]
fn every_rule_integrates_the_harmonics_through_its_degree() {
    const BAR: f64 = 1e-13;
    for (degree, n) in ORDERS {
        let lmax = degree as usize;
        let r = rule(n).unwrap();
        let mut sums = vec![0.0; (lmax + 1) * (lmax + 1)];
        let mut s = vec![0.0; sums.len()];
        for (&p, &w) in r.directions.iter().zip(&r.weights) {
            schmidt_harmonics(p, lmax, &mut s);
            for (sum, &value) in sums.iter_mut().zip(&s) {
                *sum += w * value;
            }
        }
        for l in 0..=lmax {
            for m in -(l as i64)..=l as i64 {
                let exact = if l == 0 { 1.0 } else { 0.0 };
                let got = sums[((l * l + l) as i64 + m) as usize];
                assert!(
                    (got - exact).abs() <= BAR,
                    "{n} points (degree {degree}): mean of S_{l},{m} is {got:e}, not {exact}"
                );
            }
        }
    }
}
