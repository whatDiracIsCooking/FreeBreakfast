//! D(w) by its closed forms: a p shell's is the 3 × 3 rotation, the
//! generators close under the rotations' own commutators, and a half turn
//! about z is each harmonic's sign. Against the overlap of a turned
//! molecule it is `integrals/host/tests/host/overlap_rotated.rs`'.

use std::f64::consts::PI;

use super::*;

/// The largest |a − b|.
fn apart(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// Rodrigues' rotation matrix, column-major.
fn matrix(w: [f64; 3]) -> Vec<f64> {
    let angle = w.iter().map(|x| x * x).sum::<f64>().sqrt();
    let u = w.map(|x| x / angle);
    let (sin, cos) = angle.sin_cos();
    let cross = [0.0, u[2], -u[1], -u[2], 0.0, u[0], u[1], -u[0], 0.0];
    (0..9)
        .map(|at| {
            let (i, j) = (at % 3, at / 3);
            let one = f64::from(u8::from(i == j));
            cos * one + (1.0 - cos) * u[i] * u[j] + sin * cross[at]
        })
        .collect()
}

/// A p shell's D is the rotation itself, its functions x, y and z.
#[test]
fn a_p_shells_rotation_is_the_rotation_matrix() {
    for w in [[0.3, -1.1, 0.7], [1e-7, 0.0, -2e-7], [-1.8, 2.1, 1.4]] {
        let off = apart(&rotation(1, w), &matrix(w));
        assert!(off <= 1e-14, "{w:?}: {off:e}");
    }
}

/// `[G_x, G_y] = G_z` and its two cyclic ones, through l = 8, to 1e-13 of
/// l (l + 1): the order and the signs of the harmonics are one momentum's.
/// `−Σ_k G_k²` is l (l + 1).
#[test]
fn the_generators_commute_as_rotations_do() {
    for l in 0..=8 {
        let g = generators(l);
        let n = g[0].len().isqrt();
        let casimir = f64::from(l * (l + 1));
        let bar = 1e-13 * casimir.max(1.0);
        for k in 0..3 {
            let (a, b) = (&g[(k + 1) % 3], &g[(k + 2) % 3]);
            let (ab, ba) = (matmul(a, b, n, n, n), matmul(b, a, n, n, n));
            let bracket: Vec<f64> = ab.iter().zip(&ba).map(|(x, y)| x - y).collect();
            let off = apart(&bracket, &g[k]);
            assert!(off <= bar, "l = {l}, {k}: {off:e}");
        }
        let squares = g.each_ref().map(|g| matmul(g, g, n, n, n));
        for at in 0..n * n {
            let sum: f64 = squares.iter().map(|s| s[at]).sum();
            let want = if at % n == at / n { -casimir } else { 0.0 };
            assert!((sum - want).abs() <= bar, "l = {l}: {sum} against {want}");
        }
    }
}

/// A half turn about z multiplies the harmonic m by (−1)^m, and D(−w) D(w)
/// is the identity, through l = 8.
#[test]
fn a_half_turn_is_each_harmonics_sign_and_the_reverse_undoes_it() {
    for l in 2..=8 {
        let n = function_count(l);
        let half = rotation(l, [0.0, 0.0, PI]);
        let signs: Vec<f64> = (0..n * n)
            .map(
                |at| match (at % n == at / n, (at / n).abs_diff(n / 2) % 2) {
                    (false, _) => 0.0,
                    (true, 0) => 1.0,
                    (true, _) => -1.0,
                },
            )
            .collect();
        let off = apart(&half, &signs);
        assert!(off <= 1e-12, "l = {l}: {off:e}");

        let w = [0.9, -1.7, 2.2];
        let back = matmul(&rotation(l, w.map(|x| -x)), &rotation(l, w), n, n, n);
        let one: Vec<f64> = (0..n * n)
            .map(|at| f64::from(u8::from(at % n == at / n)))
            .collect();
        let off = apart(&back, &one);
        assert!(off <= 1e-12, "l = {l}: {off:e}");
    }
}

/// `2l + 1`.
fn function_count(l: i32) -> usize {
    crate::function_count_sphe(l) as usize
}
