//! `fb_grid::becke_d1` against a central difference of `fb_grid::becke`'s
//! weights at seeded random riding points, and its translation invariance.

use fb_grid::becke::{Becke, Scheme};
use fb_grid::becke_d1::{Riding, weight_d1};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const NATM: usize = 4;

/// A seeded random H/C/O molecule, no two nuclei nearer than 1.5 bohr, and
/// points riding on each atom at offsets of 0.1 to 4 bohr, none nearer than
/// 0.1 bohr to another nucleus (where `d_X`'s gradient turns).
fn system(seed: u64, per_atom: usize) -> (Vec<u32>, Vec<[f64; 3]>, Vec<Riding>) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let z: Vec<u32> = (0..NATM)
        .map(|_| [1, 6, 8][rng.random_range(0..3)])
        .collect();
    let dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
    };
    let nuclei: Vec<[f64; 3]> = loop {
        let nuclei: Vec<[f64; 3]> = (0..NATM)
            .map(|_| [0; 3].map(|_| rng.random_range(-2.5..2.5)))
            .collect();
        if (0..NATM).all(|a| (0..a).all(|b| dist(nuclei[a], nuclei[b]) >= 1.5)) {
            break nuclei;
        }
    };
    let mut points = Vec::new();
    for parent in 0..NATM {
        while points.len() < (parent + 1) * per_atom {
            let offset = [0; 3].map(|_| rng.random_range(-4.0..4.0));
            let r = [0, 1, 2].map(|k| nuclei[parent][k] + offset[k]);
            let len = dist(offset, [0.0; 3]);
            if (0.1..=4.0).contains(&len) && nuclei.iter().all(|&n| dist(r, n) >= 0.1) {
                points.push(Riding { parent, offset });
            }
        }
    }
    (z, nuclei, points)
}

/// Every riding point's weight `w_parent` with the nuclei at `nuclei`, the
/// points moving with their parents.
fn riding_weights(z: &[u32], nuclei: &[[f64; 3]], points: &[Riding]) -> Vec<f64> {
    let at: Vec<[f64; 3]> = points
        .iter()
        .map(|q| [0, 1, 2].map(|k| nuclei[q.parent][k] + q.offset[k]))
        .collect();
    let w = Becke::new(z, nuclei, Scheme::OriginalBecke)
        .expect("H, C, O")
        .weights(&at);
    points
        .iter()
        .enumerate()
        .map(|(i, q)| w[i * NATM + q.parent])
        .collect()
}

/// The tangent `Σ_C ∂w/∂R_C · δ_C` along seeded random directions δ (unit
/// 3N-vectors) equals the five-point central difference of the riding
/// weights, `(−f(2h) + 8 f(h) − 8 f(−h) + f(−2h)) / 12h`.
///
/// The step and the bar, by analysis. The error is truncation plus
/// rounding, `K h⁴ + 1.5 δf / h`:
///
/// - truncation `h⁴ |f⁽⁵⁾| / 30`, from the next odd derivative. Each
///   derivative of the weight brings a factor of the inverse length over
///   which it changes, about 1/bohr, so `K = |f⁽⁵⁾| / 30 ≲ max_i |t_i|`
///   (bohr⁻⁴); at h = 1e-2 the residual is 0.96 of `h⁴ max |t|` and falls
///   by 16 at h/2, the h⁴ scaling, so the bound is the measured one;
/// - rounding `(1 + 8 + 8 + 1) δf / 12h`, where `δf = 1e-15` is the
///   rounding of one weight (a few dozen flops on values in [0, 1], as
///   `tests/becke.rs` states).
///
/// The sum is least at `h⁵ = 1.5 δf / 4K`, h ≈ 1e-3 bohr for K ≈ 0.3,
/// which is the step taken. The bar is the sum at that step,
/// `h⁴ max |t| + 1.5 δf / h ≈ 3e-13 + 1.5e-12`, on every point: the
/// truncation, whose bound is the tight one, is a fifth of it.
#[test]
fn tangent_matches_central_difference() {
    let (z, nuclei, points) = system(5285, 16);
    let d1 = weight_d1(&z, &nuclei, &points).expect("H, C, O");
    let mut rng = XorShiftRng::seed_from_u64(52850);
    let h = 1e-3;
    let rounding = 1.5 * 1e-15 / h;
    for direction in 0..4 {
        let delta: Vec<f64> = {
            let v: Vec<f64> = (0..3 * NATM).map(|_| rng.random_range(-1.0..1.0)).collect();
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.into_iter().map(|x| x / n).collect()
        };
        let moved = |step: f64| -> Vec<f64> {
            let at: Vec<[f64; 3]> = (0..NATM)
                .map(|c| [0, 1, 2].map(|k| nuclei[c][k] + step * delta[3 * c + k]))
                .collect();
            riding_weights(&z, &at, &points)
        };
        let (p2, p1, m1, m2) = (moved(2.0 * h), moved(h), moved(-h), moved(-2.0 * h));
        let tangent: Vec<f64> = d1
            .chunks(3 * NATM)
            .map(|row| row.iter().zip(&delta).map(|(d, e)| d * e).sum())
            .collect();
        let largest = tangent.iter().fold(0.0f64, |m, t| m.max(t.abs()));
        let bar = h.powi(4) * largest + rounding;
        let mut worst = 0.0f64;
        for (i, t) in tangent.iter().enumerate() {
            let fd = (-p2[i] + 8.0 * p1[i] - 8.0 * m1[i] + m2[i]) / (12.0 * h);
            worst = worst.max((t - fd).abs());
        }
        assert!(
            worst <= bar,
            "direction {direction}: worst |t − fd| = {worst:e} over bar {bar:e}"
        );
    }
}

/// One point's derivatives sum to zero over the atoms per Cartesian
/// direction to 1e-12: moving every nucleus, and so every point, by the
/// same vector moves no weight. The parent's column is computed directly,
/// so the sum checks it against the others.
#[test]
fn translation_invariance() {
    let (z, nuclei, points) = system(52851, 64);
    let d1 = weight_d1(&z, &nuclei, &points).expect("H, C, O");
    for (i, row) in d1.chunks(3 * NATM).enumerate() {
        for k in 0..3 {
            let sum: f64 = (0..NATM).map(|c| row[3 * c + k]).sum();
            assert!(sum.abs() <= 1e-12, "point {i}, direction {k}: Σ = {sum:e}");
        }
    }
}
