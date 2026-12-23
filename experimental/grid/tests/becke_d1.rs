//! `fb_grid::becke_d1` against a central difference of `fb_grid::becke`'s
//! weights at seeded random riding points, and its translation invariance,
//! under each `Scheme`.

use fb_grid::becke::{Becke, Scheme, mu, nu, treutler_adjust};
use fb_grid::becke_d1::{Riding, weight_d1};
use fb_grid::ssf::A;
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

/// The points a difference stencil may take under `scheme`, and how many of
/// them have a pair inside SSF's switching region (`|ν_AB| < a`), where
/// its derivatives are not zero. Under [`Scheme::OriginalBecke`], every
/// point. Under [`Scheme::Ssf`], a point is dropped if for any pair
/// `||ν_AB| − a| <= 16 reach / (R_AB − 2 reach)`, `reach` the furthest the
/// stencil moves any nucleus: then no pair crosses `|ν| = a` on the
/// stencil, where the weight is only C³ and a difference loses its order.
///
/// The margin, by analysis. Each nucleus moves by at most `reach`, so each
/// offset `x_X = r − R_X` (the point riding on its parent) by at most
/// `2 reach`, and `R_AB` stays above `R_AB − 2 reach`. `μ_AB`'s gradient in
/// `x_A` is `(u_A + μ e) / R_AB` and in `x_B` its like, each at most
/// `2 / R_AB` long (`|μ| <= 1`), so `μ` moves by at most
/// `2 · 2 reach · 2 / (R_AB − 2 reach)`; and `|dν/dμ| = |1 − 2 a_AB μ| <= 2`
/// (`|a_AB| <= ½`), so `ν` moves by at most the margin.
fn clear_of_switch(
    scheme: Scheme,
    z: &[u32],
    nuclei: &[[f64; 3]],
    points: &[Riding],
    reach: f64,
) -> (Vec<Riding>, usize) {
    if scheme == Scheme::OriginalBecke {
        return (points.to_vec(), points.len());
    }
    let dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
    };
    let (mut kept, mut switching) = (Vec::new(), 0);
    for q in points {
        let r = [0, 1, 2].map(|k| nuclei[q.parent][k] + q.offset[k]);
        let pairs: Vec<(f64, f64)> = (0..NATM)
            .flat_map(|a| (0..a).map(move |b| (a, b)))
            .map(|(a, b)| {
                let r_ab = dist(nuclei[a], nuclei[b]);
                let m = mu(dist(r, nuclei[a]), dist(r, nuclei[b]), r_ab);
                let adjust = treutler_adjust(z[a], z[b]).expect("H, C, O");
                (nu(m, adjust), 16.0 * reach / (r_ab - 2.0 * reach))
            })
            .collect();
        if pairs
            .iter()
            .all(|&(v, margin)| (v.abs() - A).abs() > margin)
        {
            switching += usize::from(pairs.iter().any(|&(v, _)| v.abs() < A));
            kept.push(*q);
        }
    }
    (kept, switching)
}

/// Every riding point's weight `w_parent` with the nuclei at `nuclei`, the
/// points moving with their parents, the partition by `scheme`.
fn riding_weights(scheme: Scheme, z: &[u32], nuclei: &[[f64; 3]], points: &[Riding]) -> Vec<f64> {
    let at: Vec<[f64; 3]> = points
        .iter()
        .map(|q| [0, 1, 2].map(|k| nuclei[q.parent][k] + q.offset[k]))
        .collect();
    let w = Becke::new(z, nuclei, scheme).expect("H, C, O").weights(&at);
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
///
/// Under SSF the same stencil, step and bar, at the points
/// [`clear_of_switch`] keeps for a reach of `2h` (each nucleus moves by
/// `2h |δ_C| <= 2h`): on the stencil each pair factor is then one
/// polynomial or a constant, as smooth as Becke's.
#[test]
fn tangent_matches_central_difference() {
    let (z, nuclei, all) = system(5285, 16);
    let h = 1e-3;
    let rounding = 1.5 * 1e-15 / h;
    for scheme in [Scheme::OriginalBecke, Scheme::Ssf] {
        let (points, switching) = clear_of_switch(scheme, &z, &nuclei, &all, 2.0 * h);
        assert!(
            switching > 0,
            "{scheme:?}: no kept point has a switching pair, the margin is wrong"
        );
        eprintln!(
            "{scheme:?}: {} of {} points kept, {switching} with a switching pair",
            points.len(),
            all.len()
        );
        tangent(scheme, &z, &nuclei, &points, h, rounding);
    }
}

/// [`tangent_matches_central_difference`] under one scheme.
fn tangent(
    scheme: Scheme,
    z: &[u32],
    nuclei: &[[f64; 3]],
    points: &[Riding],
    h: f64,
    rounding: f64,
) {
    let d1 = weight_d1(z, nuclei, scheme, points).expect("H, C, O");
    let mut rng = XorShiftRng::seed_from_u64(52850);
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
            riding_weights(scheme, z, &at, points)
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
            "{scheme:?}, direction {direction}: worst |t − fd| = {worst:e} over bar {bar:e}"
        );
    }
}

/// One point's derivatives sum to zero over the atoms per Cartesian
/// direction to 1e-12: moving every nucleus, and so every point, by the
/// same vector moves no weight. The parent's column is computed directly,
/// so the sum checks it against the others. Under each scheme, at every
/// point: no difference is taken.
#[test]
fn translation_invariance() {
    let (z, nuclei, points) = system(52851, 64);
    for scheme in [Scheme::OriginalBecke, Scheme::Ssf] {
        let d1 = weight_d1(&z, &nuclei, scheme, &points).expect("H, C, O");
        for (i, row) in d1.chunks(3 * NATM).enumerate() {
            for k in 0..3 {
                let sum: f64 = (0..NATM).map(|c| row[3 * c + k]).sum();
                assert!(
                    sum.abs() <= 1e-12,
                    "{scheme:?}, point {i}, direction {k}: Σ = {sum:e}"
                );
            }
        }
    }
}
