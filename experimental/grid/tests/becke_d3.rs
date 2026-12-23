//! `fb_grid::becke_d3` against a central difference of `fb_grid::becke_d2`
//! at seeded random riding points (the geometry and points of
//! `tests/becke_d1.rs`), its symmetry and its translation invariance,
//! under each `Scheme`.

use fb_grid::becke::{Scheme, mu, nu, treutler_adjust};
use fb_grid::becke_d1::Riding;
use fb_grid::becke_d2::weight_d2_times;
use fb_grid::becke_d3::{weight_d3, weight_d3_times};
use fb_grid::ssf::A;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const NATM: usize = 4;
const N3: usize = 3 * NATM;

/// `tests/becke_d1.rs`'s system: a seeded random H/C/O molecule, no two
/// nuclei nearer than 1.5 bohr, and points riding on each atom at offsets
/// of 0.1 to 4 bohr, none nearer than 0.1 bohr to another nucleus.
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

/// `tests/becke_d1.rs`'s `clear_of_switch`: the points a difference
/// stencil that moves each nucleus by at most `reach` may take under
/// `scheme`, and how many have a pair inside SSF's switching region. Under
/// [`Scheme::Ssf`], a point is dropped if for any pair
/// `||ν_AB| − a| <= 16 reach / (R_AB − 2 reach)`, the most `ν_AB` can
/// move on the stencil (that file's doc derives it), so no pair crosses
/// `|ν| = a`, where the weight is only C³.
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

/// A seeded random unit 3N-vector.
fn direction(rng: &mut XorShiftRng) -> Vec<f64> {
    let v: Vec<f64> = (0..N3).map(|_| rng.random_range(-1.0..1.0)).collect();
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / n).collect()
}

/// `T(a, b)` equals the five-point central difference of the Hessian
/// products along a, `(−g(2h) + 8 g(h) − 8 g(−h) + g(−2h)) / 12h`, with g
/// the riding points' `weight_d2_times(…, b)` at nuclei `R + t a`.
///
/// The step and the bar, by analysis, as `tests/becke_d2.rs` sets them.
/// The error is truncation plus rounding, `K h⁴ + 1.5 δg / h`:
///
/// - truncation `h⁴ |g⁽⁵⁾| / 30`, each derivative a factor of the inverse
///   length ℓ over which the weight changes. Measured over eight pairs of
///   directions at h from 8e-3 to 2e-3, the residual is `K h⁴` with K
///   constant to 1%, and `K / max |T|` reaches 12.8, ℓ ≈ 0.23 bohr. The
///   bound takes ℓ = 0.1 bohr, the points' closest approach to a nucleus,
///   `K ≤ max |T| / 30 ℓ⁴ = 333 max |T|` (bohr⁻⁴), 26 times the largest
///   measured;
/// - rounding `(1 + 8 + 8 + 1) δg / 12h`, `δg` the rounding of one
///   element of `weight_d2_times`, values below 1 bohr⁻² after a few
///   hundred flops per point: `δg = 2e-15`, where the residual's floor at
///   h = 2.5e-4 measures at most 7e-16.
///
/// The sum is least at `h⁵ = 1.5 δg / 4K`, h ≈ 3e-4 bohr for
/// max |T| ≈ 0.9; the step taken is h = 4e-4, where the truncation bound
/// is `8.5e-12 max |T|` and the rounding 7.5e-12. The bar is their sum on
/// every element, 9e-12 to 1.5e-11, against a residual of at most about
/// 3e-12 (the rounding at its measured δg plus the truncation at its
/// measured K).
///
/// Under SSF the same stencil, step and bar, at the points
/// [`clear_of_switch`] keeps for a reach of `2h`.
#[test]
fn contraction_matches_central_difference_of_d2() {
    let (z, nuclei, all) = system(5285, 16);
    let h = 4e-4;
    let rounding = 1.5 * 2e-15 / h;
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
        contraction(scheme, &z, &nuclei, &points, h, rounding);
    }
}

/// [`contraction_matches_central_difference_of_d2`] under one scheme.
fn contraction(
    scheme: Scheme,
    z: &[u32],
    nuclei: &[[f64; 3]],
    points: &[Riding],
    h: f64,
    rounding: f64,
) {
    let mut rng = XorShiftRng::seed_from_u64(52890);
    for along in 0..8 {
        let (a, b) = (direction(&mut rng), direction(&mut rng));
        let t = weight_d3_times(z, nuclei, scheme, points, &a, &b).expect("H, C, O");
        let moved = |step: f64| -> Vec<f64> {
            let at: Vec<[f64; 3]> = (0..NATM)
                .map(|c| [0, 1, 2].map(|k| nuclei[c][k] + step * a[3 * c + k]))
                .collect();
            weight_d2_times(z, &at, scheme, points, &b).expect("H, C, O")
        };
        let (p2, p1, m1, m2) = (moved(2.0 * h), moved(h), moved(-h), moved(-2.0 * h));
        let largest = t.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let bar = h.powi(4) * largest / (30.0 * 0.1f64.powi(4)) + rounding;
        let mut worst = 0.0f64;
        for (i, ti) in t.iter().enumerate() {
            let fd = (-p2[i] + 8.0 * p1[i] - 8.0 * m1[i] + m2[i]) / (12.0 * h);
            worst = worst.max((ti - fd).abs());
        }
        assert!(
            worst <= bar,
            "{scheme:?}, directions {along}: worst |T − fd| = {worst:e} over bar {bar:e}"
        );
    }
}

/// One point's tensor, for four points on each atom, is symmetric under
/// every permutation of its three indices to 1e-11 of its largest
/// element: the terms are added one ordering at a time, the eight blocks
/// of `μ`'s third partials each from its own index pattern, so the
/// symmetry is not built in. The contraction is the same tensor,
/// `T(a, b)` to 1e-13 of `‖X_i‖_F`. Under each scheme, at every point: no
/// difference is taken.
#[test]
fn symmetric_and_dense_agrees_with_contraction() {
    let (z, nuclei, points) = system(5285, 4);
    for scheme in [Scheme::OriginalBecke, Scheme::Ssf] {
        symmetric(scheme, &z, &nuclei, &points);
    }
}

/// [`symmetric_and_dense_agrees_with_contraction`] under one scheme.
fn symmetric(scheme: Scheme, z: &[u32], nuclei: &[[f64; 3]], points: &[Riding]) {
    let mut rng = XorShiftRng::seed_from_u64(52891);
    let (a, b) = (direction(&mut rng), direction(&mut rng));
    let t = weight_d3_times(z, nuclei, scheme, points, &a, &b).expect("H, C, O");
    let at = |p: usize, q: usize, r: usize| (p * N3 + q) * N3 + r;
    for (i, point) in points.iter().enumerate() {
        let x = weight_d3(z, nuclei, scheme, *point).expect("H, C, O");
        let largest = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let frob = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        for p in 0..N3 {
            for q in 0..N3 {
                for r in 0..N3 {
                    let v = x[at(p, q, r)];
                    for u in [
                        at(p, r, q),
                        at(q, p, r),
                        at(q, r, p),
                        at(r, p, q),
                        at(r, q, p),
                    ] {
                        let asym = (v - x[u]).abs();
                        assert!(
                            asym <= 1e-11 * largest,
                            "{scheme:?}, point {i}, ({p}, {q}, {r}): asymmetry {asym:e}, \
                             max {largest:e}"
                        );
                    }
                }
            }
            let contracted: f64 = (0..N3)
                .flat_map(|q| (0..N3).map(move |r| (q, r)))
                .map(|(q, r)| x[at(p, q, r)] * a[q] * b[r])
                .sum();
            let diff = (contracted - t[i * N3 + p]).abs();
            assert!(
                diff <= 1e-13 * frob,
                "{scheme:?}, point {i}, row {p}: {diff:e}"
            );
        }
    }
}

/// One point's tensor sums to zero over the atoms per Cartesian direction
/// along its last index to 1e-12: the Hessian is invariant under moving
/// every nucleus, and so every point, by one vector. The parent's blocks
/// are computed directly, so the sum checks them against the others.
/// Under each scheme, at every point.
#[test]
fn translation_invariance() {
    let (z, nuclei, points) = system(52851, 4);
    for (scheme, (i, point)) in [Scheme::OriginalBecke, Scheme::Ssf]
        .into_iter()
        .flat_map(|scheme| points.iter().enumerate().map(move |q| (scheme, q)))
    {
        let x = weight_d3(&z, &nuclei, scheme, *point).expect("H, C, O");
        for (pq, row) in x.chunks(N3).enumerate() {
            for k in 0..3 {
                let sum: f64 = (0..NATM).map(|c| row[3 * c + k]).sum();
                assert!(
                    sum.abs() <= 1e-12,
                    "{scheme:?}, point {i}, (p, q) {pq}, direction {k}: Σ = {sum:e}"
                );
            }
        }
    }
}
