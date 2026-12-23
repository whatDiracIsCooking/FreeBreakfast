//! `fb_grid::becke_d2` against a central difference of `fb_grid::becke_d1`
//! at seeded random riding points (the geometry and points of
//! `tests/becke_d1.rs`), its symmetry and its translation invariance,
//! under each `Scheme`; and the product over each point's neighbour list
//! against the dense one, there and at `tests/neighbours.rs`' 24-atom
//! lattice.

use fb_grid::atomic::AtomicGrid;
use fb_grid::becke::{Scheme, mu, nu, treutler_adjust};
use fb_grid::becke_d1::{Riding, weight_d1};
use fb_grid::becke_d2::{weight_d2, weight_d2_times, weight_d2_times_local};
use fb_grid::neighbours::Neighbours;
use fb_grid::ssf::{A, SCREEN};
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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `H b` equals the five-point central difference of the first
/// derivatives along b, `(−g(2h) + 8 g(h) − 8 g(−h) + g(−2h)) / 12h`,
/// with g the riding points' `weight_d1` rows at nuclei `R + t b`.
///
/// The step and the bar, by analysis, as `tests/becke_d1.rs` sets them.
/// The error is truncation plus rounding, `K h⁴ + 1.5 δg / h`:
///
/// - truncation `h⁴ |g⁽⁵⁾| / 30`. Each derivative brings a factor of the
///   inverse length ℓ over which the weight changes. One derivative up
///   from `tests/becke_d1.rs`, ℓ ≈ 1 bohr no longer bounds it: at h from
///   8e-3 to 2e-3 the residual is `K h⁴` with K constant to 1%, and
///   `K / max |H b|` reaches 14 over eight directions, ℓ ≈ 0.22 bohr. The
///   bound takes ℓ = 0.1 bohr, the points' closest approach to a nucleus,
///   `K ≤ max |H b| / 30 ℓ⁴ = 333 max |H b|` (bohr⁻⁴), 23 times the
///   largest measured;
/// - rounding `(1 + 8 + 8 + 1) δg / 12h`, `δg` the rounding of one
///   element of `weight_d1`, values below 1 bohr⁻¹ after a few dozen
///   flops per pair: `δg = 1e-15`, where the residual's floor at
///   h = 5e-4 measures 4e-16.
///
/// The sum is least at `h⁵ = 1.5 δg / 4K`, h ≈ 3e-4 bohr for
/// max |H b| ≈ 0.5; the step taken is h = 4e-4, where the truncation bound
/// is `8.5e-12 max |H b|` and the rounding 3.75e-12. The bar is their
/// sum on every element, about 8e-12, against a residual of about 1.5e-12
/// (the rounding at its measured δg plus the truncation at its measured K).
///
/// Under SSF the same stencil, step and bar, at the points
/// [`clear_of_switch`] keeps for a reach of `2h`.
#[test]
fn product_matches_central_difference_of_d1() {
    let (z, nuclei, all) = system(5285, 16);
    let h = 4e-4;
    let rounding = 1.5 * 1e-15 / h;
    for scheme in [Scheme::OriginalBecke, Scheme::Ssf { screen: SCREEN }] {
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
        product(scheme, &z, &nuclei, &points, h, rounding);
    }
}

/// [`product_matches_central_difference_of_d1`] under one scheme.
fn product(
    scheme: Scheme,
    z: &[u32],
    nuclei: &[[f64; 3]],
    points: &[Riding],
    h: f64,
    rounding: f64,
) {
    let mut rng = XorShiftRng::seed_from_u64(52880);
    for along in 0..8 {
        let b = direction(&mut rng);
        let hb = weight_d2_times(z, nuclei, scheme, points, &b).expect("H, C, O");
        let moved = |step: f64| -> Vec<f64> {
            let at: Vec<[f64; 3]> = (0..NATM)
                .map(|c| [0, 1, 2].map(|k| nuclei[c][k] + step * b[3 * c + k]))
                .collect();
            weight_d1(z, &at, scheme, points).expect("H, C, O")
        };
        let (p2, p1, m1, m2) = (moved(2.0 * h), moved(h), moved(-h), moved(-2.0 * h));
        let largest = hb.iter().fold(0.0f64, |m, t| m.max(t.abs()));
        let bar = h.powi(4) * largest / (30.0 * 0.1f64.powi(4)) + rounding;
        let mut worst = 0.0f64;
        for (i, t) in hb.iter().enumerate() {
            let fd = (-p2[i] + 8.0 * p1[i] - 8.0 * m1[i] + m2[i]) / (12.0 * h);
            worst = worst.max((t - fd).abs());
        }
        assert!(
            worst <= bar,
            "{scheme:?}, direction {along}: worst |Hb − fd| = {worst:e} over bar {bar:e}"
        );
    }
}

/// `⟨a, H b⟩ = ⟨b, H a⟩` per point to 1e-12 relative to
/// `‖a‖ ‖b‖ ‖H_i‖_F`, which bounds either side, for seeded random a, b:
/// the products are formed without the matrix, and the two cross blocks
/// of `μ`'s Hessian from their own formulas, so the symmetry is not built
/// in. The dense Hessian is the same matrix, `H_i b` to 1e-13 of
/// `‖H_i‖_F`. Under each scheme, at every point: no difference is taken.
#[test]
fn symmetric_and_dense_agrees_with_product() {
    let (z, nuclei, points) = system(5285, 16);
    for scheme in [Scheme::OriginalBecke, Scheme::Ssf { screen: SCREEN }] {
        let mut rng = XorShiftRng::seed_from_u64(52881);
        let dense = weight_d2(&z, &nuclei, scheme, &points).expect("H, C, O");
        for _ in 0..4 {
            let (a, b) = (direction(&mut rng), direction(&mut rng));
            let ha = weight_d2_times(&z, &nuclei, scheme, &points, &a).expect("H, C, O");
            let hb = weight_d2_times(&z, &nuclei, scheme, &points, &b).expect("H, C, O");
            for (i, hess) in dense.chunks(N3 * N3).enumerate() {
                let frob = hess.iter().map(|x| x * x).sum::<f64>().sqrt();
                let (ra, rb) = (&ha[i * N3..][..N3], &hb[i * N3..][..N3]);
                let asym = (dot(&a, rb) - dot(&b, ra)).abs();
                assert!(
                    asym <= 1e-12 * frob,
                    "{scheme:?}, point {i}: |⟨a,Hb⟩ − ⟨b,Ha⟩| = {asym:e}, ‖H‖ = {frob:e}"
                );
                for (p, row) in hess.chunks(N3).enumerate() {
                    let diff = (dot(row, &b) - rb[p]).abs();
                    assert!(
                        diff <= 1e-13 * frob,
                        "{scheme:?}, point {i}, row {p}: {diff:e}"
                    );
                }
            }
        }
    }
}

/// Each row of one point's Hessian sums to zero over the atoms per
/// Cartesian direction to 1e-11: the first derivative is invariant under
/// moving every nucleus, and so every point, by one vector. The parents'
/// blocks are computed directly, so the sum checks them against the
/// others. Under each scheme, at every point.
#[test]
fn translation_invariance() {
    let (z, nuclei, points) = system(52851, 64);
    for scheme in [Scheme::OriginalBecke, Scheme::Ssf { screen: SCREEN }] {
        let dense = weight_d2(&z, &nuclei, scheme, &points).expect("H, C, O");
        for (i, hess) in dense.chunks(N3 * N3).enumerate() {
            for (p, row) in hess.chunks(N3).enumerate() {
                for k in 0..3 {
                    let sum: f64 = (0..NATM).map(|c| row[3 * c + k]).sum();
                    assert!(
                        sum.abs() <= 1e-11,
                        "{scheme:?}, point {i}, row {p}, direction {k}: Σ = {sum:e}"
                    );
                }
            }
        }
    }
}

/// `tests/neighbours.rs`' `lattice`: `grid_timings`' generated molecule,
/// `nx × ny × nz` atoms on a simple cubic lattice of spacing 2.8 bohr, each
/// displaced by up to 0.3 bohr per component, H, C and O drawn 2 : 1 : 1,
/// from a SplitMix64 stream seeded 5291, written out as the binary writes
/// it.
fn lattice([nx, ny, nz]: [usize; 3]) -> (Vec<u32>, Vec<[f64; 3]>) {
    let mut state: u64 = 5291;
    let mut uniform = |lo: f64, hi: f64| {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        lo + (hi - lo) * (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut z, mut nuclei) = (Vec::new(), Vec::new());
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let site = [i, j, k].map(|n| n as f64 * 2.8);
                nuclei.push(site.map(|x| x + uniform(-0.3, 0.3)));
                z.push([1, 1, 6, 8][(uniform(0.0, 4.0) as usize).min(3)]);
            }
        }
    }
    (z, nuclei)
}

/// Every `stride`-th point of the atoms' level-1 stamps, riding on its
/// atom, atom by atom: a molecular grid's points in its order, thinned.
fn strided(z: &[u32], stride: usize) -> Vec<Riding> {
    let mut stamps: Vec<AtomicGrid> = Vec::new();
    let mut out = Vec::new();
    for (parent, &charge) in z.iter().enumerate() {
        if !stamps.iter().any(|s| s.z == charge) {
            stamps.push(AtomicGrid::new(charge, 1).expect("H, C, O at level 1"));
        }
        let stamp = stamps.iter().find(|s| s.z == charge).expect("built");
        out.extend(stamp.points.iter().map(|&offset| Riding { parent, offset }));
    }
    out.into_iter().step_by(stride).collect()
}

/// `weight_d2_times_local`, scattered to 3N by each point's list, equals
/// the dense `weight_d2_times` to 1e-12 of the dense row's largest element
/// under SSF, its blocks off the list included, and bitwise under the
/// original scheme, at the seeded molecules of the tests above and at
/// every 37th point of `tests/neighbours.rs`' 24-atom lattice, each for a
/// seeded random `b`.
///
/// The bars, by analysis. Under the original scheme every list is `0..N`
/// and both functions call the same routine with it, so the floats are
/// the same. Under SSF the routine over a list drops, against the dense
/// call, only factors of exactly 1 and terms of exactly 0
/// (`fb_grid::becke_d2`'s "Over a neighbour list"): each product and sum
/// then meets the same nonzero operands in the same order, and the two are
/// expected equal to the bit, the off-list blocks of the dense row exactly
/// 0. 1e-12 is the issue's bar, well above that; the worst seen is
/// printed.
#[test]
fn local_product_equals_dense() {
    let mut cases = Vec::new();
    for seed in [5285, 52851] {
        let (z, nuclei, points) = system(seed, 64);
        cases.push((format!("seed {seed}"), z, nuclei, points));
    }
    let (z, nuclei) = lattice([4, 3, 2]);
    let points = strided(&z, 37);
    cases.push(("lattice, 24 atoms".to_string(), z, nuclei, points));
    let mut rng = XorShiftRng::seed_from_u64(54380);
    for (name, z, nuclei, points) in cases {
        let natm = nuclei.len();
        let b: Vec<f64> = (0..3 * natm).map(|_| rng.random_range(-1.0..1.0)).collect();
        for scheme in [Scheme::OriginalBecke, Scheme::Ssf { screen: SCREEN }] {
            let lists = Neighbours::new(&z, &nuclei, scheme, &points).expect("H, C, O");
            let dense = weight_d2_times(&z, &nuclei, scheme, &points, &b).expect("H, C, O");
            let local =
                weight_d2_times_local(&z, &nuclei, scheme, &points, &lists, &b).expect("H, C, O");
            assert_eq!(local.len(), 3 * lists.offsets()[points.len()]);
            let (mut worst, mut shorter) = (0.0f64, 0usize);
            for (i, row) in dense.chunks(3 * natm).enumerate() {
                let list = lists.list(i);
                shorter += usize::from(list.len() < natm);
                let mut scattered = vec![0.0; 3 * natm];
                let block = &local[3 * lists.offsets()[i]..3 * lists.offsets()[i + 1]];
                for (values, &c) in block.chunks(3).zip(list) {
                    scattered[3 * c..][..3].copy_from_slice(values);
                }
                if scheme == Scheme::OriginalBecke {
                    assert_eq!(
                        scattered.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "{name}, {scheme:?}: point {i}"
                    );
                    continue;
                }
                let largest = row.iter().fold(0.0f64, |m, t| m.max(t.abs()));
                let diff = scattered
                    .iter()
                    .zip(row)
                    .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
                assert!(
                    diff <= 1e-12 * largest,
                    "{name}, {scheme:?}: point {i}, listed {list:?}: {diff:e} against {largest:e}"
                );
                if largest > 0.0 {
                    worst = worst.max(diff / largest);
                }
            }
            println!(
                "{name}, {scheme:?}: {} points, {shorter} with a list shorter than {natm}, \
                 n_max {}, worst relative {worst:.1e}",
                points.len(),
                lists.n_max()
            );
        }
    }
}
