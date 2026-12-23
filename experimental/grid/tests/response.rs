//! `fb_grid::response` at seeded random H/C/O molecules, the whole grid
//! rebuilt at each displaced geometry: the gradient against a central
//! difference of the functional, the Hessian-vector product against one of
//! the gradient, and the cubic contraction against one of the Hessian
//! product; the Hessian's symmetry; and the gradient's and the Hessian's
//! translation invariance: each under both partition `Scheme`s
//! ([`SCHEMES`]), at the original scheme's steps and bars. Under SSF the
//! Hessian's and the cubic's differences integrate on the points clear of
//! its switch ([`clear_grid`]); the gradient's runs on the whole grid,
//! where its residual under SSF is at most 1.0e-12 against bars of
//! 3.1e-12 to 4.8e-12 (printed). And on `grid_timings`' 24-atom lattice
//! under SSF, the gradient, the Hessian product and the cubic, their
//! weight terms fused over the neighbour lists, against the ones from the
//! dense `weight_d1`, `weight_d2_times` and `weight_d3_times`; and
//! `weight_term` at seeded random per-point values against the dense
//! `weight_d1` rows, and its translation invariance, under both schemes.

use fb_grid::becke::{Scheme, mu, nu, treutler_adjust};
use fb_grid::becke_d1::{Riding, weight_d1};
use fb_grid::becke_d2::weight_d2_times;
use fb_grid::becke_d3::weight_d3_times;
use fb_grid::molecule::MolecularGrid;
use fb_grid::response::{
    Gradient, cubic_times, energy, exponent, functional_d, gradient, hessian_times, weight_term,
};
use fb_grid::ssf::A;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const LEVEL: usize = 1;

/// The partitions every test runs under.
const SCHEMES: [Scheme; 2] = [Scheme::OriginalBecke, Scheme::Ssf];

/// The seeded random systems: (seed, atoms).
const SYSTEMS: [(u64, usize); 4] = [(52900, 3), (52901, 3), (52902, 4), (52903, 4)];

/// Every system under every scheme, scheme-major, so the original scheme's
/// cases draw the directions they drew before SSF was added.
fn cases() -> impl Iterator<Item = (Scheme, (u64, usize))> {
    SCHEMES
        .into_iter()
        .flat_map(|scheme| SYSTEMS.into_iter().map(move |system| (scheme, system)))
}

/// A seeded random H/C/O molecule of `natm` atoms in a 4-bohr box, no two
/// nuclei nearer than 1.8 bohr, so neighbours' Gaussians overlap.
fn system(seed: u64, natm: usize) -> (Vec<u32>, Vec<[f64; 3]>) {
    let mut rng = XorShiftRng::seed_from_u64(seed);
    let z: Vec<u32> = (0..natm)
        .map(|_| [1, 6, 8][rng.random_range(0..3)])
        .collect();
    let dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
    };
    let nuclei = loop {
        let nuclei: Vec<[f64; 3]> = (0..natm)
            .map(|_| [0; 3].map(|_| rng.random_range(-2.0..2.0)))
            .collect();
        if (0..natm).all(|a| (0..a).all(|b| dist(nuclei[a], nuclei[b]) >= 1.8)) {
            break nuclei;
        }
    };
    (z, nuclei)
}

/// A seeded random unit 3N-vector.
fn direction(rng: &mut XorShiftRng, n3: usize) -> Vec<f64> {
    let v: Vec<f64> = (0..n3).map(|_| rng.random_range(-1.0..1.0)).collect();
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / n).collect()
}

/// Which of `grid`'s points a difference stencil that moves each nucleus
/// by at most `reach` may integrate on, as `tests/becke_d1.rs`'s
/// `clear_of_switch` chooses them: under [`Scheme::OriginalBecke`] every
/// point; under [`Scheme::Ssf`] a point is dropped if for any pair
/// `||ν_AB| − a| <= 16 reach / (R_AB − 2 reach)`, the most `ν_AB` can move
/// on the stencil (that file's doc derives it), so that no pair of a kept
/// point crosses `|ν| = a`, where the weight is only C³. Chosen at the
/// reference geometry and applied by [`MolecularGrid::restricted`] to every
/// displaced grid, the kept points' sum is smooth on the stencil.
fn clear_of_switch(grid: &MolecularGrid, reach: f64) -> Vec<bool> {
    if grid.scheme == Scheme::OriginalBecke {
        return vec![true; grid.points.len()];
    }
    let (z, nuclei) = (&grid.charges, &grid.nuclei);
    let dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
    };
    let pairs: Vec<(usize, usize, f64, f64)> = (0..nuclei.len())
        .flat_map(|a| (0..a).map(move |b| (a, b)))
        .map(|(a, b)| {
            let r_ab = dist(nuclei[a], nuclei[b]);
            let adjust = treutler_adjust(z[a], z[b]).expect("H, C, O");
            (a, b, r_ab, adjust)
        })
        .collect();
    grid.points
        .iter()
        .map(|&r| {
            pairs.iter().all(|&(a, b, r_ab, adjust)| {
                let v = nu(mu(dist(r, nuclei[a]), dist(r, nuclei[b]), r_ab), adjust);
                (v.abs() - A).abs() > 16.0 * reach / (r_ab - 2.0 * reach)
            })
        })
        .collect()
}

/// The grid by `scheme` rebuilt from its stamps at nuclei `R + t d`,
/// restricted to the points `keep` flags.
fn grid_along(
    scheme: Scheme,
    z: &[u32],
    nuclei: &[[f64; 3]],
    d: &[f64],
    t: f64,
    keep: &[bool],
) -> MolecularGrid {
    let at: Vec<[f64; 3]> = nuclei
        .iter()
        .enumerate()
        .map(|(c, n)| [0, 1, 2].map(|k| n[k] + t * d[3 * c + k]))
        .collect();
    MolecularGrid::new(z, &at, LEVEL, scheme)
        .expect("H, C, O at level 1")
        .restricted(keep)
}

/// The largest `|x_i − fd_i|` over the elements, `fd` the five-point
/// central difference `(−g(2h) + 8 g(h) − 8 g(−h) + g(−2h)) / 12h`.
fn worst_against_five_point(x: &[f64], h: f64, g: impl Fn(f64) -> Vec<f64>) -> f64 {
    let (p2, p1, m1, m2) = (g(2.0 * h), g(h), g(-h), g(-2.0 * h));
    (0..x.len())
        .map(|i| (x[i] - (-p2[i] + 8.0 * p1[i] - 8.0 * m1[i] + m2[i]) / (12.0 * h)).abs())
        .fold(0.0, f64::max)
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

/// `F` with the grid by `scheme` rebuilt from its stamps at `nuclei`.
fn energy_at(scheme: Scheme, z: &[u32], nuclei: &[[f64; 3]]) -> f64 {
    let grid = MolecularGrid::new(z, nuclei, LEVEL, scheme).expect("H, C, O at level 1");
    energy(&grid).expect("H, C, O")
}

/// Every component of the gradient equals the five-point central
/// difference `(−F(2h) + 8 F(h) − 8 F(−h) + F(−2h)) / 12h` of `F`, the
/// grid rebuilt by `MolecularGrid::new` at each displaced geometry.
///
/// The step and the bar, by analysis. The error is truncation plus
/// rounding, `K h⁴ + 1.5 δF / h`:
///
/// - truncation `h⁴ |F⁽⁵⁾| / 30`, from the next odd derivative. The
///   steepest piece of the integrand is H's `ρ^{4/3}`, a Gaussian of
///   exponent `(4/3) α_H = 4/3` bohr⁻², whose fifth derivative is at most
///   `sup |H₅(x) e^{−x²}| (4/3)^{5/2} = 32.7 × 2.05 = 67` times its peak
///   (H₅ the Hermite polynomial); the Becke weights vary on a bohr, more
///   slowly. So `|F⁽⁵⁾| <= 67 |F|` bohr⁻⁵ and `K = 67 |F| / 30`. (The
///   largest measured on two such systems is 0.8 |F|, from the three-point
///   residual's exact h² scaling and the five-point's at h = 4e-3: the
///   bound is loose, not tight.)
/// - rounding `(1 + 8 + 8 + 1) δF / 12h`. `F` sums ~1.5e4 positive terms,
///   each a few roundings, in chunks of 1024 added in order, and each
///   displaced grid rounds afresh; `δF = 4 ε Σ|terms| = 4 ε |F|` (the
///   five-point residual at h = 2.5e-4, where rounding rules, measures
///   δF ≈ 0.35 ε |F|).
///
/// The sum is least at `h⁵ = 1.5 δF / 4K`, h ≈ 6e-4 bohr; the step taken is
/// h = 1e-3, where the sum is within 1.2 of its least, and the bar is that
/// sum, `(h⁴ 67/30 + 6 ε / h) |F| ≈ 3.6e-12 |F|`, on every component.
#[test]
fn gradient_matches_central_difference() {
    let h: f64 = 1e-3;
    for (scheme, (seed, natm)) in cases() {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, scheme).expect("H, C, O at level 1");
        let f = energy(&grid).expect("H, C, O");
        let terms = gradient(&grid).expect("H, C, O");
        let total = terms.total();
        let bar = (h.powi(4) * 67.0 / 30.0 + 6.0 * f64::EPSILON / h) * f.abs();
        let (mut worst, mut worst_explicit, mut largest) = (0.0f64, 0.0f64, 0.0f64);
        for c in 0..3 * natm {
            let moved = |step: f64| {
                let mut at = nuclei.clone();
                at[c / 3][c % 3] += step;
                energy_at(scheme, &z, &at)
            };
            let fd =
                (-moved(2.0 * h) + 8.0 * moved(h) - 8.0 * moved(-h) + moved(-2.0 * h)) / (12.0 * h);
            let error = (total[c] - fd).abs();
            assert!(
                error <= bar,
                "{scheme:?}, seed {seed}, coordinate {c}: |g − fd| = {error:e} over bar {bar:e} \
                 (g = {:e}, fd = {fd:e})",
                total[c]
            );
            worst = worst.max(error);
            worst_explicit = worst_explicit.max((terms.explicit[c] - fd).abs());
            largest = largest.max(fd.abs());
        }
        // Not gated: how far a gradient that ignores the grid is.
        eprintln!(
            "{scheme:?}, seed {seed} ({z:?}): F = {f:.6e}, max |fd| = {largest:.3e}, \
             max |g − fd| = {worst:.1e} (bar {bar:.1e}), \
             without the grid response {worst_explicit:.2e}"
        );
    }
}

/// The gradient sums to zero over the atoms per Cartesian direction to
/// 1e-10 |F|: translating the molecule moves its grid with it. The two
/// grid-response terms are what make it so; the explicit term alone does
/// not sum to zero.
#[test]
fn translation_invariance() {
    for (scheme, (seed, natm)) in cases() {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, scheme).expect("H, C, O at level 1");
        let f = energy(&grid).expect("H, C, O");
        let total = gradient(&grid).expect("H, C, O").total();
        for k in 0..3 {
            let sum: f64 = (0..natm).map(|c| total[3 * c + k]).sum();
            assert!(
                sum.abs() <= 1e-10 * f.abs(),
                "{scheme:?}, seed {seed}, direction {k}: Σ = {sum:e} against F = {f:e}"
            );
        }
    }
}

/// The step for the Hessian's and the cubic's differences, and the length
/// their truncation bounds take (the tests' docs).
const H: f64 = 6e-4;
const ELL: f64 = 0.1;

/// The grid by `scheme` at `nuclei` restricted to the points
/// [`clear_of_switch`] keeps for the Hessian's and the cubic's stencils,
/// whose reach is `2H` (each nucleus moves by `2H |d_C| <= 2H` along a
/// unit direction d), and the flags; the count kept is printed, and under
/// SSF every grid keeps most of its points and drops some.
fn clear_grid(scheme: Scheme, z: &[u32], nuclei: &[[f64; 3]]) -> (MolecularGrid, Vec<bool>) {
    let full = MolecularGrid::new(z, nuclei, LEVEL, scheme).expect("H, C, O at level 1");
    let keep = clear_of_switch(&full, 2.0 * H);
    let kept = keep.iter().filter(|&&k| k).count();
    let total = keep.len();
    eprintln!("{scheme:?}, {z:?}: {kept} of {total} points kept");
    if scheme == Scheme::Ssf {
        assert!(
            kept > total / 2 && kept < total,
            "{scheme:?}: {kept} of {total} points kept, the margin is wrong"
        );
    }
    (full.restricted(&keep), keep)
}

/// The bar on one element of a five-point difference of `g` at step `H`:
/// truncation `K H⁴` with `K = max |g'| / 30 ℓ⁴`, plus rounding
/// `1.5 δg / H` with `δg = 4 ε |F|`.
fn five_point_bar(largest_derivative: f64, f: f64) -> f64 {
    H.powi(4) * largest_derivative / (30.0 * ELL.powi(4)) + 1.5 * 4.0 * f64::EPSILON * f.abs() / H
}

/// `H b` equals the five-point central difference of the full gradient
/// (`gradient(…).total()`) along b, the grid rebuilt at `R + t b`, for two
/// seeded random unit directions b on each system.
///
/// The step and the bar, by analysis, as `tests/becke_d2.rs` sets them.
/// The error is truncation plus rounding, `K h⁴ + 1.5 δg / h`:
///
/// - truncation `h⁴ |g⁽⁵⁾| / 30`, each derivative one factor of the
///   inverse length ℓ over which the integrand changes. Measured on these
///   systems along eight other seeded directions, the residual at h from
///   8e-3 to 4e-3 is `K h⁴` with K constant to 5%, and `K / max |H b|`
///   reaches 3.7, ℓ ≈ 0.32 bohr. The bound takes ℓ = 0.1 bohr, far
///   shorter than the steepest piece, H's `ρ^{4/3}` (exponent 4/3 bohr⁻²,
///   down by e at 0.87 bohr):
///   `K ≤ max |H b| / 30 ℓ⁴ = 333 max |H b|` (bohr⁻⁴), 90 times the
///   largest measured;
/// - rounding `(1 + 8 + 8 + 1) δg / 12h`, `δg` the rounding of one
///   component of the gradient, its riding and weight terms each O(0.1)
///   and cancelling: `δg = 4 ε |F|`, as the gradient's own test takes
///   `δF`, where the residual's floor at h = 2.5e-4 measures
///   δg ≈ 0.9 ε |F|.
///
/// The sum is least at `h⁵ = 1.5 δg / 4K`, h ≈ 6e-4 bohr for
/// max |H b| ≈ 0.02 and |F| ≈ 1; the step taken is h = 6e-4, where the
/// truncation bound is `4.3e-11 max |H b|` and the rounding
/// `2.2e-12 |F|`. The bar is their sum on every element, 2.2e-12 to
/// 4.2e-12, against a residual of at most 5.2e-13 (printed).
///
/// Under SSF the same step and bar, on the grid restricted to the points
/// [`clear_grid`] keeps (9778 of 10124, 15126 of 15540, 17019 of 18012 and
/// 16683 of 18012 on the four systems, printed): on the whole grid a
/// stencil straddles `|ν| = a` at some point, the energy is only C³ there,
/// and the residual fell only as h (1.9e-11 at h = 6e-4, against the bar
/// of 3.3e-12, and half that at h/2), the difference's lost order and not
/// the product's error. On the kept points it is at most 4.6e-13 (printed).
#[test]
fn hessian_matches_central_difference_of_gradient() {
    let mut rng = XorShiftRng::seed_from_u64(52910);
    for (scheme, (seed, natm)) in cases() {
        let (z, nuclei) = system(seed, natm);
        let (grid, keep) = clear_grid(scheme, &z, &nuclei);
        let f = energy(&grid).expect("H, C, O");
        for along in 0..2 {
            let b = direction(&mut rng, 3 * natm);
            let hb = hessian_times(&grid, &b).expect("H, C, O");
            let bar = five_point_bar(largest(&hb), f);
            let worst = worst_against_five_point(&hb, H, |t| {
                gradient(&grid_along(scheme, &z, &nuclei, &b, t, &keep))
                    .expect("H, C, O")
                    .total()
            });
            assert!(
                worst <= bar,
                "{scheme:?}, seed {seed}, direction {along}: worst |H b − fd| = {worst:e} over bar {bar:e}"
            );
            eprintln!(
                "{scheme:?}, seed {seed}, direction {along}: max |H b| = {:.2e}, \
                 worst |H b − fd| = {worst:.1e} (bar {bar:.1e})",
                largest(&hb)
            );
        }
    }
}

/// `⟨a, H b⟩ = ⟨b, H a⟩` to 1e-10 of `‖H b‖ + ‖H a‖` (a and b unit), for
/// two pairs of seeded random directions on each system. The products are
/// computed apart, each from its own sums, so the symmetry is not built
/// in; it measures at most 5e-16 (printed).
#[test]
fn hessian_is_symmetric() {
    let mut rng = XorShiftRng::seed_from_u64(52911);
    for (scheme, (seed, natm)) in cases() {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, scheme).expect("H, C, O at level 1");
        for pair in 0..2 {
            let (a, b) = (direction(&mut rng, 3 * natm), direction(&mut rng, 3 * natm));
            let ha = hessian_times(&grid, &a).expect("H, C, O");
            let hb = hessian_times(&grid, &b).expect("H, C, O");
            let norm = |x: &[f64]| dot(x, x).sqrt();
            let scale = norm(&ha) + norm(&hb);
            let asym = (dot(&a, &hb) - dot(&b, &ha)).abs();
            assert!(
                asym <= 1e-10 * scale,
                "{scheme:?}, seed {seed}, pair {pair}: |⟨a, H b⟩ − ⟨b, H a⟩| = {asym:e} against {scale:e}"
            );
            eprintln!(
                "{scheme:?}, seed {seed}, pair {pair}: asymmetry {:.1e}",
                asym / scale
            );
        }
    }
}

/// `H b` sums to zero over the atoms per Cartesian direction to
/// 1e-10 |F|: the gradient is translation invariant at every geometry.
#[test]
fn hessian_translation_invariance() {
    let mut rng = XorShiftRng::seed_from_u64(52912);
    for (scheme, (seed, natm)) in cases() {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, scheme).expect("H, C, O at level 1");
        let f = energy(&grid).expect("H, C, O");
        let hb = hessian_times(&grid, &direction(&mut rng, 3 * natm)).expect("H, C, O");
        for k in 0..3 {
            let sum: f64 = (0..natm).map(|c| hb[3 * c + k]).sum();
            assert!(
                sum.abs() <= 1e-10 * f.abs(),
                "{scheme:?}, seed {seed}, direction {k}: Σ = {sum:e} against F = {f:e}"
            );
        }
    }
}

/// `C(a, b)` equals the five-point central difference of `H b` along a,
/// the grid rebuilt at `R + t a`, for one pair of seeded random unit
/// directions on each system.
///
/// The step and the bar, by analysis, as for the Hessian above:
///
/// - truncation: measured on these systems along eight other seeded pairs
///   at h from 8e-3 to 4e-3, `K / max |C|` is constant to 1% and reaches
///   9.7, ℓ ≈ 0.24 bohr; the bound takes ℓ = 0.1 bohr, `K ≤ 333 max |C|`,
///   34 times the largest measured;
/// - rounding: `δ(H b) = 4 ε |F|`, as for the gradient, where the floor
///   at h = 2.5e-4 measures about 0.15 ε |F|.
///
/// The least of the sum is again at h ≈ 6e-4 for max |C| ≈ 0.015, the
/// step taken, and the bar, `4.3e-11 max |C| + 2.2e-12 |F|`, is 2.1e-12 to
/// 3.3e-12 against a residual of at most 9e-14 (printed): the rounding
/// bound is the loose one.
///
/// Under SSF the same step and bar, on [`clear_grid`]'s points, as for the
/// Hessian above: on the whole grid the residual was 1.0e-8 at h = 6e-4
/// against a bar of 3.2e-12, falling with h; on the kept points it is at
/// most 1.9e-13 (printed).
#[test]
fn cubic_matches_central_difference_of_hessian() {
    let mut rng = XorShiftRng::seed_from_u64(52913);
    for (scheme, (seed, natm)) in cases() {
        let (z, nuclei) = system(seed, natm);
        let (grid, keep) = clear_grid(scheme, &z, &nuclei);
        let f = energy(&grid).expect("H, C, O");
        let (a, b) = (direction(&mut rng, 3 * natm), direction(&mut rng, 3 * natm));
        let c = cubic_times(&grid, &a, &b).expect("H, C, O");
        let bar = five_point_bar(largest(&c), f);
        let worst = worst_against_five_point(&c, H, |t| {
            hessian_times(&grid_along(scheme, &z, &nuclei, &a, t, &keep), &b).expect("H, C, O")
        });
        assert!(
            worst <= bar,
            "{scheme:?}, seed {seed}: worst |C(a, b) − fd| = {worst:e} over bar {bar:e}"
        );
        eprintln!(
            "{scheme:?}, seed {seed}: max |C| = {:.2e}, worst |C − fd| = {worst:.1e} (bar {bar:.1e})",
            largest(&c)
        );
    }
}

/// `grid_timings`' generated molecule (its module doc): `nx × ny × nz`
/// atoms on a simple cubic lattice of spacing 2.8 bohr, each displaced by
/// up to 0.3 bohr per component, H, C and O drawn 2 : 1 : 1, from a
/// SplitMix64 stream seeded 5291, written out as the binary writes it.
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

/// Every point of `grid` (built by `MolecularGrid::new`, so point
/// `ranges[P].start + j` is its stamp's point j) as it rides on its
/// parent, and its stamp volume.
fn riding_of(grid: &MolecularGrid) -> (Vec<Riding>, Vec<f64>) {
    let mut riding = Vec::with_capacity(grid.points.len());
    let mut volumes = Vec::with_capacity(grid.points.len());
    for (parent, range) in grid.ranges.iter().enumerate() {
        let stamp = grid.stamp(parent);
        assert_eq!(range.len(), stamp.points.len(), "an unrestricted grid");
        for (offset, v) in stamp.points.iter().zip(&stamp.weights) {
            riding.push(Riding {
                parent,
                offset: *offset,
            });
            volumes.push(*v);
        }
    }
    (riding, volumes)
}

/// Each nucleus's model exponent and normalisation (`fb_grid::response`'s
/// module doc).
fn model(z: &[u32]) -> (Vec<f64>, Vec<f64>) {
    let alpha: Vec<f64> = z.iter().map(|&z| exponent(z).expect("H, C, O")).collect();
    let norm = alpha
        .iter()
        .map(|a| (a / std::f64::consts::PI).powf(1.5))
        .collect();
    (alpha, norm)
}

/// Each nucleus's Gaussian at `r`.
fn gaussians(nuclei: &[[f64; 3]], (alpha, norm): &(Vec<f64>, Vec<f64>), r: [f64; 3]) -> Vec<f64> {
    nuclei
        .iter()
        .zip(alpha.iter().zip(norm))
        .map(|(n, (a, c))| {
            let d2: f64 = (0..3).map(|k| (r[k] - n[k]).powi(2)).sum();
            c * (-a * d2).exp()
        })
        .collect()
}

/// The gradient of `F` on `grid` (built by `MolecularGrid::new`, so point
/// `ranges[P].start + j` is its stamp's point j), every term formed as
/// before the weight term was fused: the dense `weight_d1`, `points × 3N`,
/// and the explicit and riding sums of `fb_grid::response`'s module doc,
/// each point's terms in the library's order and the points summed in
/// chunks of 1024 added in point order, as `gradient` sums them.
fn dense_gradient(grid: &MolecularGrid) -> Gradient {
    let (z, nuclei) = (&grid.charges, &grid.nuclei);
    let n3 = 3 * nuclei.len();
    let (riding, volumes) = riding_of(grid);
    let d1 = weight_d1(z, nuclei, grid.scheme, &riding).expect("H, C, O");
    let model = model(z);
    let alpha = &model.0;
    let zero = || Gradient {
        explicit: vec![0.0; n3],
        riding: vec![0.0; n3],
        weight: vec![0.0; n3],
    };
    let mut sum = zero();
    for start in (0..grid.points.len()).step_by(1024) {
        let mut part = zero();
        for i in start..(start + 1024).min(grid.points.len()) {
            let r = grid.points[i];
            let g = gaussians(nuclei, &model, r);
            let rho = g.iter().fold(0.0, |s, g| s + g);
            let [f, f1, ..] = functional_d(rho);
            let wf1 = grid.weights[i] * f1;
            let p = riding[i].parent;
            for c in 0..nuclei.len() {
                let scale = 2.0 * alpha[c] * g[c] * wf1;
                for k in 0..3 {
                    let d = scale * (r[k] - nuclei[c][k]);
                    part.explicit[3 * c + k] += d;
                    part.riding[3 * p + k] -= d;
                }
            }
            let vf = volumes[i] * f;
            for (out, dw) in part.weight.iter_mut().zip(&d1[i * n3..(i + 1) * n3]) {
                *out += vf * dw;
            }
        }
        for (s, p) in [
            (&mut sum.explicit, &part.explicit),
            (&mut sum.riding, &part.riding),
            (&mut sum.weight, &part.weight),
        ] {
            s.iter_mut().zip(p).for_each(|(s, p)| *s += p);
        }
    }
    sum
}

/// On `grid_timings`' 24-atom lattice at level 1 under SSF (86408 points,
/// 3N = 72), each term of `gradient`, its weight term fused over the
/// points' neighbour lists, equals [`dense_gradient`]'s to 1e-12 of the
/// full gradient's largest component.
///
/// The bar, by analysis. A point's local `dW` is the dense row's listed
/// blocks as the same floats, and the dense row is exactly 0 at every
/// unlisted nucleus (`fb_grid::becke_d1`'s module doc, "Over a list of
/// nuclei"), so the fused sum adds the same nonzero products, each point's
/// in the same order, and only exact zeros fewer; the explicit and riding
/// terms are the same sums, and the chunks are added in the same order. So
/// the two are expected equal to the bit. 1e-12 is the issue's bar, well
/// above that.
#[test]
fn fused_gradient_matches_dense_on_the_lattice() {
    let (z, nuclei) = lattice([4, 3, 2]);
    let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::Ssf).expect("H, C, O at level 1");
    let fused = gradient(&grid).expect("H, C, O");
    let dense = dense_gradient(&grid);
    let scale = largest(&dense.total());
    let mut worst = 0.0f64;
    for (term, x, y) in [
        ("explicit", &fused.explicit, &dense.explicit),
        ("riding", &fused.riding, &dense.riding),
        ("weight", &fused.weight, &dense.weight),
    ] {
        for (c, (x, y)) in x.iter().zip(y).enumerate() {
            let error = (x - y).abs();
            assert!(
                error <= 1e-12 * scale,
                "{term} term, coordinate {c}: fused {x:e} against dense {y:e}, \
                 largest component {scale:e}"
            );
            worst = worst.max(error / scale);
        }
    }
    println!(
        "lattice, 24 atoms: {} points, max |g| = {scale:.3e}, worst relative {worst:.1e}",
        grid.points.len()
    );
}

/// At seeded random per-point values `e_i` in [−1, 1) on each seeded
/// molecule of [`SYSTEMS`], under both schemes, `weight_term` equals
/// `Σ_i v_i e_i dW_P(r_i)` over the dense `weight_d1` rows to 1e-12 of its
/// largest component, and each of its three Cartesian components summed
/// over the atoms vanishes to the same bar.
///
/// The bars, by analysis. The dense sum here adds each point's row in
/// point order, in chunks of 1024 added in order as `weight_term` adds
/// them, and a point's local `dW` is its dense row's listed blocks as the
/// same floats, the row exactly 0 elsewhere (`fb_grid::becke_d1`'s module
/// doc, "Over a list of nuclei"): the two add the same nonzero products in
/// the same order, so they are expected equal to the bit. A point's dense
/// row sums to zero over the atoms per direction (translation invariance
/// of the weights) up to its rounding, a few ulps of its largest entry,
/// so the sum over the atoms of `Σ_i v_i e_i dW` is at most about
/// `1e-15 Σ_i |v_i e_i| |dW_i|`, printed against the bar.
#[test]
fn weight_term_matches_dense_and_is_translation_invariant() {
    for (scheme, (seed, natm)) in cases() {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, scheme).expect("H, C, O at level 1");
        let mut rng = XorShiftRng::seed_from_u64(seed + 1000);
        let values: Vec<f64> = (0..grid.points.len())
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let fused = weight_term(&grid, &values).expect("H, C, O");
        let n3 = 3 * natm;
        let (riding, volumes) = riding_of(&grid);
        let d1 = weight_d1(&z, &nuclei, scheme, &riding).expect("H, C, O");
        let mut dense = vec![0.0; n3];
        for start in (0..grid.points.len()).step_by(1024) {
            let mut part = vec![0.0; n3];
            for i in start..(start + 1024).min(grid.points.len()) {
                let ve = volumes[i] * values[i];
                for (out, dw) in part.iter_mut().zip(&d1[i * n3..(i + 1) * n3]) {
                    *out += ve * dw;
                }
            }
            dense.iter_mut().zip(&part).for_each(|(s, p)| *s += p);
        }
        let scale = largest(&fused);
        let worst = fused
            .iter()
            .zip(&dense)
            .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            worst <= 1e-12 * scale,
            "{scheme:?}, seed {seed}: fused against dense {worst:e}, largest {scale:e}"
        );
        let drift = (0..3)
            .map(|k| (0..natm).map(|c| fused[3 * c + k]).sum::<f64>().abs())
            .fold(0.0f64, f64::max);
        assert!(
            drift <= 1e-12 * scale,
            "{scheme:?}, seed {seed}: Σ over atoms {drift:e}, largest {scale:e}"
        );
        println!(
            "{scheme:?}, seed {seed}: largest {scale:.3e}, fused − dense {:.1e}, \
             Σ over atoms {:.1e} (relative)",
            worst / scale,
            drift / scale
        );
    }
}

/// The stride of the points [`fused_products_match_dense_on_the_lattice`]
/// keeps, every one in this many, so that the dense third derivatives fit
/// the suite's time.
const STRIDE: usize = 32;

/// One point's Gaussians but its parent's, in nucleus order: each one's
/// nucleus B, offset `x = r − R_B`, exponent and value.
type Others = Vec<(usize, [f64; 3], f64, f64)>;

/// `a_P − a_B`, the offset's motion along `a`.
fn moved(a: &[f64], p: usize, b: usize) -> [f64; 3] {
    [0, 1, 2].map(|k| a[3 * p + k] - a[3 * b + k])
}

fn dot3(x: [f64; 3], y: [f64; 3]) -> f64 {
    x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
}

/// `∇g`, `∇²g u` and `∇³g[u, v]` of one Gaussian (`fb_grid::response`'s
/// module doc).
fn g_d1(x: [f64; 3], alpha: f64, g: f64) -> [f64; 3] {
    let c = -2.0 * alpha * g;
    x.map(|x| c * x)
}

fn g_d2(x: [f64; 3], a: f64, g: f64, u: [f64; 3]) -> [f64; 3] {
    let xu = dot3(x, u);
    [0, 1, 2].map(|k| g * (4.0 * a * a * x[k] * xu - 2.0 * a * u[k]))
}

fn g_d3(x: [f64; 3], a: f64, g: f64, u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let (xu, xv, uv) = (dot3(x, u), dot3(x, v), dot3(u, v));
    [0, 1, 2].map(|k| {
        g * (-8.0 * a * a * a * xu * xv * x[k] + 4.0 * a * a * (uv * x[k] + xv * u[k] + xu * v[k]))
    })
}

/// `out += Σ_B J_B term(B)`: `+u` at the parent's block, `−u` at B's.
fn ride(
    out: &mut [f64],
    p: usize,
    others: &Others,
    term: impl Fn(&(usize, [f64; 3], f64, f64)) -> [f64; 3],
) {
    for x in others {
        let u = term(x);
        for k in 0..3 {
            out[3 * p + k] += u[k];
            out[3 * x.0 + k] -= u[k];
        }
    }
}

/// `H b` (`b = None`'s `a` alone) or `C(a, b)` on the points of `full`
/// that `keep` flags, every term formed as before the weight terms were
/// fused: the dense `weight_d1`, `weight_d2_times` and `weight_d3_times`,
/// `points × 3N` each, and the density's sums of `fb_grid::response`'s
/// module doc, each point's terms in the library's order and the points
/// summed in chunks of 1024 added in point order, as the library sums
/// them.
fn dense_product(full: &MolecularGrid, keep: &[bool], a: &[f64], b: Option<&[f64]>) -> Vec<f64> {
    let (z, nuclei, scheme) = (&full.charges, &full.nuclei, full.scheme);
    let n3 = 3 * nuclei.len();
    let (riding, volumes) = riding_of(full);
    let kept: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
    let riding: Vec<Riding> = kept.iter().map(|&i| riding[i]).collect();
    let model = model(z);
    let d1 = weight_d1(z, nuclei, scheme, &riding).expect("H, C, O");
    let d2a = weight_d2_times(z, nuclei, scheme, &riding, a).expect("H, C, O");
    let cubic = b.map(|b| {
        let d2b = weight_d2_times(z, nuclei, scheme, &riding, b).expect("H, C, O");
        let d3 = weight_d3_times(z, nuclei, scheme, &riding, a, b).expect("H, C, O");
        (b, d2b, d3)
    });
    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(x, y)| x * y).sum() };
    let mut sum = vec![0.0; n3];
    for start in (0..kept.len()).step_by(1024) {
        let mut out = vec![0.0; n3];
        for j in start..(start + 1024).min(kept.len()) {
            let i = kept[j];
            let (r, p) = (full.points[i], riding[j].parent);
            let g = gaussians(nuclei, &model, r);
            let rho = g.iter().fold(0.0, |s, g| s + g);
            let others: Others = (0..nuclei.len())
                .filter(|&c| c != p)
                .map(|c| (c, [0, 1, 2].map(|k| r[k] - nuclei[c][k]), model.0[c], g[c]))
                .collect();
            let [f, f1, f2, f3] = functional_d(rho);
            let (v, w) = (volumes[i], full.weights[i]);
            let rows = j * n3..(j + 1) * n3;
            let (dw, d2a) = (&d1[rows.clone()], &d2a[rows.clone()]);
            let rho_a: f64 = others
                .iter()
                .map(|&(c, x, al, g)| dot3(g_d1(x, al, g), moved(a, p, c)))
                .sum();
            let wa = dot(dw, a);
            let Some((b, d2b, d3)) = &cubic else {
                // H a: v (dW[a] φ + dW φ[a]) + v W[a] f' dρ + v W (f'' ρ[a] dρ + f' dρ[a]).
                for (o, (d2, d1)) in out.iter_mut().zip(d2a.iter().zip(dw)) {
                    *o += v * (f * d2 + f1 * rho_a * d1);
                }
                let (c_g, c_b) = (v * wa * f1 + w * f2 * rho_a, w * f1);
                ride(&mut out, p, &others, |&(c, x, al, g)| {
                    let (d1, d2) = (g_d1(x, al, g), g_d2(x, al, g, moved(a, p, c)));
                    [0, 1, 2].map(|k| c_g * d1[k] + c_b * d2[k])
                });
                continue;
            };
            let d2b = &d2b[rows];
            let (wb, wab) = (dot(dw, b), dot(d2b, a));
            let rho_b: f64 = others
                .iter()
                .map(|&(c, x, al, g)| dot3(g_d1(x, al, g), moved(b, p, c)))
                .sum();
            let rho_ab: f64 = others
                .iter()
                .map(|&(c, x, al, g)| dot3(g_d2(x, al, g, moved(a, p, c)), moved(b, p, c)))
                .sum();
            let phi_ab = f2 * rho_a * rho_b + f1 * rho_ab;
            for (k, o) in out.iter_mut().enumerate() {
                *o += v
                    * (f * d3[j * n3 + k]
                        + f1 * (rho_b * d2a[k] + rho_a * d2b[k])
                        + phi_ab * dw[k]);
            }
            let c_g = v * (wab * f1 + wa * f2 * rho_b + wb * f2 * rho_a)
                + w * (f3 * rho_a * rho_b + f2 * rho_ab);
            let c_a = v * wb * f1 + w * f2 * rho_b;
            let c_b = v * wa * f1 + w * f2 * rho_a;
            let c_ab = w * f1;
            ride(&mut out, p, &others, |&(c, x, al, g)| {
                let (ua, ub) = (moved(a, p, c), moved(b, p, c));
                let (d1, d2a, d2b, d3) = (
                    g_d1(x, al, g),
                    g_d2(x, al, g, ua),
                    g_d2(x, al, g, ub),
                    g_d3(x, al, g, ua, ub),
                );
                [0, 1, 2].map(|k| c_g * d1[k] + c_a * d2a[k] + c_b * d2b[k] + c_ab * d3[k])
            });
        }
        sum.iter_mut().zip(&out).for_each(|(s, p)| *s += p);
    }
    sum
}

/// On `grid_timings`' 24-atom lattice at level 1 under SSF, on every
/// [`STRIDE`]-th point (2701 of 86408, 3N = 72), `hessian_times` and
/// `cubic_times`, their weight terms fused over the points' neighbour
/// lists, equal [`dense_product`]'s to 1e-11 of the dense result's largest
/// component, along a seeded random pair of unit directions.
///
/// The bar, by analysis. A point's local `dW`, `dW[a]`, `dW[b]` and
/// `dW[a, b]` are the dense rows' listed blocks, their sums over the list
/// dropping only factors of exactly 1 and terms of exactly 0 (each local
/// function's module doc), so the same floats; the dense rows are exactly
/// 0 off the list, so the fused products add the same nonzero terms, each
/// point's in the same order, and only exact zeros fewer, and the scalars
/// `W[a]`, `W[b]`, `W[a, b]` are the same dot products less their zero
/// terms; the density's sums are the same, and the chunks are added in the
/// same order. So the two are expected equal to the bit. 1e-11 is the
/// issue's bar, well above that.
#[test]
fn fused_products_match_dense_on_the_lattice() {
    let (z, nuclei) = lattice([4, 3, 2]);
    let full = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::Ssf).expect("H, C, O at level 1");
    let keep: Vec<bool> = (0..full.points.len()).map(|i| i % STRIDE == 0).collect();
    let grid = full.restricted(&keep);
    let mut rng = XorShiftRng::seed_from_u64(52914);
    let (a, b) = (
        direction(&mut rng, 3 * z.len()),
        direction(&mut rng, 3 * z.len()),
    );
    for (name, fused, dense) in [
        (
            "H b",
            hessian_times(&grid, &b).expect("H, C, O"),
            dense_product(&full, &keep, &b, None),
        ),
        (
            "C(a, b)",
            cubic_times(&grid, &a, &b).expect("H, C, O"),
            dense_product(&full, &keep, &a, Some(&b)),
        ),
    ] {
        let scale = largest(&dense);
        let mut worst = 0.0f64;
        for (c, (x, y)) in fused.iter().zip(&dense).enumerate() {
            let error = (x - y).abs();
            assert!(
                error <= 1e-11 * scale,
                "{name}, coordinate {c}: fused {x:e} against dense {y:e}, largest component {scale:e}"
            );
            worst = worst.max(error / scale);
        }
        println!(
            "lattice, 24 atoms, {} of {} points: {name}, max = {scale:.3e}, worst relative {worst:.1e}",
            grid.points.len(),
            full.points.len()
        );
    }
}
