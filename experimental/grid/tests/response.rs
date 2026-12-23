//! `fb_grid::response` at seeded random H/C/O molecules, the whole grid
//! rebuilt at each displaced geometry: the gradient against a central
//! difference of the functional, the Hessian-vector product against one of
//! the gradient, and the cubic contraction against one of the Hessian
//! product; the Hessian's symmetry; and the gradient's and the Hessian's
//! translation invariance.

use fb_grid::becke::Scheme;
use fb_grid::molecule::MolecularGrid;
use fb_grid::response::{cubic_times, energy, gradient, hessian_times};
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

const LEVEL: usize = 1;

/// The seeded random systems: (seed, atoms).
const SYSTEMS: [(u64, usize); 4] = [(52900, 3), (52901, 3), (52902, 4), (52903, 4)];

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

/// The grid rebuilt from its stamps at nuclei `R + t d`.
fn grid_along(z: &[u32], nuclei: &[[f64; 3]], d: &[f64], t: f64) -> MolecularGrid {
    let at: Vec<[f64; 3]> = nuclei
        .iter()
        .enumerate()
        .map(|(c, n)| [0, 1, 2].map(|k| n[k] + t * d[3 * c + k]))
        .collect();
    MolecularGrid::new(z, &at, LEVEL, Scheme::OriginalBecke).expect("H, C, O at level 1")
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

/// `F` with the grid rebuilt from its stamps at `nuclei`.
fn energy_at(z: &[u32], nuclei: &[[f64; 3]]) -> f64 {
    let grid =
        MolecularGrid::new(z, nuclei, LEVEL, Scheme::OriginalBecke).expect("H, C, O at level 1");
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
    for (seed, natm) in SYSTEMS {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::OriginalBecke)
            .expect("H, C, O at level 1");
        let f = energy(&grid).expect("H, C, O");
        let terms = gradient(&grid).expect("H, C, O");
        let total = terms.total();
        let bar = (h.powi(4) * 67.0 / 30.0 + 6.0 * f64::EPSILON / h) * f.abs();
        let (mut worst, mut worst_explicit, mut largest) = (0.0f64, 0.0f64, 0.0f64);
        for c in 0..3 * natm {
            let moved = |step: f64| {
                let mut at = nuclei.clone();
                at[c / 3][c % 3] += step;
                energy_at(&z, &at)
            };
            let fd =
                (-moved(2.0 * h) + 8.0 * moved(h) - 8.0 * moved(-h) + moved(-2.0 * h)) / (12.0 * h);
            let error = (total[c] - fd).abs();
            assert!(
                error <= bar,
                "seed {seed}, coordinate {c}: |g − fd| = {error:e} over bar {bar:e} \
                 (g = {:e}, fd = {fd:e})",
                total[c]
            );
            worst = worst.max(error);
            worst_explicit = worst_explicit.max((terms.explicit[c] - fd).abs());
            largest = largest.max(fd.abs());
        }
        // Not gated: how far a gradient that ignores the grid is.
        eprintln!(
            "seed {seed} ({z:?}): F = {f:.6e}, max |fd| = {largest:.3e}, \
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
    for (seed, natm) in SYSTEMS {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::OriginalBecke)
            .expect("H, C, O at level 1");
        let f = energy(&grid).expect("H, C, O");
        let total = gradient(&grid).expect("H, C, O").total();
        for k in 0..3 {
            let sum: f64 = (0..natm).map(|c| total[3 * c + k]).sum();
            assert!(
                sum.abs() <= 1e-10 * f.abs(),
                "seed {seed}, direction {k}: Σ = {sum:e} against F = {f:e}"
            );
        }
    }
}

/// The step for the Hessian's and the cubic's differences, and the length
/// their truncation bounds take (the tests' docs).
const H: f64 = 6e-4;
const ELL: f64 = 0.1;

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
#[test]
fn hessian_matches_central_difference_of_gradient() {
    let mut rng = XorShiftRng::seed_from_u64(52910);
    for (seed, natm) in SYSTEMS {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::OriginalBecke)
            .expect("H, C, O at level 1");
        let f = energy(&grid).expect("H, C, O");
        for along in 0..2 {
            let b = direction(&mut rng, 3 * natm);
            let hb = hessian_times(&grid, &b).expect("H, C, O");
            let bar = five_point_bar(largest(&hb), f);
            let worst = worst_against_five_point(&hb, H, |t| {
                gradient(&grid_along(&z, &nuclei, &b, t))
                    .expect("H, C, O")
                    .total()
            });
            assert!(
                worst <= bar,
                "seed {seed}, direction {along}: worst |H b − fd| = {worst:e} over bar {bar:e}"
            );
            eprintln!(
                "seed {seed}, direction {along}: max |H b| = {:.2e}, \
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
    for (seed, natm) in SYSTEMS {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::OriginalBecke)
            .expect("H, C, O at level 1");
        for pair in 0..2 {
            let (a, b) = (direction(&mut rng, 3 * natm), direction(&mut rng, 3 * natm));
            let ha = hessian_times(&grid, &a).expect("H, C, O");
            let hb = hessian_times(&grid, &b).expect("H, C, O");
            let norm = |x: &[f64]| dot(x, x).sqrt();
            let scale = norm(&ha) + norm(&hb);
            let asym = (dot(&a, &hb) - dot(&b, &ha)).abs();
            assert!(
                asym <= 1e-10 * scale,
                "seed {seed}, pair {pair}: |⟨a, H b⟩ − ⟨b, H a⟩| = {asym:e} against {scale:e}"
            );
            eprintln!("seed {seed}, pair {pair}: asymmetry {:.1e}", asym / scale);
        }
    }
}

/// `H b` sums to zero over the atoms per Cartesian direction to
/// 1e-10 |F|: the gradient is translation invariant at every geometry.
#[test]
fn hessian_translation_invariance() {
    let mut rng = XorShiftRng::seed_from_u64(52912);
    for (seed, natm) in SYSTEMS {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::OriginalBecke)
            .expect("H, C, O at level 1");
        let f = energy(&grid).expect("H, C, O");
        let hb = hessian_times(&grid, &direction(&mut rng, 3 * natm)).expect("H, C, O");
        for k in 0..3 {
            let sum: f64 = (0..natm).map(|c| hb[3 * c + k]).sum();
            assert!(
                sum.abs() <= 1e-10 * f.abs(),
                "seed {seed}, direction {k}: Σ = {sum:e} against F = {f:e}"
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
#[test]
fn cubic_matches_central_difference_of_hessian() {
    let mut rng = XorShiftRng::seed_from_u64(52913);
    for (seed, natm) in SYSTEMS {
        let (z, nuclei) = system(seed, natm);
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL, Scheme::OriginalBecke)
            .expect("H, C, O at level 1");
        let f = energy(&grid).expect("H, C, O");
        let (a, b) = (direction(&mut rng, 3 * natm), direction(&mut rng, 3 * natm));
        let c = cubic_times(&grid, &a, &b).expect("H, C, O");
        let bar = five_point_bar(largest(&c), f);
        let worst = worst_against_five_point(&c, H, |t| {
            hessian_times(&grid_along(&z, &nuclei, &a, t), &b).expect("H, C, O")
        });
        assert!(
            worst <= bar,
            "seed {seed}: worst |C(a, b) − fd| = {worst:e} over bar {bar:e}"
        );
        eprintln!(
            "seed {seed}: max |C| = {:.2e}, worst |C − fd| = {worst:.1e} (bar {bar:.1e})",
            largest(&c)
        );
    }
}
