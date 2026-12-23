//! `fb_grid::response`'s gradient against a central difference of its
//! functional, the whole grid rebuilt at each displaced geometry, at seeded
//! random H/C/O molecules; and its translation invariance.

use fb_grid::molecule::MolecularGrid;
use fb_grid::response::{energy, gradient};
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

/// `F` with the grid rebuilt from its stamps at `nuclei`.
fn energy_at(z: &[u32], nuclei: &[[f64; 3]]) -> f64 {
    let grid = MolecularGrid::new(z, nuclei, LEVEL).expect("H, C, O at level 1");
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
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL).expect("H, C, O at level 1");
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
        let grid = MolecularGrid::new(&z, &nuclei, LEVEL).expect("H, C, O at level 1");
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
