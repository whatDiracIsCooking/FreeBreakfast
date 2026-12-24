//! The points a central difference in the nuclei may integrate on under SSF,
//! and the grids restricted to them. A test takes this file by path:
//!
//! ```ignore
//! #[path = "common/clear_grid.rs"]
//! mod clear_grid;
//! let (grid, keep) = clear_grid::clear_grid(scheme, &z, &nuclei, level, 2.0 * h);
//! let moved = clear_grid::grid_along(scheme, &z, &nuclei, level, &d, h, &keep);
//! ```

// Each test binary that takes this file reads the part it needs.
#![allow(dead_code)]

use fb_grid::becke::{Scheme, mu, nu, treutler_adjust};
use fb_grid::molecule::MolecularGrid;
use fb_grid::ssf::A;

/// Which of `grid`'s points a difference stencil that moves each nucleus
/// by at most `reach` may integrate on, as `tests/becke_d1.rs`'s
/// `clear_of_switch` chooses them: under [`Scheme::OriginalBecke`] every
/// point; under [`Scheme::Ssf`] a point is dropped if for any pair
/// `||ν_AB| − a| <= 16 reach / (R_AB − 2 reach)`, the most `ν_AB` can move
/// on the stencil (that file's doc derives it), so that no pair of a kept
/// point crosses `|ν| = a`, where the weight is only C³. Chosen at the
/// reference geometry and applied by [`MolecularGrid::restricted`] to every
/// displaced grid, the kept points' sum is smooth on the stencil.
pub fn clear_of_switch(grid: &MolecularGrid, reach: f64) -> Vec<bool> {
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
pub fn grid_along(
    scheme: Scheme,
    z: &[u32],
    nuclei: &[[f64; 3]],
    level: usize,
    d: &[f64],
    t: f64,
    keep: &[bool],
) -> MolecularGrid {
    let at: Vec<[f64; 3]> = nuclei
        .iter()
        .enumerate()
        .map(|(c, n)| [0, 1, 2].map(|k| n[k] + t * d[3 * c + k]))
        .collect();
    MolecularGrid::new(z, &at, level, scheme)
        .expect("H, C, O")
        .restricted(keep)
}

/// The grid by `scheme` at `nuclei` and `level` restricted to the points
/// [`clear_of_switch`] keeps for a stencil of that `reach` (the most a
/// nucleus moves on it), and the flags; the count kept is printed, and under
/// SSF every grid keeps most of its points and drops some.
pub fn clear_grid(
    scheme: Scheme,
    z: &[u32],
    nuclei: &[[f64; 3]],
    level: usize,
    reach: f64,
) -> (MolecularGrid, Vec<bool>) {
    let full = MolecularGrid::new(z, nuclei, level, scheme).expect("H, C, O");
    let keep = clear_of_switch(&full, reach);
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
