//! One element's atomic grid at one level, about its nucleus: the stamp a
//! molecule's grid places on each atom, as `pyscf.dft.gen_grid.gen_atomic_grids`
//! builds it by default. Its shells are the Treutler-Ahlrichs rule of
//! [`level_counts`](crate::radial::level_counts)' radial count; each takes a
//! Lebedev rule ([`rule`](crate::lebedev::rule)) of the level's angular
//! count, reduced by NWChem pruning (`gen_grid.nwchem_prune`) unless asked
//! not to. A point's weight is its shell's `4π r² dr` times its Lebedev
//! weight, so `Σ w f ≈ ∫ f d³r`.
//!
//! The points are in `gen_atomic_grids`' order: the shells grouped by their
//! Lebedev count, the counts ascending; within one count, the shells in
//! ascending radius taken 12 at a time; within such a group, Lebedev point
//! outermost and shell innermost. A grid is geometry-free: it depends on
//! (Z, level) alone.

use fb_core::error_handling::{Error, Result};

use crate::lebedev::{self, ORDERS};
use crate::radial::{bragg_radius, level_counts, treutler_ahlrichs};

/// The shells `gen_atomic_grids` lays out together (`lib.prange(0, n, 12)`).
const SHELL_GROUP: usize = 12;

/// How each shell's Lebedev count is picked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pruning {
    /// `gen_grid.nwchem_prune` over the Bragg radii: five zones by fractions
    /// of the radius, each with its reduced count.
    #[default]
    Nwchem,
    /// Every shell takes the level's full count.
    None,
}

/// One radial shell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shell {
    /// Its radius in bohr.
    pub radius: f64,
    /// `4π r² dr`, which each of its Lebedev weights is multiplied by.
    pub radial_weight: f64,
    /// Its Lebedev point count.
    pub n_lebedev: usize,
}

/// An element's atomic grid about its nucleus at the origin.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomicGrid {
    /// The element's charge.
    pub z: u32,
    /// The level, 0 to 9.
    pub level: usize,
    /// The shells in ascending radius.
    pub shells: Vec<Shell>,
    /// The points in bohr, in `gen_atomic_grids`' order.
    pub points: Vec<[f64; 3]>,
    /// One volume per point, in bohr³.
    pub weights: Vec<f64>,
}

impl AtomicGrid {
    /// Element `z`'s grid at `level`, NWChem-pruned.
    ///
    /// # Errors
    ///
    /// As [`with_pruning`](Self::with_pruning).
    pub fn new(z: u32, level: usize) -> Result<Self> {
        Self::with_pruning(z, level, Pruning::default())
    }

    /// Element `z`'s grid at `level`, its shells' Lebedev counts picked by
    /// `pruning`.
    ///
    /// # Errors
    ///
    /// An element past [`MAX_Z`](crate::radial::MAX_Z) or a level past 9,
    /// as [`level_counts`] refuses them.
    pub fn with_pruning(z: u32, level: usize, pruning: Pruning) -> Result<Self> {
        let (n_rad, n_ang) = level_counts(z, level)?;
        let (r, dr) = treutler_ahlrichs(n_rad, z)?;
        let counts = match pruning {
            Pruning::Nwchem => nwchem_prune(z, &r, n_ang)?,
            Pruning::None => vec![n_ang; n_rad],
        };
        let shells: Vec<Shell> = r
            .iter()
            .zip(&dr)
            .zip(&counts)
            .map(|((&radius, &dr), &n_lebedev)| Shell {
                radius,
                // PySCF's `4*numpy.pi * rad**2 * dr`, in its order.
                radial_weight: 4.0 * std::f64::consts::PI * (radius * radius) * dr,
                n_lebedev,
            })
            .collect();

        let n_points = counts.iter().sum();
        let mut points = Vec::with_capacity(n_points);
        let mut weights = Vec::with_capacity(n_points);
        let mut distinct = counts.clone();
        distinct.sort_unstable();
        distinct.dedup();
        for n in distinct {
            let rule = lebedev::rule(n)?;
            let taking: Vec<&Shell> = shells.iter().filter(|s| s.n_lebedev == n).collect();
            for group in taking.chunks(SHELL_GROUP) {
                for (direction, &w) in rule.directions.iter().zip(&rule.weights) {
                    for shell in group {
                        points.push(direction.map(|c| shell.radius * c));
                        weights.push(shell.radial_weight * w);
                    }
                }
            }
        }
        Ok(Self {
            z,
            level,
            shells,
            points,
            weights,
        })
    }
}

/// `gen_grid.nwchem_prune(z, r, n_ang)`: each shell's Lebedev count from
/// its zone, `r` over the Bragg radius against the fractions of `z`'s row
/// (H and He, Li to Ne, the rest). The counts it
/// indexes are the rules from 38 points up; for the 50-point rule it takes
/// `[1, 2, 2, 2, 1]` into them, so the middle zones get **74** points, more
/// than unpruned, as PySCF does. Below 50 no shell is pruned.
fn nwchem_prune(z: u32, r: &[f64], n_ang: usize) -> Result<Vec<usize>> {
    if n_ang < 50 {
        return Ok(vec![n_ang; r.len()]);
    }
    // PySCF's `LEBEDEV_NGRID[4:]`, which past its 1-point entry is `ORDERS`
    // from its fourth rule.
    let counts: Vec<usize> = ORDERS[3..].iter().map(|o| o.1).collect();
    let zones = if n_ang == 50 {
        [1, 2, 2, 2, 1]
    } else {
        let Some(at) = counts.iter().position(|&c| c == n_ang) else {
            return Err(Error::config(format!(
                "fb_grid::atomic: no Lebedev rule has {n_ang} points"
            )));
        };
        [1, 3, at - 1, at, at - 1]
    };
    let fractions: [f64; 4] = match z {
        ..=2 => [0.25, 0.5, 1.0, 4.5],
        3..=10 => [0.1667, 0.5, 0.9, 3.5],
        _ => [0.1, 0.4, 0.8, 2.5],
    };
    // PySCF's `radii[nuc] + 1e-200`, which leaves a Bragg radius as it is.
    let r_atom = bragg_radius(z)? + 1e-200;
    Ok(r.iter()
        .map(|&ri| {
            let x = ri / r_atom;
            let place = fractions.iter().filter(|&&f| x > f).count();
            counts[zones[place]]
        })
        .collect())
}
