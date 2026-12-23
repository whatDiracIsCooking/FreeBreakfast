//! The Treutler-Ahlrichs M4 radial rule, as `pyscf.dft.radi.treutler_ahlrichs`
//! computes it with PySCF's per-element scale ξ, and the tables PySCF's
//! default grid takes per element: the Bragg radii and the level table.
//!
//! Every table covers H to Kr ([`MAX_Z`](crate::radial::MAX_Z)), indexed by
//! `Z - 1`; the by-Z functions refuse an element past it.

use fb_core::error_handling::{Error, Result};

/// The heaviest element the tables carry: Kr.
pub const MAX_Z: u32 = 36;

/// PySCF's Bohr radius in Å (`pyscf.data.nist.BOHR`), which its radii are
/// converted by; not CODATA 2018's [`fb_core::constants::BOHR_PER_ANGSTROM`].
const PYSCF_BOHR: f64 = 0.52917721092;

/// Å to bohr as PySCF converts a radius, `1/BOHR * r`, rounded as it rounds.
const fn bohr(angstrom: f64) -> f64 {
    1.0 / PYSCF_BOHR * angstrom
}

/// The Bragg-Slater radii **in bohr**, H to Kr, indexed by `Z - 1`:
/// `pyscf.dft.radi.BRAGG_RADII` (`pyscf.data.radii.BRAGG`), PySCF's Å values
/// converted as it converts them, so each is its float to the bit.
pub const BRAGG_RADII: [f64; MAX_Z as usize] = {
    const ANGSTROM: [f64; MAX_Z as usize] = [
        0.35, 1.40, // 1s
        1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 1.50, // 2s2p
        1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 1.80, // 3s3p
        2.20, 1.80, // 4s
        1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35, // 3d
        1.30, 1.25, 1.15, 1.15, 1.15, 1.90, // 4p
    ];
    let mut out = [0.0; MAX_Z as usize];
    let mut i = 0;
    while i < out.len() {
        out[i] = bohr(ANGSTROM[i]);
        i += 1;
    }
    out
};

/// The M4 mapping's scale ξ per element, H to Kr, indexed by `Z - 1`:
/// PySCF's `radi._treutler_ahlrichs_xi`, from Treutler and Ahlrichs,
/// J. Chem. Phys. 102, 346 (1995), Table I.
pub const TREUTLER_XI: [f64; MAX_Z as usize] = [
    0.8, 0.9, // 1s
    1.8, 1.4, 1.3, 1.1, 0.9, 0.9, 0.9, 0.9, // 2s2p
    1.4, 1.3, 1.3, 1.2, 1.1, 1.0, 1.0, 1.0, // 3s3p
    1.5, 1.4, // 4s
    1.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1, // 3d
    1.1, 1.0, 0.9, 0.9, 0.9, 0.9, // 4p
];

/// The radial point count per level (rows, 0 to 9) and period (columns, 1
/// to 7): `pyscf.dft.gen_grid.RAD_GRIDS`.
pub const RAD_GRIDS: [[usize; 7]; 10] = [
    [10, 15, 20, 30, 35, 40, 50],
    [30, 40, 50, 60, 65, 70, 75],
    [40, 60, 65, 75, 80, 85, 90],
    [50, 75, 80, 90, 95, 100, 105],
    [60, 90, 95, 105, 110, 115, 120],
    [70, 105, 110, 120, 125, 130, 135],
    [80, 120, 125, 135, 140, 145, 150],
    [90, 135, 140, 150, 155, 160, 165],
    [100, 150, 155, 165, 170, 175, 180],
    [200, 200, 200, 200, 200, 200, 200],
];

/// The unpruned Lebedev point count per level (rows, 0 to 9) and period
/// (columns, 1 to 7): `pyscf.dft.gen_grid.ANG_ORDER`'s orders mapped
/// through `LEBEDEV_ORDER` to their point counts, the key the Lebedev rules
/// and the NWChem pruning take.
pub const ANG_POINTS: [[usize; 7]; 10] = [
    [50, 86, 110, 110, 110, 110, 110],
    [110, 194, 194, 194, 194, 194, 194],
    [194, 302, 302, 302, 302, 302, 302],
    [302, 302, 434, 434, 434, 434, 434],
    [434, 590, 590, 590, 590, 590, 590],
    [590, 770, 770, 770, 770, 770, 770],
    [770, 974, 974, 974, 974, 974, 974],
    [974, 1202, 1202, 1202, 1202, 1202, 1202],
    [1202, 1202, 1202, 1202, 1202, 1202, 1202],
    [1454, 1454, 1454, 1454, 1454, 1454, 1454],
];

/// `z`'s row in the tables, or an error past them.
fn index(z: u32) -> Result<usize> {
    if (1..=MAX_Z).contains(&z) {
        Ok(z as usize - 1)
    } else {
        Err(Error::unsupported(format!(
            "fb_grid::radial: no tables for Z = {z} (H to Kr, Z = 1..={MAX_Z})"
        )))
    }
}

/// `z`'s Bragg radius in bohr, [`BRAGG_RADII`]'s entry.
pub fn bragg_radius(z: u32) -> Result<f64> {
    Ok(BRAGG_RADII[index(z)?])
}

/// The radial and the unpruned Lebedev point counts of `z` at `level`
/// (0 to 9), from [`RAD_GRIDS`] and [`ANG_POINTS`] at `z`'s period, as
/// PySCF's `_default_rad` and `_default_ang` pick them.
pub fn level_counts(z: u32, level: usize) -> Result<(usize, usize)> {
    index(z)?;
    if level >= RAD_GRIDS.len() {
        return Err(Error::config(format!(
            "fb_grid::radial: no grid level {level} (levels 0 to 9)"
        )));
    }
    // PySCF's `(nuc > tab).sum()` over the noble gases' charges.
    let period = [2, 10, 18, 36, 54, 86, 118]
        .iter()
        .filter(|&&closed| z > closed)
        .count();
    Ok((RAD_GRIDS[level][period], ANG_POINTS[level][period]))
}

/// The Treutler-Ahlrichs M4 rule of `n` points for element `z`, scaled by
/// its [`TREUTLER_XI`]: the radii in bohr, ascending, and their weights
/// **without** the `4π r²` factor (`Σ dr f(r) ≈ ∫₀^∞ f(r) dr`), as
/// `radi.treutler_ahlrichs(n, z)` returns them; PySCF's `gen_atomic_grids`
/// multiplies `4π r²` in.
///
/// With `x_i = cos(iπ/(n+1))`, `i = 1..=n`, and `a = ξ / ln 2`,
/// `r_i = -a (1+x_i)^0.6 ln((1-x_i)/2)` and `dr_i = (π/(n+1)) sin(iπ/(n+1))
/// a (1+x_i)^0.6 (-0.6/(1+x_i) ln((1-x_i)/2) + 1/(1-x_i))`, evaluated in
/// PySCF's order of operations, the points then reversed.
pub fn treutler_ahlrichs(n: usize, z: u32) -> Result<(Vec<f64>, Vec<f64>)> {
    let xi = TREUTLER_XI[index(z)?];
    let step = std::f64::consts::PI / (n + 1) as f64;
    let ln2 = xi / std::f64::consts::LN_2;
    let (mut r, mut dr): (Vec<f64>, Vec<f64>) = (1..=n)
        .map(|i| {
            let angle = i as f64 * step;
            let x = angle.cos();
            let log = ((1.0 - x) / 2.0).ln();
            let power = (1.0 + x).powf(0.6);
            let r = -ln2 * power * log;
            let dr = step * angle.sin() * ln2 * power * (-0.6 / (1.0 + x) * log + 1.0 / (1.0 - x));
            (r, dr)
        })
        .unzip();
    r.reverse();
    dr.reverse();
    Ok((r, dr))
}
