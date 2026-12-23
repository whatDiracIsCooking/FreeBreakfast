//! Ethylene, SA-2-CASSCF(2,2)/6-31G*: the probe's and the tests' molecule.

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::Problem;

/// Bohr per ångström (CODATA 2018).
const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

/// The π, π* active space averaged over the ground and first excited
/// singlets.
pub fn problem() -> Problem {
    Problem {
        symbols: ["C", "C", "H", "H", "H", "H"].map(str::to_owned).to_vec(),
        basis: "6-31g*".to_owned(),
        ncas: 2,
        nelecas: 2,
        two_s: 0,
        nstates: 2,
    }
}

/// The planar D2h geometry (C=C 1.330 Å, C–H 1.086 Å, ∠HCC 121.2°), the
/// molecule in the yz plane with C=C along z, bohr.
pub fn geometry() -> Vec<f64> {
    let half = 0.665 * BOHR_PER_ANGSTROM;
    let ch = 1.086 * BOHR_PER_ANGSTROM;
    let angle = 121.2_f64.to_radians();
    let (y, dz) = (ch * angle.sin(), -ch * angle.cos());
    vec![
        0.0,
        0.0,
        half, //
        0.0,
        0.0,
        -half, //
        0.0,
        y,
        half + dz, //
        0.0,
        -y,
        half + dz, //
        0.0,
        y,
        -half - dz, //
        0.0,
        -y,
        -half - dz,
    ]
}

/// `geometry` with every coordinate moved by a uniform draw in
/// `[-largest, largest]` bohr, from `seed`.
pub fn displaced(seed: u64, largest: f64) -> Vec<f64> {
    displace(geometry(), seed, largest)
}

/// `geometry` with the first carbon's two hydrogens turned by `degrees`
/// about the C=C axis, then displaced as [`displaced`] does: off planarity,
/// so that no symmetry zeroes the ground and excited states' coupling.
pub fn twisted(degrees: f64, seed: u64, largest: f64) -> Vec<f64> {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let mut x = geometry();
    for atom in x.chunks_exact_mut(3).skip(2).take(2) {
        let (a, b) = (atom[0], atom[1]);
        atom[0] = cos * a - sin * b;
        atom[1] = sin * a + cos * b;
    }
    displace(x, seed, largest)
}

/// A unit vector of `3 · natom` uniform draws, from `seed`: a direction.
pub fn direction(seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let v: Vec<f64> = (0..3 * problem().symbols.len())
        .map(|_| rng.random_range(-1.0..=1.0))
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

fn displace(x: Vec<f64>, seed: u64, largest: f64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    x.into_iter()
        .map(|x| x + rng.random_range(-largest..=largest))
        .collect()
}
