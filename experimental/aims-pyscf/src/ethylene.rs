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
        charge: 0,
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

/// `geometry` bent toward the twisted-pyramidalised S0/S1 intersection:
/// the first carbon's two hydrogens turned by `twist` degrees about the
/// C=C axis (as [`twisted`]), and the second carbon's two hydrogens turned
/// by `pyramidalisation` degrees about the y axis through that carbon,
/// toward +x, so that the second CH2 folds out of its plane. At `twist` 90
/// the molecule keeps one mirror plane (xz), across which the two states'
/// coupling is odd: SA-2-CASSCF(2,2)/6-31G* crosses there near a
/// pyramidalisation of 114° (README, "Spawning on ethylene").
pub fn pyramidalised(twist: f64, pyramidalisation: f64) -> Vec<f64> {
    let (sin, cos) = twist.to_radians().sin_cos();
    let mut x = geometry();
    for atom in x.chunks_exact_mut(3).skip(2).take(2) {
        let (a, b) = (atom[0], atom[1]);
        atom[0] = cos * a - sin * b;
        atom[1] = sin * a + cos * b;
    }
    let (sin, cos) = pyramidalisation.to_radians().sin_cos();
    let carbon = [x[3], x[4], x[5]];
    for atom in x.chunks_exact_mut(3).skip(4) {
        let (rx, rz) = (atom[0] - carbon[0], atom[2] - carbon[2]);
        atom[0] = carbon[0] + cos * rx - sin * rz;
        atom[2] = carbon[2] + sin * rx + cos * rz;
    }
    x
}

/// `x` turned rigidly by `degrees` about the axis `axis` through the origin.
///
/// # Panics
///
/// If `axis` is not 3 long.
pub fn turned(x: &[f64], axis: &[f64], degrees: f64) -> Vec<f64> {
    let [a, b, c] = axis else {
        panic!("an axis of {} components", axis.len());
    };
    let norm = (a * a + b * b + c * c).sqrt();
    let (sin, cos) = degrees.to_radians().sin_cos();
    let n = [a / norm, b / norm, c / norm];
    x.chunks_exact(3)
        .flat_map(|r| {
            let along: f64 = n.iter().zip(r).map(|(n, r)| n * r).sum();
            [0, 1, 2].map(|k| {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                let cross = n[i] * r[j] - n[j] * r[i];
                cos * r[k] + sin * cross + (1.0 - cos) * along * n[k]
            })
        })
        .collect()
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
