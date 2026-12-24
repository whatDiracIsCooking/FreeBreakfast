//! The frame the Lebedev directions are in (#5924): [`Options::frame`] turned
//! together with a molecule, which is an exact symmetry of the cavity, and
//! the range of a number over the molecule's orientations in a fixed frame,
//! which turning the atoms alone, no symmetry, leaves nonzero.
//!
//! A rotation is its matrix row by row, applied to column vectors.

use contracts::debug_requires;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::error_handling::Result;
use fb_core::lt;
use fb_core::types::Double3;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::surface::Options;

/// How far `u uᵀ` and `det u` of a rotation may be from one.
const ROTATION_TOLERANCE: f64 = 1e-12;

/// `molecule`'s atoms, about the origin, and `options`' frame, both turned by
/// `u`: the same cavity, turned.
#[debug_requires(is_rotation(&u), "u is a rotation")]
#[must_use]
pub fn turned(molecule: &Molecule, options: &Options, u: [[f64; 3]; 3]) -> (Molecule, Options) {
    let atoms = molecule.atoms().iter().map(|atom| {
        let r = atom.position;
        let [x, y, z] = turn(&u, [r.x, r.y, r.z]);
        Atom {
            position: Double3 { x, y, z },
            element: atom.element,
        }
    });
    let options = Options {
        frame: product(&u, &options.frame),
        ..options.clone()
    };
    let molecule = Molecule::new(atoms.collect(), molecule.charge(), molecule.multiplicity());
    (molecule, options)
}

/// `count` rotations drawn uniformly over SO(3) from `seed`.
#[must_use]
pub fn rotations(count: usize, seed: u64) -> Vec<[[f64; 3]; 3]> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count).map(|_| rotation(&mut rng)).collect()
}

/// A number over a set of orientations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    /// The smallest.
    pub lowest: f64,
    /// The largest.
    pub highest: f64,
    /// The root mean square deviation from the mean.
    pub deviation: f64,
}

/// The spread of `number` over the molecule turned by [`rotations`]`(count,
/// seed)` in `options`' frame.
///
/// The molecule turned by `u` in the frame `F` is, by [`turned`]'s symmetry,
/// the molecule at rest in `uᵀ F`, so `number` is called with the options of
/// the latter and keeps its molecule, basis and density as they are.
///
/// # Errors
///
/// `number`'s.
#[debug_requires(lt!(0, count), "there is an orientation")]
pub fn spread(
    options: &Options,
    count: usize,
    seed: u64,
    mut number: impl FnMut(&Options) -> Result<f64>,
) -> Result<Spread> {
    let mut values = Vec::with_capacity(count);
    for u in rotations(count, seed) {
        values.push(number(&Options {
            frame: product(&transpose(&u), &options.frame),
            ..options.clone()
        })?);
    }
    #[expect(clippy::cast_precision_loss, reason = "a count of orientations")]
    let n = count as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    Ok(Spread {
        lowest: values.iter().copied().fold(f64::INFINITY, f64::min),
        highest: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        deviation: variance.sqrt(),
    })
}

/// `u r`.
#[must_use]
pub fn turn(u: &[[f64; 3]; 3], r: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| u[k][0] * r[0] + u[k][1] * r[1] + u[k][2] * r[2])
}

/// Whether `u uᵀ = 1` and `det u = 1`.
pub(crate) fn is_rotation(u: &[[f64; 3]; 3]) -> bool {
    let square = product(u, &transpose(u));
    let one = |i, j| if i == j { 1.0 } else { 0.0 };
    let orthogonal =
        (0..3).all(|i| (0..3).all(|j| (square[i][j] - one(i, j)).abs() <= ROTATION_TOLERANCE));
    let cross = |i: usize, j: usize| u[1][i] * u[2][j] - u[1][j] * u[2][i];
    let det = u[0][0] * cross(1, 2) + u[0][1] * cross(2, 0) + u[0][2] * cross(0, 1);
    orthogonal && (det - 1.0).abs() <= ROTATION_TOLERANCE
}

/// `a b`.
fn product(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    a.map(|row| [0, 1, 2].map(|j| row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]))
}

fn transpose(u: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| u[j][i]))
}

/// The rotation of a quaternion uniform on the 3-sphere, by rejection from
/// the cube around it.
fn rotation(rng: &mut ChaCha8Rng) -> [[f64; 3]; 3] {
    let [w, x, y, z] = loop {
        let q = [(); 4].map(|()| rng.random_range(-1.0..1.0));
        let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        if (0.1..=1.0).contains(&norm) {
            break q.map(|x| x / norm);
        }
    };
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}
