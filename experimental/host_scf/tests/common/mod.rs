//! What the gradients' tests share: a displaced molecule, the central
//! difference of an energy over every coordinate, and the invariances.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::TestMolecule;
use rayon::prelude::*;

/// The displacement, bohr.
pub const STEP: f64 = 1e-3;

pub fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `max |a − b|`.
pub fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

/// `test` with coordinate `3 A + k` moved by `by` bohr.
pub fn displaced(test: &TestMolecule, coordinate: usize, by: f64) -> TestMolecule {
    let mut atoms: Vec<Atom> = test.molecule.atoms().to_vec();
    let r = atoms[coordinate / 3].position;
    let mut r = [r.x, r.y, r.z];
    r[coordinate % 3] += by;
    let [x, y, z] = r;
    atoms[coordinate / 3].position = Double3 { x, y, z };
    let (charge, multiplicity) = (test.molecule.charge(), test.molecule.multiplicity());
    TestMolecule {
        molecule: Molecule::new(atoms, charge, multiplicity),
        ..test.clone()
    }
}

/// The central differences of `energy` at [`STEP`] over every coordinate:
/// the five-point one and, for its truncation, the three-point one.
pub fn differences(
    test: &TestMolecule,
    energy: impl Fn(&TestMolecule) -> f64 + Sync,
) -> (Vec<f64>, Vec<f64>) {
    (0..3 * test.molecule.atoms().len())
        .into_par_iter()
        .map(|c| {
            let at = |t: f64| energy(&displaced(test, c, t * STEP));
            let (near, far) = (at(1.0) - at(-1.0), at(2.0) - at(-2.0));
            ((8.0 * near - far) / (12.0 * STEP), near / (2.0 * STEP))
        })
        .unzip()
}

/// The largest component of the net force and of the net torque
/// `Σ_A R_A × g_A`: the energy's change under a translation and under an
/// infinitesimal rotation.
#[allow(
    dead_code,
    reason = "not every gradient's test has an isolated molecule"
)]
pub fn force_and_torque(molecule: &Molecule, gradient: &[f64]) -> (f64, f64) {
    let (mut force, mut torque) = ([0.0; 3], [0.0; 3]);
    for (atom, g) in molecule.atoms().iter().zip(gradient.as_chunks::<3>().0) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            force[k] += g[k];
            torque[k] += r[i] * g[j] - r[j] * g[i];
        }
    }
    (largest(force), largest(torque))
}
