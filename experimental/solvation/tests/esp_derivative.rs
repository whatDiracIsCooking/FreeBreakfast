//! `fb_solvation::esp_derivative` (#5914).
//!
//! **(a)** `potential` at a seeded random density against the five-point
//! difference of `esp`'s potential at every point, and `fock` at seeded
//! charges against that of `esp::fock`, every molecule: 1e-7 of the largest
//! element. The step is `esp_gradient`'s 1e-3 bohr, and as there the points
//! are carried with their atoms and not rebuilt.
//!
//! **Contracted**, `Σ_P q_P ∂v_P` is `esp_gradient`'s closed form and
//! `Σ_μν D_μν ∂F_μν` its electronic part, 1e-12 of the largest.
//!
//! **Translation**: the atoms' sum of each element vanishes, 1e-11 of the
//! largest.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::esp::{self, aux_set};
use fb_solvation::esp_derivative;
use fb_solvation::esp_gradient::potential_gradient;
use fb_solvation::surface::{Options, Surface};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const CLOSED_BAR: f64 = 1e-12;
const TRANSLATION_BAR: f64 = 1e-11;
const STEP: f64 = 1e-3;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `test` and `surface` with coordinate `c` displaced by `t`, the points
/// carried with their atom.
fn displaced(test: &TestMolecule, surface: &Surface, c: usize, t: f64) -> (TestMolecule, Surface) {
    let atoms = test.molecule.atoms().iter().enumerate().map(|(i, a)| {
        let mut r = [a.position.x, a.position.y, a.position.z];
        if i == c / 3 {
            r[c % 3] += t;
        }
        let [x, y, z] = r;
        Atom {
            position: Double3 { x, y, z },
            element: a.element,
        }
    });
    let moved = TestMolecule {
        molecule: Molecule::new(atoms.collect(), 0, 1),
        ..test.clone()
    };
    let mut surface = surface.clone();
    for (r, owner) in surface.points.iter_mut().zip(&surface.owners) {
        if *owner == c / 3 {
            r[c % 3] += t;
        }
    }
    (moved, surface)
}

/// `esp`'s potential and Fock term, one after the other.
fn values(test: &TestMolecule, surface: &Surface, d: &[f64], q: &[f64]) -> [Vec<f64>; 2] {
    let (basis, aux) = (test.basis().unwrap(), aux_set(surface));
    let mut v = esp::nuclear(&test.molecule, surface);
    let electrons = esp::electronic(&basis, &aux, d);
    v.iter_mut().zip(&electrons).for_each(|(v, e)| *v += e);
    [v, esp::fock(&basis, &aux, q)]
}

#[test]
fn the_open_forms_are_the_derivatives_and_contract_to_the_closed_one() {
    let mut rng = ChaCha8Rng::seed_from_u64(5914);
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
        let mut vector = |n: usize| -> Vec<f64> {
            let mut out = vec![0.0; n];
            out.iter_mut()
                .for_each(|x| *x = rng.random_range(-1.0..1.0));
            out
        };
        let nao = basis.nao_sphe() as usize;
        let (d, q) = (vector(nao * nao), vector(surface.len()));
        let got = [
            esp_derivative::potential(&test.molecule, &basis, &surface, &d),
            esp_derivative::fock(&basis, &surface, &q),
        ];
        let size = 3 * test.molecule.atoms().len();
        let want: Vec<[Vec<f64>; 2]> = (0..size)
            .into_par_iter()
            .map(|c| {
                let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| {
                    let (moved, points) = displaced(&test, &surface, c, t * STEP);
                    values(&moved, &points, &d, &q)
                });
                [0, 1].map(|i| {
                    let near = p1[i].iter().zip(&m1[i]).map(|(p, m)| 8.0 * (p - m));
                    let far = p2[i].iter().zip(&m2[i]).map(|(p, m)| p - m);
                    near.zip(far)
                        .map(|(n, f)| (n - f) / (12.0 * STEP))
                        .collect()
                })
            })
            .collect();

        let aux = aux_set(&surface);
        let closed = |d: &[f64]| potential_gradient(&test.molecule, &basis, &surface, &aux, d, &q);
        let whole = closed(&d);
        let nuclei = closed(&vec![0.0; nao * nao]);
        let electrons: Vec<f64> = whole.iter().zip(&nuclei).map(|(w, n)| w - n).collect();
        let cases = [("v", &q, whole), ("F", &d, electrons)];
        for (i, (name, other, closed)) in cases.into_iter().enumerate() {
            let vectors: Vec<&[f64]> = got[i].chunks_exact(other.len()).collect();
            let scale = largest(got[i].iter().copied());
            let error =
                largest(vectors.iter().zip(&want).flat_map(|(got, want)| {
                    got.iter().zip(&want[i]).map(|(got, want)| got - want)
                })) / scale;
            let shift = largest((0..3 * other.len()).map(|at| {
                let (k, at) = (at % 3, at / 3);
                vectors.iter().skip(k).step_by(3).map(|x| x[at]).sum()
            })) / scale;
            let contracted = largest(vectors.iter().zip(&closed).map(|(x, c)| dot(x, other) - c))
                / largest(closed.iter().copied());
            println!(
                "{:13} {name} {error:.1e} of {scale:.3}, contracted {contracted:.1e}, translation {shift:.1e}",
                test.name
            );
            assert!(error <= BAR, "{} {name}: {error:e}", test.name);
            assert!(
                contracted <= CLOSED_BAR,
                "{} {name}: {contracted:e}",
                test.name
            );
            assert!(shift <= TRANSLATION_BAR, "{} {name}: {shift:e}", test.name);
        }
    }
}
