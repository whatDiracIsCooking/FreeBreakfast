//! `fb_solvation::esp_gradient` (#5672).
//!
//! **(a)** `Σ q_P ∂v_P` at seeded random `D` and `q` against the central
//! difference of `⟨q, v(D)⟩` from `esp`, the points moved rigidly with
//! their atoms, every molecule: 1e-7 of the largest element. The difference
//! is host_scf's five-point one at 1e-3 bohr (#5660: the three-point one
//! truncates at 2e-7 and more on cc-pVDZ's tight core exponents). The
//! points are carried, not rebuilt: the switching function is not in `v`,
//! and a rebuilt surface may keep another set.
//!
//! **Translation**: `Σ_A` of the result is zero, 1e-11 of the largest.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::esp::{aux_set, electronic, nuclear};
use fb_solvation::esp_gradient::potential_gradient;
use fb_solvation::surface::{Options, Surface};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const TRANSLATION_BAR: f64 = 1e-11;
const STEP: f64 = 1e-3;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `test` with coordinate `c` displaced by `t`.
fn displaced(test: &TestMolecule, c: usize, t: f64) -> TestMolecule {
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
    let molecule = Molecule::new(atoms.collect(), 0, 1);
    TestMolecule {
        molecule,
        ..test.clone()
    }
}

#[test]
fn the_contraction_is_the_potentials_derivative() {
    let mut rng = ChaCha8Rng::seed_from_u64(5672);
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
        let mut vector = |n: usize| -> Vec<f64> {
            let mut out = vec![0.0; n];
            out.iter_mut()
                .for_each(|x| *x = rng.random_range(-1.0..1.0));
            out
        };
        let (d, q) = (
            vector((basis.nao_sphe() as usize).pow(2)),
            vector(surface.len()),
        );
        let aux = aux_set(&surface);
        let got = potential_gradient(&test.molecule, &basis, &surface, &aux, &d, &q);

        let want: Vec<f64> = (0..got.len())
            .into_par_iter()
            .map(|c| {
                let at = |t: f64| -> f64 {
                    let moved = displaced(&test, c, t);
                    let mut points = surface.clone();
                    for (r, owner) in points.points.iter_mut().zip(&surface.owners) {
                        if *owner == c / 3 {
                            r[c % 3] += t;
                        }
                    }
                    let electrons = electronic(&moved.basis().unwrap(), &aux_set(&points), &d);
                    let nuclei = nuclear(&moved.molecule, &points);
                    let v = nuclei.iter().zip(&electrons).map(|(n, e)| n + e);
                    v.zip(&q).map(|(v, q)| v * q).sum()
                };
                let near = at(STEP) - at(-STEP);
                let far = at(2.0 * STEP) - at(-2.0 * STEP);
                (8.0 * near - far) / (12.0 * STEP)
            })
            .collect();
        let scale = largest(got.iter().copied());
        let error = largest(got.iter().zip(&want).map(|(g, w)| g - w)) / scale;
        let shift = largest((0..3).map(|k| got.iter().skip(k).step_by(3).sum::<f64>())) / scale;
        println!(
            "{:13} ∂⟨q, v⟩ {error:.1e} of {scale:.3}, translation {shift:.1e}",
            test.name
        );
        assert!(error <= BAR, "{}: {error:e}", test.name);
        assert!(shift <= TRANSLATION_BAR, "{}: {shift:e}", test.name);
    }
}
