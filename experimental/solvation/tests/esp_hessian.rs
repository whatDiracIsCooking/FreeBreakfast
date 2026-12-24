//! `fb_solvation::esp_hessian` (#5915).
//!
//! **(a)** `Σ q_P ∂²v_P` at seeded random `D` and `q` against the five-point
//! difference at 1e-3 bohr of `esp_gradient::potential_gradient`, the points
//! carried with their atoms, every molecule: 1e-7 of the largest element.
//! The nuclei's part alone against the difference of
//! `esp_derivative::nuclear` contracted with `q`: 1e-9 of its largest.
//!
//! **Symmetry and translation**, 1e-10 of the largest.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::esp::aux_set;
use fb_solvation::esp_derivative;
use fb_solvation::esp_gradient::potential_gradient;
use fb_solvation::esp_hessian;
use fb_solvation::surface::{Options, Surface};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const NUCLEAR_BAR: f64 = 1e-9;
const INVARIANCE_BAR: f64 = 1e-10;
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

/// `got` against its difference `want` of rows, its transpose and its rows'
/// sums over the atoms.
fn check(name: &str, got: &[f64], want: &[Vec<f64>], bar: f64) {
    let size = want.len();
    let scale = largest(got.iter().copied());
    let error = largest(got.iter().zip(want.iter().flatten()).map(|(g, w)| g - w)) / scale;
    let skew = largest((0..got.len()).map(|i| got[i] - got[i % size * size + i / size])) / scale;
    let shift = largest(
        got.chunks_exact(size)
            .flat_map(|row| [0, 1, 2].map(|k| row.iter().skip(k).step_by(3).sum::<f64>())),
    ) / scale;
    println!("{name:20} {error:.1e} of {scale:.3}  asymmetry {skew:.1e}  translation {shift:.1e}");
    assert!(error <= bar, "{name}: {error:e}");
    assert!(skew <= INVARIANCE_BAR, "{name}: asymmetry {skew:e}");
    assert!(shift <= INVARIANCE_BAR, "{name}: translation {shift:e}");
}

#[test]
fn the_hessian_is_the_gradients_derivative_symmetric_and_translation_invariant() {
    let mut rng = ChaCha8Rng::seed_from_u64(5915);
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
        // The whole gradient, then the nuclei's part.
        let gradients = |c: usize, t: f64| -> [Vec<f64>; 2] {
            let moved = displaced(&test, c, t);
            let mut points = surface.clone();
            for (r, owner) in points.points.iter_mut().zip(&surface.owners) {
                if *owner == c / 3 {
                    r[c % 3] += t;
                }
            }
            let (molecule, aux) = (&moved.molecule, aux_set(&points));
            let nuclei = esp_derivative::nuclear(molecule, &points);
            let nuclei = nuclei.chunks_exact(q.len());
            [
                potential_gradient(molecule, &moved.basis().unwrap(), &points, &aux, &d, &q),
                nuclei
                    .map(|x| x.iter().zip(&q).map(|(x, q)| x * q).sum())
                    .collect(),
            ]
        };
        let rows: Vec<[Vec<f64>; 2]> = (0..3 * test.molecule.atoms().len())
            .into_par_iter()
            .map(|c| {
                let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| gradients(c, t * STEP));
                [0, 1].map(|i| {
                    let near = p1[i].iter().zip(&m1[i]).map(|(p, m)| 8.0 * (p - m));
                    let far = p2[i].iter().zip(&m2[i]).map(|(p, m)| p - m);
                    near.zip(far)
                        .map(|(n, f)| (n - f) / (12.0 * STEP))
                        .collect()
                })
            })
            .collect();
        let want = |i: usize| -> Vec<Vec<f64>> { rows.iter().map(|x| x[i].clone()).collect() };
        let whole = esp_hessian::potential_hessian(&test.molecule, &basis, &surface, &d, &q);
        check(&test.name, &whole, &want(0), BAR);
        let nuclei = esp_hessian::nuclear(&test.molecule, &surface, &q);
        check(
            &format!("{} nuclei", test.name),
            &nuclei,
            &want(1),
            NUCLEAR_BAR,
        );
    }
}
