//! `fb_solvation::surface_hessian` (#5912).
//!
//! **(a)** Each matrix against the five-point difference of
//! `SurfaceGradient`'s contraction, 1e-6 of the largest element. The seeded
//! random vectors are `F_P` times uniform numbers, for `surface_gradient`'s
//! reason. The step is 2.5e-5 bohr, not its 1e-4: at the smallest F (4e-8 on
//! water) 1e-4 is a tenth of the switching argument, over which `∂(1/F)`
//! has no five-point difference. S on water is 3.9e-6 off there, 2.3e-7 at
//! half the step and 1.4e-8 at a quarter, the rule's fourth order.
//!
//! **Symmetry and translation**, 1e-10 of the largest.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules;
use fb_solvation::surface::{Options, Surface};
use fb_solvation::surface_gradient::SurfaceGradient;
use fb_solvation::surface_hessian::SurfaceHessian;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-6;
const INVARIANCE_BAR: f64 = 1e-10;
const STEP: f64 = 2.5e-5;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `molecule` with coordinate `c` moved by `by` bohr.
fn moved(molecule: &Molecule, c: usize, by: f64) -> Molecule {
    let atoms = molecule.atoms().iter().enumerate().map(|(i, a)| {
        let mut r = [a.position.x, a.position.y, a.position.z];
        if i == c / 3 {
            r[c % 3] += by;
        }
        let [x, y, z] = r;
        Atom {
            position: Double3 { x, y, z },
            element: a.element,
        }
    });
    Molecule::new(atoms.collect(), molecule.charge(), molecule.multiplicity())
}

/// The surface and two seeded vectors `F_P u_P`.
fn setup(molecule: &Molecule, seed: u64) -> (Surface, Vec<f64>, Vec<f64>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let surface = Surface::new(molecule, &Options::default()).unwrap();
    let mut vector = || -> Vec<f64> {
        let f = surface.switching.iter();
        f.map(|f| f * rng.random_range(-1.0..1.0)).collect()
    };
    let (a, b) = (vector(), vector());
    (surface, a, b)
}

/// The five-point difference of `gradient` in every coordinate, row by row.
fn difference(molecule: &Molecule, gradient: impl Fn(&Molecule) -> Vec<f64> + Sync) -> Vec<f64> {
    let rows: Vec<Vec<f64>> = (0..3 * molecule.atoms().len())
        .into_par_iter()
        .map(|c| {
            let [p1, m1, p2, m2] =
                [1.0, -1.0, 2.0, -2.0].map(|t| gradient(&moved(molecule, c, t * STEP)));
            (0..p1.len())
                .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * STEP))
                .collect()
        })
        .collect();
    rows.concat()
}

/// `got` against its difference, its transpose and its rows' sums over the
/// atoms.
fn check(name: &str, got: &[f64], want: &[f64]) {
    let size = got.len().isqrt();
    let scale = largest(got.iter().copied());
    let error = largest(got.iter().zip(want).map(|(got, want)| got - want)) / scale;
    let skew = largest((0..got.len()).map(|i| got[i] - got[i % size * size + i / size])) / scale;
    let shift = largest(
        got.chunks_exact(size)
            .flat_map(|row| [0, 1, 2].map(|k| row.iter().skip(k).step_by(3).sum::<f64>())),
    ) / scale;
    println!("{name:16} {error:.1e} of {scale:.3}  asymmetry {skew:.1e}  translation {shift:.1e}");
    assert!(error <= BAR, "{name}: {error:e}");
    assert!(skew <= INVARIANCE_BAR, "{name}: asymmetry {skew:e}");
    assert!(shift <= INVARIANCE_BAR, "{name}: translation {shift:e}");
}

#[test]
fn both_are_the_gradients_derivative_symmetric_and_translation_invariant() {
    for test in molecules::all().unwrap() {
        let options = Options::default();
        let (surface, a, b) = setup(&test.molecule, 5912);
        let hessian = SurfaceHessian::new(&test.molecule, &surface, &options).unwrap();
        let want = |of: &(dyn Fn(&SurfaceGradient<'_>) -> Vec<f64> + Sync)| {
            difference(&test.molecule, |molecule| {
                let surface = Surface::new(molecule, &options).unwrap();
                assert_eq!(surface.len(), a.len(), "a displacement moved the kept set");
                of(&SurfaceGradient::new(molecule, &surface, &options).unwrap())
            })
        };
        let name = &test.name;
        check(
            &format!("{name} S"),
            &hessian.s(&a, &b),
            &want(&|g| g.s(&a, &b)),
        );
        check(
            &format!("{name} A"),
            &hessian.area(&a),
            &want(&|g| g.area(&a)),
        );
    }
}
