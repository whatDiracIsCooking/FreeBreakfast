//! `fb_solvation::surface_derivative` (#5911).
//!
//! The vectors are `surface_gradient`'s, `F_P` times uniform numbers, and so
//! is the difference, five-point at 1e-4 bohr.
//!
//! - **(a)** every open form against the difference of `matrices`' product,
//!   1e-7 of the largest element. S's and K's element P is weighted by
//!   `F_P`, as a left vector would weight it: `∂S_PP b_P` is `u ∂ ln F_P`,
//!   which goes as `1/x`, x the switching argument, and at F = 4e-8 the step
//!   is about a tenth of x. Unweighted, that one point's difference is 1e-3
//!   off on water.
//! - Contracted with a second vector it is `SurfaceGradient`'s closed form,
//!   1e-12 of the largest.
//! - **Translation**: the atoms' sum of each vector vanishes, 1e-11 of the
//!   largest.

use faer::{Mat, MatRef};
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::matrices::{Matrices, Method};
use fb_solvation::surface::{Options, Surface};
use fb_solvation::surface_derivative::SurfaceDerivative;
use fb_solvation::surface_gradient::SurfaceGradient;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const CLOSED_BAR: f64 = 1e-12;
const TRANSLATION_BAR: f64 = 1e-11;
const STEP: f64 = 1e-4;
const EPSILON: f64 = 78.3553;
const METHODS: [Method; 4] = [Method::CPcm, Method::Cosmo, Method::IefPcm, Method::SsVPe];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn apply(m: MatRef<'_, f64>, b: &[f64]) -> Vec<f64> {
    let y = m * MatRef::from_column_major_slice(b, b.len(), 1);
    y.col(0).iter().copied().collect()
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
fn setup(test: &TestMolecule, seed: u64) -> (Surface, Vec<f64>, Vec<f64>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let surface = Surface::new(&test.molecule, &Options::default()).unwrap();
    let mut vector = || -> Vec<f64> {
        let f = surface.switching.iter();
        f.map(|f| f * rng.random_range(-1.0..1.0)).collect()
    };
    let (a, b) = (vector(), vector());
    (surface, a, b)
}

/// Every product with `b`, named.
fn values(molecule: &Molecule, b: &[f64]) -> Vec<(String, Vec<f64>)> {
    let surface = Surface::new(molecule, &Options::default()).unwrap();
    assert_eq!(surface.len(), b.len(), "a displacement moved the kept set");
    let m = Matrices::new(&surface);
    let mut out = vec![
        ("S".to_owned(), apply(m.s.as_ref(), b)),
        ("D".to_owned(), apply(m.d.as_ref(), b)),
        ("Dt".to_owned(), apply(m.d.transpose(), b)),
        ("A".to_owned(), m.a.clone()),
    ];
    for method in METHODS {
        let (k, r): (Mat<f64>, Mat<f64>) = m.k_and_r(method, EPSILON);
        out.push((format!("K {method:?}"), apply(k.as_ref(), b)));
        out.push((format!("Kt {method:?}"), apply(k.transpose(), b)));
        out.push((format!("R {method:?}"), apply(r.as_ref(), b)));
        out.push((format!("Rt {method:?}"), apply(r.transpose(), b)));
    }
    out
}

/// The open forms, in `values`' order.
fn derivatives(molecule: &Molecule, surface: &Surface, b: &[f64]) -> Vec<Vec<f64>> {
    let m = Matrices::new(surface);
    let g = SurfaceDerivative::new(molecule, surface, &Options::default()).unwrap();
    let mut out = vec![g.s(b), g.d(b), g.d_transpose(b), g.area()];
    for method in METHODS {
        out.push(g.k(&m, method, EPSILON, b));
        out.push(g.k_transpose(&m, method, EPSILON, b));
        out.push(g.r(&m, method, EPSILON, b));
        out.push(g.r_transpose(&m, method, EPSILON, b));
    }
    out
}

/// The closed forms `a · (∂M) b`, in `values`' order.
fn contracted(molecule: &Molecule, surface: &Surface, a: &[f64], b: &[f64]) -> Vec<Vec<f64>> {
    let m = Matrices::new(surface);
    let g = SurfaceGradient::new(molecule, surface, &Options::default()).unwrap();
    let mut out = vec![g.s(a, b), g.d(a, b), g.d(b, a), g.area(a)];
    for method in METHODS {
        out.push(g.k(&m, method, EPSILON, a, b));
        out.push(g.k(&m, method, EPSILON, b, a));
        out.push(g.r(&m, method, EPSILON, a, b));
        out.push(g.r(&m, method, EPSILON, b, a));
    }
    out
}

#[test]
fn every_open_form_is_the_derivative_of_the_product() {
    for test in molecules::all().unwrap() {
        let (surface, _, b) = setup(&test, 5911);
        let n = surface.len();
        let got = derivatives(&test.molecule, &surface, &b);
        let points: Vec<_> = (0..3 * test.molecule.atoms().len())
            .into_par_iter()
            .map(|c| {
                [1.0, -1.0, 2.0, -2.0].map(|t| values(&moved(&test.molecule, c, t * STEP), &b))
            })
            .collect();
        for (i, got) in got.iter().enumerate() {
            let name = &points[0][0][i].0;
            let weight = |p: usize| match name.as_bytes()[0] {
                b'S' | b'K' => surface.switching[p],
                _ => 1.0,
            };
            let mut scale: f64 = 0.0;
            let mut error: f64 = 0.0;
            for (got, points) in got.chunks_exact(n).zip(&points) {
                let [p1, m1, p2, m2] = points.each_ref().map(|v| &v[i].1);
                for (p, got) in got.iter().enumerate() {
                    let want = (8.0 * (p1[p] - m1[p]) - (p2[p] - m2[p])) / (12.0 * STEP);
                    scale = scale.max((weight(p) * got).abs());
                    error = error.max((weight(p) * (got - want)).abs());
                }
            }
            println!("{:13} {name:10} {error:.1e} of {scale:.3}", test.name);
            assert!(error <= BAR * scale, "{} {name}: {error:e}", test.name);
            let zero = name.starts_with('R') && (name.ends_with("CPcm") || name.ends_with("Cosmo"));
            assert_eq!(scale == 0.0, zero, "{} {name}", test.name);
        }
    }
}

#[test]
fn contracted_it_is_the_closed_form_and_the_atoms_sum_to_zero() {
    for test in molecules::all().unwrap() {
        let (surface, a, b) = setup(&test, 59_110);
        let n = surface.len();
        let open = derivatives(&test.molecule, &surface, &b);
        let closed = contracted(&test.molecule, &surface, &a, &b);
        for (i, (open, closed)) in open.iter().zip(&closed).enumerate() {
            let vectors: Vec<&[f64]> = open.chunks_exact(n).collect();
            let scale = largest(closed.iter().copied());
            let error = largest(
                vectors
                    .iter()
                    .zip(closed)
                    .map(|(x, want)| dot(&a, x) - want),
            );
            let size = largest(open.iter().copied());
            let shift = largest((0..3 * n).map(|kp| {
                let atoms = vectors.iter().skip(kp / n).step_by(3);
                atoms.map(|x| x[kp % n]).sum::<f64>()
            }));
            println!(
                "{:13} {i:2} closed {error:.1e} of {scale:.3}  translation {shift:.1e} of {size:.3}",
                test.name
            );
            assert!(error <= CLOSED_BAR * scale, "{} {i}: {error:e}", test.name);
            assert!(
                shift <= TRANSLATION_BAR * size,
                "{} {i}: {shift:e}",
                test.name
            );
        }
    }
}
