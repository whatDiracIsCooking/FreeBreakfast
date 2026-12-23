//! `fb_solvation::surface_gradient` (#5671).
//!
//! **(a)** Each contraction against the central difference of `matrices`'
//! output contracted the same way, every molecule and method: 1e-7 of the
//! largest element.
//!
//! - The seeded random vectors are `F_P` times uniform numbers, as a surface
//!   charge vanishes with `F_P`. S's diagonal is `1/F_P`: with unscaled
//!   vectors a point at F = 3e-8 alone is the whole contraction (5e11 on
//!   water), and its `1/x³` has no finite difference at any usable step.
//! - The difference is the five-point one at 1e-4 bohr. The switching
//!   function is a quintic of width `R_sw`, 0.5 to 0.9 bohr, whose third
//!   derivative jumps where it leaves 0 and reaches 1: the three-point one
//!   at 1e-3 bohr is 4e-6 to 2e-4 off here, and its displacements drop or
//!   add a point on water and formaldehyde. None does at this step, which
//!   is asserted.
//!
//! **Translation and rotation**, 1e-11 of the largest element. The Lebedev
//! directions are fixed in the laboratory, so turning the atoms alone is no
//! symmetry of a discretized cavity and `Σ R_A × g_A` is not zero (printed);
//! turning the atoms and the points together is, and the gradient turns with
//! them.

use faer::MatRef;
use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::matrices::{Matrices, Method};
use fb_solvation::surface::{Options, Surface};
use fb_solvation::surface_gradient::SurfaceGradient;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const INVARIANCE_BAR: f64 = 1e-11;
const STEP: f64 = 1e-4;
const EPSILON: f64 = 78.3553;
const NAMES: [&str; 8] = [
    "S",
    "D",
    "A",
    "K C-PCM",
    "K IEF",
    "K SS(V)PE",
    "R IEF",
    "R SS(V)PE",
];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn bilinear(a: &[f64], m: MatRef<'_, f64>, b: &[f64]) -> f64 {
    let y = m * MatRef::from_column_major_slice(b, b.len(), 1);
    a.iter().enumerate().map(|(p, a)| a * y[(p, 0)]).sum()
}

fn moved(molecule: &Molecule, place: impl Fn(usize, [f64; 3]) -> [f64; 3]) -> Molecule {
    let atoms = molecule.atoms().iter().enumerate().map(|(i, a)| {
        let [x, y, z] = place(i, [a.position.x, a.position.y, a.position.z]);
        Atom {
            position: Double3 { x, y, z },
            element: a.element,
        }
    });
    Molecule::new(atoms.collect(), molecule.charge(), molecule.multiplicity())
}

/// The eight contractions, in `NAMES`' order.
fn values(molecule: &Molecule, a: &[f64], b: &[f64]) -> Vec<f64> {
    let surface = Surface::new(molecule, &Options::default()).unwrap();
    assert_eq!(surface.len(), a.len(), "a displacement moved the kept set");
    let m = Matrices::new(&surface);
    let (kc, _) = m.k_and_r(Method::CPcm, EPSILON);
    let (ki, ri) = m.k_and_r(Method::IefPcm, EPSILON);
    let (ks, rs) = m.k_and_r(Method::SsVPe, EPSILON);
    let area = a.iter().zip(&m.a).map(|(a, x)| a * x).sum();
    let mut out = vec![bilinear(a, m.s.as_ref(), b), bilinear(a, m.d.as_ref(), b)];
    out.push(area);
    out.extend([kc, ki, ks, ri, rs].map(|m| bilinear(a, m.as_ref(), b)));
    out
}

fn gradients(molecule: &Molecule, surface: &Surface, a: &[f64], b: &[f64]) -> Vec<Vec<f64>> {
    let m = Matrices::new(surface);
    let g = SurfaceGradient::new(molecule, surface, &Options::default()).unwrap();
    vec![
        g.s(a, b),
        g.d(a, b),
        g.area(a),
        g.k(&m, Method::CPcm, EPSILON, a, b),
        g.k(&m, Method::IefPcm, EPSILON, a, b),
        g.k(&m, Method::SsVPe, EPSILON, a, b),
        g.r(&m, Method::IefPcm, EPSILON, a, b),
        g.r(&m, Method::SsVPe, EPSILON, a, b),
    ]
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

#[test]
fn every_contraction_is_the_matrices_derivative() {
    for test in molecules::all().unwrap() {
        let (surface, a, b) = setup(&test, 5671);
        let got = gradients(&test.molecule, &surface, &a, &b);
        let size = 3 * test.molecule.atoms().len();
        let want: Vec<Vec<f64>> = (0..size)
            .into_par_iter()
            .map(|c| {
                let at = |t: f64| {
                    let molecule = moved(&test.molecule, |atom, mut r| {
                        if atom == c / 3 {
                            r[c % 3] += t * STEP;
                        }
                        r
                    });
                    values(&molecule, &a, &b)
                };
                let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
                (0..NAMES.len())
                    .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * STEP))
                    .collect()
            })
            .collect();
        for (i, name) in NAMES.iter().enumerate() {
            let scale = largest(got[i].iter().copied());
            let error = largest((0..size).map(|c| got[i][c] - want[c][i])) / scale;
            println!("{:13} {name:10} {error:.1e} of {scale:.3}", test.name);
            assert!(error <= BAR, "{} {name}: {error:e}", test.name);
        }
    }
}

/// A turn by z-y-z Euler angles.
fn rotation() -> [[f64; 3]; 3] {
    let ((sa, ca), (sb, cb), (sc, cc)) = (0.7_f64.sin_cos(), 1.1_f64.sin_cos(), 2.3_f64.sin_cos());
    [
        [ca * cb * cc - sa * sc, -ca * cb * sc - sa * cc, ca * sb],
        [sa * cb * cc + ca * sc, -sa * cb * sc + ca * cc, sa * sb],
        [-sb * cc, sb * sc, cb],
    ]
}

fn turn(q: &[[f64; 3]; 3], r: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| (0..3).map(|j| q[i][j] * r[j]).sum())
}

#[test]
fn every_contraction_is_translation_and_rotation_invariant() {
    let q = rotation();
    for test in molecules::all().unwrap() {
        let (surface, a, b) = setup(&test, 56_710);
        let got = gradients(&test.molecule, &surface, &a, &b);
        let turned_molecule = moved(&test.molecule, |_, r| turn(&q, r));
        let mut turned = surface.clone();
        for r in turned.points.iter_mut().chain(&mut turned.normals) {
            *r = turn(&q, *r);
        }
        let turned = gradients(&turned_molecule, &turned, &a, &b);
        for (i, name) in NAMES.iter().enumerate() {
            let scale = largest(got[i].iter().copied());
            let atoms = got[i].as_chunks::<3>().0;
            let shift = largest([0, 1, 2].map(|k| atoms.iter().map(|g| g[k]).sum::<f64>())) / scale;
            let pairs = atoms.iter().zip(turned[i].as_chunks::<3>().0);
            let spin = largest(pairs.flat_map(|(g, t)| {
                let g = turn(&q, *g);
                [0, 1, 2].map(|k| g[k] - t[k])
            })) / scale;
            let torque = [0, 1, 2].map(|k| {
                let (l, m) = ((k + 1) % 3, (k + 2) % 3);
                let atoms = atoms.iter().zip(test.molecule.atoms());
                atoms
                    .map(|(g, atom)| {
                        let r = [atom.position.x, atom.position.y, atom.position.z];
                        r[l] * g[m] - r[m] * g[l]
                    })
                    .sum::<f64>()
            });
            println!(
                "{:13} {name:10} translation {shift:.1e}  rotation {spin:.1e}  \
                 (atoms alone: torque {:.1e})",
                test.name,
                largest(torque) / scale
            );
            assert!(shift.max(spin) <= INVARIANCE_BAR, "{} {name}", test.name);
        }
    }
}
