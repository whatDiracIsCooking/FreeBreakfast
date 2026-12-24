//! `fb_solvation::fock_derivative` (#5918).
//!
//! - **(a)** At a seeded random symmetric density, every molecule, the three
//!   methods in water, against the five-point difference at 1e-4 bohr of
//!   `Pcm::term`'s Fock matrix at the same density, the surface and the
//!   basis moving: 1e-7 of the largest element.
//! - At the converged solvated densities, every method and solvent, against
//!   PySCF's `analytical_grad_vmat`: 1e-8 of the largest.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::primitives::lower_index;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::energy::Pcm;
use fb_solvation::fock_derivative::fock_derivative;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::surface::Options;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const REFERENCE_BAR: f64 = 1e-8;
const STEP: f64 = 1e-4;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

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
    TestMolecule {
        molecule: Molecule::new(atoms.collect(), 0, 1),
        ..test.clone()
    }
}

fn seeded_density(nao: usize) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(5918);
    let mut d = vec![0.0; nao * nao];
    for mu in 0..nao {
        for nu in 0..=mu {
            let x = rng.random_range(-1.0..1.0);
            d[mu + nao * nu] = x;
            d[nu + nao * mu] = x;
        }
    }
    d
}

fn pcm(test: &TestMolecule, method: Method, epsilon: f64) -> Pcm {
    let basis = test.basis().unwrap();
    Pcm::new(&test.molecule, &basis, method, epsilon, &Options::default()).unwrap()
}

#[test]
fn it_is_the_fock_terms_derivative() {
    let water = &reference::solvents().unwrap()[0];
    assert_eq!(water.name, "water");
    for test in molecules::all().unwrap() {
        let d = seeded_density(test.basis().unwrap().nao_sphe() as usize);
        for (name, method) in METHODS {
            let here = pcm(&test, method, water.epsilon);
            let got = fock_derivative(&here, &d).unwrap();
            let scale = largest(got.iter().copied());
            let errors: Vec<f64> = got
                .par_chunks_exact(d.len())
                .enumerate()
                .map(|(c, got)| {
                    let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| {
                        let moved = pcm(&displaced(&test, c, t * STEP), method, water.epsilon);
                        let (points, kept) = (moved.surface.len(), here.surface.len());
                        assert_eq!(points, kept, "a displacement moved the kept set");
                        moved.term(&d).0
                    });
                    largest((0..got.len()).map(|i| {
                        let near = 8.0 * (p1[i] - m1[i]);
                        got[i] - (near - (p2[i] - m2[i])) / (12.0 * STEP)
                    }))
                })
                .collect();
            let error = largest(errors) / scale;
            println!("{:13} {name:7} {error:.1e} of {scale:.3}", test.name);
            assert!(error <= BAR, "{} {name}: {error:e}", test.name);
        }
    }
}

#[test]
fn at_the_converged_densities_it_matches_pyscf() {
    for test in molecules::all().unwrap() {
        for (key, method) in METHODS {
            for solvent in reference::solvents().unwrap() {
                let case = format!("{}_{key}_{}", test.name, solvent.name);
                let d = reference::read_reference(&format!("scf/{case}_d")).unwrap();
                let golden = reference::read_reference(&format!("fock_derivative/{case}"));
                let golden = golden.unwrap().data;
                let nao = test.basis().unwrap().nao_sphe() as usize;
                let got = fock_derivative(&pcm(&test, method, solvent.epsilon), &d.data).unwrap();
                let pairs = lower_index(nao, 0);
                assert_eq!(golden.len() * nao * nao, got.len() * pairs);
                let scale = largest(got.iter().copied());
                let coordinates = got.chunks_exact(nao * nao).zip(golden.chunks_exact(pairs));
                let error = largest(coordinates.flat_map(|(got, golden)| {
                    (0..nao * nao).map(|i| {
                        let (mu, nu) = (i % nao, i / nao);
                        got[i] - golden[lower_index(mu.max(nu), mu.min(nu))]
                    })
                })) / scale;
                println!("{case:27} {error:.1e} of {scale:.4}");
                assert!(error <= REFERENCE_BAR, "{case}: {error:e}");
            }
        }
    }
}
