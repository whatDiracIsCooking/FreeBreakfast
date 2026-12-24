//! `fb_solvation::hessian` (#5916).
//!
//! - **(a)** At a seeded random symmetric density in water, against the
//!   five-point difference of `gradient::solvent_gradient` at the same
//!   density: 1e-6 hartree/bohr². Every method on water and H2S, and
//!   IEF-PCM on formaldehyde: a case is `12 natoms` gradients.
//! - Symmetry and translation there, 1e-9 hartree/bohr².
//! - At the converged solvated densities, every method and solvent, against
//!   PySCF's three pieces: 1e-7 hartree/bohr².

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_solvation::energy::Pcm;
use fb_solvation::gradient::solvent_gradient;
use fb_solvation::hessian::solvent_hessian;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::surface::Options;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const BAR: f64 = 1e-6;
const INVARIANCE_BAR: f64 = 1e-9;
const REFERENCE_BAR: f64 = 1e-7;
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
    let mut rng = ChaCha8Rng::seed_from_u64(5916);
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

/// The largest asymmetry and the largest row sum over the atoms.
fn invariance(h: &[f64]) -> (f64, f64) {
    let size = h.len().isqrt();
    let skew = largest((0..h.len()).map(|i| h[i] - h[i % size * size + i / size]));
    let rows = h.chunks_exact(size);
    let shift =
        largest(rows.flat_map(|row| [0, 1, 2].map(|k| row.iter().skip(k).step_by(3).sum::<f64>())));
    (skew, shift)
}

fn check_difference(name: &str, methods: &[(&str, Method)]) {
    let water = &reference::solvents().unwrap()[0];
    assert_eq!(water.name, "water");
    let test = molecules::load(name).unwrap();
    let d = seeded_density(test.basis().unwrap().nao_sphe() as usize);
    for (key, method) in methods {
        let here = pcm(&test, *method, water.epsilon);
        let got = solvent_hessian(&here, &d).unwrap();
        let size = got.len().isqrt();
        let want: Vec<Vec<f64>> = (0..size)
            .into_par_iter()
            .map(|c| {
                let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| {
                    let moved = pcm(&displaced(&test, c, t * STEP), *method, water.epsilon);
                    let (points, kept) = (moved.surface.len(), here.surface.len());
                    assert_eq!(points, kept, "a displacement moved the kept set");
                    solvent_gradient(&moved, &d).unwrap()
                });
                (0..size)
                    .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * STEP))
                    .collect()
            })
            .collect();
        let error = largest(got.iter().zip(want.iter().flatten()).map(|(g, w)| g - w));
        let (skew, shift) = invariance(&got);
        println!(
            "{name:13} {key:7} {error:.1e} of {:.3}, asymmetry {skew:.1e}, translation {shift:.1e}",
            largest(got.iter().copied())
        );
        assert!(error <= BAR, "{name} {key}: {error:e}");
        assert!(skew <= INVARIANCE_BAR, "{name} {key}: asymmetry {skew:e}");
        assert!(
            shift <= INVARIANCE_BAR,
            "{name} {key}: translation {shift:e}"
        );
    }
}

#[test]
fn the_hessian_is_the_gradients_derivative_water() {
    check_difference("water", &METHODS);
}

#[test]
fn the_hessian_is_the_gradients_derivative_h2s() {
    check_difference("h2s", &METHODS);
}

#[test]
fn the_hessian_is_the_gradients_derivative_formaldehyde() {
    check_difference("formaldehyde", &METHODS[1..2]);
}

#[test]
fn at_the_converged_densities_it_matches_pyscf() {
    for test in molecules::all().unwrap() {
        let golden = reference::read_json(&format!("hessian/{}.json", test.name)).unwrap();
        for (key, method) in METHODS {
            for solvent in reference::solvents().unwrap() {
                let case = format!("{key}_{}", solvent.name);
                let d = reference::read_reference(&format!("scf/{}_{case}_d", test.name)).unwrap();
                let got = solvent_hessian(&pcm(&test, method, solvent.epsilon), &d.data).unwrap();
                let size = got.len().isqrt();
                let golden = &golden[&case];
                let error = largest(
                    (0..got.len()).map(|i| got[i] - golden[i / size][i % size].as_f64().unwrap()),
                );
                let scale = largest(got.iter().copied());
                println!("{:13} {case:14} {error:.1e} of {scale:.5}", test.name);
                assert!(error <= REFERENCE_BAR, "{} {case}: {error:e}", test.name);
            }
        }
    }
}
