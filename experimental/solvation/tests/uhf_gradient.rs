//! `fb_solvation::uhf_gradient` (#5920), at SCFs converged to 1e-10:
//!
//! - **(a)** triplet methylene and the OH radical in water, IEF-PCM and
//!   C-PCM, against the central difference of the solvated UHF's energy, the
//!   surface, its equations and the SCF redone at each displacement:
//!   1e-7 hartree/bohr. `tests/total_gradient.rs`' five-point difference, of
//!   displacements of 5e-4 and 1e-3 bohr, none of which moves a point in or
//!   out of the kept set (asserted);
//! - every method and solvent against PySCF's total gradient
//!   (`reference/uhf_gradient.py`): 1e-7 hartree/bohr;
//! - water at a singlet against `scf::solvated_gradient`: 1e-9.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::{Matrices, Method, Solver};
use fb_solvation::reference;
use fb_solvation::scf::{solvated_gradient, solvated_rhf};
use fb_solvation::surface::Options;
use fb_solvation::uhf::{SolvatedUhf, solvated_uhf};
use fb_solvation::uhf_gradient::solvated_uhf_gradient;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const SINGLET_BAR: f64 = 1e-9;
/// Bohr; the difference reads it once and twice.
const STEP: f64 = 5e-4;

type Case = (String, Method, f64);

/// Every method and solvent, by the golden's key.
fn cases() -> Vec<Case> {
    let methods = [
        ("cpcm", Method::CPcm),
        ("iefpcm", Method::IefPcm),
        ("ssvpe", Method::SsVPe),
    ];
    let mut out = Vec::new();
    for (key, method) in methods {
        for s in reference::solvents().unwrap() {
            out.push((format!("{key}_{}", s.name), method, s.epsilon));
        }
    }
    out
}

/// The OH radical's hole takes the DIIS over 100 builds (`tests/uhf.rs`).
fn options() -> rhf::Options {
    rhf::Options {
        tolerance: 1e-10,
        max_iterations: 300,
        ..rhf::Options::default()
    }
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `test` with coordinate `3 A + k` moved by `by` bohr.
fn displaced(test: &TestMolecule, coordinate: usize, by: f64) -> TestMolecule {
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

/// The solvated UHF of `test` in each of `cases`, the surface, its matrices
/// and the integrals over it built once.
fn converged(test: &TestMolecule, cases: &[Case]) -> Vec<(Pcm, SolvatedUhf)> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let surface = Options::default();
    let mut pcm = Pcm::new(&test.molecule, &basis, Method::CPcm, 1.0, &surface).unwrap();
    let matrices = Matrices::new(&pcm.surface);
    let case = |(_, method, epsilon): &Case| {
        pcm.solver = Solver::new(&matrices, *method, *epsilon);
        (pcm.method, pcm.epsilon) = (*method, *epsilon);
        let solvated = solvated_uhf(&test.molecule, &basis, &aux, &core, &pcm, &options());
        (pcm.clone(), solvated.unwrap())
    };
    cases.iter().map(case).collect()
}

fn gradient(test: &TestMolecule, (pcm, solvated): &(Pcm, SolvatedUhf)) -> Vec<f64> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let got = solvated_uhf_gradient(&test.molecule, &basis, &aux, pcm, solvated).unwrap();
    println!(
        "{:10} {:?} {}: |g|∞ {:.6}, of the solvent {:.6}",
        test.name,
        pcm.method,
        pcm.epsilon,
        largest(got.total.iter().copied()),
        largest(got.hook.unwrap())
    );
    got.total
}

#[test]
fn the_gradient_is_the_energys_difference() {
    let water = |(key, ..): &Case| ["cpcm_water", "iefpcm_water"].contains(&key.as_str());
    let cases: Vec<Case> = cases().into_iter().filter(water).collect();
    for test in molecules::open_shell().unwrap() {
        let reference = converged(&test, &cases);
        let points = reference[0].0.surface.len();
        let energies = |test: &TestMolecule| -> Vec<f64> {
            let energy = |(pcm, solvated): (Pcm, SolvatedUhf)| {
                let kept = pcm.surface.len();
                assert_eq!(kept, points, "a displacement moved the kept set");
                solvated.scf.energy
            };
            converged(test, &cases).into_iter().map(energy).collect()
        };
        let differences: Vec<Vec<f64>> = (0..3 * test.molecule.atoms().len())
            .into_par_iter()
            .map(|c| {
                let at = |t: f64| energies(&displaced(&test, c, t * STEP));
                let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
                (0..cases.len())
                    .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * STEP))
                    .collect()
            })
            .collect();
        for (i, (case, ..)) in cases.iter().enumerate() {
            let got = gradient(&test, &reference[i]);
            let error = largest(got.iter().zip(&differences).map(|(g, d)| g - d[i]));
            println!("{:10} {case:14} difference {error:.1e}", test.name);
            assert!(error <= BAR, "{} {case}: {error:e}", test.name);
        }
    }
}

#[test]
fn the_gradient_is_pyscfs() {
    for test in molecules::open_shell().unwrap() {
        let golden = reference::read_json(&format!("uhf_gradient/{}.json", test.name)).unwrap();
        for ((case, ..), solvated) in cases().iter().zip(converged(&test, &cases())) {
            let got = gradient(&test, &solvated);
            let want = |c: usize| golden[case][c / 3][c % 3].as_f64().unwrap();
            let error = largest(got.iter().enumerate().map(|(c, g)| g - want(c)));
            println!("{:10} {case:14} PySCF {error:.1e}", test.name);
            assert!(error <= BAR, "{} {case}: {error:e}", test.name);
        }
    }
}

#[test]
fn a_closed_shell_singlet_is_the_restricted_gradient() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    for ((case, ..), solvated) in cases().iter().zip(converged(&test, &cases())) {
        let pcm = &solvated.0;
        let restricted = solvated_rhf(&test.molecule, &basis, &aux, &core, pcm, &options());
        let want = solvated_gradient(&test.molecule, &basis, &aux, pcm, &restricted.unwrap());
        let got = gradient(&test, &solvated);
        let error = largest(got.iter().zip(want.unwrap().total).map(|(g, w)| g - w));
        println!("{case:14} {error:.1e}");
        assert!(error <= SINGLET_BAR, "{case}: {error:e}");
    }
}
