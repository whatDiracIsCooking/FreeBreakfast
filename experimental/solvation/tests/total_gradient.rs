//! `fb_solvation::scf::solvated_gradient` (#5681): every molecule, method and
//! solvent, at SCFs converged to 1e-10.
//!
//! - **(a)** against the central difference of the solvated SCF's energy, the
//!   surface, its equations and the SCF redone at each displacement: 1e-7
//!   hartree/bohr. The five-point difference of displacements of 5e-4 and
//!   1e-3 bohr: none of them moves a point in or out of the kept set, which
//!   is asserted, where 2e-3 does;
//! - against PySCF's total gradient (`reference/total_gradient.py`): 1e-7
//!   hartree/bohr.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::{Matrices, Method, Solver};
use fb_solvation::reference;
use fb_solvation::scf::{Solvated, solvated_gradient, solvated_rhf};
use fb_solvation::surface::Options;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
/// Bohr; the difference reads it once and twice.
const STEP: f64 = 5e-4;

const METHODS: [(&str, Method); 3] = [
    ("cpcm", Method::CPcm),
    ("iefpcm", Method::IefPcm),
    ("ssvpe", Method::SsVPe),
];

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
    TestMolecule {
        molecule: Molecule::new(atoms, 0, 1),
        ..test.clone()
    }
}

fn cases() -> Vec<(String, Method, f64)> {
    let solvents = reference::solvents().unwrap();
    METHODS
        .iter()
        .flat_map(|(key, method)| {
            solvents
                .iter()
                .map(move |s| (format!("{key}_{}", s.name), *method, s.epsilon))
        })
        .collect()
}

/// The solvated SCF of `test` in every case, in [`cases`]' order: the
/// surface, its matrices and the integrals over it built once for the six.
fn converged(test: &TestMolecule) -> Vec<(Pcm, Solvated)> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = rhf::Options {
        tolerance: 1e-10,
        ..rhf::Options::default()
    };
    let surface = Options::default();
    let mut pcm = Pcm::new(&test.molecule, &basis, Method::CPcm, 1.0, &surface).unwrap();
    let matrices = Matrices::new(&pcm.surface);
    let case = |(_, method, epsilon): (String, Method, f64)| {
        pcm.solver = Solver::new(&matrices, method, epsilon);
        (pcm.method, pcm.epsilon) = (method, epsilon);
        let solvated = solvated_rhf(&test.molecule, &basis, &aux, &core, &pcm, &options);
        (pcm.clone(), solvated.unwrap())
    };
    cases().into_iter().map(case).collect()
}

/// The energies of `test` displaced, whose cavity must keep `points`.
fn energies(test: &TestMolecule, points: usize) -> Vec<f64> {
    let energy = |(pcm, solvated): (Pcm, Solvated)| {
        let kept = pcm.surface.len();
        assert_eq!(kept, points, "a displacement moved the kept set");
        solvated.scf.energy
    };
    converged(test).into_iter().map(energy).collect()
}

fn check(name: &str) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let golden = reference::read_json(&format!("total_gradient/{name}.json")).unwrap();
    let reference = converged(&test);
    let points = reference[0].0.surface.len();
    let differences: Vec<Vec<f64>> = (0..3 * test.molecule.atoms().len())
        .into_par_iter()
        .map(|c| {
            let at = |t: f64| energies(&displaced(&test, c, t * STEP), points);
            let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
            (0..p1.len())
                .map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * STEP))
                .collect()
        })
        .collect();
    for (i, ((case, ..), (pcm, solvated))) in cases().iter().zip(&reference).enumerate() {
        let got = solvated_gradient(&test.molecule, &basis, &aux, pcm, solvated).unwrap();
        let total = got.total.iter().enumerate();
        let difference = largest(total.clone().map(|(c, g)| g - differences[c][i]));
        let pyscf = largest(total.map(|(c, g)| g - golden[case][c / 3][c % 3].as_f64().unwrap()));
        println!(
            "{name:13} {case:14} |g|∞ {:.6}  of the solvent {:.6}  difference {difference:.1e}  \
             PySCF {pyscf:.1e}",
            largest(got.total.iter().copied()),
            largest(got.hook.unwrap()),
        );
        assert!(difference <= BAR, "{name} {case}: {difference:e}");
        assert!(pyscf <= BAR, "{name} {case}: {pyscf:e}");
    }
}

#[test]
fn the_total_gradient_water() {
    check("water");
}

#[test]
fn the_total_gradient_formaldehyde() {
    check("formaldehyde");
}

#[test]
fn the_total_gradient_h2s() {
    check("h2s");
}
