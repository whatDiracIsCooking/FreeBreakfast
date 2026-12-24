//! `fb_solvation::total_hessian::hessian` (#6396): C-PCM and IEF-PCM in
//! water and IEF-PCM in toluene, at SCFs converged to 1e-10.
//!
//! - **(a)** every column on water and three on each other molecule against
//!   the difference of `solvated_gradient`, five-point at 1e-3 bohr, the
//!   surface, its equations and the SCF redone at each displacement: 1e-6
//!   hartree/bohr²;
//! - **(c)** symmetric as it stands: 1e-8, and its sums over the atoms zero:
//!   1e-8;
//! - against PySCF's (`reference/total_hessian.py`): 1e-6;
//! - at ε = 1 `rhf_hessian` of the vacuum SCF: 1e-10.

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::cphf;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_host_scf::rhf_hessian::{NuclearHessian, rhf_hessian};
use fb_integrals_host::df_hessian::{sum_rule, symmetrize};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::{Matrices, Method, Solver};
use fb_solvation::reference;
use fb_solvation::scf::{Solvated, solvated_gradient, solvated_rhf};
use fb_solvation::surface::Options;
use fb_solvation::total_hessian::hessian;
use rayon::prelude::*;

const BAR: f64 = 1e-6;
const INVARIANCE_BAR: f64 = 1e-8;
const VACUUM_BAR: f64 = 1e-10;
/// Bohr; the difference reads it once and twice.
const STEP: f64 = 1e-3;

const CASES: [(&str, Method, &str); 3] = [
    ("cpcm", Method::CPcm, "water"),
    ("iefpcm", Method::IefPcm, "water"),
    ("iefpcm", Method::IefPcm, "toluene"),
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

/// The methods and dielectric constants of [`CASES`].
fn cases() -> Vec<(Method, f64)> {
    let solvents = reference::solvents().unwrap();
    let epsilon = |name| solvents.iter().find(|s| s.name == name).unwrap().epsilon;
    CASES
        .map(|(_, method, name)| (method, epsilon(name)))
        .to_vec()
}

fn scf_options() -> rhf::Options {
    rhf::Options {
        tolerance: 1e-10,
        ..rhf::Options::default()
    }
}

/// `of` the solvated SCF of `test` in each of `cases`: the surface, its
/// matrices and the integrals over it built once for them all.
fn converged<T>(
    test: &TestMolecule,
    cases: &[(Method, f64)],
    of: impl Fn(&Pcm, &Solvated) -> T,
) -> Vec<T> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let surface = Options::default();
    let mut pcm = Pcm::new(&test.molecule, &basis, Method::CPcm, 1.0, &surface).unwrap();
    let matrices = Matrices::new(&pcm.surface);
    let case = |&(method, epsilon): &(Method, f64)| {
        pcm.solver = Solver::new(&matrices, method, epsilon);
        (pcm.method, pcm.epsilon) = (method, epsilon);
        let solvated = solvated_rhf(&test.molecule, &basis, &aux, &core, &pcm, &scf_options());
        of(&pcm, &solvated.unwrap())
    };
    cases.iter().map(case).collect()
}

fn hessians(test: &TestMolecule, cases: &[(Method, f64)]) -> Vec<NuclearHessian> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = cphf::Options::default();
    converged(test, cases, |pcm, solvated| {
        let start = Instant::now();
        let got = hessian(&test.molecule, &basis, &aux, pcm, solvated, &options).unwrap();
        println!(
            "{:13} {} points, {} products, {:.1} s",
            test.name,
            pcm.surface.len(),
            got.iterations.iter().sum::<usize>(),
            start.elapsed().as_secs_f64()
        );
        got
    })
}

fn gradients(test: &TestMolecule) -> Vec<Vec<f64>> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    converged(test, &cases(), |pcm, solvated| {
        let gradient = solvated_gradient(&test.molecule, &basis, &aux, pcm, solvated);
        gradient.unwrap().total
    })
}

/// Every check but ε = 1's, the difference over the coordinates `columns`.
fn check(name: &str, columns: &[usize]) {
    let test = molecules::load(name).unwrap();
    let golden = reference::read_json(&format!("total_hessian/{name}.json")).unwrap();
    let size = 3 * test.molecule.atoms().len();
    let got = hessians(&test, &cases());
    let differences: Vec<Vec<Vec<f64>>> = columns
        .into_par_iter()
        .map(|&x| {
            let at = |t: f64| gradients(&displaced(&test, x, t * STEP));
            let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
            let five = |i: usize, r: usize| {
                (8.0 * (p1[i][r] - m1[i][r]) - (p2[i][r] - m2[i][r])) / (12.0 * STEP)
            };
            (0..CASES.len())
                .map(|i| (0..size).map(|r| five(i, r)).collect())
                .collect()
        })
        .collect();
    for (i, ((key, _, solvent), got)) in CASES.iter().zip(&got).enumerate() {
        let case = format!("{key}_{solvent}");
        let h = &got.total;
        let columns = columns.iter().zip(&differences);
        let difference = largest(columns.flat_map(|(&x, column)| {
            let rows = column[i].iter().enumerate();
            rows.map(move |(r, want)| h[r * size + x] - want)
        }));
        let golden = &golden[&case];
        let pyscf =
            largest((0..h.len()).map(|at| h[at] - golden[at / size][at % size].as_f64().unwrap()));
        let shift = sum_rule(h, size);
        let skew = symmetrize(&mut h.clone(), size);
        println!(
            "{name:13} {case:14} |H|∞ {:.6}  the solvent's explicit {:.6}  difference \
             {difference:.1e}  PySCF {pyscf:.1e}  asymmetry {skew:.1e}  translation {shift:.1e}",
            largest(h.iter().copied()),
            largest(got.hook.iter().flatten().copied()),
        );
        assert!(difference <= BAR, "{name} {case}: {difference:e}");
        assert!(pyscf <= BAR, "{name} {case}: PySCF {pyscf:e}");
        assert!(skew <= INVARIANCE_BAR, "{name} {case}: asymmetry {skew:e}");
        assert!(
            shift <= INVARIANCE_BAR,
            "{name} {case}: translation {shift:e}"
        );
    }
}

#[test]
fn the_total_hessian_water() {
    check("water", &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn the_total_hessian_formaldehyde() {
    check("formaldehyde", &[2, 3, 10]);
}

#[test]
fn the_total_hessian_h2s() {
    check("h2s", &[2, 4, 8]);
}

#[test]
fn at_a_dielectric_constant_of_one_it_is_the_vacuums() {
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        let (molecule, options) = (&test.molecule, cphf::Options::default());
        let vacuum = rhf::rhf(molecule, &basis, &aux, &core, None, &scf_options()).unwrap();
        let want = rhf_hessian(molecule, &basis, &aux, &vacuum, None, &options).unwrap();
        let methods = [Method::CPcm, Method::IefPcm].map(|method| (method, 1.0));
        for got in hessians(&test, &methods) {
            let pairs = got.total.iter().zip(&want.total);
            let error = largest(pairs.map(|(a, b)| a - b));
            println!("{:13} ε = 1: {error:.1e}", test.name);
            assert!(error <= VACUUM_BAR, "{}: {error:e}", test.name);
        }
    }
}
