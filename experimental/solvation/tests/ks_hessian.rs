//! `fb_solvation::ks_hessian` (#6411): `pbe,pbe` and B3LYP on the level-1
//! SSF grid, IEF-PCM in water, at SCFs converged to 1e-10 and responses to
//! 1e-8; hartree/bohr²:
//!
//! - **(a)** every column on water and two on formaldehyde against the
//!   difference of `ks_gradient::gradient`, five-point at 1e-3 bohr, the
//!   grid, the surface, its equations and the SCF redone at each
//!   displacement: 1e-6;
//! - **(c)** symmetric as it stands, and its sums over the atoms zero: 1e-7;
//! - with the grid held, against PySCF's (`reference/ks_hessian.py`): 1e-5;
//! - at ε = 1, `fb_grid::ks_scf::hessian` of the vacuum SCF: 1e-9, on water;
//!   the other two by hand (`--ignored`).

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_grid::ks_hessian::GridResponse;
use fb_grid::ks_scf::{self, HessianOptions, rks};
use fb_grid::xc::Functional;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf;
use fb_integrals_host::df_hessian::{sum_rule, symmetrize};
use fb_solvation::energy::Pcm;
use fb_solvation::ks::{SolvatedRks, solvated_rks};
use fb_solvation::ks_gradient::gradient;
use fb_solvation::ks_hessian::hessian;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::surface::Options;
use rayon::prelude::*;

const BAR: f64 = 1e-6;
const INVARIANCE_BAR: f64 = 1e-7;
const FIXED_GRID_BAR: f64 = 1e-5;
const VACUUM_BAR: f64 = 1e-9;
/// Bohr; the difference reads it once and twice.
const STEP: f64 = 1e-3;
const LEVEL: usize = 1;

const FUNCTIONALS: [(&str, Functional); 2] =
    [("pbe", Functional::Pbe), ("b3lyp", Functional::B3lyp)];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    largest(a.iter().zip(b).map(|(a, b)| a - b))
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

fn scf_options() -> rhf::Options {
    rhf::Options {
        tolerance: 1e-10,
        ..rhf::Options::default()
    }
}

fn water() -> f64 {
    let solvents = reference::solvents().unwrap();
    solvents.iter().find(|s| s.name == "water").unwrap().epsilon
}

/// `test`'s cavity at `epsilon` and its two SCFs there.
fn converged(test: &TestMolecule, epsilon: f64) -> (Pcm, [SolvatedRks; 2]) {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let (molecule, surface) = (&test.molecule, Options::default());
    let pcm = Pcm::new(molecule, &basis, Method::IefPcm, epsilon, &surface).unwrap();
    let options = scf_options();
    let scfs = FUNCTIONALS.map(|(_, functional)| {
        solvated_rks(molecule, &basis, &aux, LEVEL, functional, &pcm, &options).unwrap()
    });
    (pcm, scfs)
}

/// Every check but ε = 1's, the difference over the coordinates `columns`.
fn check(name: &str, columns: &[usize]) {
    let test = molecules::load(name).unwrap();
    let golden = reference::read_json(&format!("ks_hessian/{name}.json")).unwrap();
    let size = 3 * test.molecule.atoms().len();
    let (pcm, scfs) = converged(&test, water());
    let differences: Vec<[Vec<f64>; 2]> = columns
        .par_iter()
        .map(|&x| {
            let at = |t: f64| {
                let (pcm, scfs) = converged(&displaced(&test, x, t * STEP), water());
                scfs.map(|scf| gradient(&pcm, &scf).unwrap().total)
            };
            let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
            let five = |i: usize, r: usize| {
                (8.0 * (p1[i][r] - m1[i][r]) - (p2[i][r] - m2[i][r])) / (12.0 * STEP)
            };
            [0, 1].map(|i| (0..size).map(|r| five(i, r)).collect())
        })
        .collect();
    for (i, ((key, _), solvated)) in FUNCTIONALS.iter().zip(&scfs).enumerate() {
        let start = Instant::now();
        let got = hessian(&pcm, solvated, &HessianOptions::default()).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let held = HessianOptions {
            grid: GridResponse::Fixed,
            ..HessianOptions::default()
        };
        let held = hessian(&pcm, solvated, &held).unwrap().total;
        let h = &got.total;
        let columns = columns.iter().zip(&differences);
        let difference = largest(columns.flat_map(|(&x, column)| {
            let rows = column[i].iter().enumerate();
            rows.map(move |(r, want)| h[r * size + x] - want)
        }));
        let golden = &golden[*key];
        let pyscf = largest(
            (0..h.len()).map(|at| held[at] - golden[at / size][at % size].as_f64().unwrap()),
        );
        let shift = sum_rule(h, size);
        let skew = symmetrize(&mut h.clone(), size);
        println!(
            "{name:13} {key:6} |H|∞ {:.6}  the solvent's explicit {:.6}  difference \
             {difference:.1e}  asymmetry {skew:.1e}  translation {shift:.1e}  held grid: PySCF \
             {pyscf:.1e}, off the full {:.1e}  {} products, {seconds:.1} s",
            largest(h.iter().copied()),
            largest(got.solvent.iter().copied()),
            distance(h, &held),
            got.iterations.iter().sum::<usize>(),
        );
        assert!(difference <= BAR, "{name} {key}: {difference:e}");
        assert!(skew <= INVARIANCE_BAR, "{name} {key}: asymmetry {skew:e}");
        assert!(shift <= INVARIANCE_BAR, "{name} {key}: sums {shift:e}");
        assert!(pyscf <= FIXED_GRID_BAR, "{name} {key}: PySCF {pyscf:e}");
    }
}

#[test]
fn the_hessian_water() {
    check("water", &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn the_hessian_formaldehyde() {
    check("formaldehyde", &[2, 10]);
}

#[test]
fn the_hessian_h2s() {
    check("h2s", &[4]);
}

fn is_the_vacuums(names: &[&str]) {
    for name in names {
        let test = molecules::load(name).unwrap();
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let (pcm, scfs) = converged(&test, 1.0);
        let options = HessianOptions::default();
        for ((key, functional), solvated) in FUNCTIONALS.iter().zip(&scfs) {
            let scf = scf_options();
            let vacuum = rks(&test.molecule, &basis, &aux, LEVEL, *functional, &scf).unwrap();
            let want = ks_scf::hessian(&vacuum, &options).unwrap().total;
            let got = hessian(&pcm, solvated, &options).unwrap().total;
            let error = distance(&got, &want);
            println!("{name:13} {key:6} ε = 1: {error:.1e}");
            assert!(error <= VACUUM_BAR, "{name} {key}: {error:e}");
        }
    }
}

#[test]
fn at_a_dielectric_constant_of_one_it_is_the_vacuums() {
    is_the_vacuums(&["water"]);
}

#[test]
#[ignore = "by hand: four Hessians of each, 2 minutes"]
fn at_a_dielectric_constant_of_one_it_is_the_vacuums_on_the_others() {
    is_the_vacuums(&["formaldehyde", "h2s"]);
}
