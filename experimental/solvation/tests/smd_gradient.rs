//! `fb_solvation::smd_gradient` (#6397): every molecule in both solvents, at
//! SCFs converged to 1e-10.
//!
//! - **(a)** against the difference of `Smd::energy`, the surfaces, the
//!   equations and the SCF redone at each displacement: 1e-7 hartree/bohr.
//!   The five-point difference of displacements of 5e-4 and 1e-3 bohr. On
//!   formaldehyde they move a point in or out of the kept set, whose weight
//!   times switching function is 1e-16 there, and so nothing in the energy;
//! - against PySCF's SMD gradient (`reference/smd_gradient.py`): 1e-7
//!   hartree/bohr;
//! - no pair of accessible spheres is near touching, where `G_CDS`'s
//!   gradient jumps: asserted, with `cds::accessible_areas` for the radii.

use std::f64::consts::PI;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::cds::accessible_areas;
use fb_solvation::cds_gradient::free_energy_gradient;
use fb_solvation::reference;
use fb_solvation::smd::{self, Solvent};
use fb_solvation::smd_gradient::{Smd, gradient, smd_rhf};
use rayon::prelude::*;

const BAR: f64 = 1e-7;
/// Bohr; the difference reads it once and twice.
const STEP: f64 = 5e-4;
/// How far each pair is from a contact, bohr.
const CLEAR: f64 = 0.1;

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

fn converged(test: &TestMolecule, solvent: &Solvent) -> Smd {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = rhf::Options {
        tolerance: 1e-10,
        ..rhf::Options::default()
    };
    smd_rhf(&test.molecule, &basis, &aux, &core, solvent, &options).unwrap()
}

/// The least distance of a pair of `molecule`'s accessible spheres from
/// touching, from outside or from inside, bohr. A sphere's radius is its
/// area's when it is alone.
fn clearance(molecule: &Molecule) -> f64 {
    let atoms = molecule.atoms();
    let radius = |atom: &Atom| {
        let alone = Molecule::new(vec![*atom], 0, 1);
        // The routine's bohr.
        (accessible_areas(&alone).unwrap()[0] / (4.0 * PI)).sqrt() / 0.529_177_249_24
    };
    let mut least = f64::INFINITY;
    for (i, a) in atoms.iter().enumerate() {
        for b in &atoms[..i] {
            let (p, q) = (a.position, b.position);
            let d = (p.x - q.x).hypot(p.y - q.y).hypot(p.z - q.z);
            let (r, s) = (radius(a), radius(b));
            least = least.min((d - r - s).abs()).min((d - (r - s).abs()).abs());
        }
    }
    least
}

fn check(name: &str) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let golden = reference::read_json(&format!("smd_gradient/{name}.json")).unwrap();
    let clear = clearance(&test.molecule);
    assert!(
        clear > CLEAR,
        "{name}: a pair is {clear} bohr from touching"
    );
    for solvent in smd::solvents().unwrap() {
        let smd = converged(&test, &solvent);
        let points = smd.pcm.surface.len();
        let got = gradient(&test.molecule, &basis, &aux, &smd).unwrap();
        let difference = largest(
            (0..got.total.len())
                .into_par_iter()
                .map(|c| {
                    let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| {
                        let there = converged(&displaced(&test, c, t * STEP), &solvent);
                        there.energy()
                    });
                    got.total[c] - (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * STEP)
                })
                .collect::<Vec<f64>>(),
        );
        let golden = &golden[&solvent.name];
        let total = got.total.iter().enumerate();
        let pyscf = largest(total.map(|(c, g)| g - golden[c / 3][c % 3].as_f64().unwrap()));
        println!(
            "{name:13} {:8} {points} points, {clear:.2} bohr clear, E {:.8}  |g|∞ {:.6}  of SMD \
             {:.6}  of G_CDS {:.6}  difference {difference:.1e}  PySCF {pyscf:.1e}",
            solvent.name,
            smd.energy(),
            largest(got.total.iter().copied()),
            largest(got.hook.unwrap()),
            largest(free_energy_gradient(&test.molecule, &solvent).unwrap()),
        );
        assert!(difference <= BAR, "{name}: {difference:e}");
        assert!(pyscf <= BAR, "{name}: PySCF {pyscf:e}");
    }
}

#[test]
fn smds_gradient_water() {
    check("water");
}

#[test]
fn smds_gradient_formaldehyde() {
    check("formaldehyde");
}

#[test]
fn smds_gradient_h2s() {
    check("h2s");
}
