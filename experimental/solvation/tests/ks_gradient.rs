//! `fb_solvation::ks_gradient` (#6406): `lda,vwn`, `pbe,pbe` and B3LYP on
//! the level-1 SSF grid, IEF-PCM in water on the three molecules and C-PCM
//! on water, at SCFs converged to 1e-10; hartree/bohr:
//!
//! - **(a)** every component against the difference of `solvated_rks`'
//!   energy, the grid, the surface, its equations and the SCF redone at each
//!   displacement: 1e-7. `tests/total_gradient.rs`' five-point one, over
//!   displacements of 5e-4 and 1e-3 bohr, none of which moves a surface
//!   point in or out of the kept set (asserted);
//! - against PySCF's with the grid's and the fitting set's responses
//!   (`reference/ks_gradient.py`): 1e-7;
//! - the sum over the atoms: 1e-9.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::Atom;
use fb_core::types::Double3;
use fb_grid::xc::Functional;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf;
use fb_solvation::energy::Pcm;
use fb_solvation::ks::{SolvatedRks, solvated_rks};
use fb_solvation::ks_gradient::gradient;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::surface::Options;
use rayon::prelude::*;

const BAR: f64 = 1e-7;
const INVARIANCE_BAR: f64 = 1e-9;
/// Bohr; the difference reads it once and twice.
const STEP: f64 = 5e-4;
const LEVEL: usize = 1;

const FUNCTIONALS: [(&str, Functional); 3] = [
    ("lda_vwn", Functional::SlaterVwn5),
    ("pbe", Functional::Pbe),
    ("b3lyp", Functional::B3lyp),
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

/// `test`'s cavity in water and its three SCFs there.
fn converged(test: &TestMolecule, method: Method) -> (Pcm, [SolvatedRks; 3]) {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let solvents = reference::solvents().unwrap();
    let epsilon = solvents.iter().find(|s| s.name == "water").unwrap().epsilon;
    let (molecule, surface) = (&test.molecule, Options::default());
    let pcm = Pcm::new(molecule, &basis, method, epsilon, &surface).unwrap();
    let options = rhf::Options {
        tolerance: 1e-10,
        ..rhf::Options::default()
    };
    let scfs = FUNCTIONALS.map(|(_, functional)| {
        solvated_rks(molecule, &basis, &aux, LEVEL, functional, &pcm, &options).unwrap()
    });
    (pcm, scfs)
}

fn check(name: &str, key: &str, method: Method) {
    let test = molecules::load(name).unwrap();
    let golden = reference::read_json(&format!("ks_gradient/{name}.json")).unwrap();
    let (pcm, scfs) = converged(&test, method);
    let differences: Vec<[f64; 3]> = (0..3 * test.molecule.atoms().len())
        .into_par_iter()
        .map(|c| {
            let at = |t: f64| {
                let (there, scfs) = converged(&displaced(&test, c, t * STEP), method);
                let kept = there.surface.len();
                assert_eq!(kept, pcm.surface.len(), "a displacement moved the kept set");
                scfs.map(|scf| scf.rks.scf.energy)
            };
            let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(at);
            [0, 1, 2].map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * STEP))
        })
        .collect();
    for (i, ((functional, _), solvated)) in FUNCTIONALS.iter().zip(&scfs).enumerate() {
        let case = format!("{functional}_{key}_water");
        let got = gradient(&pcm, solvated).unwrap();
        let total = got.total.iter().enumerate();
        let difference = largest(total.clone().map(|(c, g)| g - differences[c][i]));
        let pyscf = largest(total.map(|(c, g)| g - golden[&case][c / 3][c % 3].as_f64().unwrap()));
        let force = largest((0..3).map(|k| got.total.iter().skip(k).step_by(3).sum::<f64>()));
        println!(
            "{name:13} {case:20} |g|∞ {:.6}  of E_xc {:.6}  of the solvent {:.6}  difference \
             {difference:.1e}  PySCF {pyscf:.1e}  force {force:.1e}",
            largest(got.total.iter().copied()),
            largest(got.xc.total()),
            largest(got.solvent.iter().copied()),
        );
        assert!(difference <= BAR, "{name} {case}: {difference:e}");
        assert!(pyscf <= BAR, "{name} {case}, PySCF: {pyscf:e}");
        assert!(force <= INVARIANCE_BAR, "{name} {case}, the sum: {force:e}");
    }
}

#[test]
fn the_gradient_water() {
    check("water", "iefpcm", Method::IefPcm);
}

#[test]
fn the_gradient_water_cpcm() {
    check("water", "cpcm", Method::CPcm);
}

#[test]
fn the_gradient_formaldehyde() {
    check("formaldehyde", "iefpcm", Method::IefPcm);
}

#[test]
fn the_gradient_h2s() {
    check("h2s", "iefpcm", Method::IefPcm);
}
