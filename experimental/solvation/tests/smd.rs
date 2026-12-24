//! `fb_solvation::smd` (#5921) against `pyscf.solvent.smd`, every molecule
//! in both solvents.
//!
//! - The radii of every element through xenon, and which have none: 1e-15,
//!   relative.
//! - The surface, `tests/surface.rs`' bar: the kept count of each atom, and
//!   each area and ζ to 1e-12, relative.
//! - The solvated DF-RHF, `tests/scf.rs`' bars: the electrostatic energy and
//!   `G` to 1e-8 hartree, the dipole to 1e-6 a.u.

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_basis::molecule::nuclear_charge;
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::scf::solvated_rhf;
use fb_solvation::smd::{self, Solvent};
use fb_solvation::surface::Surface;

const SURFACE_BAR: f64 = 1e-12;
const ENERGY_BAR: f64 = 1e-8;
const DIPOLE_BAR: f64 = 1e-6;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

#[test]
fn the_radii_are_pyscfs_and_an_element_without_one_is_refused() {
    let table = reference::read_json("smd/radii.json").unwrap();
    for solvent in smd::solvents().unwrap() {
        let want = table[&solvent.name].as_array().unwrap();
        assert_eq!(want.len(), 54);
        for (z, want) in (1..).zip(want) {
            let element = Element::from_z(z).unwrap();
            let got = smd::radius(element, solvent.acidity);
            match want.as_f64() {
                Some(want) => assert!((got.unwrap() / want - 1.0).abs() <= 1e-15),
                None => assert!(got.is_err(), "{}", element.symbol()),
            }
        }
    }
    let iron = Atom {
        element: Element::Fe,
        ..Atom::default()
    };
    let iron = Molecule::new(vec![iron], 0, 1);
    assert!(smd::options(&iron, &smd::solvents().unwrap()[0]).is_err());
}

fn check(test: &TestMolecule, solvent: &Solvent) {
    let case = format!("{} in {}", test.name, solvent.name);
    let golden = &reference::read_json(&format!("smd/{}.json", test.name)).unwrap()[&solvent.name];
    let options = smd::options(&test.molecule, solvent).unwrap();
    let surface = Surface::new(&test.molecule, &options).unwrap();
    let n = surface.len();
    let kept = |atom| surface.owners.iter().filter(|o| **o == atom).count() as u64;
    let want: Vec<u64> = golden["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_u64().unwrap())
        .collect();
    assert_eq!(
        (0..want.len()).map(kept).collect::<Vec<_>>(),
        want,
        "{case}"
    );
    let columns = reference::read_reference(&format!("smd/{}_{}_surface", test.name, solvent.name));
    let columns = columns.unwrap().data;
    let relative = |got: &[f64], want: &[f64]| largest((0..n).map(|p| got[p] / want[p] - 1.0));
    let areas = relative(&surface.areas, &columns[..n]);
    let zetas = relative(&surface.zetas, &columns[n..]);
    println!("{case:22}: {n:4} points, areas {areas:.1e}, zeta {zetas:.1e}");
    assert!(areas.max(zetas) <= SURFACE_BAR, "{case}");

    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let pcm = Pcm::new(
        &test.molecule,
        &basis,
        Method::IefPcm,
        solvent.epsilon,
        &options,
    )
    .unwrap();
    let options = rhf::Options::default();
    let got = solvated_rhf(&test.molecule, &basis, &aux, &core, &pcm, &options).unwrap();
    let error = |got: f64, key: &str| (got - golden[key].as_f64().unwrap()).abs();
    let energy = error(got.scf.energy, "energy");
    let g = error(got.solvation, "solvation");
    let moments = dipole_matrices(&basis);
    let dipole = largest((0..3).map(|k| {
        let nuclei: f64 = test
            .molecule
            .atoms()
            .iter()
            .map(|a| f64::from(nuclear_charge(a)) * [a.position.x, a.position.y, a.position.z][k])
            .sum();
        let electrons: f64 = got
            .scf
            .density
            .iter()
            .zip(&moments[k])
            .map(|(d, m)| d * m)
            .sum();
        nuclei - electrons - golden["dipole"][k].as_f64().unwrap()
    }));
    println!(
        "{:22}  E {:.8}, G {:.8}, errors {energy:.1e}, {g:.1e}, dipole {dipole:.1e}, {} builds",
        "", got.scf.energy, got.solvation, got.scf.iterations
    );
    assert!(energy.max(g) <= ENERGY_BAR, "{case}: {energy:e} {g:e}");
    assert!(dipole <= DIPOLE_BAR, "{case}: {dipole:e}");
}

#[test]
fn the_surface_and_the_electrostatic_scf_match_pyscfs_smd() {
    let solvents = smd::solvents().unwrap();
    for test in molecules::all().unwrap() {
        for solvent in &solvents {
            check(&test, solvent);
        }
    }
}
