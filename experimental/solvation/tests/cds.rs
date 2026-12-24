//! `fb_solvation::cds` (#5922) against the compiled routine behind
//! `pyscf.solvent.smd.get_cds_legacy`, in both solvents.
//!
//! - `G_CDS`, 1e-8 hartree, and the total area, 1e-8 relative: the three
//!   molecules; gly5; and sixteen seeded clusters of 12 to 27 atoms, which
//!   open every bond switch the tensions have and bury some spheres.
//! - SMD's total energy, the electrostatic SCF plus `G_CDS`, 1e-8 hartree.
//! - Translation and a quarter turn, 1e-12 hartree.
//! - The areas of spheres whose exposed part has a closed form.

use std::f64::consts::PI;
use std::path::Path;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{self, core_hamiltonian};
use fb_solvation::cds::{accessible_areas, free_energy};
use fb_solvation::energy::Pcm;
use fb_solvation::matrices::Method;
use fb_solvation::scf::solvated_rhf;
use fb_solvation::{reference, smd};
use serde_json::Value;

const ENERGY_BAR: f64 = 1e-8;
const AREA_BAR: f64 = 1e-8;
const INVARIANCE_BAR: f64 = 1e-12;

/// The routine's bohr, angstrom.
const BOHR: f64 = 0.529_177_249_24;

fn atom(element: Element, [x, y, z]: [f64; 3]) -> Atom {
    Atom {
        position: Double3 { x, y, z },
        element,
    }
}

/// The term's and the area's largest error over the solvents of `golden`.
fn errors(molecule: &Molecule, golden: &Value) -> (f64, f64) {
    let area: f64 = accessible_areas(molecule).unwrap().iter().sum();
    let mut worst = (0.0_f64, 0.0_f64);
    for solvent in smd::solvents().unwrap() {
        let want = &golden[&solvent.name];
        let number = |key: &str| want[key].as_f64().unwrap();
        let g = free_energy(molecule, &solvent).unwrap();
        worst.0 = worst.0.max((g - number("cds")).abs());
        worst.1 = worst.1.max((area / number("area") - 1.0).abs());
    }
    worst
}

#[test]
fn the_term_and_the_area_match_the_compiled_routine() {
    let mut cases = Vec::new();
    let golden = reference::read_json("cds/molecules.json").unwrap();
    for test in molecules::all().unwrap() {
        cases.push((test.name.clone(), test.molecule, golden[&test.name].clone()));
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/gly5.xyz");
    let gly5 = fb_io::xyz::read_xyz(&path, 0, 1).unwrap();
    let golden = reference::read_json("cds/gly5.json").unwrap();
    cases.push(("gly5".to_owned(), gly5, golden));
    let golden = reference::read_json("cds/clusters.json").unwrap();
    for (i, cluster) in golden["clusters"].as_array().unwrap().iter().enumerate() {
        let atoms = cluster["atoms"].as_array().unwrap().iter().map(|entry| {
            let r = [0, 1, 2].map(|k| entry[1][k].as_f64().unwrap());
            atom(Element::from_symbol(entry[0].as_str().unwrap()), r)
        });
        let molecule = Molecule::new(atoms.collect(), 0, 1);
        cases.push((format!("cluster {i}"), molecule, cluster.clone()));
    }
    let mut buried = 0;
    for (name, molecule, golden) in &cases {
        let areas = accessible_areas(molecule).unwrap();
        buried += areas.iter().filter(|a| **a == 0.0).count();
        let (energy, area) = errors(molecule, golden);
        println!(
            "{name:12} {:2} atoms: {energy:.1e} Eh, area {area:.1e}",
            areas.len()
        );
        assert!(energy <= ENERGY_BAR, "{name}: {energy:e}");
        assert!(area <= AREA_BAR, "{name}: {area:e}");
    }
    assert!(buried > 0, "no sphere of the clusters is buried");
}

#[test]
fn the_total_energy_matches_pyscfs_smd() {
    let golden = reference::read_json("cds/molecules.json").unwrap();
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        for solvent in smd::solvents().unwrap() {
            let cavity = smd::options(&test.molecule, &solvent).unwrap();
            let method = Method::IefPcm;
            let pcm = Pcm::new(&test.molecule, &basis, method, solvent.epsilon, &cavity).unwrap();
            let options = rhf::Options::default();
            let scf = solvated_rhf(&test.molecule, &basis, &aux, &core, &pcm, &options).unwrap();
            let energy = scf.scf.energy + free_energy(&test.molecule, &solvent).unwrap();
            let want = golden[&test.name][&solvent.name]["energy"]
                .as_f64()
                .unwrap();
            let error = (energy - want).abs();
            println!(
                "{:13} {:8} E {energy:.8}  {error:.1e}",
                test.name, solvent.name
            );
            assert!(error <= ENERGY_BAR, "{}: {error:e}", test.name);
        }
    }
}

#[test]
fn the_term_is_translation_and_quarter_turn_invariant() {
    for test in molecules::all().unwrap() {
        let moved = |place: fn(Double3) -> [f64; 3]| {
            let atoms = test.molecule.atoms().iter();
            let atoms = atoms.map(|a| atom(a.element, place(a.position)));
            Molecule::new(atoms.collect(), 0, 1)
        };
        for solvent in smd::solvents().unwrap() {
            let g = free_energy(&test.molecule, &solvent).unwrap();
            let shifted = moved(|r| [r.x + 1.3, r.y - 0.7, r.z + 2.1]);
            let turned = moved(|r| [-r.y, r.x, r.z]);
            for image in [shifted, turned] {
                let error = (free_energy(&image, &solvent).unwrap() - g).abs();
                println!("{:13} {:8} {error:.1e}", test.name, solvent.name);
                assert!(error <= INVARIANCE_BAR, "{}: {error:e}", test.name);
            }
        }
    }
}

/// Two spheres lose a cap each; far apart, neither; three in a row, the
/// middle one two caps that do not meet; a hydrogen on top of an iodine, all
/// of it.
#[test]
fn free_spheres_lone_caps_and_an_enclosed_sphere_have_their_closed_forms() {
    let areas = |atoms: &[(Element, f64)]| {
        let atoms = atoms.iter().map(|(e, z)| atom(*e, [0.2, -0.1, z / BOHR]));
        accessible_areas(&Molecule::new(atoms.collect(), 0, 1)).unwrap()
    };
    // The routine's radii are single-precision literals.
    let [c, o, i] = [1.70_f32, 1.52, 1.98].map(|r| f64::from(r) + 0.4);
    // The area of a sphere of radius a not in one of radius b at d.
    let left = |a: f64, b: f64, d: f64| 2.0 * PI * a * (a + (a * a + d * d - b * b) / (2.0 * d));
    let close = |got: &[f64], want: &[f64]| {
        assert_eq!(got.len(), want.len());
        for (got, want) in got.iter().zip(want) {
            assert!(
                (got - want).abs() <= 1e-12 * 4.0 * PI * c * c,
                "{got} {want}"
            );
        }
    };
    let (carbon, oxygen) = (Element::C, Element::O);
    let whole = [4.0 * PI * c * c, 4.0 * PI * o * o];
    close(&areas(&[(carbon, 0.0), (oxygen, 9.0)]), &whole);
    close(
        &areas(&[(carbon, 0.0), (oxygen, 1.4)]),
        &[left(c, o, 1.4), left(o, c, 1.4)],
    );
    let row = [(oxygen, -2.5), (carbon, 0.0), (oxygen, 2.5)];
    let ends = left(o, c, 2.5);
    close(
        &areas(&row),
        &[ends, 2.0 * left(c, o, 2.5) - whole[0], ends],
    );
    let iodine = 4.0 * PI * i * i;
    close(
        &areas(&[(Element::I, 0.0), (Element::H, 0.3)]),
        &[iodine, 0.0],
    );
}

#[test]
fn an_element_past_xenon_is_refused() {
    let gold = Molecule::new(vec![atom(Element::Au, [0.0; 3])], 0, 1);
    assert!(accessible_areas(&gold).is_err());
    assert!(free_energy(&gold, &smd::solvents().unwrap()[0]).is_err());
}
