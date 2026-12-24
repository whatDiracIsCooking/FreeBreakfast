//! `fb_solvation::cds_gradient` (#5923), in both solvents.
//!
//! - **(a)** The three molecules against the five-point difference of
//!   `cds::free_energy` at 1e-3 bohr: 1e-7 hartree/bohr. The term is a
//!   function of the geometry, so nothing is held fixed.
//! - Against the compiled routine's own derivative, `get_cds_legacy`'s
//!   second return, 1e-7 hartree/bohr: the molecules, gly5, and
//!   `tests/cds.rs`' clusters.
//! - With `gradient::solvent_gradient` on SMD's surface, against PySCF's
//!   `SMD.grad` at a fixed density: 1e-7 hartree/bohr.
//! - Translation 1e-11 and a quarter turn 1e-10 hartree/bohr.

use std::path::Path;

use fb_basis::molecule::Molecule;
use fb_basis::molecule::atom::{Atom, Element};
use fb_core::types::Double3;
use fb_host_scf::molecules;
use fb_solvation::cds::free_energy;
use fb_solvation::cds_gradient::free_energy_gradient;
use fb_solvation::energy::Pcm;
use fb_solvation::gradient::solvent_gradient;
use fb_solvation::matrices::Method;
use fb_solvation::{reference, smd};
use serde_json::Value;

const BAR: f64 = 1e-7;
const TRANSLATION_BAR: f64 = 1e-11;
const TURN_BAR: f64 = 1e-10;
const STEP: f64 = 1e-3;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The largest difference of `got` from the `natoms × 3` rows `want`.
fn error(got: &[f64], want: &Value) -> f64 {
    let rows = want.as_array().unwrap().iter();
    let want: Vec<f64> = rows
        .flat_map(|row| [0, 1, 2].map(|k| row[k].as_f64().unwrap()))
        .collect();
    assert_eq!(got.len(), want.len());
    largest(got.iter().zip(&want).map(|(a, b)| a - b))
}

/// `molecule` with each atom at `place(atom, position)`.
fn moved(molecule: &Molecule, place: impl Fn(usize, [f64; 3]) -> [f64; 3]) -> Molecule {
    let atoms = molecule.atoms().iter().enumerate().map(|(i, a)| {
        let [x, y, z] = place(i, [a.position.x, a.position.y, a.position.z]);
        Atom {
            position: Double3 { x, y, z },
            element: a.element,
        }
    });
    Molecule::new(atoms.collect(), 0, 1)
}

#[test]
fn the_gradient_is_the_terms_derivative() {
    for test in molecules::all().unwrap() {
        for solvent in smd::solvents().unwrap() {
            let got = free_energy_gradient(&test.molecule, &solvent).unwrap();
            let difference = |c: usize| {
                let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| {
                    let displaced = moved(&test.molecule, |atom, mut r| {
                        if atom == c / 3 {
                            r[c % 3] += t * STEP;
                        }
                        r
                    });
                    free_energy(&displaced, &solvent).unwrap()
                });
                (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * STEP)
            };
            let error = largest((0..got.len()).map(|c| got[c] - difference(c)));
            println!(
                "{:13} {:8} {error:.1e} of {:.3e}",
                test.name,
                solvent.name,
                largest(got.iter().copied())
            );
            assert!(error <= BAR, "{}: {error:e}", test.name);
        }
    }
}

#[test]
fn the_gradient_matches_the_compiled_routines() {
    let mut cases = Vec::new();
    let golden = reference::read_json("cds_gradient/molecules.json").unwrap();
    for test in molecules::all().unwrap() {
        let want = &golden[&test.name];
        let own = |solvent: &str| want[solvent]["cds"].clone();
        let want = [own("water"), own("toluene")];
        cases.push((test.name.clone(), test.molecule, want));
    }
    let own = |want: &Value| ["water", "toluene"].map(|s| want[s].clone());
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/gly5.xyz");
    let gly5 = fb_io::xyz::read_xyz(&path, 0, 1).unwrap();
    let golden = reference::read_json("cds_gradient/gly5.json").unwrap();
    cases.push(("gly5".to_owned(), gly5, own(&golden)));
    let clusters = reference::read_json("cds/clusters.json").unwrap();
    let golden = reference::read_json("cds_gradient/clusters.json").unwrap();
    let [clusters, golden] =
        [&clusters, &golden].map(|table| table["clusters"].as_array().unwrap().clone());
    assert_eq!(clusters.len(), golden.len());
    for (i, (cluster, want)) in clusters.iter().zip(&golden).enumerate() {
        let atoms = cluster["atoms"].as_array().unwrap().iter().map(|entry| {
            let [x, y, z] = [0, 1, 2].map(|k| entry[1][k].as_f64().unwrap());
            Atom {
                position: Double3 { x, y, z },
                element: Element::from_symbol(entry[0].as_str().unwrap()),
            }
        });
        let molecule = Molecule::new(atoms.collect(), 0, 1);
        cases.push((format!("cluster {i}"), molecule, own(want)));
    }
    let solvents = smd::solvents().unwrap();
    for (name, molecule, want) in &cases {
        for (solvent, want) in solvents.iter().zip(want) {
            let got = free_energy_gradient(molecule, solvent).unwrap();
            let error = error(&got, want);
            let size = largest(got.iter().copied());
            println!("{name:13} {:8} {error:.1e} of {size:.3e}", solvent.name);
            assert!(error <= BAR, "{name} in {}: {error:e}", solvent.name);
        }
    }
}

#[test]
fn with_the_solvent_gradient_it_is_all_smd_adds() {
    let golden = reference::read_json("cds_gradient/molecules.json").unwrap();
    for test in molecules::all().unwrap() {
        let (molecule, basis) = (&test.molecule, test.basis().unwrap());
        for solvent in smd::solvents().unwrap() {
            let file = format!("scf/{}_iefpcm_{}_d", test.name, solvent.name);
            let d = reference::read_reference(&file).unwrap().data;
            let options = smd::options(molecule, &solvent).unwrap();
            let pcm = Pcm::new(molecule, &basis, Method::IefPcm, solvent.epsilon, &options);
            let electrostatic = solvent_gradient(&pcm.unwrap(), &d).unwrap();
            let own = free_energy_gradient(molecule, &solvent).unwrap();
            let got: Vec<f64> = electrostatic.iter().zip(&own).map(|(a, b)| a + b).collect();
            let error = error(&got, &golden[&test.name][&solvent.name]["total"]);
            println!(
                "{:13} {:8} {error:.1e}, largest {:.3e} and {:.3e}",
                test.name,
                solvent.name,
                largest(electrostatic),
                largest(own)
            );
            assert!(error <= BAR, "{}: {error:e}", test.name);
        }
    }
}

#[test]
fn the_gradient_is_translation_and_quarter_turn_invariant() {
    for test in molecules::all().unwrap() {
        // r -> (−y, x, z).
        let turn = |[x, y, z]: [f64; 3]| [-y, x, z];
        let turned = moved(&test.molecule, |_, r| turn(r));
        for solvent in smd::solvents().unwrap() {
            let got = free_energy_gradient(&test.molecule, &solvent).unwrap();
            let shift = largest((0..3).map(|k| got.iter().skip(k).step_by(3).sum::<f64>()));
            let image = free_energy_gradient(&turned, &solvent).unwrap();
            let rows = got.as_chunks::<3>().0.iter();
            let spin = largest(rows.zip(image.as_chunks::<3>().0).flat_map(|(g, t)| {
                let g = turn(*g);
                [0, 1, 2].map(|k| g[k] - t[k])
            }));
            println!(
                "{:13} {:8} {shift:.1e}, {spin:.1e}",
                test.name, solvent.name
            );
            assert!(shift <= TRANSLATION_BAR, "{}: {shift:e}", test.name);
            assert!(spin <= TURN_BAR, "{}: {spin:e}", test.name);
        }
    }
}
