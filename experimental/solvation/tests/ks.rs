//! `fb_solvation::ks` (#6400): the solvated DF-RKS of the three molecules
//! under `lda,vwn`, `pbe,pbe` and B3LYP on the level-1 SSF grid.
//!
//! - C-PCM and IEF-PCM in water against PySCF's (`reference/ks.py`):
//!   `tests/scf.rs`'s bars, 1e-8 hartree for the total energy and `G`, 1e-6
//!   a.u. for the dipole moment; and `E_xc` and the electron count, 1e-8;
//! - ε = 1 is `fb_grid::ks_scf::rks`: 1e-10;
//! - **(a)** `V_xc + F_solvent` against the five-point difference of
//!   `E_xc + G` along a seeded random symmetric δD: 1e-7 relative.

use std::time::Instant;

use fb_basis::molecule::nuclear_charge;
use fb_grid::ao::Ao;
use fb_grid::becke::Scheme;
use fb_grid::ks_scf::rks;
use fb_grid::molecule::MolecularGrid;
use fb_grid::xc::Functional;
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf;
use fb_solvation::energy::Pcm;
use fb_solvation::ks::{solvated_rks, term};
use fb_solvation::matrices::Method;
use fb_solvation::reference;
use fb_solvation::surface::Options;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const ENERGY_BAR: f64 = 1e-8;
const DIPOLE_BAR: f64 = 1e-6;
const VACUUM_BAR: f64 = 1e-10;
const DERIVATIVE_BAR: f64 = 1e-7;
/// The difference's step along δD, whose elements are in [−1, 1].
const STEP: f64 = 1e-3;
const LEVEL: usize = 1;

const FUNCTIONALS: [(&str, Functional); 3] = [
    ("lda_vwn", Functional::SlaterVwn5),
    ("pbe", Functional::Pbe),
    ("b3lyp", Functional::B3lyp),
];
const METHODS: [(&str, Method); 2] = [("cpcm", Method::CPcm), ("iefpcm", Method::IefPcm)];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn water() -> f64 {
    let solvents = reference::solvents().unwrap();
    let water = solvents.iter().find(|s| s.name == "water");
    water.unwrap().epsilon
}

fn pcm(test: &TestMolecule, method: Method, epsilon: f64) -> Pcm {
    let (basis, options) = (test.basis().unwrap(), Options::default());
    Pcm::new(&test.molecule, &basis, method, epsilon, &options).unwrap()
}

fn matches_pyscf(name: &str) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let golden = reference::read_json(&format!("ks/{name}.json")).unwrap();
    let moments = dipole_matrices(&basis);
    let nuclei = [0, 1, 2].map(|k| {
        let atoms = test.molecule.atoms().iter();
        let moment = atoms.map(|a| {
            let r = [a.position.x, a.position.y, a.position.z];
            f64::from(nuclear_charge(a)) * r[k]
        });
        moment.sum::<f64>()
    });
    for (method_key, method) in METHODS {
        let pcm = pcm(&test, method, water());
        for (key, functional) in FUNCTIONALS {
            let case = format!("{key}_{method_key}_water");
            let (want, vacuum) = (&golden[&case], &golden[format!("{key}_vacuum")]);
            let number = |field: &str| want[field].as_f64().unwrap();
            let start = Instant::now();
            let options = rhf::Options::default();
            let (molecule, level) = (&test.molecule, LEVEL);
            let got = solvated_rks(molecule, &basis, &aux, level, functional, &pcm, &options);
            let (solvated, rks) = got.map(|got| (got.solvated, got.rks)).unwrap();
            let seconds = start.elapsed().as_secs_f64();

            assert_eq!(rks.grid.points.len() as u64, golden["points"]);
            // The charges are the ones whose Fock term the SCF took.
            let fock = pcm.fock(&solvated.charges);
            assert_eq!(fock, pcm.term(&rks.scf.density).0);
            assert_eq!(solvated.scf.density, rks.scf.density);
            assert_eq!(rks.scf.exchange, functional.exact_exchange());
            let mu = [0, 1, 2].map(|k| nuclei[k] - dot(&rks.scf.density, &moments[k]));
            let moment = largest((0..3).map(|k| mu[k] - want["dipole"][k].as_f64().unwrap()));
            let errors = [
                rks.scf.energy - number("energy"),
                solvated.solvation - number("solvation"),
                rks.exc - number("exc"),
                rks.electrons - number("electrons"),
            ];
            println!(
                "{name:13} {case:20} E {:.6}  from the vacuum {:+.3} mEh  G {:+.3} mEh  \
                 |μ| {:.4}  off: E {:.1e}  G {:.1e}  E_xc {:.1e}  N {:.1e}  μ {moment:.1e}  \
                 {} builds, {seconds:.1} s",
                rks.scf.energy,
                1e3 * (rks.scf.energy - vacuum["energy"].as_f64().unwrap()),
                1e3 * solvated.solvation,
                dot(&mu, &mu).sqrt(),
                errors[0].abs(),
                errors[1].abs(),
                errors[2].abs(),
                errors[3].abs(),
                rks.scf.iterations,
            );
            assert!(largest(errors) <= ENERGY_BAR, "{name} {case}: {errors:?}");
            assert!(moment <= DIPOLE_BAR, "{name} {case}: {moment:e}");
        }
    }
}

#[test]
fn the_solvated_scf_matches_pyscf_water() {
    matches_pyscf("water");
}

#[test]
fn the_solvated_scf_matches_pyscf_formaldehyde() {
    matches_pyscf("formaldehyde");
}

#[test]
fn the_solvated_scf_matches_pyscf_h2s() {
    matches_pyscf("h2s");
}

#[test]
fn at_a_dielectric_constant_of_one_it_is_the_vacuums() {
    let options = rhf::Options::default();
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let (molecule, level) = (&test.molecule, LEVEL);
        let pcms = METHODS.map(|(_, method)| pcm(&test, method, 1.0));
        for (key, functional) in FUNCTIONALS {
            let want = rks(molecule, &basis, &aux, level, functional, &options).unwrap();
            for pcm in &pcms {
                let got = solvated_rks(molecule, &basis, &aux, level, functional, pcm, &options);
                let (solvated, got) = got.map(|got| (got.solvated, got.rks)).unwrap();
                let density = got.scf.density.iter().zip(&want.scf.density);
                let error = largest(density.map(|(a, b)| a - b).chain([
                    got.scf.energy - want.scf.energy,
                    got.exc - want.exc,
                    solvated.solvation,
                ]));
                println!("{:13} {key:8} ε = 1: {error:.1e}", test.name);
                assert!(error <= VACUUM_BAR, "{} {key}: {error:e}", test.name);
            }
        }
    }
}

/// At `D = C Cᵀ`, C `nao × 2 nao`, whose smallest eigenvalue keeps ρ
/// positive at every displaced density, so that no point crosses the
/// functionals' zero at ρ <= 0.
#[test]
fn the_fock_term_is_the_derivative_of_the_energy() {
    let mut rng = ChaCha8Rng::seed_from_u64(6400);
    for test in molecules::all().unwrap() {
        let basis = test.basis().unwrap();
        let (ao, n) = (Ao::new(&basis), basis.nao_sphe() as usize);
        let atoms = test.molecule.atoms().iter().map(|a| {
            let r = [a.position.x, a.position.y, a.position.z];
            (u32::from(a.element.z()), r)
        });
        let (charges, nuclei): (Vec<u32>, Vec<[f64; 3]>) = atoms.unzip();
        let grid = MolecularGrid::new(&charges, &nuclei, LEVEL, Scheme::Ssf).unwrap();
        for (method_key, method) in METHODS {
            let pcm = pcm(&test, method, water());
            for (key, functional) in FUNCTIONALS {
                let c: Vec<f64> = (0..2 * n * n)
                    .map(|_| rng.random_range(-1.0..1.0) / (2.0 * n as f64).sqrt())
                    .collect();
                let x: Vec<f64> = (0..n * n).map(|_| rng.random_range(-1.0..1.0)).collect();
                let element = |(i, j): (usize, usize)| {
                    (0..2 * n).map(|k| c[i + n * k] * c[j + n * k]).sum::<f64>()
                };
                let d: Vec<f64> = (0..n * n).map(|at| element((at % n, at / n))).collect();
                let delta: Vec<f64> = (0..n * n)
                    .map(|at| 0.5 * (x[at] + x[at / n + n * (at % n)]))
                    .collect();
                let at = |t: f64| {
                    let d: Vec<f64> = d
                        .iter()
                        .zip(&delta)
                        .map(|(d, x)| d + t * STEP * x)
                        .collect();
                    term(&grid, &ao, functional, &pcm, &d).unwrap()
                };
                let five = |of: fn(&fb_solvation::ks::Term) -> f64| {
                    let [p1, m1, p2, m2] = [1.0, -1.0, 2.0, -2.0].map(|t| of(&at(t)));
                    (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * STEP)
                };
                let difference = five(|t| t.exc + t.solvation);
                let solvent = five(|t| t.solvation);
                let slope = dot(&at(0.0).matrix, &delta);
                let error = ((slope - difference) / difference).abs();
                println!(
                    "{:13} {key:8} {method_key:7} ∂(E_xc + G) {difference:+.6}, G's {solvent:+.6}: \
                     {error:.1e}",
                    test.name
                );
                assert!(error <= DERIVATIVE_BAR, "{} {key}: {error:e}", test.name);
                // Either term missing would show.
                let share = (solvent / difference).abs();
                assert!(share > 100.0 * DERIVATIVE_BAR && (share - 1.0).abs() > 1e-5);
            }
        }
    }
}
