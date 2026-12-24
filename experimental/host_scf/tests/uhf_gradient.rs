//! `fb_host_scf::uhf_gradient` (#5680), at SCFs converged to 1e-10:
//!
//! - triplet methylene and the OH radical against the central difference of
//!   `uhf`'s energy, at a step of 1e-3 bohr (`common::differences`'
//!   five-point one): 1e-7 hartree/bohr;
//! - against PySCF's DF-UHF gradient with the fitting set's response
//!   (`reference/uhf_gradient.py`): 1e-7 hartree/bohr;
//! - every closed-shell molecule at a singlet against `rhf_gradient`: 1e-9;
//! - methylene in `reference/uhf.py`'s point charges, the hook's term in both
//!   the SCF and the gradient, against its own central difference: 1e-7.

mod common;

use std::time::Instant;

use common::{differences, distance, force_and_torque, largest};
use fb_host_scf::hook::{Embedding, UhfHook, embedding_gradient};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_host_scf::uhf::{Uhf, uhf};
use fb_host_scf::uhf_gradient::uhf_gradient;
use fb_integrals_host::v_potential_en::PointCharge;

const BAR: f64 = 1e-7;
const SINGLET_BAR: f64 = 1e-9;

fn options() -> Options {
    Options {
        tolerance: 1e-10,
        ..Options::default()
    }
}

/// The SCF, in the field of `charges` (none is the vacuum's).
fn converged(test: &TestMolecule, charges: &[PointCharge]) -> Uhf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let embedding = Embedding::new(&basis, &test.molecule, charges);
    let mut hook = embedding.hook();
    let hook = Some(UhfHook::Total(&mut hook));
    uhf(&test.molecule, &basis, &aux, &core, hook, &options()).unwrap()
}

#[test]
fn the_gradient_is_the_energys_derivative_and_pyscfs() {
    for test in molecules::open_shell().unwrap() {
        let scf = converged(&test, &[]);
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let start = Instant::now();
        let got = uhf_gradient(&test.molecule, &basis, &aux, &scf, None);
        let seconds = start.elapsed().as_secs_f64();

        let (five, three) = differences(&test, |test| converged(test, &[]).energy);
        let difference = distance(&got.total, &five);
        let golden = molecules::read_reference(&format!("uhf_gradient/{}", test.name)).unwrap();
        let reference = distance(&got.total, &golden.data);
        let (force, torque) = force_and_torque(&test.molecule, &got.total);
        println!(
            "{:10} |g|∞ {:.6}  difference {difference:.1e} (three-point {:.1e})  PySCF \
             {reference:.1e}  force {force:.1e}  torque {torque:.1e}  {seconds:.3} s",
            test.name,
            largest(got.total.iter().copied()),
            distance(&got.total, &three)
        );
        assert!(difference <= BAR, "{}: {difference:e}", test.name);
        assert!(reference <= BAR, "{}: {reference:e}", test.name);
    }
}

#[test]
fn a_closed_shell_singlet_is_the_restricted_gradient() {
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        let restricted = rhf(&test.molecule, &basis, &aux, &core, None, &options()).unwrap();
        let want = rhf_gradient(&test.molecule, &basis, &aux, &restricted, None);
        let got = uhf_gradient(&test.molecule, &basis, &aux, &converged(&test, &[]), None);
        let error = distance(&got.total, &want.total);
        println!("{:13} {error:.1e}", test.name);
        assert!(error <= SINGLET_BAR, "{}: {error:e}", test.name);
    }
}

#[test]
fn the_embedded_gradient_is_the_embedded_energys_derivative() {
    let test = molecules::load("methylene").unwrap();
    let golden = molecules::read_json("uhf/methylene.json").unwrap();
    let charges = golden["embedded"]["charges"].as_array().unwrap().iter();
    let charges: Vec<PointCharge> = charges
        .map(|c| PointCharge {
            position: [0, 1, 2].map(|k| c["position"][k].as_f64().unwrap()),
            charge: c["charge"].as_f64().unwrap(),
        })
        .collect();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let scf = converged(&test, &charges);
    let mut hook = |d: &[f64]| embedding_gradient(&basis, &test.molecule, &charges, d);
    let got = uhf_gradient(&test.molecule, &basis, &aux, &scf, Some(&mut hook));
    let (five, _) = differences(&test, |test| converged(test, &charges).energy);
    let error = distance(&got.total, &five);
    println!(
        "embedded methylene |g|∞ {:.6}  of the hook {:.6}  difference {error:.1e}",
        largest(got.total.iter().copied()),
        largest(got.hook.unwrap())
    );
    assert!(error <= BAR, "{error:e}");
}
