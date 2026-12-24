//! `fb_host_scf::uhf_gradient` (#5680), at SCFs converged to 1e-10:
//!
//! - triplet methylene and the OH radical against the central difference of
//!   `uhf`'s energy, at a step of 1e-3 bohr (`common::differences`'
//!   five-point one): 1e-7 hartree/bohr;
//! - against PySCF's DF-UHF gradient with the fitting set's response
//!   (`reference/uhf_gradient.py`): 1e-7 hartree/bohr;
//! - every closed-shell molecule at a singlet against `rhf_gradient`, at the
//!   exchange fractions 1 and 0.2: 1e-9;
//! - methylene in `reference/uhf.py`'s point charges, the hook's term in both
//!   the SCF and the gradient, against its own central difference: 1e-7;
//! - methylene at the exchange fractions 0.2 and 0, and at 0.2 with those
//!   charges seen by the α electrons alone, through the spin hooks (#6273),
//!   against the same difference: 1e-7.

mod common;

use std::time::Instant;

use common::{differences, distance, force_and_torque, largest};
use fb_host_scf::hook::{Embedding, UhfGradientHook, UhfHook, embedding_gradient};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_host_scf::uhf::{Uhf, uhf};
use fb_host_scf::uhf_gradient::uhf_gradient;
use fb_integrals_host::df_gradient::TERMS;
use fb_integrals_host::v_potential_en::PointCharge;

const BAR: f64 = 1e-7;
const SINGLET_BAR: f64 = 1e-9;

fn options(exchange: f64) -> Options {
    Options {
        tolerance: 1e-10,
        exchange,
        ..Options::default()
    }
}

/// The charges `reference/uhf.py` embeds methylene in.
fn charges() -> Vec<PointCharge> {
    let golden = molecules::read_json("uhf/methylene.json").unwrap();
    let charges = golden["embedded"]["charges"].as_array().unwrap().iter();
    charges
        .map(|c| PointCharge {
            position: [0, 1, 2].map(|k| c["position"][k].as_f64().unwrap()),
            charge: c["charge"].as_f64().unwrap(),
        })
        .collect()
}

/// The SCF at the `exchange` fraction, in the field of `charges` (none is
/// the vacuum's).
fn converged(test: &TestMolecule, charges: &[PointCharge], exchange: f64) -> Uhf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let embedding = Embedding::new(&basis, &test.molecule, charges);
    let mut hook = embedding.hook();
    let hook = Some(UhfHook::Total(&mut hook));
    uhf(
        &test.molecule,
        &basis,
        &aux,
        &core,
        hook,
        &options(exchange),
    )
    .unwrap()
}

/// The SCF at the `exchange` fraction with `charges` seen by the α electrons
/// (and the nuclei) alone: `V_α` the charges' potential, `V_β = 0`,
/// `E_term = tr(D_α V_α) + Σ_A Σ_i Z_A q_i / |R_A − r_i|`.
fn converged_alpha_embedded(test: &TestMolecule, charges: &[PointCharge], exchange: f64) -> Uhf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let embedding = Embedding::new(&basis, &test.molecule, charges);
    let mut term = embedding.hook();
    let mut hook = |da: &[f64], db: &[f64]| {
        let (v, energy) = term(da);
        (v, vec![0.0; db.len()], energy)
    };
    let hook = Some(UhfHook::Spin(&mut hook));
    uhf(
        &test.molecule,
        &basis,
        &aux,
        &core,
        hook,
        &options(exchange),
    )
    .unwrap()
}

#[test]
fn the_gradient_is_the_energys_derivative_and_pyscfs() {
    for test in molecules::open_shell().unwrap() {
        let scf = converged(&test, &[], 1.0);
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let start = Instant::now();
        let got = uhf_gradient(&test.molecule, &basis, &aux, &scf, None);
        let seconds = start.elapsed().as_secs_f64();

        let (five, three) = differences(&test, |test| converged(test, &[], 1.0).energy);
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
        for exchange in [1.0, 0.2] {
            let options = options(exchange);
            let restricted = rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
            let want = rhf_gradient(&test.molecule, &basis, &aux, &restricted, None);
            let scf = converged(&test, &[], exchange);
            let got = uhf_gradient(&test.molecule, &basis, &aux, &scf, None);
            let error = distance(&got.total, &want.total);
            let name = &test.name;
            println!("{name:13} x {exchange}  {error:.1e}");
            assert!(error <= SINGLET_BAR, "{name} x {exchange}: {error:e}");
        }
    }
}

#[test]
fn the_embedded_gradient_is_the_embedded_energys_derivative() {
    let test = molecules::load("methylene").unwrap();
    let charges = charges();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let scf = converged(&test, &charges, 1.0);
    let mut hook = |d: &[f64]| embedding_gradient(&basis, &test.molecule, &charges, d);
    let hook = Some(UhfGradientHook::Total(&mut hook));
    let got = uhf_gradient(&test.molecule, &basis, &aux, &scf, hook);
    let (five, _) = differences(&test, |test| converged(test, &charges, 1.0).energy);
    let error = distance(&got.total, &five);
    println!(
        "embedded methylene |g|∞ {:.6}  of the hook {:.6}  difference {error:.1e}",
        largest(got.total.iter().copied()),
        largest(got.hook.unwrap())
    );
    assert!(error <= BAR, "{error:e}");
}

#[test]
fn the_gradient_at_an_exchange_fraction_is_the_energys_derivative() {
    let test = molecules::load("methylene").unwrap();
    assert_eq!(test.molecule.multiplicity(), 3);
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    assert_eq!(TERMS[4], "exchange");
    for exchange in [0.2, 0.0] {
        let scf = converged(&test, &[], exchange);
        let got = uhf_gradient(&test.molecule, &basis, &aux, &scf, None);
        let (five, three) = differences(&test, |test| converged(test, &[], exchange).energy);
        let error = distance(&got.total, &five);
        let term = largest(got.terms[4].iter().copied());
        println!(
            "methylene x {exchange}  |g|∞ {:.6}  of the exchange {term:.6}  difference \
             {error:.1e} (three-point {:.1e})",
            largest(got.total.iter().copied()),
            distance(&got.total, &three)
        );
        assert_eq!(term == 0.0, exchange == 0.0);
        assert!(error <= BAR, "x {exchange}: {error:e}");
    }
}

/// The two spins see different terms, so the hook's densities in the wrong
/// order, or `V_α` in both spins' part of `W`, is another number.
#[test]
fn a_spin_hooks_gradient_is_the_energys_derivative() {
    let test = molecules::load("methylene").unwrap();
    let charges = charges();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let scf = converged_alpha_embedded(&test, &charges, 0.2);
    let mut calls = 0;
    let mut hook = |da: &[f64], _: &[f64]| {
        calls += 1;
        embedding_gradient(&basis, &test.molecule, &charges, da)
    };
    let hook = Some(UhfGradientHook::Spin(&mut hook));
    let got = uhf_gradient(&test.molecule, &basis, &aux, &scf, hook);
    assert_eq!(calls, 1);
    let (five, _) = differences(&test, |test| {
        converged_alpha_embedded(test, &charges, 0.2).energy
    });
    let error = distance(&got.total, &five);
    println!(
        "alpha-embedded methylene |g|∞ {:.6}  of the hook {:.6}  difference {error:.1e}",
        largest(got.total.iter().copied()),
        largest(got.hook.unwrap())
    );
    assert!(error <= BAR, "{error:e}");
}
