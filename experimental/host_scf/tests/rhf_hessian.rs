//! `fb_host_scf::rhf_hessian` (#6058), at SCFs converged to 1e-10:
//!
//! - the whole matrix against the five-point difference of `rhf_gradient`,
//!   the SCF converged at each displaced geometry, on every molecule, at a
//!   step of 1e-3 bohr: 1e-6 hartree/bohr²; and on water at exchange
//!   fractions of 0 and 0.2, which the milestone's functionals take;
//! - against PySCF's DF-RHF Hessian with the fitting set's response
//!   (`reference/rhf_hessian.py`): 1e-6 hartree/bohr²;
//! - symmetric, and its rows summing to zero over the atoms, to 1e-7: both
//!   are first order in the response's residual, 1e-8.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod hessian_common;

use std::time::Instant;

use common::{distance, largest};
use fb_host_scf::cphf;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_host_scf::rhf_hessian::rhf_hessian;
use fb_core::primitives::{sum_rule, symmetrize};
use fb_integrals_host::df_hessian::TERMS;
use hessian_common::difference;

const BAR: f64 = 1e-6;
const INVARIANCE_BAR: f64 = 1e-7;

fn converged(test: &TestMolecule, exchange: f64) -> Scf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options {
        tolerance: 1e-10,
        exchange,
        ..Options::default()
    };
    rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap()
}

/// One molecule at one fraction, every check but the golden's; the matrix.
fn check(name: &str, exchange: f64) -> Vec<f64> {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let scf = converged(&test, exchange);
    let start = Instant::now();
    let options = cphf::Options::default();
    let got = rhf_hessian(&test.molecule, &basis, &aux, &scf, None, &options).unwrap();
    let seconds = start.elapsed().as_secs_f64();

    let want = difference(&test, |test| {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let scf = converged(test, exchange);
        rhf_gradient(&test.molecule, &basis, &aux, &scf, None).total
    });
    let error = distance(&got.total, &want);
    let n3 = 3 * test.molecule.atoms().len();
    let sums = sum_rule(&got.total, n3);
    let asymmetry = symmetrize(&mut got.total.clone(), n3);
    println!(
        "{name:13} x {exchange}  |H|∞ {:.6}  difference {error:.1e}  asymmetry {asymmetry:.1e}  \
         row sums {sums:.1e}  {} products  {seconds:.2} s",
        largest(got.total.iter().copied()),
        got.iterations.iter().sum::<usize>()
    );
    for (name, term) in TERMS.iter().zip(&got.terms) {
        println!("    {name:18} |H|∞ {:.6}", largest(term.iter().copied()));
    }
    assert_eq!(
        largest(got.terms[3].iter().copied()) == 0.0,
        exchange == 0.0
    );
    assert!(error <= BAR, "{name}, x {exchange}: {error:e}");
    assert!(
        asymmetry <= INVARIANCE_BAR,
        "{name}, x {exchange}: {asymmetry:e}"
    );
    assert!(sums <= INVARIANCE_BAR, "{name}, x {exchange}: {sums:e}");
    got.total
}

/// Hartree-Fock's matrix, and PySCF's.
fn check_with_pyscf(name: &str) {
    let got = check(name, 1.0);
    let golden = molecules::read_reference(&format!("rhf_hessian/{name}")).unwrap();
    let reference = distance(&got, &golden.data);
    println!("{name:13} PySCF {reference:.1e}");
    assert!(reference <= BAR, "{name}: {reference:e}");
}

#[test]
fn water_matches_the_difference_and_pyscf() {
    check_with_pyscf("water");
}

#[test]
fn formaldehyde_matches_the_difference_and_pyscf() {
    check_with_pyscf("formaldehyde");
}

#[test]
fn h2s_matches_the_difference_and_pyscf() {
    check_with_pyscf("h2s");
}

#[test]
fn water_with_no_exchange_matches_the_difference() {
    check("water", 0.0);
}

#[test]
fn water_at_an_exchange_fraction_matches_the_difference() {
    check("water", 0.2);
}
