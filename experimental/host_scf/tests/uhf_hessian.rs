//! `fb_host_scf::uhf_hessian` (#6278), at SCFs converged to 1e-10:
//!
//! - triplet methylene and the hydroxyl radical, and methylene at an exchange
//!   fraction of 0.2: the whole matrix against the five-point difference of
//!   `uhf_gradient`, the SCF converged at each displaced geometry, at a step
//!   of 1e-3 bohr: 1e-6 hartree/bohr²;
//! - against PySCF's DF-UHF Hessian with the fitting set's response
//!   (`reference/uhf_hessian.py`): 1e-6 hartree/bohr²;
//! - symmetric, and its rows summing to zero over the atoms, to 1e-7: both
//!   are first order in the response's residual, 1e-8. The hydrogen atom,
//!   whose β spin has no occupied orbital, is a zero matrix;
//! - every closed-shell molecule at a singlet against `rhf_hessian`, term by
//!   term, and water at the fractions 0.2 and 0: 1e-7.
//!
//! Hydroxyl's hole may point anywhere about the bond, so a displaced SCF may
//! stop at another orientation than the undisplaced one. A diatomic stays
//! axial under any displacement, so the energy and the gradient do not depend
//! on the orientation, and the difference is the Hessian's all the same.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod hessian_common;

use std::time::Instant;

use common::{distance, largest};
use fb_basis::molecule::Molecule;
use fb_host_scf::cphf;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_host_scf::rhf_hessian::{NuclearHessian, rhf_hessian};
use fb_host_scf::uhf::{Uhf, uhf};
use fb_host_scf::uhf_gradient::uhf_gradient;
use fb_host_scf::uhf_hessian::uhf_hessian;
use fb_core::primitives::{sum_rule, symmetrize};
use fb_integrals_host::df_hessian::TERMS;
use hessian_common::difference;

const BAR: f64 = 1e-6;
const INVARIANCE_BAR: f64 = 1e-7;
const SINGLET_BAR: f64 = 1e-7;

fn options(exchange: f64) -> Options {
    Options {
        tolerance: 1e-10,
        exchange,
        ..Options::default()
    }
}

fn converged(test: &TestMolecule, exchange: f64) -> Uhf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = options(exchange);
    uhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap()
}

fn hessian(test: &TestMolecule, exchange: f64) -> NuclearHessian {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let scf = converged(test, exchange);
    let options = cphf::Options::default();
    uhf_hessian(&test.molecule, &basis, &aux, &scf, None, &options).unwrap()
}

/// The matrix, held to be symmetric and to sum to zero over the atoms.
fn check_invariances(test: &TestMolecule, exchange: f64) -> NuclearHessian {
    let name = &test.name;
    let start = Instant::now();
    let got = hessian(test, exchange);
    let seconds = start.elapsed().as_secs_f64();
    let n3 = 3 * test.molecule.atoms().len();
    assert_eq!(got.total.len(), n3 * n3);
    let sums = sum_rule(&got.total, n3);
    let asymmetry = symmetrize(&mut got.total.clone(), n3);
    println!(
        "{name:10} x {exchange}  |H|∞ {:.6}  asymmetry {asymmetry:.1e}  row sums {sums:.1e}  \
         {} products  {seconds:.2} s with the SCF",
        largest(got.total.iter().copied()),
        got.iterations.iter().sum::<usize>()
    );
    for (name, term) in TERMS.iter().zip(&got.terms) {
        println!("    {name:18} |H|∞ {:.6}", largest(term.iter().copied()));
    }
    assert!(
        asymmetry <= INVARIANCE_BAR,
        "{name}, x {exchange}: {asymmetry:e}"
    );
    assert!(sums <= INVARIANCE_BAR, "{name}, x {exchange}: {sums:e}");
    got
}

/// One radical at one fraction, every check but PySCF's; the matrix.
fn check(name: &str, exchange: f64) -> Vec<f64> {
    let test = molecules::load(name).unwrap();
    assert!(test.molecule.multiplicity() > 1);
    let got = check_invariances(&test, exchange).total;
    let want = difference(&test, |test| {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let scf = converged(test, exchange);
        uhf_gradient(&test.molecule, &basis, &aux, &scf, None).total
    });
    let error = distance(&got, &want);
    println!("{name:10} x {exchange}  difference {error:.1e}");
    assert!(error <= BAR, "{name}, x {exchange}: {error:e}");
    got
}

/// Hartree-Fock's matrix, and PySCF's.
fn check_with_pyscf(name: &str) {
    let got = check(name, 1.0);
    let golden = molecules::read_reference(&format!("uhf_hessian/{name}")).unwrap();
    let reference = distance(&got, &golden.data);
    println!("{name:10} PySCF {reference:.1e}");
    assert!(reference <= BAR, "{name}: {reference:e}");
}

#[test]
fn methylene_matches_the_difference_and_pyscf() {
    check_with_pyscf("methylene");
}

#[test]
fn hydroxyl_matches_the_difference_and_pyscf() {
    check_with_pyscf("hydroxyl");
}

#[test]
fn methylene_at_an_exchange_fraction_matches_the_difference() {
    check("methylene", 0.2);
}

/// One atom: every term is zero and so is the sum, through an empty β block
/// in the response.
#[test]
fn the_hydrogen_atoms_matrix_is_zero() {
    let hydroxyl = molecules::load("hydroxyl").unwrap();
    let atom = hydroxyl.molecule.atoms()[1];
    let test = TestMolecule {
        name: "hydrogen".into(),
        molecule: Molecule::new(vec![atom], 0, 2),
        ..hydroxyl
    };
    assert_eq!(test.molecule.electron_count(), 1);
    check_invariances(&test, 1.0);
}

#[test]
fn a_closed_shell_singlet_is_the_restricted_hessian() {
    let fractions = |name: &str| match name {
        "water" => vec![1.0, 0.2, 0.0],
        _ => vec![1.0],
    };
    for test in molecules::all().unwrap() {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let core = core_hamiltonian(&basis, &test.molecule);
        let name = &test.name;
        for exchange in fractions(name) {
            let options = options(exchange);
            let scf = rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap();
            let options = cphf::Options::default();
            let want = rhf_hessian(&test.molecule, &basis, &aux, &scf, None, &options).unwrap();
            let got = hessian(&test, exchange);
            let error = distance(&got.total, &want.total);
            println!("{name:13} x {exchange}  {error:.1e}");
            assert!(error <= SINGLET_BAR, "{name} x {exchange}: {error:e}");
            for (term, (got, want)) in TERMS.iter().zip(got.terms.iter().zip(&want.terms)) {
                let error = distance(got, want);
                assert!(
                    error <= SINGLET_BAR,
                    "{name} x {exchange}, {term}: {error:e}"
                );
            }
        }
    }
}
