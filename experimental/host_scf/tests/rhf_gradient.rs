//! `fb_host_scf::rhf_gradient` (#5678), at SCFs converged to 1e-10:
//!
//! - against the central difference of `rhf`'s energy, every molecule, at a
//!   step of 1e-3 bohr: 1e-7 hartree/bohr. It is the five-point stencil, as
//!   `tests/three_center_gradient.rs`': the three-point one's `h²` is
//!   printed beside it;
//! - against PySCF's DF-RHF gradient with the fitting set's response
//!   (`reference/rhf_gradient.py`): 1e-7 hartree/bohr;
//! - the net force and the net torque: 1e-9, the SCF's residual.

mod common;

use std::time::Instant;

use common::{differences, distance, force_and_torque, largest};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_integrals_host::df_gradient::TERMS;

const BAR: f64 = 1e-7;
const INVARIANCE_BAR: f64 = 1e-9;

fn converged(test: &TestMolecule) -> Scf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap()
}

#[test]
fn the_gradient_is_the_energys_derivative_and_pyscfs() {
    for test in molecules::all().unwrap() {
        let scf = converged(&test);
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let start = Instant::now();
        let got = rhf_gradient(&test.molecule, &basis, &aux, &scf, None);
        let seconds = start.elapsed().as_secs_f64();

        let (five, three) = differences(&test, |test| converged(test).energy);
        let difference = distance(&got.total, &five);
        let golden = molecules::read_reference(&format!("rhf_gradient/{}", test.name)).unwrap();
        let reference = distance(&got.total, &golden.data);
        let (force, torque) = force_and_torque(&test.molecule, &got.total);
        println!(
            "{:13} |g|∞ {:.6}  difference {difference:.1e} (three-point {:.1e})  PySCF \
             {reference:.1e}  force {force:.1e}  torque {torque:.1e}  {seconds:.3} s",
            test.name,
            largest(got.total.iter().copied()),
            distance(&got.total, &three)
        );
        for (name, term) in TERMS.iter().zip(&got.terms) {
            println!("    {name:18} |g|∞ {:.6}", largest(term.iter().copied()));
        }
        assert!(difference <= BAR, "{}: {difference:e}", test.name);
        assert!(reference <= BAR, "{}: {reference:e}", test.name);
        let invariance = force.max(torque);
        assert!(
            invariance <= INVARIANCE_BAR,
            "{}: {invariance:e}",
            test.name
        );
    }
}
