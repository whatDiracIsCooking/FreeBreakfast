//! `fb_host_scf::rhf_cubic` (#6548), at SCFs and responses converged to
//! 1e-11, on every molecule at exchange fractions of 1, 0.2 and 0:
//!
//! - along both pairs of directions of `reference/data/rhf_cubic/`, against
//!   its differences of `rhf_hessian`'s product
//!   (`experimental/grid`'s `grid_ks_cubic_reference`, #6515): 1e-7
//!   hartree/bohr³, the bar the files' own error estimates are under;
//! - summing to zero over the atoms, and at 0.2, where J and K are
//!   both in it, symmetric in the two directions, to 1e-9: both are first
//!   order in the residuals.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;

use std::time::Instant;

use common::{distance, largest};
use fb_host_scf::cphf;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_host_scf::rhf_cubic::rhf_cubic;
use serde_json::Value;

const BAR: f64 = 1e-7;
const INVARIANCE_BAR: f64 = 1e-9;
const RESPONSE: cphf::Options = cphf::Options {
    tolerance: 1e-11,
    max_iterations: 100,
};

fn converged(test: &TestMolecule, exchange: f64) -> Scf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options {
        tolerance: 1e-11,
        exchange,
        ..Options::default()
    };
    rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap()
}

fn cubic(test: &TestMolecule, scf: &Scf, a: &[f64], b: &[f64]) -> Vec<f64> {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    rhf_cubic(&test.molecule, &basis, &aux, scf, a, b, None, &RESPONSE).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    let values = value.as_array().unwrap().iter();
    values.map(|x| x.as_f64().unwrap()).collect()
}

fn check(name: &str) {
    let test = molecules::load(name).unwrap();
    let golden = molecules::read_json(&format!("rhf_cubic/{name}.json")).unwrap();
    let fractions = golden["fractions"].as_array().unwrap();
    let exchanges: Vec<_> = fractions.iter().map(|f| f["exchange"].as_f64()).collect();
    assert_eq!(exchanges, [Some(1.0), Some(0.2), Some(0.0)]);
    for fraction in fractions {
        let exchange = fraction["exchange"].as_f64().unwrap();
        let scf = converged(&test, exchange);
        let pairs = fraction["pairs"].as_array().unwrap();
        assert_eq!(pairs.len(), 2);
        for (at, pair) in pairs.iter().enumerate() {
            let [a, b, want] = ["a", "b", "difference"].map(|key| numbers(&pair[key]));
            let start = Instant::now();
            let got = cubic(&test, &scf, &a, &b);
            let seconds = start.elapsed().as_secs_f64();
            let error = distance(&got, &want);
            let sums = largest((0..3).map(|k| got.iter().skip(k).step_by(3).sum()));
            println!(
                "{name:13} x {exchange} pair {at} max {:.2e}  difference {error:.1e}  sum over \
                 the atoms {sums:.1e}  {seconds:.2} s",
                largest(want)
            );
            assert!(error <= BAR, "{name}, {exchange}: {error:e}");
            assert!(sums <= INVARIANCE_BAR, "{name}, {exchange}: {sums:e}");
            if at == 0 && exchange == 0.2 {
                let asymmetry = distance(&got, &cubic(&test, &scf, &b, &a));
                println!("{name:13} x {exchange} exchanged {asymmetry:.1e}");
                assert!(
                    asymmetry <= INVARIANCE_BAR,
                    "{name}, {exchange}: {asymmetry:e}"
                );
            }
        }
    }
}

#[test]
fn water_matches_the_difference_of_the_hessians() {
    check("water");
}

#[test]
fn formaldehyde_matches_the_difference_of_the_hessians() {
    check("formaldehyde");
}

#[test]
fn h2s_matches_the_difference_of_the_hessians() {
    check("h2s");
}
