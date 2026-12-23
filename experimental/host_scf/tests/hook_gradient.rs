//! The hook's term of the gradient (#5679), on electrostatic embedding in
//! `reference/hook.py`'s seeded point charges, held fixed, at SCFs converged
//! to 1e-10:
//!
//! - `rhf_gradient` with `embedding_gradient` as its hook against the central
//!   difference of the embedded energy, every molecule, at a step of 1e-3
//!   bohr (`common::differences`' five-point one): 1e-7 hartree/bohr;
//! - against PySCF's `qmmm` DF-RHF gradient (`reference/hook_gradient.py`):
//!   1e-7 hartree/bohr;
//! - the same term of the same field added to `core` instead: the SCF's
//!   residual, 1e-9.

mod common;

use common::{differences, distance, largest};
use fb_host_scf::hook::{Embedding, embedding_gradient};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_integrals_host::v_potential_en::PointCharge;

const BAR: f64 = 1e-7;
const ROUTES_BAR: f64 = 1e-9;

fn charges(name: &str) -> Vec<PointCharge> {
    let golden = molecules::read_json(&format!("hook/{name}.json")).unwrap();
    let charges = golden["charges"].as_array().unwrap().iter();
    charges
        .map(|c| PointCharge {
            position: [0, 1, 2].map(|k| c["position"][k].as_f64().unwrap()),
            charge: c["charge"].as_f64().unwrap(),
        })
        .collect()
}

/// The SCF in the charges' field, by the hook or added to `core` (its energy
/// then without the nuclei's in the field).
fn embedded(test: &TestMolecule, charges: &[PointCharge], by_hook: bool) -> Scf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let mut core = core_hamiltonian(&basis, &test.molecule);
    let embedding = Embedding::new(&basis, &test.molecule, charges);
    let options = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    if by_hook {
        let mut hook = embedding.hook();
        rhf(
            &test.molecule,
            &basis,
            &aux,
            &core,
            Some(&mut hook),
            &options,
        )
        .unwrap()
    } else {
        for (h, v) in core.iter_mut().zip(&embedding.potential) {
            *h += v;
        }
        rhf(&test.molecule, &basis, &aux, &core, None, &options).unwrap()
    }
}

#[test]
fn the_embedded_gradient_is_the_embedded_energys_and_pyscfs() {
    for test in molecules::all().unwrap() {
        let charges = charges(&test.name);
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let gradient = |scf: &Scf| {
            let mut calls = 0;
            let mut hook = |d: &[f64]| {
                calls += 1;
                assert_eq!(d, scf.density, "the hook is given the converged D");
                embedding_gradient(&basis, &test.molecule, &charges, d)
            };
            let got = rhf_gradient(&test.molecule, &basis, &aux, scf, Some(&mut hook));
            assert_eq!(calls, 1);
            got
        };
        let got = gradient(&embedded(&test, &charges, true));
        let by_core = gradient(&embedded(&test, &charges, false));

        let (five, three) = differences(&test, |test| embedded(test, &charges, true).energy);
        let difference = distance(&got.total, &five);
        let golden = molecules::read_reference(&format!("hook_gradient/{}", test.name)).unwrap();
        let reference = distance(&got.total, &golden.data);
        let routes = distance(&got.total, &by_core.total);
        println!(
            "{:13} |g|∞ {:.6}  of the hook {:.6}  difference {difference:.1e} (three-point \
             {:.1e})  PySCF {reference:.1e}  routes {routes:.1e}",
            test.name,
            largest(got.total.iter().copied()),
            largest(got.hook.unwrap()),
            distance(&got.total, &three)
        );
        assert!(difference <= BAR, "{}: {difference:e}", test.name);
        assert!(reference <= BAR, "{}: {reference:e}", test.name);
        assert!(routes <= ROUTES_BAR, "{}: {routes:e}", test.name);
    }
}
