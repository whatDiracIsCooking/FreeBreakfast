//! The hook's terms of the Hessian (#6062), at SCFs converged to 1e-10,
//! each matrix against the five-point difference of `rhf_gradient` with the
//! same term as its hook, 1e-3 bohr a step, every displaced point its own
//! SCF: 1e-6 hartree/bohr², and symmetric to 1e-7, first order in the
//! response's residual of 1e-8. There is no translation check: what the
//! terms are of is held fixed.
//!
//! - **Electrostatic embedding** in `reference/hook.py`'s seeded point
//!   charges (`hook::embedding_hessian`), every molecule: a term that moves
//!   with the nuclei and has no kernel.
//! - **`hook::quadratic` in a fixed `M`**, water: no nuclear derivative at
//!   all, so its whole effect past the SCF's is its kernel's.

#[allow(dead_code, reason = "the energy difference is the gradients' tests'")]
mod common;
mod hessian_common;

use common::{distance, largest};
use fb_host_scf::cphf;
use fb_host_scf::hook::{
    Embedding, HessianHook, HessianTerm, Hook, embedding_gradient, embedding_hessian, quadratic,
};
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::{Options, Scf, core_hamiltonian, rhf};
use fb_host_scf::rhf_gradient::rhf_gradient;
use fb_host_scf::rhf_hessian::{NuclearHessian, rhf_hessian};
use fb_integrals_host::df_hessian::symmetrize;
use fb_integrals_host::v_potential_en::PointCharge;
use hessian_common::difference;

const BAR: f64 = 1e-6;
const SYMMETRY_BAR: f64 = 1e-7;
/// `tests/hook.rs`' strength: enough to move `D` well past the bar's
/// resolution, and an SCF that converges as the plain one does.
const LAMBDA: f64 = 0.05;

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

fn converged(test: &TestMolecule, hook: &mut Hook<'_>) -> Scf {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let core = core_hamiltonian(&basis, &test.molecule);
    let options = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    rhf(&test.molecule, &basis, &aux, &core, Some(hook), &options).unwrap()
}

fn hessian(test: &TestMolecule, scf: &Scf, hook: HessianHook<'_>) -> NuclearHessian {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = cphf::Options::default();
    rhf_hessian(&test.molecule, &basis, &aux, scf, Some(hook), &options).unwrap()
}

fn check_embedded(name: &str) {
    let test = molecules::load(name).unwrap();
    let charges = charges(name);
    let embedded = |test: &TestMolecule| {
        let embedding = Embedding::new(&test.basis().unwrap(), &test.molecule, &charges);
        converged(test, &mut embedding.hook())
    };
    let scf = embedded(&test);
    let mut calls = 0;
    let mut term = |d: &[f64]| {
        calls += 1;
        assert_eq!(d, scf.density, "the hook is given the converged D");
        embedding_hessian(&test.basis().unwrap(), &test.molecule, &charges, d)
    };
    let hook = HessianHook {
        term: &mut term,
        kernel: None,
    };
    let got = hessian(&test, &scf, hook);
    assert_eq!(calls, 1);

    let want = difference(&test, |test| {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        let mut hook = |d: &[f64]| embedding_gradient(&basis, &test.molecule, &charges, d);
        rhf_gradient(
            &test.molecule,
            &basis,
            &aux,
            &embedded(test),
            Some(&mut hook),
        )
        .total
    });
    let error = distance(&got.total, &want);
    let asymmetry = symmetrize(&mut got.total.clone(), 3 * test.molecule.atoms().len());
    println!(
        "{name:13} |H|∞ {:.6}  of the hook {:.6}  difference {error:.1e}  asymmetry \
         {asymmetry:.1e}",
        largest(got.total.iter().copied()),
        largest(got.hook.unwrap()),
    );
    assert!(error <= BAR, "{name}: {error:e}");
    assert!(asymmetry <= SYMMETRY_BAR, "{name}: {asymmetry:e}");
}

#[test]
fn embedded_water_matches_the_difference() {
    check_embedded("water");
}

#[test]
fn embedded_formaldehyde_matches_the_difference() {
    check_embedded("formaldehyde");
}

#[test]
fn embedded_h2s_matches_the_difference() {
    check_embedded("h2s");
}

/// The same matrix with the kernel left out is off by more than the bar, so
/// the check sees the kernel.
#[test]
fn a_quadratic_term_reaches_the_hessian_by_its_kernel() {
    let test = molecules::load("water").unwrap();
    let basis = test.basis().unwrap();
    let n = basis.nao_sphe() as usize;
    // One matrix for every geometry: the charges' potential at this one.
    let m = Embedding::new(&basis, &test.molecule, &charges("water")).potential;
    let in_the_term = |test: &TestMolecule| converged(test, &mut quadratic(&m, n, LAMBDA));
    let scf = in_the_term(&test);
    let n3 = 3 * test.molecule.atoms().len();
    let mut still = |d: &[f64]| HessianTerm {
        second: vec![0.0; n3 * n3],
        potentials: vec![vec![0.0; d.len()]; n3],
    };
    let mut response = quadratic(&m, n, LAMBDA);
    let mut kernel = |d: &[f64]| response(d).0;
    let hook = HessianHook {
        term: &mut still,
        kernel: Some(&mut kernel),
    };
    let got = hessian(&test, &scf, hook).total;
    let hook = HessianHook {
        term: &mut still,
        kernel: None,
    };
    let without = hessian(&test, &scf, hook).total;

    let want = difference(&test, |test| {
        let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
        rhf_gradient(&test.molecule, &basis, &aux, &in_the_term(test), None).total
    });
    let (error, missing) = (distance(&got, &want), distance(&without, &want));
    let asymmetry = symmetrize(&mut got.clone(), n3);
    println!(
        "water, quadratic  |H|∞ {:.6}  difference {error:.1e}, without the kernel \
         {missing:.1e}  asymmetry {asymmetry:.1e}",
        largest(got)
    );
    assert!(error <= BAR, "{error:e}");
    assert!(missing > BAR, "the kernel is worth {missing:e} alone");
    assert!(asymmetry <= SYMMETRY_BAR, "{asymmetry:e}");
}
