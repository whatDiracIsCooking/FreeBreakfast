//! `fb_relativistic::dlu_gradient` (#5458): the DLU core Hamiltonian's
//! energy gradient at a seeded random symmetric `D` against a central
//! difference of `dlu`'s forward Hamiltonian, the translation sum rule,
//! and the refusal of `Decoupling::AtomicX`, on water, H2S and HBr in
//! contracted cc-pVDZ.
//!
//! The difference is `D(h) = (E(h) − E(−h)) / 2h` at `h = 1e-3` bohr, one
//! Richardson level `(4 D(h) − D(2h)) / 3`, `E = Σ D ⊙ h` with `h` the
//! contracted DLU core Hamiltonian at the displaced geometry: its
//! truncation error is `O(h⁴)`. Bars, of the gradient's largest element:
//! 1e-7 for the difference, 1e-10 for `Σ_A g_A = 0`.

mod common;

use std::time::Instant;

use fb_basis::BasisStamp;
use fb_basis::molecule::Molecule;
use fb_relativistic::dlu::{Decoupling, dlu_core_hamiltonian, dlu_parts};
use fb_relativistic::dlu_gradient::dlu_gradient;
use fb_relativistic::molecules::{self, TestMolecule};
use fb_relativistic::x2c::x2c_core_hamiltonian;
use fb_relativistic::x2c_gradient::x2c_gradient;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const MOLECULES: [&str; 3] = ["water", "h2s", "hbr"];
const STEP: f64 = 1e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-10;

/// The molecule `name` and its carried (contracted) basis stamp.
fn molecule(name: &str) -> (TestMolecule, BasisStamp) {
    let test = molecules::load(name).unwrap();
    let stamp = fb_io::basis::resolve_basis(&test.basis_name).unwrap();
    (test, stamp)
}

/// A seeded random symmetric `n × n` column-major matrix, entries in
/// `[−1, 1)`.
fn random_symmetric(rng: &mut ChaCha8Rng, n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            let value: f64 = rng.random_range(-1.0..1.0);
            m[i + n * j] = value;
            m[j + n * i] = value;
        }
    }
    m
}

/// `molecule` with atom `atom`'s coordinate `k` moved by `shift`.
fn moved(molecule: &Molecule, (atom, k, shift): (usize, usize, f64)) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    match k {
        0 => r.x += shift,
        1 => r.y += shift,
        _ => r.z += shift,
    }
    Molecule::new(atoms, molecule.charge(), molecule.multiplicity())
}

/// `Σ D ⊙ h` of the DLU core Hamiltonian at `molecule`.
fn energy(stamp: &BasisStamp, molecule: &Molecule, c: f64, d: &[f64]) -> f64 {
    let h = dlu_core_hamiltonian(stamp, molecule, c, Decoupling::Dlu).unwrap();
    h.iter().zip(d).map(|(a, b)| a * b).sum()
}

/// The Richardson-extrapolated central difference of `energy` at every
/// coordinate, `3 n_atom` at `3 A + k`.
fn difference(stamp: &BasisStamp, molecule: &Molecule, c: f64, d: &[f64]) -> Vec<f64> {
    let natoms = molecule.atoms().len();
    (0..3 * natoms)
        .map(|i| {
            let at = |shift| energy(stamp, &moved(molecule, (i / 3, i % 3, shift)), c, d);
            let central = |h: f64| (at(h) - at(-h)) / (2.0 * h);
            (4.0 * central(STEP) - central(2.0 * STEP)) / 3.0
        })
        .collect()
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[test]
fn gradient_matches_a_central_difference_and_sums_to_zero() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(5458);
    let (mut worst, mut worst_sum) = (0.0_f64, 0.0_f64);
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let start = Instant::now();
        let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
        let built = start.elapsed();
        let n = parts.uncontraction.n_contracted;
        let d = random_symmetric(&mut rng, n);
        let start = Instant::now();
        let analytic = dlu_gradient(&parts, &test.molecule, c, &d).unwrap();
        let took = start.elapsed();
        let start = Instant::now();
        let numeric = difference(&stamp, &test.molecule, c, &d);
        let differenced = start.elapsed();
        let scale = largest(&analytic);
        let error = analytic
            .iter()
            .zip(&numeric)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        let natoms = test.molecule.atoms().len();
        let sum = (0..3)
            .map(|k| (0..natoms).map(|a| analytic[3 * a + k]).sum::<f64>().abs())
            .fold(0.0_f64, f64::max)
            / scale;
        println!(
            "{name:6} n {n:3} N {:3}  vs difference {error:.2e}  sum rule {sum:.2e}  \
             largest {scale:.3e}  parts {built:.2?} gradient {took:.2?} difference {differenced:.2?}",
            parts.n
        );
        assert!(
            error <= DIFFERENCE_BAR,
            "{name}: {error:e} of the largest element"
        );
        assert!(sum <= SUM_RULE_BAR, "{name}: sum rule {sum:e}");
        worst = worst.max(error);
        worst_sum = worst_sum.max(sum);
    }
    println!("worst: difference {worst:.2e}, sum rule {worst_sum:.2e}");
}

#[test]
fn atomic_x_is_refused() {
    let c = molecules::light_speed().unwrap();
    let (test, stamp) = molecule("water");
    let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::AtomicX).unwrap();
    let n = parts.uncontraction.n_contracted;
    let error = dlu_gradient(&parts, &test.molecule, c, &vec![0.0; n * n]).unwrap_err();
    assert!(error.to_string().contains("AtomicX"), "{error}");
}

/// Not gated: the DLU gradient at the converged X2C DF-RHF density,
/// computed here (`common::rhf`), against PySCF's molecular X2C
/// core-Hamiltonian gradient with response at PySCF's own
/// (`reference/dlu_gradient.py`) and against the tree's `x2c_gradient`
/// at the computed one, with the times of the two: the
/// approximation's size in a gradient (`notes/dlu_gradient.md`).
#[test]
fn approximation_size_at_the_x2c_density() {
    let c = molecules::light_speed().unwrap();
    let summary = molecules::read_json("dlu_gradient/summary.json").unwrap();
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let core = x2c_core_hamiltonian(&stamp, &test.molecule, c).unwrap();
        let density = common::rhf(&test, &core).density;
        let start = Instant::now();
        let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
        let built = start.elapsed();
        let start = Instant::now();
        let g = dlu_gradient(&parts, &test.molecule, c, &density).unwrap();
        let took = start.elapsed();
        let want: Vec<f64> = summary[name]["x2c_gradient"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(want.len(), g.len(), "{name}");
        let start = Instant::now();
        let x2c = x2c_gradient(&stamp, &test.molecule, &density, c).unwrap();
        let x2c_took = start.elapsed();
        let max_gap = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        };
        let gap = max_gap(&g, &x2c);
        println!(
            "{name:6} max |g_DLU − g_x2c_gradient| {gap:.3e} ({:.2e} relative)  \
             vs PySCF's X2C {:.3e}  x2c_gradient vs PySCF {:.2e}  largest {:.3e}  \
             DLU parts {built:.2?} + gradient {took:.2?}, x2c_gradient {x2c_took:.2?}",
            gap / largest(&x2c),
            max_gap(&g, &want),
            max_gap(&x2c, &want),
            largest(&x2c)
        );
    }
}
