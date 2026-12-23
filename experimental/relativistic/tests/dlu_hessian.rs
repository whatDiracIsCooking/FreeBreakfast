//! `fb_relativistic::dlu_hessian` (#5647): the DLU core Hamiltonian's
//! nuclear Hessian at a seeded random symmetric `D`, on water, H2S and
//! HBr in contracted cc-pVDZ: its symmetry, each column against a central
//! difference of `dlu_gradient`, the translation sum rule; zero on one
//! atom (Br); and the refusal of `Decoupling::AtomicX`.
//!
//! The difference is `D(h) = (g(h) − g(−h)) / 2h` at `h = 1e-3` bohr, one
//! Richardson level `(4 D(h) − D(2h)) / 3`, `g` the analytic gradient at
//! the displaced geometry: truncation `O(h⁴)`. Bars, of the Hessian's
//! largest element: 1e-10 for `H − Hᵀ`, 1e-6 for the difference (its
//! truncation and the gradient's ~1e-10 rounding over the step are about
//! 1e-7), 1e-9 for `Σ_B H_{A,B} = 0`; on one atom 1e-10 of `h`'s largest
//! element.

use std::time::Instant;

use fb_basis::BasisStamp;
use fb_basis::molecule::Molecule;
use fb_relativistic::dlu::{Decoupling, dlu_parts};
use fb_relativistic::dlu_gradient::dlu_gradient;
use fb_relativistic::dlu_hessian::dlu_hessian;
use fb_relativistic::molecules::{self, TestMolecule};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const MOLECULES: [&str; 3] = ["water", "h2s", "hbr"];
const STEP: f64 = 1e-3;
const SYMMETRY_BAR: f64 = 1e-10;
const DIFFERENCE_BAR: f64 = 1e-6;
const SUM_RULE_BAR: f64 = 1e-9;
const ONE_ATOM_BAR: f64 = 1e-10;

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

/// The analytic DLU gradient of `Σ D ⊙ h` at `molecule`.
fn gradient(stamp: &BasisStamp, molecule: &Molecule, c: f64, d: &[f64]) -> Vec<f64> {
    let parts = dlu_parts(stamp, molecule, c, Decoupling::Dlu).unwrap();
    dlu_gradient(&parts, molecule, c, d).unwrap()
}

/// The Richardson-extrapolated central difference of the gradient by
/// every coordinate: column `j` (coordinate `3 B + l`) at
/// `i 3 n_atom + j`, as the Hessian's.
fn difference(stamp: &BasisStamp, molecule: &Molecule, c: f64, d: &[f64]) -> Vec<f64> {
    let n3 = 3 * molecule.atoms().len();
    let mut out = vec![0.0; n3 * n3];
    for j in 0..n3 {
        let at = |shift| gradient(stamp, &moved(molecule, (j / 3, j % 3, shift)), c, d);
        let central = |h: f64| -> Vec<f64> {
            at(h)
                .iter()
                .zip(at(-h))
                .map(|(p, m)| (p - m) / (2.0 * h))
                .collect()
        };
        let (one, two) = (central(STEP), central(2.0 * STEP));
        for i in 0..n3 {
            out[i * n3 + j] = (4.0 * one[i] - two[i]) / 3.0;
        }
    }
    out
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[test]
fn hessian_is_symmetric_matches_a_difference_of_the_gradient_and_sums_to_zero() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(5647);
    let (mut worst, mut worst_symmetry, mut worst_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let start = Instant::now();
        let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
        let built = start.elapsed();
        let n = parts.uncontraction.n_contracted;
        let d = random_symmetric(&mut rng, n);
        let start = Instant::now();
        let analytic = dlu_hessian(&parts, &test.molecule, c, &d).unwrap();
        let took = start.elapsed();
        let start = Instant::now();
        let numeric = difference(&stamp, &test.molecule, c, &d);
        let differenced = start.elapsed();
        let natoms = test.molecule.atoms().len();
        let n3 = 3 * natoms;
        let scale = largest(&analytic);
        let symmetry = (0..n3)
            .flat_map(|i| (0..n3).map(move |j| (i, j)))
            .fold(0.0_f64, |m, (i, j)| {
                m.max((analytic[i * n3 + j] - analytic[j * n3 + i]).abs())
            })
            / scale;
        let error = analytic
            .iter()
            .zip(&numeric)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        let sum = (0..n3)
            .flat_map(|i| (0..3).map(move |l| (i, l)))
            .map(|(i, l)| {
                (0..natoms)
                    .map(|b| analytic[i * n3 + 3 * b + l])
                    .sum::<f64>()
                    .abs()
            })
            .fold(0.0_f64, f64::max)
            / scale;
        println!(
            "{name:6} n {n:3} N {:3}  symmetry {symmetry:.2e}  vs difference {error:.2e}  \
             sum rule {sum:.2e}  largest {scale:.3e}  parts {built:.2?} hessian {took:.2?} \
             difference ({} gradients) {differenced:.2?}",
            parts.n,
            4 * n3
        );
        assert!(symmetry <= SYMMETRY_BAR, "{name}: symmetry {symmetry:e}");
        assert!(
            error <= DIFFERENCE_BAR,
            "{name}: {error:e} of the largest element"
        );
        assert!(sum <= SUM_RULE_BAR, "{name}: sum rule {sum:e}");
        worst = worst.max(error);
        worst_symmetry = worst_symmetry.max(symmetry);
        worst_sum = worst_sum.max(sum);
    }
    println!(
        "worst: symmetry {worst_symmetry:.2e}, difference {worst:.2e}, sum rule {worst_sum:.2e}"
    );
}

#[test]
fn one_atom_hessian_is_zero() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(5647);
    let (test, stamp) = molecule("br");
    let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
    let n = parts.uncontraction.n_contracted;
    let d = random_symmetric(&mut rng, n);
    let hessian = dlu_hessian(&parts, &test.molecule, c, &d).unwrap();
    let scale = largest(&parts.core_hamiltonian());
    let error = largest(&hessian) / scale;
    println!("br     max |H| {error:.2e} of h's largest element {scale:.3e}");
    assert!(error <= ONE_ATOM_BAR, "br: {error:e}");
}

#[test]
fn atomic_x_is_refused() {
    let c = molecules::light_speed().unwrap();
    let (test, stamp) = molecule("water");
    let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::AtomicX).unwrap();
    let n = parts.uncontraction.n_contracted;
    let error = dlu_hessian(&parts, &test.molecule, c, &vec![0.0; n * n]).unwrap_err();
    assert!(error.to_string().contains("AtomicX"), "{error}");
}
