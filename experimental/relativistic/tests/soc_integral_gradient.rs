//! `fb_relativistic::soc_integral_gradient` (#5641): at a seeded random
//! antisymmetric triple `P^k`, the gradient of each operator against a
//! central difference of `Σ_k ⟨P^k, h^k(R)⟩` with `h^k` from the
//! operator's forward function, and the translation sum rule, on
//! formaldehyde and thioformaldehyde in contracted cc-pVDZ for all three
//! operators and HBr for the picture-changed one; the AMFI operator minus
//! the Breit–Pauli one held fixed between two geometries; and the refusal
//! of `Decoupling::AtomicX`.
//!
//! The difference is `D(h) = (E(h) − E(−h)) / 2h` at `h = 1e-3` bohr, one
//! Richardson level `(4 D(h) − D(2h)) / 3`: truncation `O(h⁴)`. Bars, of
//! the gradient's largest element: 1e-7 for the difference (#5453's),
//! 1e-10 for `Σ_A g_A = 0`; 1e-13 of the AMFI blocks' largest element for
//! their change between the geometries.

use std::time::Instant;

use fb_basis::BasisStamp;
use fb_basis::molecule::Molecule;
use fb_relativistic::amfi;
use fb_relativistic::dlu::Decoupling;
use fb_relativistic::molecules::{self, Contraction, TestMolecule};
use fb_relativistic::soc::{breit_pauli, nuclear_charges};
use fb_relativistic::soc_integral_gradient::{Operator, soc_integral_gradient};
use fb_relativistic::x2c_soc::{Scaling, Source, x2c_soc};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const STEP: f64 = 1e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-10;
const AMFI_BAR: f64 = 1e-13;

/// A test table of effective charges, O and S (no shipped table exists):
/// the Breit–Pauli case runs at these, so an effective charge is held.
const EFFECTIVE: [(u8, f64); 2] = [(8, 5.5), (16, 12.25)];

/// The molecule `name` and its carried cc-pVDZ stamp.
fn molecule(name: &str) -> (TestMolecule, BasisStamp) {
    let test = molecules::load(name).unwrap();
    let stamp = fb_io::basis::resolve_basis(&test.basis_name).unwrap();
    (test, stamp)
}

/// A seeded random antisymmetric triple of `n × n` column-major matrices,
/// entries in `[−1, 1)`.
fn random_triple(rng: &mut ChaCha8Rng, n: usize) -> [Vec<f64>; 3] {
    std::array::from_fn(|_| {
        let mut m = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..j {
                let value: f64 = rng.random_range(-1.0..1.0);
                m[i + n * j] = value;
                m[j + n * i] = -value;
            }
        }
        m
    })
}

/// `molecule` with each atom moved by its own `shift`.
fn shifted(molecule: &Molecule, shift: impl Fn(usize, usize) -> f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    for (a, atom) in atoms.iter_mut().enumerate() {
        let r = &mut atom.position;
        r.x += shift(a, 0);
        r.y += shift(a, 1);
        r.z += shift(a, 2);
    }
    Molecule::new(atoms, molecule.charge(), molecule.multiplicity())
}

/// `test` at `molecule`'s geometry.
fn at(test: &TestMolecule, molecule: Molecule) -> TestMolecule {
    TestMolecule {
        molecule,
        ..test.clone()
    }
}

/// `h^k` of `operator` at `test`'s geometry, from its forward function.
fn forward(operator: Operator<'_>, test: &TestMolecule, c: f64) -> [Vec<f64>; 3] {
    let basis = test.basis(Contraction::Contracted).unwrap();
    match operator {
        Operator::BreitPauli { effective } => {
            breit_pauli(&basis, &nuclear_charges(&test.molecule, effective), c)
        }
        Operator::Amfi => amfi::operator(&basis, &test.molecule, c).unwrap(),
        Operator::X2c {
            stamp,
            decoupling,
            scaling,
        } => x2c_soc(
            stamp,
            &test.molecule,
            c,
            Source::Atomic(decoupling),
            scaling,
        )
        .unwrap()
        .contracted(),
    }
}

/// `Σ_k ⟨P^k, h^k⟩`.
fn energy(h: &[Vec<f64>; 3], p: &[Vec<f64>; 3]) -> f64 {
    h.iter()
        .zip(p)
        .map(|(h, p)| h.iter().zip(p).map(|(a, b)| a * b).sum::<f64>())
        .sum()
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The analytic gradient of `operator` on `name` at a random triple
/// against the difference, and the sum rule, each held to its bar.
fn check(name: &str, label: &str, operator: Operator<'_>, rng: &mut ChaCha8Rng) {
    let c = molecules::light_speed().unwrap();
    let test = molecules::load(name).unwrap();
    let basis = test.basis(Contraction::Contracted).unwrap();
    let n = basis.nao_sphe() as usize;
    let p = random_triple(rng, n);
    let start = Instant::now();
    let analytic = soc_integral_gradient(operator, &basis, &test.molecule, c, &p).unwrap();
    let took = start.elapsed();
    let start = Instant::now();
    let natoms = test.molecule.atoms().len();
    let numeric: Vec<f64> = (0..3 * natoms)
        .map(|i| {
            let e = |s: f64| {
                let moved = shifted(&test.molecule, |a, k| {
                    if (a, k) == (i / 3, i % 3) { s } else { 0.0 }
                });
                energy(&forward(operator, &at(&test, moved), c), &p)
            };
            let central = |h: f64| (e(h) - e(-h)) / (2.0 * h);
            (4.0 * central(STEP) - central(2.0 * STEP)) / 3.0
        })
        .collect();
    let differenced = start.elapsed();
    let scale = largest(&analytic);
    let error = analytic
        .iter()
        .zip(&numeric)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
        / scale;
    let sum = (0..3)
        .map(|k| (0..natoms).map(|a| analytic[3 * a + k]).sum::<f64>().abs())
        .fold(0.0_f64, f64::max)
        / scale;
    println!(
        "{name:16} {label:12} n {n:3}  vs difference {error:.2e}  sum rule {sum:.2e}  \
         largest {scale:.3e}  gradient {took:.2?} difference {differenced:.2?}"
    );
    assert!(
        error <= DIFFERENCE_BAR,
        "{name} {label}: {error:e} of the largest element"
    );
    assert!(sum <= SUM_RULE_BAR, "{name} {label}: sum rule {sum:e}");
}

#[test]
fn breit_pauli_matches_a_central_difference() {
    let mut rng = ChaCha8Rng::seed_from_u64(5641);
    for name in ["formaldehyde", "thioformaldehyde"] {
        let operator = Operator::BreitPauli {
            effective: &EFFECTIVE,
        };
        check(name, "breit-pauli", operator, &mut rng);
    }
}

#[test]
fn amfi_matches_a_central_difference() {
    let mut rng = ChaCha8Rng::seed_from_u64(5642);
    for name in ["formaldehyde", "thioformaldehyde"] {
        check(name, "amfi", Operator::Amfi, &mut rng);
    }
}

#[test]
fn picture_changed_matches_a_central_difference() {
    let mut rng = ChaCha8Rng::seed_from_u64(5643);
    for name in ["formaldehyde", "thioformaldehyde", "hbr"] {
        let (_, stamp) = molecule(name);
        for (label, scaling) in [("x2c bare", Scaling::Bare), ("x2c snso", Scaling::Snso)] {
            let operator = Operator::X2c {
                stamp: &stamp,
                decoupling: Decoupling::Dlu,
                scaling,
            };
            check(name, label, operator, &mut rng);
        }
    }
}

/// The AMFI statement: `amfi::operator − soc::breit_pauli` (the atoms'
/// blocks) is the same at two geometries of thioformaldehyde a seeded
/// random displacement apart, so the blocks carry no gradient.
#[test]
fn amfi_blocks_do_not_move() {
    let c = molecules::light_speed().unwrap();
    let test = molecules::load("thioformaldehyde").unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(5644);
    let natoms = test.molecule.atoms().len();
    let shift: Vec<f64> = (0..3 * natoms)
        .map(|_| rng.random_range(-0.3..0.3))
        .collect();
    let blocks = |test: &TestMolecule| {
        let amfi = forward(Operator::Amfi, test, c);
        let bare = forward(Operator::BreitPauli { effective: &[] }, test, c);
        amfi.iter()
            .zip(&bare)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>())
            .collect::<Vec<f64>>()
    };
    let here = blocks(&test);
    let there = blocks(&at(&test, shifted(&test.molecule, |a, k| shift[3 * a + k])));
    let scale = largest(&here);
    let change = here
        .iter()
        .zip(&there)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
        / scale;
    println!(
        "thioformaldehyde: AMFI − Breit–Pauli changes by {change:.2e} of its largest element \
         {scale:.3e} over a displacement of up to {:.3} bohr",
        largest(&shift)
    );
    assert!(change <= AMFI_BAR, "the AMFI blocks moved: {change:e}");
}

#[test]
fn atomic_x_is_refused() {
    let c = molecules::light_speed().unwrap();
    let (test, stamp) = molecule("formaldehyde");
    let basis = test.basis(Contraction::Contracted).unwrap();
    let n = basis.nao_sphe() as usize;
    let operator = Operator::X2c {
        stamp: &stamp,
        decoupling: Decoupling::AtomicX,
        scaling: Scaling::Bare,
    };
    let p: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; n * n]);
    let error = soc_integral_gradient(operator, &basis, &test.molecule, c, &p).unwrap_err();
    assert!(error.to_string().contains("AtomicX"), "{error}");
}
