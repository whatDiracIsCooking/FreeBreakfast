//! `fb_relativistic::x2c_gradient` (#5456) on water and H2S in cc-pVDZ:
//!
//! - the forward function the adjoints are of, [`hamiltonian`], is
//!   `x2c_parts`' `h` (bit for bit: the same operations in the same order);
//! - check (b): the four adjoints at a seeded random `G` paired with a
//!   seeded random tangent of the inputs, against a central difference of
//!   [`hamiltonian`] along it (no integrals: the inputs are held fixed
//!   matrices), within 1e-8 of the difference;
//! - check (a): the analytic gradient at a seeded random symmetric `D`
//!   against a central difference of `⟨D, x2c_core_hamiltonian⟩`, step
//!   1e-3 bohr, one Richardson level, within 1e-7 of the gradient's largest
//!   element, and `Σ_A g_A = 0` within 1e-10 of it.

mod common;

use std::time::Instant;

use fb_basis::BasisStamp;
use fb_basis::molecule::Molecule;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::molecules::{self, TestMolecule};
use fb_relativistic::x2c::{X2cParts, uncontraction, x2c_core_hamiltonian, x2c_parts};
use fb_relativistic::x2c_gradient::{adjoints, hamiltonian, x2c_gradient};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const MOLECULES: [&str; 2] = ["water", "h2s"];
const SEED: u64 = 5456;
/// Check (a)'s step, bohr.
const STEP: f64 = 1e-3;
/// Check (b)'s step along the tangent.
const TANGENT_STEP: f64 = 3e-3;
/// Each input's tangent, relative to its own elements: `S`'s is the
/// smallest, `S^{−1/2}` being the most curved of the construction.
const TANGENT_SCALES: [f64; 4] = [1e-2, 1.0, 1.0, 1.0];
const GRADIENT_BAR: f64 = 1e-7;
const ADJOINT_BAR: f64 = 1e-8;
const SUM_RULE_BAR: f64 = 1e-10;

/// A seeded random symmetric `n × n` column-major matrix, entries in
/// `[-1, 1)`.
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

fn molecule(name: &str) -> (TestMolecule, BasisStamp) {
    let test = molecules::load(name).unwrap();
    let stamp = fb_io::basis::resolve_basis(&test.basis_name).unwrap();
    (test, stamp)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// `(4 D(h) − D(2h)) / 3` of `f` at 0, `D(h)` the central difference.
fn richardson(f: impl Fn(f64) -> f64, h: f64) -> f64 {
    let d1 = (f(h) - f(-h)) / (2.0 * h);
    let d2 = (f(2.0 * h) - f(-2.0 * h)) / (4.0 * h);
    (4.0 * d1 - d2) / 3.0
}

#[test]
fn hamiltonian_is_x2c_parts_h() {
    let c = molecules::light_speed().unwrap();
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let unc = uncontraction(&stamp, &test.molecule).unwrap();
        let parts = x2c_parts(&unc.basis, &point_charges(&test.molecule), c).unwrap();
        assert_eq!(hamiltonian(&parts, c).unwrap(), parts.h, "{name}");
    }
}

#[test]
fn adjoints_match_a_directional_difference() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp) = molecule(name);
        let unc = uncontraction(&stamp, &test.molecule).unwrap();
        let parts = x2c_parts(&unc.basis, &point_charges(&test.molecule), c).unwrap();
        let n = parts.n;
        let g = random_symmetric(&mut rng, n);
        let bar = adjoints(&parts, &g, c).unwrap();
        // δO = O ∘ (random symmetric): each element moved relative to
        // itself, so the tangent has each input's scale and sparsity.
        let inputs = [&parts.s, &parts.t, &parts.v, &parts.w];
        let tangents: Vec<Vec<f64>> = inputs
            .iter()
            .zip(TANGENT_SCALES)
            .map(|(o, scale)| {
                random_symmetric(&mut rng, n)
                    .iter()
                    .zip(o.iter())
                    .map(|(r, o)| scale * r * o)
                    .collect()
            })
            .collect();
        let bars = [&bar.s, &bar.t, &bar.v, &bar.w];
        let along = |which: [bool; 4]| {
            let moved = |e: f64| {
                let mut p: X2cParts = parts.clone();
                let fields = [&mut p.s, &mut p.t, &mut p.v, &mut p.w];
                for ((field, tangent), on) in fields.into_iter().zip(&tangents).zip(which) {
                    if on {
                        for (o, d) in field.iter_mut().zip(tangent) {
                            *o += e * d;
                        }
                    }
                }
                dot(&g, &hamiltonian(&p, c).unwrap())
            };
            let numeric = richardson(moved, TANGENT_STEP);
            let analytic: f64 = (0..4)
                .filter(|&i| which[i])
                .map(|i| dot(bars[i], &tangents[i]))
                .sum();
            (analytic, numeric)
        };
        for (label, which) in [
            ("S", [true, false, false, false]),
            ("T", [false, true, false, false]),
            ("V", [false, false, true, false]),
            ("W", [false, false, false, true]),
            ("all", [true; 4]),
        ] {
            let (analytic, numeric) = along(which);
            let error = (analytic - numeric).abs() / numeric.abs();
            println!(
                "{name:6} N {n:3} {label:4} analytic {analytic:+.12e} difference {numeric:+.12e} \
                 {error:.2e}"
            );
            assert!(error <= ADJOINT_BAR, "{name} {label}: {error:e}");
            worst = worst.max(error);
        }
    }
    println!("largest: {worst:.2e}");
}

/// `⟨D, h⟩` at `test`'s geometry with atom `atom`'s coordinate `k` moved
/// by `shift`.
fn energy(
    test: &TestMolecule,
    stamp: &BasisStamp,
    d: &[f64],
    (atom, k, shift): (usize, usize, f64),
) -> f64 {
    let c = molecules::light_speed().unwrap();
    let mut atoms = test.molecule.atoms().to_vec();
    let r = &mut atoms[atom].position;
    match k {
        0 => r.x += shift,
        1 => r.y += shift,
        _ => r.z += shift,
    }
    let molecule = Molecule::new(atoms, test.molecule.charge(), test.molecule.multiplicity());
    dot(d, &x2c_core_hamiltonian(stamp, &molecule, c).unwrap())
}

#[test]
fn gradient_matches_a_central_difference_and_sums_to_zero() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(SEED + 1);
    let (mut worst, mut worst_sum) = (0.0_f64, 0.0_f64);
    for name in MOLECULES {
        let start = Instant::now();
        let (test, stamp) = molecule(name);
        let unc = uncontraction(&stamp, &test.molecule).unwrap();
        let d = random_symmetric(&mut rng, unc.n_contracted);
        let analytic = x2c_gradient(&stamp, &test.molecule, &d, c).unwrap();
        let analytic_time = start.elapsed();
        let natoms = test.molecule.atoms().len();
        let mut numeric = vec![0.0; 3 * natoms];
        for atom in 0..natoms {
            for k in 0..3 {
                numeric[3 * atom + k] =
                    richardson(|s| energy(&test, &stamp, &d, (atom, k, s)), STEP);
            }
        }
        let scale = max_abs(&analytic);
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
            "{name:6} n {:3} N {:3}  max |g| {scale:.4e}  vs difference {error:.2e}  \
             sum rule {sum:.2e}  analytic {:.2} s, case {:.2} s",
            unc.n_contracted,
            unc.n_uncontracted,
            analytic_time.as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
        for (a, b) in analytic.iter().zip(&numeric) {
            println!("    {a:+.12e} {b:+.12e} {:.2e}", (a - b).abs() / scale);
        }
        assert!(error <= GRADIENT_BAR, "{name}: {error:e} of the largest");
        assert!(sum <= SUM_RULE_BAR, "{name}: sum rule {sum:e}");
        worst = worst.max(error);
        worst_sum = worst_sum.max(sum);
    }
    println!("largest vs difference: {worst:.2e}, sum rule {worst_sum:.2e}");
}

/// Not gated (check (a) is the gate): the gradient at water's X2C DF-RHF
/// density, computed here (`common::rhf`), against PySCF's `sfx2c1e_grad`
/// at PySCF's own (`reference/x2c_gradient.py`), printed for `notes/x2c_gradient.md`.
#[test]
fn gradient_beside_pyscf() {
    let c = molecules::light_speed().unwrap();
    let (test, stamp) = molecule("water");
    let core = x2c_core_hamiltonian(&stamp, &test.molecule, c).unwrap();
    let d = common::rhf(&test, &core).density;
    let want = molecules::read_reference("x2c_gradient/water_gradient").unwrap();
    let got = x2c_gradient(&stamp, &test.molecule, &d, c).unwrap();
    let scale = max_abs(&want.data);
    let error = got
        .iter()
        .zip(&want.data)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
        / scale;
    for (a, b) in got.iter().zip(&want.data) {
        println!("    {a:+.12e} {b:+.12e}");
    }
    println!("water vs PySCF sfx2c1e_grad: {error:.2e} of max |g| {scale:.4e}");
}
