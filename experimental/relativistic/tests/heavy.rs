//! Milestone 103's `x2c`, `dlu` and `dlu_gradient` on the heavy set
//! (#5637): HBr and HI in contracted x2c-SVPall, point nuclei, against
//! PySCF (`reference/heavy.py`), and the atom I against the molecular X2C:
//!
//! - the molecular X2C `h` (`x2c::x2c_core_hamiltonian`) within 1e-8,
//!   relative to its largest element, of `sfx2c1e`'s;
//! - `Decoupling::AtomicX` within 1e-8 of `sfx2c1e`'s `approx = 'atom1e'`,
//!   `Decoupling::Dlu` within 1e-8 of `reference/dlu.py`'s atom-diagonal
//!   build on this set;
//! - `dlu_gradient` at a seeded random symmetric `D` against a central
//!   difference of the contracted DLU `h` (step 1e-3 bohr, one Richardson
//!   level), 1e-7 of the gradient's largest element, and `Σ_A g_A = 0` to
//!   1e-10;
//! - on the atom I, both variants' `h` equal to the molecular X2C's to
//!   1e-10 relative.
//!
//! The approximations' sizes (each variant's `h`, and the DLU gradient at
//! the X2C RHF density, against the molecular X2C) and the two gradients'
//! times are printed, not gated (`notes/heavy.md`).

use std::time::Instant;

use fb_basis::BasisStamp;
use fb_basis::molecule::Molecule;
use fb_integrals_host::v_potential_en::point_charges;
use fb_relativistic::dlu::{Decoupling, dlu_core_hamiltonian, dlu_parts};
use fb_relativistic::dlu_gradient::dlu_gradient;
use fb_relativistic::molecules::{self, BasisName, Contraction, TestMolecule};
use fb_relativistic::x2c::{uncontraction, x2c_core_hamiltonian, x2c_parts};
use fb_relativistic::x2c_gradient::x2c_gradient;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SET: BasisName = BasisName::X2cSvpAll;
const MOLECULES: [&str; 2] = ["hbr", "hi"];
const HAMILTONIAN_BAR: f64 = 1e-8;
const ATOM_BAR: f64 = 1e-10;
const STEP: f64 = 1e-3;
const DIFFERENCE_BAR: f64 = 1e-7;
const SUM_RULE_BAR: f64 = 1e-10;
const VARIANTS: [(Decoupling, &str); 2] =
    [(Decoupling::AtomicX, "atomic_x"), (Decoupling::Dlu, "dlu")];

/// `max |got − want| / max |want|`.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    max_gap(got, want) / largest(want)
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// The molecule `name`, its contracted x2c-SVPall stamp and its
/// reference-file stem.
fn molecule(name: &str) -> (TestMolecule, BasisStamp, String) {
    let test = molecules::load(name).unwrap();
    let stamp = SET.stamp().unwrap();
    let case = test.case(SET, Contraction::Contracted);
    (test, stamp, case)
}

#[test]
fn x2c_matches_sfx2c1e() {
    let c = molecules::light_speed().unwrap();
    let summary = molecules::read_json("heavy/summary.json").unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp, case) = molecule(name);
        let h = x2c_core_hamiltonian(&stamp, &test.molecule, c).unwrap();
        let file = format!("heavy/{case}_x2c_h");
        let want = molecules::read_reference(&file).unwrap();
        let n = uncontraction(&stamp, &test.molecule).unwrap().n_contracted;
        assert_eq!(want.shape, [n, n], "{file}");
        let error = relative_error(&h, &want.data);
        println!(
            "{file:40} n {n:3}  {error:.2e}  largest {:.3e}  cond(S) uncontracted {:.3e}",
            largest(&want.data),
            summary[name]["cond_s_uncontracted"].as_f64().unwrap()
        );
        assert!(
            error <= HAMILTONIAN_BAR,
            "{file}: {error:e} of the largest element"
        );
        worst = worst.max(error);
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn atom_diagonal_matches_pyscf() {
    let c = molecules::light_speed().unwrap();
    let mut worst = 0.0_f64;
    for name in MOLECULES {
        let (test, stamp, case) = molecule(name);
        let molecular = molecules::read_reference(&format!("heavy/{case}_x2c_h")).unwrap();
        for (decoupling, label) in VARIANTS {
            let parts = dlu_parts(&stamp, &test.molecule, c, decoupling).unwrap();
            let h = parts.core_hamiltonian();
            let n = parts.uncontraction.n_contracted;
            let file = format!("heavy/{case}_{label}_h");
            let want = molecules::read_reference(&file).unwrap();
            assert_eq!(want.shape, [n, n], "{file}");
            let error = relative_error(&h, &want.data);
            // Not gated: the approximation's size, against the molecular X2C.
            let gap = max_gap(&h, &molecular.data);
            println!(
                "{file:40} n {n:3} N {:3}  {error:.2e}   max |h − h_X2C| {gap:.3e} ({:.2e} relative)",
                parts.n,
                gap / largest(&molecular.data)
            );
            assert!(
                error <= HAMILTONIAN_BAR,
                "{file}: {error:e} of the largest element"
            );
            worst = worst.max(error);
        }
    }
    println!("largest: {worst:.2e}");
}

#[test]
fn one_heavy_atom_is_the_molecular_x2c() {
    let c = molecules::light_speed().unwrap();
    let (test, stamp, _) = molecule("i");
    let unc = uncontraction(&stamp, &test.molecule).unwrap();
    let molecular = x2c_parts(&unc.basis, &point_charges(&test.molecule), c).unwrap();
    let contracted = unc.contract(&molecular.h);
    for (decoupling, label) in VARIANTS {
        let parts = dlu_parts(&stamp, &test.molecule, c, decoupling).unwrap();
        for (what, got, want) in [
            ("uncontracted", parts.h.clone(), &molecular.h),
            ("contracted", parts.core_hamiltonian(), &contracted),
        ] {
            let error = relative_error(&got, want);
            println!("i {label:8} {what:12} {error:.2e}");
            assert!(error <= ATOM_BAR, "i {label} {what}: {error:e}");
        }
    }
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

/// The Richardson-extrapolated central difference of `Σ D ⊙ h_DLU` at
/// every coordinate, `3 n_atom` at `3 A + k`.
fn difference(stamp: &BasisStamp, molecule: &Molecule, c: f64, d: &[f64]) -> Vec<f64> {
    let energy = |m: &Molecule| -> f64 {
        let h = dlu_core_hamiltonian(stamp, m, c, Decoupling::Dlu).unwrap();
        h.iter().zip(d).map(|(a, b)| a * b).sum()
    };
    (0..3 * molecule.atoms().len())
        .map(|i| {
            let at = |shift| energy(&moved(molecule, (i / 3, i % 3, shift)));
            let central = |h: f64| (at(h) - at(-h)) / (2.0 * h);
            (4.0 * central(STEP) - central(2.0 * STEP)) / 3.0
        })
        .collect()
}

#[test]
fn dlu_gradient_matches_a_central_difference() {
    let c = molecules::light_speed().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(5637);
    for name in MOLECULES {
        let (test, stamp, _) = molecule(name);
        let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
        let n = parts.uncontraction.n_contracted;
        let d = random_symmetric(&mut rng, n);
        let start = Instant::now();
        let analytic = dlu_gradient(&parts, &test.molecule, c, &d).unwrap();
        let numeric = difference(&stamp, &test.molecule, c, &d);
        let took = start.elapsed();
        let scale = largest(&analytic);
        let error = max_gap(&analytic, &numeric) / scale;
        let natoms = test.molecule.atoms().len();
        let sum = (0..3)
            .map(|k| (0..natoms).map(|a| analytic[3 * a + k]).sum::<f64>().abs())
            .fold(0.0_f64, f64::max)
            / scale;
        println!(
            "{name:4} n {n:3} N {:3}  vs difference {error:.2e}  sum rule {sum:.2e}  \
             largest {scale:.3e}  gradient + difference {took:.2?}",
            parts.n
        );
        assert!(
            error <= DIFFERENCE_BAR,
            "{name}: {error:e} of the largest element"
        );
        assert!(sum <= SUM_RULE_BAR, "{name}: sum rule {sum:e}");
    }
}

/// Not gated: the DLU gradient at PySCF's X2C RHF density against the
/// tree's `x2c_gradient` (and PySCF's, `summary.json`), and the two
/// gradients' times, like for like (`dlu_parts` + `dlu_gradient` against
/// `x2c_gradient`, which builds its own forward parts).
#[test]
fn approximation_size_at_the_x2c_density() {
    let c = molecules::light_speed().unwrap();
    let summary = molecules::read_json("heavy/summary.json").unwrap();
    for name in MOLECULES {
        let (test, stamp, case) = molecule(name);
        let density = molecules::read_reference(&format!("heavy/{case}_density")).unwrap();
        let start = Instant::now();
        let parts = dlu_parts(&stamp, &test.molecule, c, Decoupling::Dlu).unwrap();
        let built = start.elapsed();
        let start = Instant::now();
        let g = dlu_gradient(&parts, &test.molecule, c, &density.data).unwrap();
        let took = start.elapsed();
        let start = Instant::now();
        let x2c = x2c_gradient(&stamp, &test.molecule, &density.data, c).unwrap();
        let x2c_took = start.elapsed();
        let pyscf: Vec<f64> = summary[name]["x2c_gradient"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(pyscf.len(), g.len(), "{name}");
        let gap = max_gap(&g, &x2c);
        println!(
            "{name:4} max |g_DLU − g_x2c_gradient| {gap:.3e} ({:.2e} relative)  \
             vs PySCF's X2C {:.3e}  x2c_gradient vs PySCF {:.2e}  largest {:.3e}  \
             DLU parts {built:.2?} + gradient {took:.2?}, x2c_gradient {x2c_took:.2?}",
            gap / largest(&x2c),
            max_gap(&g, &pyscf),
            max_gap(&x2c, &pyscf),
            largest(&x2c)
        );
    }
}
