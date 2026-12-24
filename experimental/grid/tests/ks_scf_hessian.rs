//! `fb_grid::ks_scf::hessian`: the nuclear Hessian of the self-consistent
//! DF-RKS of water, formaldehyde and H2S, `lda,vwn`, `pbe,pbe` and B3LYP on
//! the SSF grid at level 1, at SCFs converged to 1e-10 and responses to
//! 1e-8:
//!
//! - its product with seeded unit directions against the five-point
//!   difference of `ks_scf::gradient` along each, the SCF converged and the
//!   grid rebuilt at every displaced geometry: 1e-6 hartree/bohr²;
//! - every element against the golden (`tests/data/README.md`,
//!   "`ks_response`"), the same difference of PySCF's gradient with
//!   `grid_response` and `auxbasis_response`: 1e-6;
//! - symmetric, and its rows summing to zero over the atoms: 1e-7, first
//!   order in the response's residual;
//! - with the grid held ([`GridResponse::Fixed`]), every element against
//!   PySCF's analytic Hessian, which holds it in the semilocal part: 1e-5.
//!   What the response is worth, the README's comparison, is printed: 4e-2
//!   to 4 hartree/bohr², so neither reference passes for the other.
//!
//! **The step** is the golden's, 2e-3 bohr. The gradients are good to 1e-9,
//! first order in the SCFs' residuals, times the rule's `1.5 / h`: 7.5e-7
//! at the worst. A wide step costs little here: halving it moves no element
//! of the golden by more than 5.7e-8 (its README).

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_core::types::Double3;
use fb_grid::ks_hessian::GridResponse;
use fb_grid::ks_scf::{HessianOptions, Rks, gradient, hessian, rks};
use fb_grid::xc::Functional;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::Options;
use fb_integrals_host::df_hessian::TERMS;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/ks_response.rs"]
mod golden;

const BAR: f64 = 1e-6;
const FIXED_GRID_BAR: f64 = 1e-5;
const SYMMETRY_BAR: f64 = 1e-7;
const SEED: u64 = 6065;
const DIRECTIONS: usize = 3;
/// The displacement along a unit direction, bohr.
const STEP: f64 = 2e-3;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

fn converged(test: &TestMolecule, functional: Functional) -> Rks {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    let level = golden::LEVEL;
    rks(&test.molecule, &basis, &aux, level, functional, &options).expect("the SCF converges")
}

/// `test` with every coordinate moved by `t` times `direction`'s.
fn displaced(test: &TestMolecule, direction: &[f64], t: f64) -> TestMolecule {
    let mut atoms = test.molecule.atoms().to_vec();
    for (atom, d) in atoms.iter_mut().zip(direction.as_chunks::<3>().0) {
        let r = atom.position;
        atom.position = Double3 {
            x: r.x + t * d[0],
            y: r.y + t * d[1],
            z: r.z + t * d[2],
        };
    }
    let (charge, multiplicity) = (test.molecule.charge(), test.molecule.multiplicity());
    TestMolecule {
        molecule: Molecule::new(atoms, charge, multiplicity),
        ..test.clone()
    }
}

/// The five-point difference of the gradient along `direction`.
fn difference(test: &TestMolecule, functional: Functional, direction: &[f64]) -> Vec<f64> {
    let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|t| {
        let moved = displaced(test, direction, t * STEP);
        gradient(&converged(&moved, functional))
            .expect("the gradient")
            .total
    });
    (0..a.len())
        .map(|i| (a[i] - d[i] + 8.0 * (c[i] - b[i])) / (12.0 * STEP))
        .collect()
}

fn check(name: &str, key: &str, functional: Functional) {
    let test = molecules::load(name).unwrap();
    let rks = converged(&test, functional);
    let start = Instant::now();
    let got = hessian(&rks, &HessianOptions::default()).expect("the Hessian");
    let seconds = start.elapsed().as_secs_f64();
    let held = HessianOptions {
        grid: GridResponse::Fixed,
        ..HessianOptions::default()
    };
    let held = hessian(&rks, &held).expect("the Hessian on a held grid");
    let n3 = 3 * test.molecule.atoms().len();
    let h = |i: usize, j: usize| got.total[i * n3 + j];

    // The goldens are column-major.
    let want = golden::response(name, key);
    let rows =
        |m: &[f64]| -> Vec<f64> { (0..n3 * n3).map(|at| m[at / n3 + n3 * (at % n3)]).collect() };
    let (full, fixed) = (rows(&want.hessian), rows(&want.fixed_grid_hessian));
    let (error, fixed_error) = (distance(&got.total, &full), distance(&held.total, &fixed));
    let worth = distance(&got.total, &held.total);

    let asymmetry = largest((0..n3 * n3).map(|at| h(at / n3, at % n3) - h(at % n3, at / n3)));
    let sum = largest((0..3 * n3).map(|at| {
        let (i, k) = (at / 3, at % 3);
        (0..n3 / 3).map(|b| h(i, 3 * b + k)).sum()
    }));

    let mut rng = XorShiftRng::seed_from_u64(SEED);
    let mut product_error = 0.0_f64;
    for _ in 0..DIRECTIONS {
        let mut b: Vec<f64> = (0..n3).map(|_| rng.random_range(-1.0..1.0)).collect();
        let norm = b.iter().map(|d| d * d).sum::<f64>().sqrt();
        b.iter_mut().for_each(|d| *d /= norm);
        let product: Vec<f64> = (0..n3)
            .map(|i| (0..n3).map(|j| h(i, j) * b[j]).sum())
            .collect();
        product_error = product_error.max(distance(&product, &difference(&test, functional, &b)));
    }

    println!(
        "{name:12} {key:7} |H|∞ {:.4}  difference {product_error:.1e}  PySCF {error:.1e}  \
         asymmetry {asymmetry:.1e}  row sums {sum:.1e}  held grid: PySCF {fixed_error:.1e}, off the \
         full {worth:.1e}  {seconds:.1} s, products {:?}",
        largest(got.total.iter().copied()),
        got.iterations
    );
    let xc = ["xc, explicit", "xc, riding", "xc, weight"];
    for (term, values) in (TERMS.into_iter())
        .zip(&got.terms)
        .chain(xc.into_iter().zip(&got.xc))
    {
        println!(
            "    {name} {key} {term:18} |H|∞ {:.6}",
            largest(values.iter().copied())
        );
    }
    for (what, error, bar) in [
        ("a product, against the difference", product_error, BAR),
        ("an element, against PySCF", error, BAR),
        ("H − Hᵀ", asymmetry, SYMMETRY_BAR),
        ("a row's sum over atoms", sum, SYMMETRY_BAR),
        (
            "the held grid's, against PySCF",
            fixed_error,
            FIXED_GRID_BAR,
        ),
    ] {
        assert!(error <= bar, "{name} {key}: {what}: {error:e}");
    }
}

macro_rules! cases {
    ($($molecule:ident)*) => {$(
        mod $molecule {
            use super::*;

            #[test]
            fn lda() {
                check(stringify!($molecule), "lda_vwn", Functional::SlaterVwn5);
            }

            #[test]
            fn pbe() {
                check(stringify!($molecule), "pbe", Functional::Pbe);
            }

            #[test]
            fn b3lyp() {
                check(stringify!($molecule), "b3lyp", Functional::B3lyp);
            }
        }
    )*};
}

cases!(water formaldehyde h2s);
