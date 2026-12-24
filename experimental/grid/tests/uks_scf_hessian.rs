//! `fb_grid::uks_scf::hessian` (#6293): the nuclear Hessian of the
//! self-consistent DF-UKS of triplet methylene and the NH2 radical,
//! `lda,vwn`, `pbe,pbe` and B3LYP on the SSF grid at level 1, at SCFs
//! converged to 1e-10 and responses to 1e-8:
//!
//! - its product with seeded unit directions against the five-point
//!   difference of `uks_scf::gradient` along each, the SCF converged and the
//!   grid rebuilt at every displaced geometry: 1e-6 hartree/bohr²;
//! - every element against the golden (`tests/data/README.md`, "`uks`"), the
//!   same difference of PySCF's gradient with `grid_response` and
//!   `auxbasis_response`: 1e-6;
//! - symmetric, and its rows summing to zero over the atoms: 1e-7, first
//!   order in the response's residual;
//! - with the grid held ([`GridResponse::Fixed`]), every element against
//!   PySCF's analytic Hessian, which holds it in the semilocal part: 1e-5.
//!   What the grid's response is worth is printed, and is over a hundred
//!   times that bar, so neither reference passes for the other;
//! - a singlet's, water's under `pbe,pbe`, against `ks_scf::hessian`, the
//!   total and every term: 1e-7.
//!
//! The step and its error are `tests/ks_scf_hessian.rs`'s.

use std::time::Instant;

use fb_grid::ks_hessian::GridResponse;
use fb_grid::ks_scf::{self, HessianOptions, rks};
use fb_grid::uks_scf::{gradient, hessian};
use fb_grid::xc::Functional;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::Options;
use fb_integrals_host::df_hessian::TERMS;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/uks_scf.rs"]
mod converged;

use converged::{displaced, golden, run};

const BAR: f64 = 1e-6;
const FIXED_GRID_BAR: f64 = 1e-5;
const SYMMETRY_BAR: f64 = 1e-7;
/// On a singlet's Hessian against the closed shell's, hartree/bohr².
const SINGLET_BAR: f64 = 1e-7;
const SEED: u64 = 6293;
const DIRECTIONS: usize = 3;
/// The displacement along a unit direction, bohr.
const STEP: f64 = 2e-3;
const LEVEL: usize = golden::RESPONSE_LEVEL;

fn options() -> Options {
    Options {
        tolerance: 1e-10,
        ..Options::default()
    }
}

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

/// The five-point difference of the gradient along `direction`.
fn difference(test: &TestMolecule, functional: Functional, direction: &[f64]) -> Vec<f64> {
    let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0].map(|t| {
        let moved = displaced(test, direction, t * STEP);
        let uks = run(&moved, functional, LEVEL, &options());
        gradient(&uks).expect("the gradient").total
    });
    (0..a.len())
        .map(|i| (a[i] - d[i] + 8.0 * (c[i] - b[i])) / (12.0 * STEP))
        .collect()
}

/// The Hessian's terms, named: [`TERMS`]' five, then the xc part's three.
fn terms(hessian: &ks_scf::Hessian) -> impl Iterator<Item = (&'static str, &Vec<f64>)> {
    let xc = ["xc, explicit", "xc, riding", "xc, weight"];
    (TERMS.into_iter().zip(&hessian.terms)).chain(xc.into_iter().zip(&hessian.xc))
}

fn check(name: &str, key: &str) {
    let uks = converged::radical(name, key, LEVEL, &options());
    let start = Instant::now();
    let got = hessian(&uks, &HessianOptions::default()).expect("the Hessian");
    let seconds = start.elapsed().as_secs_f64();
    let held = HessianOptions {
        grid: GridResponse::Fixed,
        ..HessianOptions::default()
    };
    let held = hessian(&uks, &held).expect("the Hessian on a held grid");
    let test = molecules::load(name).unwrap();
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
        let want = difference(&test, uks.functional, &b);
        product_error = product_error.max(distance(&product, &want));
    }

    println!(
        "{name:9} {key:7} |H|∞ {:.4}  difference {product_error:.1e}  PySCF {error:.1e}  \
         asymmetry {asymmetry:.1e}  row sums {sum:.1e}  held grid: PySCF {fixed_error:.1e}, off the \
         full {worth:.1e}  {seconds:.1} s, products {:?}",
        largest(got.total.iter().copied()),
        got.iterations
    );
    for (term, values) in terms(&got) {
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
                check(stringify!($molecule), "lda_vwn");
            }

            #[test]
            fn pbe() {
                check(stringify!($molecule), "pbe");
            }

            #[test]
            fn b3lyp() {
                check(stringify!($molecule), "b3lyp");
            }
        }
    )*};
}

cases!(methylene nh2);

#[test]
fn a_singlet_is_the_closed_shell() {
    let test = molecules::load("water").unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let (functional, options) = (Functional::Pbe, options());
    let closed = rks(&test.molecule, &basis, &aux, LEVEL, functional, &options).unwrap();
    let want = ks_scf::hessian(&closed, &HessianOptions::default()).unwrap();
    let uks = run(&test, functional, LEVEL, &options);
    let got = hessian(&uks, &HessianOptions::default()).unwrap();
    let total = [("total", &got.total, &want.total)];
    let split = terms(&got)
        .zip(terms(&want))
        .map(|((term, a), (_, b))| (term, a, b));
    for (term, a, b) in total.into_iter().chain(split) {
        let error = distance(a, b);
        println!("water pbe {term:18} apart {error:.1e}");
        assert!(error <= SINGLET_BAR, "{term}: {error:e} off");
    }
}
