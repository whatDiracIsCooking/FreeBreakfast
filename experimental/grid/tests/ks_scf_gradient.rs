//! `fb_grid::ks_scf::gradient` (#5887): the nuclear gradient of the
//! self-consistent DF-RKS of water, formaldehyde and H2S, `lda,vwn`,
//! `pbe,pbe` and B3LYP on the SSF grid at level 1, at SCFs converged to
//! 1e-10:
//!
//! - against PySCF's with `grid_response` and `auxbasis_response`
//!   (`ks_scf.json`), the total and its semilocal xc part: 1e-7
//!   hartree/bohr, first order in the two SCFs' residuals;
//! - its projection on seeded unit directions against the central
//!   difference of `rks`'s energy along each, the grid rebuilt at every
//!   displaced geometry: 1e-7 hartree/bohr. It is the five-point stencil:
//!   the three-point one's own `h² E‴/6` is over the bar on some molecules
//!   (`tests/data/README.md`, "`ks_scf`"), and is printed beside it;
//! - its sum over the atoms: 1e-9, translation invariance, exact with the
//!   grid's response in.

use std::time::Instant;

use fb_basis::molecule::Molecule;
use fb_core::types::Double3;
use fb_grid::ks_scf::{Rks, gradient, rks};
use fb_grid::xc::Functional;
use fb_host_scf::molecules::{self, TestMolecule};
use fb_host_scf::rhf::Options;
use fb_integrals_host::df_gradient::TERMS;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/ks_scf.rs"]
mod golden;

const BAR: f64 = 1e-7;
const INVARIANCE_BAR: f64 = 1e-9;
const SEED: u64 = 5887;
const DIRECTIONS: usize = 3;
/// The displacement along a unit direction, bohr.
const STEP: f64 = 1e-3;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[[f64; 3]]) -> f64 {
    let b = b.as_flattened();
    assert_eq!(a.len(), b.len());
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

fn converged(test: &TestMolecule, functional: Functional) -> Rks {
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    let level = golden::GRAD_LEVEL;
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

fn check(name: &str, key: &str, functional: Functional) {
    let test = molecules::load(name).unwrap();
    let rks = converged(&test, functional);
    let start = Instant::now();
    let got = gradient(&rks).expect("the gradient");
    let seconds = start.elapsed().as_secs_f64();

    let want = golden::gradient(name, key);
    let xc = got.xc.total();
    let (total_error, xc_error) = (distance(&got.total, &want.total), distance(&xc, &want.xc));
    let force = largest((0..3).map(|k| got.total.iter().skip(k).step_by(3).sum::<f64>()));

    let mut rng = XorShiftRng::seed_from_u64(SEED);
    let (mut five_error, mut three_error, mut slopes) = (0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..DIRECTIONS {
        let mut direction: Vec<f64> = (0..got.total.len())
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let norm = direction.iter().map(|d| d * d).sum::<f64>().sqrt();
        direction.iter_mut().for_each(|d| *d /= norm);
        let slope: f64 = got.total.iter().zip(&direction).map(|(g, d)| g * d).sum();
        let at = |t: f64| {
            let moved = displaced(&test, &direction, t * STEP);
            converged(&moved, functional).scf.energy
        };
        let (near, far) = (at(1.0) - at(-1.0), at(2.0) - at(-2.0));
        five_error = five_error.max((slope - (8.0 * near - far) / (12.0 * STEP)).abs());
        three_error = three_error.max((slope - near / (2.0 * STEP)).abs());
        slopes = slopes.max(slope.abs());
    }

    println!(
        "{name:12} {key:7} |g|∞ {:.6}  PySCF {total_error:.1e}, xc {xc_error:.1e}  difference \
         {five_error:.1e} (three-point {three_error:.1e}, largest slope {slopes:.4})  force \
         {force:.1e}  {seconds:.2} s",
        largest(got.total.iter().copied())
    );
    let parts = [
        ("xc, explicit", &got.xc.explicit),
        ("xc, riding", &got.xc.riding),
        ("xc, weight", &got.xc.weight),
    ];
    for (term, values) in TERMS.into_iter().zip(&got.terms).chain(parts) {
        println!(
            "    {name} {key} {term:18} |g|∞ {:.6}",
            largest(values.iter().copied())
        );
    }
    assert_eq!(TERMS[4], "exchange");
    let exact = largest(got.terms[4].iter().copied());
    assert_eq!(exact == 0.0, functional.exact_exchange() == 0.0);
    for (what, error, bar) in [
        ("the total, against PySCF", total_error, BAR),
        ("the xc part, against PySCF", xc_error, BAR),
        ("a projection, against the difference", five_error, BAR),
        ("the sum over atoms", force, INVARIANCE_BAR),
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
