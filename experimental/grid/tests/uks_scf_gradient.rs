//! `fb_grid::uks_scf::gradient` (#6288): the nuclear gradient of the
//! self-consistent DF-UKS of triplet methylene and the NH2 radical,
//! `lda,vwn`, `pbe,pbe` and B3LYP on the SSF grid at level 1, at SCFs
//! converged to 1e-10:
//!
//! - against PySCF's with `grid_response` and `auxbasis_response`
//!   (`uks.json`), the total and its semilocal xc part: 1e-7 hartree/bohr,
//!   first order in the two SCFs' residuals;
//! - its projection on seeded unit directions against the five-point
//!   difference of `uks`'s energy along each, the grid rebuilt at every
//!   displaced geometry: 1e-7 hartree/bohr. The three-point one's own
//!   `h² E‴/6` is of the bar's order (`tests/ks_scf_gradient.rs`), and is
//!   printed beside it;
//! - its sum over the atoms: 1e-9, translation invariance, exact with the
//!   grid's response in;
//! - a singlet's, water's under `pbe,pbe`, against `ks_scf::gradient`, the
//!   total and every term: 1e-9.

use std::time::Instant;

use fb_grid::ks_scf::{self, rks};
use fb_grid::uks_scf::gradient;
use fb_grid::xc::Functional;
use fb_host_scf::molecules;
use fb_host_scf::rhf::Options;
use fb_integrals_host::df_gradient::TERMS;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/uks_scf.rs"]
mod converged;

use converged::{displaced, functional, golden, run};

const BAR: f64 = 1e-7;
const INVARIANCE_BAR: f64 = 1e-9;
/// On a singlet's gradient against the closed shell's, hartree/bohr.
const SINGLET_BAR: f64 = 1e-9;
const SEED: u64 = 6288;
const DIRECTIONS: usize = 3;
/// The displacement along a unit direction, bohr.
const STEP: f64 = 1e-3;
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

/// The gradient's terms, named: [`TERMS`]' six, then the xc part's three.
fn terms(gradient: &ks_scf::Gradient) -> impl Iterator<Item = (&'static str, &Vec<f64>)> {
    let xc = [
        ("xc, explicit", &gradient.xc.explicit),
        ("xc, riding", &gradient.xc.riding),
        ("xc, weight", &gradient.xc.weight),
    ];
    TERMS.into_iter().zip(&gradient.terms).chain(xc)
}

fn check(name: &str, key: &str) {
    let uks = converged::radical(name, key, LEVEL, &options());
    let start = Instant::now();
    let got = gradient(&uks).expect("the gradient");
    let seconds = start.elapsed().as_secs_f64();

    let want = golden::gradient(name, key);
    let total_error = distance(&got.total, want.total.as_flattened());
    let xc_error = distance(&got.xc.total(), want.xc.as_flattened());
    let force = largest((0..3).map(|k| got.total.iter().skip(k).step_by(3).sum::<f64>()));

    let test = molecules::load(name).unwrap();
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
            run(&moved, uks.functional, LEVEL, &options()).scf.energy
        };
        let (near, far) = (at(1.0) - at(-1.0), at(2.0) - at(-2.0));
        five_error = five_error.max((slope - (8.0 * near - far) / (12.0 * STEP)).abs());
        three_error = three_error.max((slope - near / (2.0 * STEP)).abs());
        slopes = slopes.max(slope.abs());
    }

    println!(
        "{name:9} {key:7} |g|∞ {:.6}  PySCF {total_error:.1e}, xc {xc_error:.1e}  difference \
         {five_error:.1e} (three-point {three_error:.1e}, largest slope {slopes:.4})  force \
         {force:.1e}  {seconds:.2} s",
        largest(got.total.iter().copied())
    );
    for (term, values) in terms(&got) {
        println!(
            "    {name} {key} {term:18} |g|∞ {:.6}",
            largest(values.iter().copied())
        );
    }
    assert_eq!(TERMS[4], "exchange");
    let exact = largest(got.terms[4].iter().copied());
    assert_eq!(exact == 0.0, functional(key).exact_exchange() == 0.0);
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
    let want = ks_scf::gradient(&closed).unwrap();
    let got = gradient(&run(&test, functional, LEVEL, &options)).unwrap();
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
