//! `fb_grid::ks_scf::cubic`: the third nuclear derivatives of the
//! self-consistent DF-RKS energy of water, formaldehyde and H2S, `lda,vwn`,
//! `pbe,pbe` and B3LYP on the SSF grid at level 1, contracted with the two
//! seeded pairs of unit directions of `tests/data/ks_cubic.json`
//! (`tests/data/README.md`, "`ks_cubic`"), at SCFs and responses converged
//! to 1e-10:
//!
//! - against the committed five-point difference of `ks_scf::hessian`'s
//!   product, the SCF converged and the grid rebuilt at every displaced
//!   geometry: 1e-7 hartree/bohr³;
//! - `C(a, b) = C(b, a)` on the first pair and `Σ_A C(a, b)_A = 0` on both,
//!   to 1e-9: first order in the residuals, 1e-10.

use std::time::Instant;

use fb_grid::ks_scf::{cubic, rks};
use fb_grid::xc::Functional;
use fb_host_scf::cphf;
use fb_host_scf::molecules;
use fb_host_scf::rhf::Options;

#[path = "common/ks_cubic.rs"]
mod golden;

/// Hartree/bohr³.
const BAR: f64 = 1e-7;
const SYMMETRY_BAR: f64 = 1e-9;
/// The SCF's and the response's.
const TOLERANCE: f64 = 1e-10;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

fn check(name: &str, key: &str, functional: Functional) {
    let test = molecules::load(name).unwrap();
    let options = Options {
        tolerance: TOLERANCE,
        ..Options::default()
    };
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let level = golden::LEVEL;
    let rks = rks(&test.molecule, &basis, &aux, level, functional, &options).expect("the SCF");
    let response = cphf::Options {
        tolerance: TOLERANCE,
        ..cphf::Options::default()
    };
    let of = |a: &[f64], b: &[f64]| cubic(&rks, a, b, &response).expect("the cubic");
    for (i, pair) in golden::cubic(name, key).iter().enumerate() {
        let start = Instant::now();
        let got = of(&pair.a, &pair.b);
        let seconds = start.elapsed().as_secs_f64();
        let error = distance(&got, &pair.difference);
        let sum = largest((0..3).map(|k| got.iter().skip(k).step_by(3).sum()));
        // On the first pair alone: it doubles the pair's time.
        let asymmetry = (i == 0).then(|| distance(&got, &of(&pair.b, &pair.a)));
        println!(
            "{name:12} {key:7} seed {}: |C|∞ {:.4}  difference {error:.1e} (its own {:.1e})  sum \
             {sum:.1e}  asymmetry {}  {seconds:.1} s",
            pair.seed,
            largest(got.iter().copied()),
            pair.step_error,
            asymmetry.map_or("not taken".into(), |x| format!("{x:.1e}")),
        );
        for (what, error, bar) in [
            ("against the difference", error, BAR),
            ("its sum over the atoms", sum, SYMMETRY_BAR),
            ("C(a, b) − C(b, a)", asymmetry.unwrap_or(0.0), SYMMETRY_BAR),
        ] {
            assert!(
                error <= bar,
                "{name} {key}, seed {}: {what}: {error:e}",
                pair.seed
            );
        }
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
