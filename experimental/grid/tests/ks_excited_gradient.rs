//! `ks_excitations::gradient` (#6570): the total gradient of the two lowest
//! singlet states, TDA and TDDFT, at level 1 under the LDA, PBE and B3LYP,
//! `ks_scf::gradient`'s with the excitation energy's, against (a) the
//! committed differences of PySCF's total excited-state energy along three
//! seeded directions (`tests/data/ks_excited.json`: the SCF, the grid and
//! the states built again at every point); and its translation invariance.

use std::time::Instant;

use fb_grid::ks_excitations::{gradient, gradient_on, matrices, tda, tddft};
use fb_grid::ks_hessian::GridResponse;
use fb_grid::ks_scf::{self, Rks, rks};
use fb_grid::xc::Functional;
use fb_host_scf::molecules;
use fb_host_scf::rhf::Options;

#[path = "common/ks_excited.rs"]
mod golden;

/// Against the difference, hartree/bohr.
const BAR: f64 = 1e-7;
/// The gradient's sum over the atoms, hartree/bohr.
const TRANSLATION_BAR: f64 = 1e-9;
/// The grid's level.
const LEVEL: usize = 1;
/// The SCF's residual, the excitation energy's gradient first order in it.
const TOLERANCE: f64 = 1e-9;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn converged(name: &str, functional: Functional, level: usize) -> Rks {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options {
        tolerance: TOLERANCE,
        ..Options::default()
    };
    rks(&test.molecule, &basis, &aux, level, functional, &options).expect("the SCF")
}

fn check(name: &str, key: &str, functional: Functional) {
    let rks = converged(name, functional, LEVEL);
    let ground = ks_scf::gradient(&rks).expect("the ground state's").total;
    let built = matrices(&rks);
    let found = [tda(&rks, &built).unwrap(), tddft(&rks, &built).unwrap()];

    let golden = golden::excited(name, key, LEVEL);
    let directions = golden::directions(name);
    let golden = [("TDA", golden.tda), ("TDDFT", golden.tddft)];
    for ((kind, states), found) in golden.iter().zip(&found) {
        assert!(!states.is_empty(), "{name} {key} {kind}: no golden state");
        for want in states {
            let start = Instant::now();
            let own = gradient(&rks, found, want.state).expect("the gradient");
            let seconds = start.elapsed().as_secs_f64();
            let total: Vec<f64> = own.iter().zip(&ground).map(|(a, b)| a + b).collect();
            let translation = largest((0..3).map(|k| total.iter().skip(k).step_by(3).sum()));
            let error = largest(directions.iter().zip(&want.difference).map(|(d, want)| {
                let slope: f64 = d.iter().zip(&total).map(|(d, g)| d * g).sum();
                slope - want
            }));
            let label = format!("{name} {key} {kind} state {}", want.state);
            println!(
                "{label}: |g|∞ {:.6}, |∂ω|∞ {:.6}; difference {error:.1e} (itself good to {:.1e})  \
                 translation {translation:.1e}  {seconds:.2} s",
                largest(total.iter().copied()),
                largest(own.iter().copied()),
                largest(want.error.iter().copied()),
            );
            assert!(error <= BAR, "{label}: {error:e} off the difference");
            assert!(
                translation <= TRANSLATION_BAR,
                "{label}: translation {translation:e}"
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

/// What a held grid costs the lowest TDA state's gradient, of its total
/// energy and of the excitation energy alone, each at levels 1 and 3. The
/// bar is only that a finer grid costs less.
fn fixed_grid(name: &str, functional: Functional) {
    let costs = [1, 3].map(|level| {
        let rks = converged(name, functional, level);
        let states = tda(&rks, &matrices(&rks)).unwrap();
        let ground = ks_scf::gradient(&rks).expect("the ground state's").xc;
        let [full, fixed] = [GridResponse::Full, GridResponse::Fixed]
            .map(|grid| gradient_on(&rks, &states, 0, grid).expect("the gradient"));
        let own: Vec<f64> = full.iter().zip(&fixed).map(|(a, b)| a - b).collect();
        let ground: Vec<f64> = (ground.riding.iter().zip(&ground.weight))
            .map(|(r, w)| r + w)
            .collect();
        let total = largest(own.iter().zip(&ground).map(|(a, b)| a + b));
        let [own, ground] = [own, ground].map(largest);
        println!(
            "{name} {functional:?} level {level}: a held grid costs the TDA state's gradient \
             {total:.1e}, the ground state's {ground:.1e}, the excitation energy's {own:.1e}"
        );
        total
    });
    assert!(costs[1] < costs[0], "{name} {functional:?}: {costs:?}");
}

#[test]
fn a_held_grid_water() {
    for functional in [Functional::SlaterVwn5, Functional::Pbe, Functional::B3lyp] {
        fixed_grid("water", functional);
    }
}
