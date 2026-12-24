//! `ks_excitations::relaxed_density` (#6568): the relaxed dipole
//! `−tr(P_rel r)` of the two lowest singlet states, TDA and TDDFT, at level 1
//! under the LDA, PBE and B3LYP,
//!
//! - against (a) the central difference of the excitation energy over a
//!   uniform field, the SCF and every state solved again in it, for water
//!   and formaldehyde;
//! - against PySCF's (`tests/data/ks_excited.json`), for H2S too;
//!
//! and the difference densities' own identities: no charge, and symmetric.

use std::time::Instant;

use fb_grid::ao::Ao;
use fb_grid::ks::vxc;
use fb_grid::ks_excitations::{Excitations, matrices, relaxed_density, tda, tddft};
use fb_grid::ks_scf::{Rks, rks};
use fb_grid::xc::Functional;
use fb_host_scf::cphf::dipole_matrices;
use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::molecules;
use fb_host_scf::rhf::{Options, core_hamiltonian, rhf};
use fb_integrals_host::s_overlap::overlap;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

#[path = "common/ks_excited.rs"]
mod golden;

/// Against the difference, a.u.
const DIFFERENCE_BAR: f64 = 1e-7;
/// Against PySCF, a.u.
const GOLDEN_BAR: f64 = 1e-6;
/// The charge of a difference density, whose elements' rounding is 1e-16 of
/// order one over 38 functions at most.
const CHARGE_BAR: f64 = 1e-12;
/// The grid's level.
const LEVEL: usize = 1;
/// The approximations, in [`states`]' order.
const KINDS: [&str; 2] = ["TDA", "TDDFT"];
const SEED: u64 = 6568;
/// The finite field's step, a.u.
const STEP: f64 = 1e-4;
/// Every SCF's residual. An excitation energy is first order in it and the
/// difference multiplies its error by `1.5/STEP`: 1.5e-8 a.u.
const TOLERANCE: f64 = 1e-12;
/// The states of each kind.
const STATES: usize = 2;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The TDA and the TDDFT states of `rks`.
fn states(rks: &Rks) -> [Excitations; 2] {
    let built = matrices(rks);
    [tda(rks, &built).unwrap(), tddft(rks, &built).unwrap()]
}

/// `reference` converged again under `h + e field`, on its grid.
fn in_field(reference: &Rks, field: &[f64], e: f64) -> Rks {
    let mut rks = reference.clone();
    let ao = Ao::new(&rks.basis);
    let core = core_hamiltonian(&rks.basis, &rks.molecule);
    let core: Vec<f64> = core.iter().zip(field).map(|(h, m)| h + e * m).collect();
    let mut hook = |d: &[f64]| {
        let xc = vxc(&rks.grid, &ao, d, rks.functional).expect("V_xc");
        (xc.matrix, xc.exc)
    };
    let options = Options {
        tolerance: TOLERANCE,
        exchange: rks.functional.exact_exchange(),
        ..Options::default()
    };
    let (molecule, basis, aux) = (&rks.molecule, &rks.basis, &rks.aux);
    let scf = rhf(molecule, basis, aux, &core, Some(&mut hook), &options).expect("the SCF");
    rks.scf = scf;
    rks
}

/// Every check of one molecule and functional, the difference if asked.
///
/// The difference is the five-point one over [`STEP`]. The three-point one's
/// truncation, `h²/6` of the third derivative, is no bound on the code: that
/// derivative is 40 a.u. for water's lowest state and 250 for formaldehyde's
/// second, 4e-7 a.u. of truncation, which the test prints beside it.
fn check(name: &str, key: &str, functional: Functional, difference: bool) {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options {
        tolerance: TOLERANCE,
        ..Options::default()
    };
    let rks = rks(&test.molecule, &basis, &aux, LEVEL, functional, &options).expect("the SCF");
    let dipoles = dipole_matrices(&basis);
    let n = rks.scf.fit.nao();
    let s = unpack_lower(n, &overlap(&basis));

    let mut rng = XorShiftRng::seed_from_u64(SEED);
    let axis = [(); 3].map(|()| rng.random_range(-1.0..1.0));
    let norm = axis.iter().map(|x: &f64| x * x).sum::<f64>().sqrt();
    let axis = axis.map(|x| x / norm);
    let field: Vec<f64> = (0..n * n)
        .map(|at| (0..3).map(|k| axis[k] * dipoles[k][at]).sum())
        .collect();
    let moved = difference
        .then(|| [-2.0, -1.0, 1.0, 2.0].map(|at| states(&in_field(&rks, &field, at * STEP))));

    let want = golden::excited(name, key, LEVEL);
    let want = [want.tda, want.tddft];
    for (kind, found) in states(&rks).iter().enumerate() {
        let what = KINDS[kind];
        for state in 0..STATES {
            let start = Instant::now();
            let relaxed = relaxed_density(&rks, found, state).expect("the Z-vector");
            let seconds = start.elapsed().as_secs_f64();
            let dipole = [0, 1, 2].map(|k| -dot(&relaxed.density, &dipoles[k]));
            let unrelaxed = [0, 1, 2].map(|k| -dot(&relaxed.unrelaxed, &dipoles[k]));
            let label = format!("{name} {key} {what} state {state}");
            println!(
                "{label}: ω {:.6}, dipole {dipole:.6?}, unrelaxed {unrelaxed:.6?}, |z|∞ {:.1e}, \
                 {seconds:.2} s",
                found.energies[state],
                largest(relaxed.z.iter().copied()),
            );
            for (density, which) in [(&relaxed.unrelaxed, "P"), (&relaxed.density, "P_rel")] {
                let charge = dot(density, &s).abs();
                let asymmetry =
                    largest((0..n * n).map(|at| density[at] - density[at / n + n * (at % n)]));
                assert!(charge <= CHARGE_BAR, "{label}: {which}'s charge {charge:e}");
                assert!(asymmetry <= CHARGE_BAR, "{label}: {which} by {asymmetry:e}");
            }

            if let Some(moved) = &moved {
                let [m2, m1, p1, p2] = moved.each_ref().map(|at| at[kind].energies[state]);
                let three = (p1 - m1) / (2.0 * STEP);
                let five = (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * STEP);
                // dω/dE = tr(P_rel r) in the field h + E · r.
                let slope = -(0..3).map(|k| axis[k] * dipole[k]).sum::<f64>();
                let error = (five - slope).abs();
                println!(
                    "    against the difference {error:.1e}, the three-point one {:.1e}",
                    (three - slope).abs()
                );
                assert!(
                    error <= DIFFERENCE_BAR,
                    "{label}: {error:e} off the difference"
                );
            }
            if let Some(want) = want[kind].iter().find(|w| w.state == state) {
                let energy = (found.energies[state] - want.excitation_energy).abs();
                let error = largest((0..3).map(|k| dipole[k] - want.relaxed_dipole[k]));
                println!("    against PySCF {error:.1e}, ω {energy:.1e}");
                assert!(error <= GOLDEN_BAR, "{label}: {error:e} off PySCF's");
            }
        }
    }
}

macro_rules! cases {
    ($($molecule:ident $difference:literal)*) => {$(
        mod $molecule {
            use super::*;

            #[test]
            fn lda() {
                check(stringify!($molecule), "lda_vwn", Functional::SlaterVwn5, $difference);
            }

            #[test]
            fn pbe() {
                check(stringify!($molecule), "pbe", Functional::Pbe, $difference);
            }

            #[test]
            fn b3lyp() {
                check(stringify!($molecule), "b3lyp", Functional::B3lyp, $difference);
            }
        }
    )*};
}

cases!(water true formaldehyde true h2s false);
