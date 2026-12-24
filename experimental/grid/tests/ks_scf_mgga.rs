//! `fb_grid::ks_scf` with a meta-GGA: the self-consistent TPSS and r2SCAN of
//! water, formaldehyde and H2S, density-fitted in the tree's cc-pVDZ and
//! cc-pVDZ-JKFIT on the SSF grid, against PySCF's `dft.RKS(mol).density_fit`
//! on the same grid (`ks_breadth.json`): the energy and D at level 1, and at
//! level 3 on water, and the gradient, with its grid response, at level 1.
//! And everything that takes a kernel refuses the functional by name.
//!
//! **The bars** are `tests/ks_scf.rs`'s and `tests/ks_scf_gradient.rs`'s, at
//! points both sides converge to a commutator of 1e-9 or under: the energy
//! 1e-8 hartree, second order in it, and E_xc and the electron count to the
//! same, first order; D 1e-6 of its largest element and the gradient 1e-7
//! hartree/bohr, first order. The functionals themselves agree to 1e-12, but
//! for the correlation of TPSS, 1e-10 (libxc's zeta threshold,
//! `tests/data/README.md`, "The meta-GGAs"): far under them.

use std::panic::{AssertUnwindSafe, catch_unwind};

use fb_grid::ks_cubic::cubic_times;
use fb_grid::ks_excitations::{matrices, triplet_matrices};
use fb_grid::ks_scf::{self, HessianOptions, Rks, gradient, hessian, polarizability, rks};
use fb_grid::xc::Functional;
use fb_host_scf::rhf::Options;
use fb_host_scf::{cphf, molecules};

#[path = "common/ks_breadth.rs"]
mod golden;

const ENERGY_BAR: f64 = 1e-8;
const DENSITY_BAR: f64 = 1e-6;
const GRADIENT_BAR: f64 = 1e-7;
/// `tests/ks_scf_gradient.rs`'s.
const FORCE_BAR: f64 = 1e-9;

fn converged(name: &str, level: usize, functional: Functional) -> Rks {
    let test = molecules::load(name).unwrap();
    let (basis, aux) = (test.basis().unwrap(), test.aux().unwrap());
    let options = Options::default();
    rks(&test.molecule, &basis, &aux, level, functional, &options).expect("the SCF converges")
}

/// The energy, E_xc, the electron count and D at `level`.
fn check_scf(name: &str, key: &str, level: usize, got: &Rks) {
    let want = golden::scf(name, key, level);
    assert_eq!(got.grid.points.len(), want.n_points, "the grid is PySCF's");
    assert_eq!(got.scf.exchange, want.exact_exchange);
    let largest = want.density.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    let density =
        (got.scf.density.iter().zip(&want.density)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    let count = 2.0 * got.scf.occupied as f64;
    println!(
        "{name} {key} level {level}: E {:.12}, {} builds (PySCF's {})",
        got.scf.energy, got.scf.iterations, want.cycles
    );
    for (what, error, bar) in [
        ("the energy", got.scf.energy - want.energy, ENERGY_BAR),
        ("E_xc", got.exc - want.exc, ENERGY_BAR),
        ("N", got.electrons - want.electrons, 1e-8 * count),
        ("D over its largest", density / largest, DENSITY_BAR),
    ] {
        println!("  {what} off {:.1e}, bar {bar:.1e}", error.abs());
        assert!(error.abs() <= bar, "{name} {key} level {level}: {what}");
    }
}

/// The gradient and its xc part.
fn check_gradient(name: &str, key: &str, got: &Rks) {
    let want = golden::gradient(name, key);
    let ours = gradient(got).expect("the gradient");
    for (what, ours, want) in [
        ("the gradient", &ours.total, &want.total),
        ("its xc part", &ours.xc.total(), &want.xc),
    ] {
        let error =
            (ours.iter().zip(want.as_flattened())).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        println!("{name} {key}: {what} off {error:.1e}, bar {GRADIENT_BAR:.1e}");
        assert_eq!(ours.len(), 3 * want.len());
        assert!(error <= GRADIENT_BAR, "{name} {key}: {what}");
    }
    let largest = |x: &mut dyn Iterator<Item = f64>| x.fold(0.0_f64, |m, x| m.max(x.abs()));
    let total = &ours.total;
    let force = largest(&mut (0..3).map(|k| total.iter().skip(k).step_by(3).sum()));
    println!(
        "{name} {key}: its largest component {:.6}, its sum over the atoms {force:.1e}, bar \
         {FORCE_BAR:.1e}",
        largest(&mut total.iter().copied())
    );
    assert!(force <= FORCE_BAR, "{name} {key}: the sum over the atoms");
}

fn check(key: &str, functional: Functional) {
    let [coarse, fine] = golden::LEVELS;
    assert_eq!(coarse, golden::GRAD_LEVEL);
    for name in golden::MOLECULES {
        let got = converged(name, coarse, functional);
        check_scf(name, key, coarse, &got);
        check_gradient(name, key, &got);
    }
    check_scf("water", key, fine, &converged("water", fine, functional));
}

#[test]
fn tpss_matches_pyscf() {
    check("tpss", Functional::Tpss);
}

#[test]
fn r2scan_matches_pyscf() {
    check("r2scan", Functional::R2scan);
}

/// Each entry point that takes f_xc or its derivative names the functional
/// it refuses: an error where it returns a `Result` of its own making, else
/// a panic.
#[test]
fn the_response_refuses_a_meta_gga_by_name() {
    for functional in [Functional::Tpss, Functional::R2scan] {
        let scf = converged("water", 1, functional);
        let name = format!("{functional:?} is a meta-GGA");
        let still = vec![0.0; 3 * scf.grid.nuclei.len()];
        let errors = [
            polarizability(&scf, &cphf::Options::default()).err(),
            hessian(&scf, &HessianOptions::default()).err(),
            ks_scf::cubic(&scf, &still, &still, &cphf::Options::default()).err(),
        ];
        for error in errors {
            let error = error.expect("refused").to_string();
            assert!(error.contains(&name), "{error}");
        }
        let cubic = || {
            let _ = cubic_times(
                &scf.grid,
                &scf.basis,
                &scf.scf.density,
                functional,
                &still,
                &still,
            );
        };
        let calls: [(&str, &dyn Fn()); 3] = [
            ("the singlets", &|| drop(matrices(&scf))),
            ("the triplets", &|| drop(triplet_matrices(&scf))),
            ("the cubic", &cubic),
        ];
        for (what, call) in calls {
            let panic = catch_unwind(AssertUnwindSafe(call)).expect_err(what);
            let message = panic.downcast_ref::<String>().expect("a message");
            assert!(message.contains(&name), "{what}: {message}");
        }
    }
}
