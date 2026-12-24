//! `fb_grid::ks_scf` on the range-separated hybrids CAM-B3LYP and wB97X
//! (#6565): the self-consistent DF-RKS of water, formaldehyde and H2S on the
//! SSF grid, at SCFs converged to 1e-10, against PySCF's, its long-range K
//! fitted in the same set (`ks_breadth.json`, `tests/data/README.md`).
//!
//! The bars are `tests/ks_scf.rs`'s and `tests/ks_scf_gradient.rs`'s, whose
//! module docs derive them: 1e-8 hartree on the energy and on E_xc, 1e-8 of
//! the electron count, 1e-6 of D's largest element, 1e-7 hartree/bohr on the
//! gradient and its xc part, and 1e-9 on its sum over the atoms. The
//! long-range fit adds nothing to them: both sides drop the metric's
//! directions at one floor (`fb_host_scf::jk`). That the gradient is the
//! derivative of the energy is `fb_host_scf`'s `tests/rhf_gradient.rs` for
//! the long-range exchange and `tests/ks_scf_gradient.rs` for the rest.

use fb_grid::ks_scf::{Rks, gradient, rks};
use fb_grid::xc::Functional;
use fb_host_scf::molecules;
use fb_host_scf::rhf::Options;

#[path = "common/ks_breadth.rs"]
mod golden;

const FUNCTIONALS: [(&str, Functional); 2] = [
    ("camb3lyp", Functional::CamB3lyp),
    ("wb97x", Functional::Wb97x),
];

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    largest(a.iter().zip(b).map(|(a, b)| a - b))
}

fn hold(at: &str, errors: &[(&str, f64, f64)]) {
    for (what, error, bar) in errors {
        assert!(error <= bar, "{at}: {what} is {error:e} off, over {bar:e}");
    }
}

/// The SCF at `level`, held to the golden.
fn converged(name: &str, key: &str, functional: Functional, level: usize) -> Rks {
    let test = molecules::load(name).unwrap();
    let options = Options {
        tolerance: 1e-10,
        ..Options::default()
    };
    let got = rks(
        &test.molecule,
        &test.basis().unwrap(),
        &test.aux().unwrap(),
        level,
        functional,
        &options,
    )
    .expect("the SCF converges");
    let want = golden::scf(name, key, level);
    let long = golden::long_range(key).expect("the golden is range-separated");
    assert_eq!(got.grid.points.len(), want.n_points, "the grid is PySCF's");
    assert_eq!(functional.exact_exchange(), want.exact_exchange);
    assert_eq!(functional.long_range(), Some((long.omega, long.fraction)));

    let energy = (got.scf.energy - want.energy).abs();
    let exc = (got.exc - want.exc).abs();
    let electrons = (got.electrons - want.electrons).abs();
    let d = distance(&got.scf.density, &want.density) / largest(want.density.iter().copied());
    println!(
        "{name:12} {key:8} level {level}  E {:.12}  ΔE {energy:.1e}  ΔE_xc {exc:.1e}  \
         ΔN {electrons:.1e}  D {d:.1e}  {} builds",
        got.scf.energy, got.scf.iterations
    );
    hold(
        &format!("{name} {key} level {level}"),
        &[
            ("the energy", energy, 1e-8),
            ("E_xc", exc, 1e-8),
            (
                "the electron count",
                electrons,
                2e-8 * got.scf.occupied as f64,
            ),
            ("D over its largest element", d, 1e-6),
        ],
    );
    got
}

fn matches_pyscf(name: &str) {
    for (key, functional) in FUNCTIONALS {
        let got =
            gradient(&converged(name, key, functional, golden::GRAD_LEVEL)).expect("the gradient");
        let want = golden::gradient(name, key);
        let total = distance(&got.total, want.total.as_flattened());
        let xc = distance(&got.xc.total(), want.xc.as_flattened());
        let force = largest((0..3).map(|k| got.total.iter().skip(k).step_by(3).sum::<f64>()));
        println!("{name:12} {key:8} gradient {total:.1e}  xc {xc:.1e}  force {force:.1e}");
        hold(
            &format!("{name} {key}"),
            &[
                ("the gradient", total, 1e-7),
                ("its xc part", xc, 1e-7),
                ("its sum over the atoms", force, 1e-9),
            ],
        );
    }
}

#[test]
fn water_matches_pyscf() {
    matches_pyscf(golden::MOLECULES[0]);
}

#[test]
fn formaldehyde_matches_pyscf() {
    matches_pyscf(golden::MOLECULES[1]);
}

#[test]
fn h2s_matches_pyscf() {
    matches_pyscf(golden::MOLECULES[2]);
}

#[test]
fn water_matches_pyscf_at_level_3() {
    for (key, functional) in FUNCTIONALS {
        converged("water", key, functional, golden::LEVELS[1]);
    }
}
