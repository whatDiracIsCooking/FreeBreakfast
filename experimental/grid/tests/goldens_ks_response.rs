//! Every Kohn-Sham response golden (`tests/data/ks_response*`, written by
//! `tools/grid/reference_ks_response.py`) loads by `common/ks_response.rs`
//! and is what `tests/data/README.md` ("`ks_response`") says of it: the
//! geometries `fb_host_scf::molecules`' and the energies the `ks_scf`
//! golden's; the polarizability symmetric and positive definite; at least
//! ten excitations of each kind, ascending, each TDDFT one at or under its
//! TDA one; and the Hessian symmetric with rows that sum to zero over the
//! atoms, to the header's bar, where the analytic one's do not have to.

use fb_host_scf::molecules;

#[path = "common/ks_response.rs"]
mod golden;
#[path = "common/ks_scf.rs"]
mod ks_scf;

use golden::{FUNCTIONALS, LEVEL, MOLECULES, find, header, response};

/// The issue's bar on the Hessian's symmetry and its rows' sums: gradients
/// good to 1e-9 over a 2e-3 bohr step.
const HESSIAN_BAR: f64 = 1e-6;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

#[test]
fn the_header_names_the_cases_at_the_molecules_geometries() {
    let h = header();
    assert_eq!(h["level"], LEVEL);
    assert_eq!(h["bars"]["hessian"], HESSIAN_BAR);
    let cases = h["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), MOLECULES.len());
    for (case, name) in cases.iter().zip(MOLECULES) {
        assert_eq!(case["name"], name);
        let test = molecules::load(name).expect("the molecule reads");
        let coords = case["coords_bohr"].as_array().expect("coordinates");
        assert_eq!(coords.len(), test.molecule.atoms().len(), "{name}");
        for (atom, r) in test.molecule.atoms().iter().zip(coords) {
            let r = [0, 1, 2].map(|k| r[k].as_f64().expect("a coordinate"));
            assert_eq!(r, [atom.position.x, atom.position.y, atom.position.z]);
        }
        let rows = case["responses"].as_array().expect("responses");
        assert_eq!(rows.len(), FUNCTIONALS.len(), "{name}");
        for functional in FUNCTIONALS {
            find(&case["responses"], "functional", functional);
        }
    }
}

#[test]
fn every_response_is_what_it_says() {
    for name in MOLECULES {
        for functional in FUNCTIONALS {
            let what = format!("{name} {functional}");
            let r = response(name, functional);
            let energy = ks_scf::scf(name, functional, LEVEL).energy;
            assert!((r.energy - energy).abs() <= 1e-12 * energy.abs(), "{what}");

            // Symmetric, and positive definite by its leading minors.
            let a = r.polarizability;
            let transposed = [0, 1, 2].map(|k| a.map(|row| row[k]));
            assert_eq!(a, transposed, "{what}");
            let two = a[0][0] * a[1][1] - a[0][1] * a[1][0];
            let three = two * a[2][2] - a[0][0] * a[1][2] * a[2][1] - a[1][1] * a[0][2] * a[2][0]
                + 2.0 * a[0][1] * a[1][2] * a[2][0];
            assert!(a[0][0] > 0.0 && two > 0.0 && three > 0.0, "{what}: {a:?}");

            for (kind, states) in [("TDA", &r.tda), ("TDDFT", &r.tddft)] {
                assert!(states.len() >= 10, "{what}: {} {kind}", states.len());
                assert!(states[0] > 0.0, "{what} {kind}");
                assert!(states.is_sorted(), "{what} {kind}");
            }
            // A + B and A − B positive definite: ω <= the TDA energy.
            assert!(r.tddft.iter().zip(&r.tda).all(|(w, a)| w <= a), "{what}");

            let n = 3 * molecules::load(name).unwrap().molecule.atoms().len();
            let h = &r.hessian;
            let asymmetry = largest((0..n * n).map(|k| h[k] - h[k / n + n * (k % n)]));
            let sums = largest((0..3 * n).map(|k| {
                let (i, axis) = (k / 3, k % 3);
                (axis..n).step_by(3).map(|j| h[i + n * j]).sum::<f64>()
            }));
            let gap = largest(h.iter().zip(&r.fixed_grid_hessian).map(|(a, b)| a - b));
            println!(
                "{what:20} asymmetry {asymmetry:.1e}  sums {sums:.1e}  the analytic one off by \
                 {gap:.1e}"
            );
            assert!(asymmetry <= HESSIAN_BAR, "{what}: {asymmetry:e}");
            assert!(sums <= HESSIAN_BAR, "{what}: {sums:e}");
            // The missing grid response, far over the bar.
            assert!(gap > 1e2 * HESSIAN_BAR, "{what}: {gap:e}");
        }
    }
}
