//! Every open-shell Kohn-Sham golden (`tests/data/uks*`, written by
//! `tools/grid/reference_uks.py`) loads by `common/uks.rs` and is what
//! `tests/data/README.md` ("`uks`") says of it: the geometries
//! `fb_host_scf::molecules`'; each spin density a projector of its own
//! electron count in the tree's overlap, and `<S^2>` the two densities';
//! each SCF a minimum; each gradient's sums over the atoms zero; the
//! polarizability symmetric and positive definite; at least ten excitations
//! of each kind, ascending, each TDDFT one at or under its TDA one; the
//! Hessian symmetric with rows that sum to zero over the atoms; and a closed
//! shell's lowest triplet under its lowest singlet.

use fb_host_scf::linalg::unpack_lower;
use fb_host_scf::molecules;
use fb_integrals_host::s_overlap::overlap;

#[path = "common/uks.rs"]
mod golden;
#[path = "common/ks_response.rs"]
mod ks_response;

use golden::{CLOSED_SHELLS, Excitations, FUNCTIONALS, LEVELS, RADICALS, RESPONSE_LEVEL};

/// The issue's bar on a Hessian's symmetry and its rows' sums: gradients good
/// to 1e-9 over a 2e-3 bohr step.
const HESSIAN_BAR: f64 = 1e-6;
/// On `D S D = D`, `tr(D S)` and `<S^2>`: what the generator refuses a stored
/// density past.
const DENSITY_BAR: f64 = 1e-10;
/// On `sum_A dE/dR_A`, hartree/bohr.
const TRANSLATION_BAR: f64 = 1e-9;

fn largest(x: impl IntoIterator<Item = f64>) -> f64 {
    x.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// `a b`, column-major `n × n`.
fn times(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    (0..n * n)
        .map(|k| (0..n).map(|l| a[k % n + n * l] * b[l + n * (k / n)]).sum())
        .collect()
}

fn trace(n: usize, a: &[f64]) -> f64 {
    (0..n).map(|i| a[i + n * i]).sum()
}

fn check_excitations(states: &Excitations, what: &str) {
    for (kind, e) in [("TDA", &states.tda), ("TDDFT", &states.tddft)] {
        assert!(e.len() >= 10, "{what}: {} {kind}", e.len());
        assert!(e[0] > 0.0 && e.is_sorted(), "{what} {kind}: {e:?}");
    }
    // A + B and A − B positive definite: ω <= the TDA energy.
    let pairs = states.tddft.iter().zip(&states.tda);
    assert!(pairs.into_iter().all(|(w, a)| w <= a), "{what}");
}

#[test]
fn the_header_names_the_cases_at_the_molecules_geometries() {
    let h = golden::header();
    assert_eq!(h["levels"], serde_json::json!(LEVELS));
    assert_eq!(h["response_level"], RESPONSE_LEVEL);
    assert_eq!(h["bars"]["hessian"], HESSIAN_BAR);
    assert_eq!(h["bars"]["trace_ds"], DENSITY_BAR);
    assert_eq!(h["bars"]["translation"], TRANSLATION_BAR);
    let table = molecules::read_json("molecules.json").expect("the table reads");
    assert_eq!(table["open_shell_ks"], serde_json::json!(RADICALS));
    for (list, names) in [("cases", &RADICALS[..]), ("closed_shells", &CLOSED_SHELLS)] {
        let cases = h[list].as_array().expect("cases");
        assert_eq!(cases.len(), names.len(), "{list}");
        for (case, &name) in cases.iter().zip(names) {
            assert_eq!(case["name"], name);
            let test = molecules::load(name).expect("the molecule reads");
            let coords = case["coords_bohr"].as_array().expect("coordinates");
            assert_eq!(coords.len(), test.molecule.atoms().len(), "{name}");
            for (atom, r) in test.molecule.atoms().iter().zip(coords) {
                let r = [0, 1, 2].map(|k| r[k].as_f64().expect("a coordinate"));
                assert_eq!(r, [atom.position.x, atom.position.y, atom.position.z]);
            }
        }
    }
    let multiplicities = RADICALS.map(|name| {
        let test = molecules::load(name).expect("the molecule reads");
        assert_eq!(
            golden::case(&h, "cases", name)["multiplicity"],
            test.molecule.multiplicity()
        );
        test.molecule.multiplicity()
    });
    assert_eq!(multiplicities, [3, 2]);
}

#[test]
fn every_scf_is_a_stable_determinant() {
    let h = golden::header();
    for name in RADICALS {
        let test = molecules::load(name).expect("the molecule reads");
        let basis = test.basis().expect("the basis reads");
        let n = basis.nao_sphe() as usize;
        let s = unpack_lower(n, &overlap(&basis));
        let counts = &golden::case(&h, "cases", name)["electrons"];
        let counts = [0, 1].map(|k| counts[k].as_f64().expect("a count"));
        let ms = (counts[0] - counts[1]) / 2.0;
        assert_eq!(2.0 * ms + 1.0, f64::from(test.molecule.multiplicity()));
        for functional in FUNCTIONALS {
            for level in LEVELS {
                let what = format!("{name} {functional} level {level}");
                let scf = golden::scf(name, functional, level);
                let ds = [0, 1].map(|k| times(n, &scf.densities[k], &s));
                for k in [0, 1] {
                    let d = &scf.densities[k];
                    let transposed = (0..n * n).map(|i| d[i / n + n * (i % n)]);
                    assert!(d.iter().copied().eq(transposed), "{what}: asymmetric");
                    let electrons = trace(n, &ds[k]);
                    assert!((electrons - counts[k]).abs() <= DENSITY_BAR, "{what}");
                    let dsd = times(n, &ds[k], d);
                    let off = largest(dsd.iter().zip(d).map(|(a, b)| a - b));
                    assert!(off <= DENSITY_BAR, "{what}: D S D is off D by {off:e}");
                    // The right spin, to a grid's error.
                    assert!((scf.electrons[k] - counts[k]).abs() < 1e-3, "{what}");
                }
                let both = trace(n, &times(n, &ds[0], &ds[1]));
                let s_squared = ms * (ms + 1.0) + counts[1] - both;
                let off = (s_squared - scf.s_squared).abs();
                assert!(off <= DENSITY_BAR, "{what}: <S^2> is off by {off:e}");
                assert!(scf.a_plus_b_min > 0.0 && scf.a_minus_b_min > 0.0, "{what}");
                let hybrid = functional == "b3lyp";
                assert_eq!(scf.exact_exchange, if hybrid { 0.2 } else { 0.0 });
                assert_eq!(scf.exact_exchange_energy < 0.0, hybrid, "{what}");
            }
        }
    }
}

#[test]
fn every_response_is_what_it_says() {
    for name in RADICALS {
        for functional in FUNCTIONALS {
            let what = format!("{name} {functional}");
            let gradient = golden::gradient(name, functional);
            for part in [&gradient.total, &gradient.xc] {
                let sums = [0, 1, 2].map(|k| part.iter().map(|g| g[k]).sum::<f64>());
                assert!(largest(sums) <= TRANSLATION_BAR, "{what}: {sums:?}");
            }

            // Symmetric, and positive definite by its leading minors.
            let r = golden::response(name, functional);
            let a = r.polarizability;
            let transposed = [0, 1, 2].map(|k| a.map(|row| row[k]));
            assert_eq!(a, transposed, "{what}");
            let two = a[0][0] * a[1][1] - a[0][1] * a[1][0];
            let three = two * a[2][2] - a[0][0] * a[1][2] * a[2][1] - a[1][1] * a[0][2] * a[2][0]
                + 2.0 * a[0][1] * a[1][2] * a[2][0];
            assert!(a[0][0] > 0.0 && two > 0.0 && three > 0.0, "{what}: {a:?}");
            check_excitations(&r.excitations, &what);

            let n = 3 * gradient.total.len();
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

#[test]
fn every_closed_shells_lowest_triplet_is_under_its_lowest_singlet() {
    for name in CLOSED_SHELLS {
        for functional in FUNCTIONALS {
            let what = format!("{name} {functional}");
            let triplets = golden::triplets(name, functional);
            check_excitations(&triplets, &what);
            let singlets = ks_response::response(name, functional);
            assert!(triplets.tda[0] < singlets.tda[0], "{what}");
            assert!(triplets.tddft[0] < singlets.tddft[0], "{what}");
        }
    }
}
