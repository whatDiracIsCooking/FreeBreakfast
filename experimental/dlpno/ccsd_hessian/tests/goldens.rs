//! The canonical goldens (#6574), files alone: nothing is computed here but
//! their consistency.
//!
//! - the asymmetry and the translational sum rule of either index, from the
//!   matrix, [`GOLDEN_BAR`], and the file's own two numbers are these;
//! - the differenced gradient at the reference geometry against
//!   `../../ccsd_gradient`'s golden, a difference of energies,
//!   [`GRADIENT_BAR`];
//! - every float to the bit Python wrote;
//! - the frequencies' masses, order and count.

use fb_dlpno_ccsd_gradient::goldens::canonical_gradient;
use fb_dlpno_ccsd_hessian::goldens::{
    NAMES, canonical_frequencies, canonical_hessian, reference_dir,
};
use fb_dlpno_mp2::molecules;

/// Hartree/bohr²: the difference's error at the step,
/// `../../mp2_hessian/notes/harness.md`.
const GOLDEN_BAR: f64 = 1e-7;
/// Hartree per bohr: the gradient golden's own error.
const GRADIENT_BAR: f64 = 1e-9;

fn max_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

/// Column-major `a`, `n × n`, as its rows one after another.
fn transposed(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|at| a[at / n + n * (at % n)]).collect()
}

#[test]
fn the_hessians_are_symmetric_and_translation_invariant() {
    for name in NAMES {
        let golden = canonical_hessian(name).unwrap();
        assert_eq!(golden.steps, [1e-3, 2e-3]);
        let n = golden.gradient.len();
        let transpose = transposed(&golden.hessian, n);
        let asymmetry = max_difference(&golden.hessian, &transpose);
        let sum_rule = [&golden.hessian, &transpose]
            .iter()
            .flat_map(|h| h.chunks_exact(n))
            .flat_map(|column| (0..3).map(|k| column.iter().skip(k).step_by(3).sum::<f64>()))
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        println!("{name:10} asymmetry {asymmetry:.1e}, sum rule {sum_rule:.1e}");
        assert!(asymmetry <= GOLDEN_BAR && sum_rule <= GOLDEN_BAR, "{name}");
        // The sums' rounding.
        assert!((asymmetry - golden.asymmetry).abs() <= 1e-13, "{name}");
        assert!((sum_rule - golden.sum_rule).abs() <= 1e-13, "{name}");
    }
}

#[test]
fn the_differenced_gradient_is_the_energys() {
    for name in NAMES {
        let analytic = canonical_hessian(name).unwrap().gradient;
        let error = max_difference(&analytic, &canonical_gradient(name).unwrap().gradient);
        println!("{name:10} gradient {error:.1e}");
        assert!(error <= GRADIENT_BAR, "{name}: {error:e}");
    }
}

/// The numbers of the list at `key`, nested or not, by the standard library's
/// parser, which rounds correctly. The files are indented by two, so the
/// list ends at a bracket indented so.
fn written(kind: &str, name: &str, key: &str) -> Vec<f64> {
    let path = reference_dir().join(kind).join(format!("{name}.json"));
    let text = std::fs::read_to_string(path).unwrap();
    let (_, rest) = text.split_once(&format!("\"{key}\": [")).unwrap();
    let (list, _) = rest.split_once("\n  ]").unwrap();
    list.split([',', '[', ']'])
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| x.parse().unwrap())
        .collect()
}

#[test]
fn every_float_is_read_to_the_bit() {
    let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for name in NAMES {
        let golden = canonical_hessian(name).unwrap();
        let n = golden.gradient.len();
        let rows = transposed(&golden.hessian, n);
        let frequencies = canonical_frequencies(name).unwrap();
        for (kind, key, got) in [
            ("hessian", "hessian", &rows),
            ("hessian", "gradient", &golden.gradient),
            ("frequencies", "rhf", &frequencies.rhf),
            ("frequencies", "total", &frequencies.total),
        ] {
            assert_eq!(bits(got), bits(&written(kind, name, key)), "{name} {key}");
        }
    }
}

#[test]
fn the_frequencies_are_ascending_at_the_molecules_masses() {
    for name in NAMES {
        let golden = canonical_frequencies(name).unwrap();
        let masses = molecules::load(name).unwrap().molecule.masses();
        assert!(max_difference(&golden.masses, &masses) <= 1e-9, "{name}");
        assert!(golden.rhf.is_sorted() && golden.total.is_sorted(), "{name}");
        let shift = max_difference(&golden.rhf, &golden.total);
        println!("{name:10} largest shift {shift:.1} cm^-1");
        assert!(shift > 1.0, "{name}: the correlation Hessian is in it");
    }
}

#[test]
fn a_molecule_without_a_golden_is_an_error() {
    assert!(canonical_hessian("octane").is_err());
    assert!(canonical_frequencies("octane").is_err());
}
