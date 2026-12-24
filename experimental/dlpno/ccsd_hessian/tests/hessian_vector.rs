//! One direction of the frozen energy's Hessian (#6597), by the gradient
//! alone:
//!
//! - **Gate 2**: `H v` along two seeded directions against the four-point
//!   difference of `../../ccsd_gradient`'s gradient at the same frozen
//!   choices, each displaced geometry's own SCF converged
//!   (`harness::gradient_difference`): h2o_dimer and butane at the default
//!   thresholds, h2o_dimer at `t_cut_pairs` 1e-3 too, with strong, weak and
//!   dropped pairs.
//! - **(c)**: `⟨a, H b⟩ = ⟨b, H a⟩` for the two.
//! - The translations: `H v` is zero along each, and sums over the atoms to
//!   zero along every direction.

use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_hessian::harness::{Point, STEP, capture, direction, gradient_difference, load};
use fb_dlpno_ccsd_hessian::hessian_vector::{GradientPass, HessianReference, hessian_vector};

/// Hartree/bohr², against the difference: `../notes/harness.md`'s bar at its
/// step.
const BAR: f64 = 1e-7;

/// Of `⟨a, H b⟩ − ⟨b, H a⟩`, over the larger of `‖a‖ ‖H b‖` and
/// `‖b‖ ‖H a‖`, what either product can be: along two directions that H all
/// but uncouples the products themselves are a cancellation, 70 times
/// smaller on butane. No step is in it.
const SYMMETRY: f64 = 1e-8;

/// Hartree/bohr², of what a translation leaves.
const TRANSLATION: f64 = 1e-9;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn max_abs(a: impl IntoIterator<Item = f64>) -> f64 {
    a.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The largest of the three sums over the atoms.
fn atoms_sum(a: &[f64]) -> f64 {
    max_abs((0..3).map(|k| a.iter().skip(k).step_by(3).sum()))
}

/// Every check of `name` at `thresholds`, once it is seen that every class of
/// pair is there where `classes` asks for it.
fn check(name: &str, thresholds: &CcsdThresholds, classes: bool) {
    let molecule = load(name).unwrap();
    let choices = capture(&molecule, thresholds).unwrap();
    let strong = choices.kept.strong.iter().filter(|&&s| s).count();
    let weak = choices.kept.strong.len() - strong;
    let dropped = choices.dropped.pairs.len();
    println!("{name:10} pairs: {strong} strong, {weak} weak, {dropped} dropped");
    assert!(!classes || (strong > 0 && weak > 0 && dropped > 0));

    let here = Point::reference(&molecule, &choices).unwrap();
    let pass = GradientPass::new(&molecule, &choices, &here.scf).unwrap();
    println!("{name:10} the reference, s: {:.2?}", pass.seconds);
    let point = pass.amplitude_point();
    let reference = HessianReference::new(&pass, &point).unwrap();

    let [a, b] = [1, 2].map(|seed| direction(&molecule, seed));
    let mut errors = Vec::new();
    let [ha, hb] = [&a, &b].map(|v| {
        let got = hessian_vector(&reference, v).unwrap();
        println!("{name:10} a direction, s: {:.2?}", got.seconds);
        println!("{name:10} {:?}", got.iterations);
        for (term, value) in got.terms() {
            println!("    {term:16} {:.1e}", max_abs(value.iter().copied()));
        }
        let want = gradient_difference(&here, v, STEP).unwrap();
        let error = max_abs(got.total.iter().zip(&want).map(|(a, b)| a - b));
        let sum = atoms_sum(&got.total);
        println!(
            "{name:10} error {error:.1e} of {:.1e}, sum over the atoms {sum:.1e}",
            max_abs(want.iter().copied())
        );
        errors.push((error, sum));
        got.total
    });
    let [ab, ba] = [dot(&a, &hb), dot(&b, &ha)];
    let norm = |x: &[f64]| dot(x, x).sqrt();
    let size = (norm(&a) * norm(&hb)).max(norm(&b) * norm(&ha));
    let skew = (ab - ba).abs() / size;
    println!(
        "{name:10} ⟨a, H b⟩ - ⟨b, H a⟩ {:.1e}, {skew:.1e} of the norms' {size:.1e}, {:.1e} of {ab:.1e}",
        ab - ba,
        (ab - ba).abs() / ab.abs()
    );
    let moved = [0, 1, 2].map(|k| {
        let v: Vec<f64> = (0..a.len()).map(|x| f64::from(x % 3 == k)).collect();
        let moved = max_abs(hessian_vector(&reference, &v).unwrap().total);
        println!("{name:10} translation {k}: {moved:.1e}");
        moved
    });

    for (error, sum) in errors {
        assert!(error <= BAR, "{name}: {error:e}");
        assert!(sum <= TRANSLATION, "{name}: {sum:e}");
    }
    assert!(skew <= SYMMETRY, "{name}: {skew:e}");
    assert!(max_abs(moved) <= TRANSLATION, "{name}: {moved:?}");
}

#[test]
fn h2o_dimer_at_the_defaults() {
    check("h2o_dimer", &CcsdThresholds::default(), false);
}

#[test]
fn h2o_dimer_with_every_class_of_pair() {
    check("h2o_dimer", &CcsdThresholds::with_pairs(1e-3), true);
}

#[test]
fn butane_at_the_defaults() {
    check("butane", &CcsdThresholds::default(), false);
}
