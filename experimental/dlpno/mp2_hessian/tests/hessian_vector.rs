//! One direction of the frozen energy's Hessian (#6117), by the gradient
//! alone:
//!
//! - **Gate 2**: `H v` along two seeded directions against the four-point
//!   difference of `../../mp2_gradient`'s gradient at the same frozen
//!   choices, each displaced geometry's own SCF converged
//!   (`harness::gradient_difference`): h2o_dimer and butane at the default
//!   thresholds, h2o and h2o_dimer at zero ones.
//! - **(c)**: `⟨a, H b⟩ = ⟨b, H a⟩` for the two.
//! - The translations: `H v` is zero along each, and sums over the atoms to
//!   zero along every direction.

use fb_dlpno_mp2::thresholds::Thresholds;
use fb_dlpno_mp2_gradient::frozen::Frozen;
use fb_dlpno_mp2_hessian::harness::{Point, STEP, direction, gradient_difference, load};
use fb_dlpno_mp2_hessian::hessian_vector::{HessianReference, hessian_vector};

/// Hartree/bohr², every check's. The stencil truncates at `h⁴ = 1e-12` of a
/// fifth derivative that the smallest occupation gap, 1.9e-9 on h2o_dimer
/// and 2.5e-10 on butane, enlarges, and divides the gradient's rounding by
/// h: planning's differenced Hessians were symmetric to 5.4e-10 and 3.3e-8
/// at this step (`../../README.md`, "The Hessian", "The hazards"). The
/// analytic side's solves stop at 1e-10.
const BAR: f64 = 1e-7;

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

fn check(name: &str, thresholds: &Thresholds) {
    let molecule = load(name).unwrap();
    let frozen = Frozen::capture(&molecule, thresholds).unwrap();
    let here = Point::reference(&molecule, &frozen).unwrap();
    let reference = HessianReference::new(&molecule, &frozen, &frozen.reference).unwrap();
    println!("{name:10} the reference, s: {:.2?}", reference.seconds);

    let [a, b] = [1, 2].map(|seed| direction(&molecule, seed));
    let [ha, hb] = [&a, &b].map(|v| {
        let got = hessian_vector(&reference, v).unwrap();
        println!("{name:10} a direction, s: {:.2?}", got.seconds);
        println!("{name:10} iterations {:?}", got.iterations);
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
        assert!(error <= BAR, "{name}: {error:e}");
        assert!(sum <= BAR, "{name}: {sum:e}");
        got.total
    });
    let skew = (dot(&a, &hb) - dot(&b, &ha)).abs();
    println!("{name:10} ⟨a, H b⟩ - ⟨b, H a⟩ {skew:.1e}");
    assert!(skew <= BAR, "{name}: {skew:e}");

    for k in 0..3 {
        let v: Vec<f64> = (0..a.len()).map(|x| f64::from(x % 3 == k)).collect();
        let moved = max_abs(hessian_vector(&reference, &v).unwrap().total);
        println!("{name:10} translation {k}: {moved:.1e}");
        assert!(moved <= BAR, "{name} translation {k}: {moved:e}");
    }
}

#[test]
fn h2o_dimer_at_the_defaults() {
    check("h2o_dimer", &Thresholds::default());
}

#[test]
fn butane_at_the_defaults() {
    check("butane", &Thresholds::default());
}

#[test]
fn h2o_at_zero_thresholds() {
    check("h2o", &Thresholds::zero());
}

#[test]
fn h2o_dimer_at_zero_thresholds() {
    check("h2o_dimer", &Thresholds::zero());
}
