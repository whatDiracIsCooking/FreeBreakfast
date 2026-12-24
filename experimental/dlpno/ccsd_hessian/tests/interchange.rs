//! The whole Hessian by interchange (#6599): [`interchange`]'s columns
//! against [`hessian`]'s, neither symmetrized, to [`FORMS_BAR`] of the
//! largest element.
//!
//! - h2o_dimer and butane at the default thresholds, strong and weak pairs;
//!   butane is `#[ignore]`d for its 2.6 hours.
//! - h2o at cutoffs that leave strong, weak and dropped pairs, so
//!   that the dropped pairs' right-hand side is in it.
//!
//! Its own asymmetry is held to the same bar, and the orbital equations are
//! counted by the reference that solves them: `3N` against `6N`.

use std::time::Instant;

use fb_dlpno_ccsd::thresholds::CcsdThresholds;
use fb_dlpno_ccsd_hessian::harness::{capture, load};
use fb_dlpno_ccsd_hessian::hessian::hessian;
use fb_dlpno_ccsd_hessian::hessian_vector::{GradientPass, HessianReference, hessian_vector};
use fb_dlpno_ccsd_hessian::interchange::interchange;

/// Relative to the largest element.
const FORMS_BAR: f64 = 1e-8;

fn max_abs(a: impl IntoIterator<Item = f64>) -> f64 {
    a.into_iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn the_two_forms_are_one(name: &str, thresholds: &CcsdThresholds, classes: [bool; 3]) {
    let molecule = load(name).unwrap();
    let choices = capture(&molecule, thresholds).unwrap();
    let strong = choices.kept.strong.iter().filter(|&&s| s).count();
    let pairs = [
        strong,
        choices.kept.strong.len() - strong,
        choices.dropped.pairs.len(),
    ];
    println!("{name:10} strong, weak, dropped: {pairs:?}");
    assert_eq!(pairs.map(|count| count > 0), classes);
    let pass = GradientPass::new(&molecule, &choices, &choices.kept.mp2.reference).unwrap();
    let point = pass.amplitude_point();
    let reference = HessianReference::new(&pass, &point).unwrap();
    let n = pass.coordinates();
    assert_eq!(pass.scf.solves(), 0);

    let start = Instant::now();
    let got = interchange(&reference).unwrap();
    println!(
        "{name:10} interchanged {:.1?}, {} amplitude updates; s: {:.2?}",
        start.elapsed(),
        got.amplitude_updates,
        got.seconds
    );
    assert_eq!(got.orbital_solves, n, "{name}: one solve a coordinate");
    assert_eq!(pass.scf.solves(), n);

    let start = Instant::now();
    let want = hessian(&reference).unwrap();
    println!("{name:10} by columns {:.1?}", start.elapsed());
    assert_eq!(pass.scf.solves(), 3 * n, "{name}: and two there");
    let mut v = vec![0.0; n];
    v[0] = 1.0;
    let one = hessian_vector(&reference, &v).unwrap();
    println!("{name:10} one of them, s: {:.2?}", one.seconds);
    println!("{name:10} and {:?}", one.iterations);

    let largest = max_abs(want.columns.iter().copied());
    let apart = got.hessian.columns.iter().zip(&want.columns);
    let error = max_abs(apart.map(|(a, b)| a - b)) / largest;
    let skew = got.hessian.asymmetry / largest;
    println!(
        "{name:10} apart {error:.1e} of {largest:.2e}, asymmetry {skew:.1e} against {:.1e}",
        want.asymmetry / largest
    );
    assert!(error <= FORMS_BAR, "{name}: {error:e}");
    assert!(skew <= FORMS_BAR, "{name}: {skew:e}");
}

#[test]
fn h2o_with_every_class_of_pair() {
    // The energies of its ten pairs are within a factor of a few.
    let thresholds = CcsdThresholds {
        t_cut_pairs: 2.2e-2,
        t_cut_pairs_mp2: 2e-2,
        ..CcsdThresholds::default()
    };
    the_two_forms_are_one("h2o", &thresholds, [true; 3]);
}

#[test]
fn h2o_dimer_at_the_defaults() {
    let thresholds = CcsdThresholds::default();
    the_two_forms_are_one("h2o_dimer", &thresholds, [true, true, false]);
}

#[test]
#[ignore = "slow: 2.6 hours on two threads; run by `cargo test --test interchange -- --ignored --nocapture`"]
fn butane_at_the_defaults() {
    let thresholds = CcsdThresholds::default();
    the_two_forms_are_one("butane", &thresholds, [true, true, false]);
}
