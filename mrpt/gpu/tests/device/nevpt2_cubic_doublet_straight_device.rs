//! `common::nevpt2_cubic::straight` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The correlation energy's third derivative",
//! "The bars"): N‴ along straight input lines at `point::DOUBLET`'s point,
//! SC and PC, by the water's checks (`nevpt2_cubic_straight_device`'s
//! module doc), its own set `doublet_straight` over `doublet_point.json`:
//! the array and its ladder, check (a) against the Hessian product's
//! difference, SC's lines in the molecule's plane with no ḣ across h_MO's
//! blocks (the point's active orbitals are σ's, a″ among them), and the
//! guard against a changed `doublet_point.json`.
//!
//! Slow: `the_doublets_guard_fails_on_a_changed_point` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;
use crate::nevpt2_cubic_straight_device::{
    generator, the_guard_fails_on_a_changed_point_of, the_thirds_are_the_difference_at,
};

use common::nevpt2_cubic::point::{DOUBLET, Point};
use common::nevpt2_water::Contraction;

/// The set's files' prefix.
const PREFIX: &str = "doublet_";
/// The ladder's first step, bohr, SC's and PC's: 2⁻¹⁶ and 2⁻¹⁴. SC's
/// E_corr is t⁴ to about 2e10 times along the parameters (`doublet_b`'s
/// check (a)), so its ladder is off h² down to 2⁻¹⁵ (ratios 5.1 to 15 at
/// 2⁻¹⁴ and 2⁻¹⁵) and at 2⁻¹⁶ every row's spread is under the rounding
/// bound σ_E / h³ = 0.56, the bar the rounding's; PC's ratios at 2⁻¹³
/// reach 10.7 and at 2⁻¹⁴ settle, and at 2⁻¹⁰ its Sr class meets an
/// intruder (λ + Δ = −1.2e-3).
const H: (f64, f64) = (1.0 / 65536.0, 1.0 / 16384.0);

/// The two points, timed.
fn points() -> (Point, Point) {
    let [sc, pc] = [Contraction::Sc, Contraction::Pc].map(|contraction| {
        let start = std::time::Instant::now();
        let p = Point::on(&DOUBLET, contraction, &[]).0;
        println!(
            "the {contraction:?} point: {:.1} s",
            start.elapsed().as_secs_f64()
        );
        p
    });
    (sc, pc)
}

/// Every check over the two points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_straight_thirds_are_the_difference_of_the_hessian_product() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (sc, pc) = points();
    the_thirds_are_the_difference_at(PREFIX, (&sc, &pc), H);
}

/// The guard holds the committed manifest and fails it on a changed
/// `doublet_point.json` or energy.
#[test]
fn the_doublets_guard_fails_on_a_changed_point() {
    the_guard_fails_on_a_changed_point_of(PREFIX);
}

/// The generator: the water's at the doublet's points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !common::fd::writing() {
        return;
    }
    let (sc, pc) = points();
    generator::writes_the_difference_references(PREFIX, (&sc, &pc), H);
}
