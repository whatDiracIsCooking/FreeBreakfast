//! `common::nevpt2_cubic::b_shares` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "The bars"): b^A apart
//! by L's parts at `point::DOUBLET`'s point, SC and PC, by the water's
//! checks (`nevpt2_cubic_b_shares_device`'s module doc), its own set
//! `doublet_b_shares` over `doublet_point.json` and `doublet_b.json`: on
//! `doublet_b`'s ladder, h = 2⁻¹⁰ and under SC each coordinate's line its
//! in-plane part (`total::in_plane`) and `b::cross_irrep`'s rows zero, so
//! the shares sum to the committed b^A.
//!
//! Slow: `the_doublets_shares_sum_to_b_and_the_guard_fails_on_a_changed_input`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;
use crate::nevpt2_cubic_b_shares_device::{
    generator, the_parts_sum_to_the_gradient_and_hold_the_guard_at,
    the_shares_sum_to_b_and_the_guard_fails_on_a_changed_input_of,
};

use common::nevpt2_cubic::point::{DOUBLET, Point};
use common::nevpt2_cubic::total::in_plane;
use common::nevpt2_water::Contraction;

/// The set's files' prefix.
const PREFIX: &str = "doublet_";
/// The ladder's least step, bohr: `doublet_b`'s, 2⁻¹⁰.
const H: f64 = 1.0 / 1024.0;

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

/// A coordinate line at `p`: under SC its in-plane part (the module's doc).
fn along(p: &Point, e: &[f64]) -> Vec<f64> {
    match p.contraction {
        Contraction::Sc => in_plane(p, e),
        Contraction::Pc => e.to_vec(),
    }
}

/// The sum, check (a), the ladder's record and the guard's failing on a
/// changed `doublet_point.json` and `doublet_b.json`.
#[test]
fn the_doublets_shares_sum_to_b_and_the_guard_fails_on_a_changed_input() {
    the_shares_sum_to_b_and_the_guard_fails_on_a_changed_input_of(PREFIX);
}

/// The parts sum to L_x at 2h along the guard's line, and the guard holds.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_parts_sum_to_the_gradient_and_hold_the_guard() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (sc, pc) = points();
    the_parts_sum_to_the_gradient_and_hold_the_guard_at(PREFIX, (&sc, &pc), H, &along);
}

/// The generator: the water's at the doublet's points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !common::fd::writing() {
        return;
    }
    let (sc, pc) = points();
    generator::writes_the_difference_references(PREFIX, (&sc, &pc), H, &along);
}
