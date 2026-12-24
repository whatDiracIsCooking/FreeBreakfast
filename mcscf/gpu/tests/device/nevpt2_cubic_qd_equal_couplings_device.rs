//! `common::nevpt2_cubic::qd::couplings` (tier 4; `docs/nevpt2_cubic.md`,
//! "A QD state", eqs. qd3 and hab, "The bars"): the NEVPT2 cubic
//! harness's couplings at the equal-weight QD point, SC and PC, its set
//! `qd_equal_couplings` over `qd_equal_point.json`, by
//! `nevpt2_cubic_qd_unequal_couplings_device`'s arrays, bars, checks and
//! guard at the other point: every pair an equal one, no Θ, ζ each pair's
//! multiplier in the pairs' Lagrangians.
//!
//! Slow: `the_qd_equal_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![allow(
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;
use crate::nevpt2_cubic_qd_unequal_couplings_device::{
    generate, the_couplings_are_the_numerators,
    the_ladders_hold_and_the_guard_fails_on_a_changed_point,
};

use common::fd;
use common::nevpt2_cubic::qd::point::Point;

/// The set's files' prefix: the set is `qd_equal_couplings`, its point's
/// `qd_equal_point`.
const PREFIX: &str = "qd_equal_";

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::equal();
    println!("the QD point: {:.1} s", start.elapsed().as_secs_f64());
    p
}

#[test]
fn the_qd_equal_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_ladders_hold_and_the_guard_fails_on_a_changed_point(PREFIX);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_equal_couplings_are_the_numerators() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_couplings_are_the_numerators(PREFIX, &point());
}

/// The generator: the ladders into `qd_equal_couplings_<second|first>_<sc|pc>.npy`
/// and the manifest into `qd_equal_couplings.json`, refused off the ratio
/// or check (a).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    generate(PREFIX, &point());
}
