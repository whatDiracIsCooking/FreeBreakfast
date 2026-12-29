//! `common::nevpt2_cubic::qd::couplings` at the doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "A QD state", eqs. qd3 and hab, "Open shells",
//! "The bars"): the couplings at the SA-3 of doublets' QD point, SC alone,
//! its set `qd_doublet_couplings` over `qd_doublet_point.json`, by
//! `nevpt2_cubic_qd_unequal_couplings_device`'s arrays, steps, bars, checks
//! and guard (its `Over`): a, b and c the seeds' in-plane parts
//! (`qd::b::in_plane`, Cs), a step skipped while a corner reaches past
//! 6.25e-3 bohr, the guard the roots' energies and SC's H_eff.
//!
//! Slow: `the_qd_doublet_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![allow(
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;
use crate::common::nevpt2_cubic::straight::SEEDS;
use crate::nevpt2_cubic_qd_unequal_couplings_device::{
    Over, generate_over, the_couplings_are_the_numerators_over,
    the_ladders_hold_and_the_guard_fails_on_a_changed_point_over,
};

use common::fd;
use common::nevpt2_cubic::qd::b::in_plane;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_water::Contraction;

/// The set's files' prefix: the set is `qd_doublet_couplings`, its point's
/// `qd_doublet_point`.
const PREFIX: &str = "qd_doublet_";

/// The directions a, b and c: each seed's in-plane part.
fn directions(p: &Point) -> [Vec<f64>; 3] {
    SEEDS.map(|seed| in_plane(p, &fd::direction(seed, p.coordinates())))
}

/// SC alone, in-plane, within the SA-3's reach.
const OVER: Over = Over {
    contractions: &[Contraction::Sc],
    directions,
    bars: &[("energies", 1e-9), ("h_eff_sc", 1e-9)],
    reach: 6.25e-3,
};

/// The point, timed.
fn point() -> Point {
    let start = std::time::Instant::now();
    let p = Point::doublet();
    println!(
        "the doublets' QD point: {:.1} s",
        start.elapsed().as_secs_f64()
    );
    p
}

#[test]
fn the_qd_doublet_couplings_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_ladders_hold_and_the_guard_fails_on_a_changed_point_over(PREFIX, &OVER);
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_qd_doublet_couplings_are_the_numerators() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_couplings_are_the_numerators_over(PREFIX, &point(), &OVER);
}

/// The generator: the ladders into `qd_doublet_couplings_<second|first>_sc.npy`
/// and the manifest into `qd_doublet_couplings.json`, refused off the
/// ratio or check (a).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !fd::writing() {
        return;
    }
    generate_over(PREFIX, &point(), &OVER);
}
