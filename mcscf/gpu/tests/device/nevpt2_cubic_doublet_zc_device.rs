//! `common::nevpt2_cubic::zc` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. zcx, "The bars"): the
//! NEVPT2 cubic harness's z^c,A at `point::DOUBLET`'s point, SC and PC, by
//! the water's checks (`nevpt2_cubic_zc_device`'s module doc), its own set
//! `doublet_zc` over `doublet_point.json`:
//!
//! - **The array is the difference of the closed form** (check (a)), into
//!   `doublet_zcx_<sc|pc>.npy` and `doublet_zc_ladder_<sc|pc>.npy`, the
//!   water's layouts. **Under SC each coordinate's line is its in-plane
//!   part** (`total::in_plane` of e_A): the point is Cs, its a″ orbital
//!   active, and SC's E_corr is not differentiable along an a′–a″ κ
//!   (`b::cross_irrep`), which an out-of-plane move turns on; SC's array is
//!   z^c,A's in-plane share, PC's the whole. **The steps** ([`TAGS`]) are
//!   set by z^c's rate along the path, as the water's: the ratio's
//!   correction (ρ 4h)² well under its 0.8.
//! - **The ladder's ratio and eq. zcx's premise** (the fast case, on the
//!   committed ladders), and the guard against a changed
//!   `doublet_point.json`.
//! - **The closed form at the point** against the Lagrangian's z^c within
//!   1e-10, and the guard (the slow case).
//!
//! Slow: `the_doublets_committed_ladders_hold_and_the_guard_fails_on_a_changed_point`
//! is its fast representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;
use crate::nevpt2_cubic_zc_device::{
    generator, the_closed_form_is_the_lagrangians_at, the_committed_ladders_hold,
};

use common::nevpt2_cubic::point::{DOUBLET, Point};
use common::nevpt2_cubic::total::in_plane;
use common::nevpt2_water::Contraction;

/// The set's files' prefix.
const PREFIX: &str = "doublet_";
/// The contractions, their files' tags and their ladders' smallest steps,
/// bohr (the module's doc).
const TAGS: [(Contraction, &str, f64); 2] = [
    (Contraction::Sc, "sc", 1.0 / 4096.0),
    (Contraction::Pc, "pc", 1.0 / 4096.0),
];

/// The two points, timed.
fn points() -> [Point; 2] {
    TAGS.map(|(contraction, _, _)| {
        let start = std::time::Instant::now();
        let p = Point::on(&DOUBLET, contraction, &[]).0;
        println!(
            "the {contraction:?} point: {:.1} s",
            start.elapsed().as_secs_f64()
        );
        p
    })
}

/// A coordinate's line at `p`: under SC its in-plane part (the module's
/// doc).
fn along(p: &Point, e: &[f64]) -> Vec<f64> {
    match p.contraction {
        Contraction::Sc => in_plane(p, e),
        Contraction::Pc => e.to_vec(),
    }
}

/// The committed ladders' ratio and the premise, and the guard against a
/// changed `doublet_point.json`.
#[test]
fn the_doublets_committed_ladders_hold_and_the_guard_fails_on_a_changed_point() {
    the_committed_ladders_hold(PREFIX, TAGS);
}

/// The closed form at each point against its Lagrangian's z^c, and the
/// guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_closed_form_at_the_point_is_the_lagrangians() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    the_closed_form_is_the_lagrangians_at(PREFIX, &points().each_ref(), TAGS);
}

/// The generator: the water's at the doublet's points.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn writes_the_difference_references() {
    if !common::fd::writing() {
        return;
    }
    generator::writes_the_difference_references(PREFIX, &points().each_ref(), TAGS, along);
}
