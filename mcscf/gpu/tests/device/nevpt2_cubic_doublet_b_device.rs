//! `common::nevpt2_cubic::b` at its doublet (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "The bars"): the NEVPT2
//! cubic harness's b^A = D_A L_x at `point::DOUBLET`'s point, SC and PC, by
//! the water's checks (`nevpt2_cubic_b_device`'s module doc), its own set
//! `doublet_b` over `doublet_point.json`:
//!
//! - **L_x is the difference of L** (check (a)) at a displaced geometry
//!   along two seeded parameter directions, their root's part at the root's
//!   own spin, S = ½ (`common::singlet`, which keeps the root within
//!   [`SPIN`]), and **zero at the point**.
//! - **Under SC every direction keeps the point's irrep**: the point is Cs
//!   with its a″ orbital active, so `b::cross_irrep` marks the orbital rows
//!   across the irreps and the root's rows over determinants of the other
//!   irrep, which check (a)'s directions and SC's array zero; and the
//!   coordinate lines, check (a)'s and the ladder's, are their in-plane
//!   parts (`total::in_plane`), as `doublet_zc`'s are. SC's array is b^A's
//!   in-plane share; PC keeps full directions.
//! - **The array** (`doublet_b_<sc|pc>.npy` and its bar) and its ladder's
//!   ratio, and **the guard** against a changed `doublet_point.json`.
//!
//! Slow: `the_doublets_guard_fails_on_a_changed_point` is its fast
//! representative.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_ci::strings::StringSet;

use crate::common;
use crate::nevpt2_cubic_b_device::{
    Stencil, generator, the_gradient_is_the_difference_and_zero_at,
    the_guard_fails_on_a_changed_point_of,
};

use common::nevpt2_cubic::point::{DOUBLET, Point};
use common::nevpt2_cubic::total::in_plane;
use common::nevpt2_water::Contraction;

/// The set's files' prefix.
const PREFIX: &str = "doublet_";
/// The ladder's least step, bohr: 2⁻¹⁰. The water's 2⁻¹³ is set by its
/// κ_oo (37 a bohr); the doublet's reaches 0.014 a bohr, and at 2⁻¹³ no
/// component's D(h) − D(2h) cleared ten times its rounding under SC.
const H: f64 = 1.0 / 1024.0;
/// Check (a)'s stencil: seven points at 2⁻¹⁵. SC's E_corr along 52101 is
/// t⁴ to about 2e10 times, which no five-point step clears between its
/// truncation and its rounding. The seven-point's difference from its own
/// at 2t falls 170 times from 2⁻¹⁴ to here, past t⁶'s 64, so its 63rd
/// bounds the truncation: at most 5.5e-11 here against the rounding's
/// 5.4e-10 and the least bar, 8.7e-10 (`check_a`'s `errors`).
const CHECK_A: Stencil = Stencil::Seven(1.0 / 32768.0);
/// The root against its S = ½ part, by component: the CASCI's residual,
/// 1e-12 relative, on a unit vector.
const SPIN: f64 = 1e-10;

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

/// Check (a), L_x zero at the point, and the guard.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_doublets_gradient_is_the_difference_and_zero_at_the_point() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (sc, pc) = points();
    // The projection the directions take keeps the root: it is S = ½.
    let w = &sc.water;
    let (alpha, beta) = (
        StringSet::new(w.n_act, w.electrons.0).unwrap(),
        StringSet::new(w.n_act, w.electrons.1).unwrap(),
    );
    let kept = common::singlet(&alpha, &beta, &sc.root);
    let off = (kept.iter().zip(&sc.root)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
    println!("the root against its S = ½ part: {off:.1e}");
    assert!(off <= SPIN, "the root's S = ½ part misses it by {off:e}");
    the_gradient_is_the_difference_and_zero_at(PREFIX, (&sc, &pc), H, &along);
}

/// The guard holds, fails on a changed `doublet_point.json`, and the
/// committed arrays are visible over their bars.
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
    generator::writes_the_difference_references(PREFIX, (&sc, &pc), (H, CHECK_A), &along);
}
