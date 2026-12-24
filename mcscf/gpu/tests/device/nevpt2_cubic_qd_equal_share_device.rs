//! `common::nevpt2_cubic::qd::share` (tier 4; `docs/nevpt2_hessian.md`,
//! "The QD Hessian"; `docs/nevpt2_cubic.md`, "A QD state"): E_ρ's Hessian
//! share S(t) at the equal-weight QD point (`qd::point::Point::equal`)
//! moved along a parameter direction, the CP columns held, in one plan:
//!
//! - **Symmetry** (check (c)): at t = 0, ρ = diag W^P under SC and x the
//!   point's columns (their equal pairs' θ from ċ), S_ab against S_ba at
//!   every (a, b), within 1e-10 of S's largest: the same operator's
//!   products and both orders of the right-hand side's.
//! - **At one-hot ρ** (the step path's identity, `hessian_share`'s doc, not
//!   a difference): at ρ = e_I and x the plan's own CP solve (its equal
//!   pairs' Θ `every_pair`'s 0), S(0) against root I's `exy +
//!   lxlambda_lambda + its transpose + root_hessian` from the same plan at
//!   z = 0, within 1e-10 of their largest, for each root I.
//! - **The move is live**: along a seeded combination v of the three equal
//!   pairs' unit θ directions at t = [`T`], S(t) off S(0) by more than the
//!   symmetry's bar.
//!
//! Slow: the point's plan and the share's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::time::Instant;

use crate::common;

use common::fd::direction;
use common::nevpt2_cubic::qd::point::Point;
use common::nevpt2_cubic::qd::share::{Evaluation, columns, share_at, theta_direction};

/// The bar, of the compared arrays' largest element: the same terms in
/// another order.
const BAR: f64 = 1e-10;
/// The seed of the θ direction's weights over the three pairs.
const SEED: u64 = 6773;
/// The move's step along it.
const T: f64 = 1e-3;

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// The share at the equal point: symmetric at t = 0, the roots' response
/// at one-hot ρ, and live along an equal pair's θ.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_equal_points_share_is_symmetric_the_roots_response_at_one_hot_and_moves() {
    if fb_core_gpu::device::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let start = Instant::now();
    let p = Point::equal();
    println!("the point: {:.1} s", start.elapsed().as_secs_f64());
    let (r, m) = (p.weights.len(), p.water.n_mo);
    let n3 = p.coordinates();
    let rho = p.qd[0].mix.clone();
    println!("ρ = diag W^P (SC): {rho:?}");
    let x = columns(&p);
    let pairs: Vec<(usize, usize)> = (0..r)
        .flat_map(|low| (low + 1..r).map(move |high| (low, high)))
        .collect();
    let weights = direction(SEED, pairs.len());
    let mut v = vec![0.0; p.roots.len()];
    for (w, &pair) in weights.iter().zip(&pairs) {
        for (to, from) in v.iter_mut().zip(theta_direction(&p, pair)) {
            *to += T * w * from;
        }
    }
    let still = |rho: Vec<f64>, c_dot: Vec<f64>, columns| Evaluation {
        rho,
        kappa: vec![0.0; m * m],
        c_dot,
        columns,
    };
    let mut evaluations = vec![
        still(rho.clone(), vec![0.0; p.roots.len()], Some(x.clone())),
        still(rho, v, Some(x)),
    ];
    for root in 0..r {
        let mut one_hot = vec![0.0; r];
        one_hot[root] = 1.0;
        evaluations.push(still(one_hot, vec![0.0; p.roots.len()], None));
    }
    let start = Instant::now();
    let got = share_at(&p, &evaluations);
    println!("the share's plan: {:.1} s", start.elapsed().as_secs_f64());
    println!(
        "the energies at t = 0 {:?}, the point's {:?}",
        got[0].energies, p.energies
    );

    // Symmetry at t = 0.
    let s0 = &got[0].share;
    let scale = largest(s0);
    let asymmetry = (0..n3 * n3).fold(0.0_f64, |l, at| {
        l.max((s0[at] - s0[(at % n3) * n3 + at / n3]).abs())
    }) / scale;
    println!("S(0): largest {scale:.3e}, asymmetry {asymmetry:.1e} of it");
    assert!(
        asymmetry <= BAR,
        "S(0) is asymmetric by {asymmetry:e} of its largest, past {BAR:e}"
    );

    // The move is live.
    let moved =
        (got[1].share.iter().zip(s0)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs())) / scale;
    println!("S({T:e} v) off S(0) by {moved:.1e} of its largest");
    assert!(
        moved > BAR,
        "S does not move along v: {moved:e} of its largest, within {BAR:e}"
    );

    // At one-hot ρ, the root's response places.
    for (root, g) in got[2..].iter().enumerate() {
        let want: Vec<f64> = (0..n3 * n3)
            .map(|at| g.exy[at] + g.lxl[at] + g.lxl[(at % n3) * n3 + at / n3] + g.root_hessian[at])
            .collect();
        let off = (g.share.iter().zip(&want)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()))
            / largest(&want);
        println!("ρ = e_{root}: S(0) off the root's response at z = 0 by {off:.1e}");
        assert!(off <= BAR, "ρ = e_{root}: {off:e} past {BAR:e}");
    }
}
