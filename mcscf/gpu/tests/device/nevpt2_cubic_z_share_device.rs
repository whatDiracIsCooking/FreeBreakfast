//! `fb_mcscf::nevpt2::cubic_response::z_share` (tier 4;
//! `docs/nevpt2_cubic.md`, "The 2n+1 form", eq. bx, "The bars"): b^A's Z
//! share at one root, SC and PC, its joint and frame parts apart.
//!
//! - **Check (a)**: at the harness's point, the joint part plus the frame
//!   part over every coordinate (`b_shares::z_share_at`), against the harness's b_z, the
//!   Richardson difference of Z·g's part of L_x along (A, x^A)
//!   (`b_shares`), within twice b_z's error bar, every coordinate and
//!   every (κ_nr, c) row; b_z's κ_oo rows within twice their bar of zero,
//!   the share's. Under SC the in-irrep rows alone (`b::cross_irrep`).
//! - **The frame part is seen**: the joint part alone misses b_z by more
//!   than ten times the bar on some row.
//!
//! Slow: no fast representative; `nevpt2_cubic_n_share_device`'s fast
//! case is the harness's.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use crate::common;

use common::nevpt2_cubic::b::{self, inactive_pairs};
use common::nevpt2_cubic::b_shares;
use common::nevpt2_cubic::point::Point;
use common::nevpt2_water::Contraction;

/// Check (a) (the module's doc): the joint part plus the frame part is
/// the harness's b_z within twice its bar, and the joint part alone is
/// not.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn z_share_is_the_harnesss_b_z_sc_and_pc() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    for contraction in [Contraction::Sc, Contraction::Pc] {
        let start = std::time::Instant::now();
        let p = Point::build(contraction);
        let (share, e_cas) = b_shares::z_share_at(p);
        println!(
            "{contraction:?}: the point and the share, {:.1} s; E_cas {e_cas} against the \
             point's {}",
            start.elapsed().as_secs_f64(),
            p.e_cas
        );
        let shares = b_shares::read("", contraction);
        let [n_param, n3] = shares.shape;
        let w = &p.water;
        let oo = inactive_pairs(w.n_mo, (w.n_core, w.n_act));
        let per = n_param - oo.len();
        assert_eq!(n_param, b::n_param(p), "{contraction:?}: the shares' rows");
        assert_eq!(share.joint.len(), per * n3, "{contraction:?}: the rows");
        let kept: Vec<bool> = match contraction {
            Contraction::Sc => b::cross_irrep(p).iter().map(|c| !c).collect(),
            Contraction::Pc => vec![true; n_param],
        };
        let (mut worst, mut worst_oo, mut joint_miss, mut checked) = (0.0_f64, 0.0_f64, 0.0_f64, 0);
        for x in 0..n3 {
            for i in (0..n_param).filter(|&i| kept[i]) {
                let (want, bar) = (shares.value[2][i * n3 + x], shares.bar[2][i * n3 + x]);
                let allowance = 2.0 * bar;
                let (got, joint) = match i < per {
                    true => {
                        let j = share.joint[x * per + i];
                        (j + share.frame[x * per + i], j)
                    }
                    false => (0.0, 0.0),
                };
                let ratio = (got - want).abs() / allowance;
                assert!(
                    ratio <= 1.0,
                    "{contraction:?}: row {i}, coordinate {x}: z_share {got:e} (joint {joint:e}), \
                     b_z {want:e}, bar {bar:e}"
                );
                match i < per {
                    true => worst = worst.max(ratio),
                    false => worst_oo = worst_oo.max(ratio),
                }
                joint_miss = joint_miss.max((joint - want).abs() / bar);
                checked += 1;
            }
        }
        println!(
            "{contraction:?}: {checked} components, |z_share − b_z| at most {worst:.2e} of twice \
             the bar, {worst_oo:.2e} on the κ_oo rows; the joint part alone misses by \
             {joint_miss:.2e} bars"
        );
        assert!(
            joint_miss > 10.0,
            "{contraction:?}: the joint part alone is within {joint_miss:.2e} bars of b_z"
        );
    }
}
