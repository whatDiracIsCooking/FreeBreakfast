//! Root I's cubic term with z at dynamic weights (tier 4,
//! `docs/casscf_cubic.md`, "Dynamic weights", "The bars"):
//! D_xyz E_I + Σ_r w_r a_{r,xyz}, the `df_cubic` step's k = 3 by
//! `fb_mcscf::df_cubic::k3_average` and `k3_averaged` plus
//! `casscf_cubic_response`'s k = 2, 1 and 0 by `k2_averaged`, `k1` and
//! `k0` at z and z^x, on `dw_casscf_cubic.json`'s skew H₂CO SA-2
//! CAS(4,3), STO-3G over cc-pVDZ-JKFIT, root 0, at its committed point,
//! through [`casscf_dw_plan`](crate::casscf_dw_plan)'s [`thirds_at`] at
//! [`Thirds::WithZ`]: the plan's own λ^x, z of root I's mix and z^x
//! (`Weighting::Dynamic`).
//!
//! **Check (a)**: the sum against the harness's `dw_d + dw_a`
//! (`tools/emit/casscf_cubic_prototype.py`), each entry within twice the
//! two arrays' error bars plus the harness's `residual_term` plus the
//! fit's rounding ε κ(M) max|term|, κ(M) = 2e6 for the JKFIT metric. An
//! entry sums k = 2's three splits, so k = 2 and k = 0 over a set of
//! coordinates give every entry whose three indices are in the set.
//!
//! Every case is slow, the nightly's (`docs/testing.md`, "Slow cases"):
//! β = 10's one entry (2, 2, 2) at coordinate 2, the carbon's z, in the
//! plan the family shares ([`one_coordinate`]) and from a plan of its own,
//! CP columns alone, coordinates 2 and 4, the carbon's z and the oxygen's
//! y, and the `2³` entries over them, and the whole tensors at β = 3 and
//! 10.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;
use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::fast_tests;

use fb_core_gpu::flow::Plan;

use crate::casscf_dw_plan::{
    CpS, Run, TOLERANCE, Thirds, ZCubicS, ZThirdS, ZxS, case_of, one_coordinate, thirds_at,
};

/// The harness.
const HARNESS: &str = "dw_casscf_cubic.json";
/// The fit's rounding, ε κ(M), κ(M) = 2e6 for the JKFIT metric.
const FIT: f64 = f64::EPSILON * 2e6;

fn read(file: &str) -> Vec<f64> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file);
    fb_io::npy::read_npy(&path).expect(file).data
}

/// Root I's term at `beta` over the entries whose indices are all in
/// `coordinates`, from a plan of its own, against the harness.
fn root_is_term_matches_the_harness(beta: f64, coordinates: &[usize]) {
    let start = Instant::now();
    let plan = thirds_at(
        "dw_casscf_derivatives.json",
        beta,
        ("sto-3g", HARNESS),
        (coordinates, Thirds::WithZ),
    );
    println!("the plan in {:.1} s", start.elapsed().as_secs_f64());
    root_is_term_matches(&plan);
}

/// Root I's term in `plan` over the entries whose indices are all in its
/// coordinates, against the harness at its β.
fn root_is_term_matches(plan: &Plan<Run>) {
    let s = &plan.bus().shared;
    let (_, h) = case_of(HARNESS, s.beta);
    let (n3, coordinates) = (3 * s.n_atom(), &s.coordinates);
    let residual = max_abs(&plan.output(CpS).residuals).max(max_abs(&plan.output(ZxS).residuals));
    assert!(residual <= TOLERANCE, "a column's residual {residual:.3e}");

    let array = |key: &str| {
        let entry = &h["arrays"][key];
        let bar = entry["error_bar"].as_f64().expect(key);
        (read(entry["file"].as_str().expect(key)), bar)
    };
    let ((d, d_bar), (a, a_bar)) = (array("dw_d"), array("dw_a"));
    let want: Vec<f64> = d.iter().zip(&a).map(|(d, a)| d + a).collect();
    let bar = 2.0 * (d_bar + a_bar)
        + h["residual_term"].as_f64().expect("residual_term")
        + FIT * max_abs(&want);
    let (third, groups) = (plan.output(ZThirdS), plan.output(ZCubicS));
    let [e2, e1, e0] = &groups.got;
    let (mut off, mut top) = (0.0_f64, 0.0_f64);
    for &x in coordinates {
        for &y in coordinates {
            for &z in coordinates {
                let got = [&third.e3, e2, e1, e0]
                    .iter()
                    .map(|e| e[(x * n3 + y) * n3 + z])
                    .sum::<f64>();
                let w = want[x + n3 * (y + n3 * z)];
                off = off.max((got - w).abs());
                top = top.max(w.abs());
            }
        }
    }
    println!(
        "root I: off {off:.3e} of {top:.3e}, bar {bar:.3e}, {:.2} of the bar; z's share \
         {:.1} s, k = 3 {:.1} s, k = 2 {:.1} s, k = 1 {:.1} s, k = 0 {:.1} s",
        off / bar,
        third.seconds[0],
        third.seconds[1],
        groups.seconds[0],
        groups.seconds[1],
        groups.seconds[2]
    );
    assert!(
        top > 0.0 && off <= bar,
        "root I: {:.2} of its bar",
        off / bar
    );
}

/// Slow (`docs/testing.md`, "Slow cases"): the shared plan's nineteen steps;
/// `the_dynamic_cubics_pieces_match_the_harness_at_beta_10` and
/// `k2_first_order_values_are_the_harness_g_xy_a` are its family's
/// representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn root_is_term_matches_the_harness_in_the_shared_plan() {
    if fb_core::testing::fast_tests() {
        return;
    }
    root_is_term_matches(one_coordinate());
}

/// Slow ("Slow cases"): the gate checks the entry in the shared plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn root_is_term_matches_the_harness_at_beta_10_at_one_coordinate() {
    if fast_tests() {
        return;
    }
    root_is_term_matches_the_harness(10.0, &[2]);
}

/// Slow ("Slow cases"): the gate runs β = 10 at one coordinate.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn root_is_term_matches_the_harness_at_beta_10_over_two_coordinates() {
    if fast_tests() {
        return;
    }
    root_is_term_matches_the_harness(10.0, &[2, 4]);
}

/// Slow ("Slow cases"): the gate runs β = 10 over two coordinates.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn root_is_term_matches_the_harness_at_beta_10() {
    if fast_tests() {
        return;
    }
    root_is_term_matches_the_harness(10.0, &(0..12).collect::<Vec<_>>());
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn root_is_term_matches_the_harness_at_beta_3() {
    if fast_tests() {
        return;
    }
    root_is_term_matches_the_harness(3.0, &(0..12).collect::<Vec<_>>());
}
