//! Each root's third derivative at dynamic weights (tier 4,
//! `docs/casscf_cubic.md`, "Dynamic weights", "The bars"): D_xyz E_s at
//! z = 0, the `df_cubic` step's k = 3 by `fb_mcscf::df_cubic::k3` plus
//! `casscf_cubic_response`'s k = 2, 1 and 0 by `k2_averaged`, `k1` and
//! `k0` at root s's one-hot weights over the average's λ^x, on
//! `dw_casscf_cubic.json`'s skew H₂CO SA-2 CAS(4,3), STO-3G over
//! cc-pVDZ-JKFIT, at its committed point, through
//! [`casscf_dw_plan`](crate::casscf_dw_plan)'s [`thirds_at`] (the plan's
//! own λ^x, `Weighting::Dynamic`).
//!
//! - **Check (a)**: each root's sum against the harness's `de_xyz[s]`
//!   (`tools/emit/casscf_cubic_prototype.py`), each entry within twice its
//!   error bar plus the harness's `residual_term` plus the fit's rounding
//!   ε κ(M) max|term|, κ(M) = 2e6 for the JKFIT metric. An entry sums
//!   k = 2's three splits, so k = 2 and k = 0 over a set of coordinates
//!   give every entry whose three indices are in the set.
//! - **Path agreement**: at z = 0, `k3_averaged` at
//!   [`AVERAGED_ROOT`] equals `k3` to [`PATH`] of its largest element.
//!
//! Every case is slow, the nightly's (`docs/testing.md`, "Slow cases"):
//! β = 10's one entry (2, 2, 2) at [`AVERAGED_ROOT`] alone, k = 2 and
//! k = 0 over coordinate 2, the carbon's z, in the plan the family shares
//! ([`one_coordinate`]) and from a plan of its own, coordinates 2 and 4,
//! the carbon's z and the oxygen's y, and the `2³` entries over them, and
//! both roots' whole tensors at β = 3 and 10.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;
use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::{fast_tests, max_abs_diff};

use fb_core_gpu::flow::Plan;

use crate::casscf_dw_plan::{
    AVERAGED_ROOT, BODY_ROOT, CpS, RootCubicS, RootThirdS, Run, TOLERANCE, Thirds, case_of,
    one_coordinate, thirds_at,
};

/// The harness.
const HARNESS: &str = "dw_casscf_cubic.json";
/// The fit's rounding, ε κ(M), κ(M) = 2e6 for the JKFIT metric.
const FIT: f64 = f64::EPSILON * 2e6;
/// Path agreement's bar, relative to the largest element
/// (`docs/testing.md`, "Acceptance criteria").
const PATH: f64 = 1e-10;

fn read(file: &str) -> Vec<f64> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file);
    fb_io::npy::read_npy(&path).expect(file).data
}

/// [`AVERAGED_ROOT`]'s D_xyz E_s, and at [`Thirds::Every`] [`BODY_ROOT`]'s,
/// at `beta` over the entries whose indices are all in `coordinates`,
/// from a plan of its own.
fn the_roots_thirds_match_the_harness(beta: f64, (coordinates, which): (&[usize], Thirds)) {
    let start = Instant::now();
    let plan = thirds_at(
        "dw_casscf_derivatives.json",
        beta,
        ("sto-3g", HARNESS),
        (coordinates, which),
    );
    println!("the plan in {:.1} s", start.elapsed().as_secs_f64());
    the_roots_thirds_match(&plan, which == Thirds::Every);
}

/// [`AVERAGED_ROOT`]'s D_xyz E_s in `plan`, and with `both` [`BODY_ROOT`]'s,
/// over the entries whose indices are all in its coordinates, against the
/// harness at its β, and k = 3's two paths.
fn the_roots_thirds_match(plan: &Plan<Run>, both: bool) {
    let s = &plan.bus().shared;
    let (_, h) = case_of(HARNESS, s.beta);
    let (n3, r, coordinates) = (3 * s.n_atom(), s.roots(), &s.coordinates);
    let residual = max_abs(&plan.output(CpS).residuals);
    assert!(
        residual <= TOLERANCE,
        "a CP column's residual {residual:.3e}"
    );

    let entry = &h["arrays"]["de_xyz"];
    let want = read(entry["file"].as_str().expect("de_xyz"));
    let bar = 2.0 * entry["error_bar"].as_f64().expect("its error bar")
        + h["residual_term"].as_f64().expect("residual_term")
        + FIT * max_abs(&want);
    let mut roots = vec![(
        AVERAGED_ROOT,
        plan.output(RootThirdS::<AVERAGED_ROOT, false>),
        plan.output(RootCubicS::<AVERAGED_ROOT>),
    )];
    if both {
        roots.push((
            BODY_ROOT,
            plan.output(RootThirdS::<BODY_ROOT, false>),
            plan.output(RootCubicS::<BODY_ROOT>),
        ));
    }
    for (root, third, groups) in &roots {
        let [e2, e1, e0] = &groups.got;
        let e3 = &third.e3;
        let (mut off, mut top) = (0.0_f64, 0.0_f64);
        for &x in coordinates {
            for &y in coordinates {
                for &z in coordinates {
                    let at = (x * n3 + y) * n3 + z;
                    let got = e3[at] + e2[at] + e1[at] + e0[at];
                    let w = want[root + r * (x + n3 * (y + n3 * z))];
                    off = off.max((got - w).abs());
                    top = top.max(w.abs());
                }
            }
        }
        println!(
            "root {root}: off {off:.3e} of {top:.3e}, bar {bar:.3e}, {:.2} of the bar; \
             k = 3 {:.1} s, k = 2 {:.1} s, k = 1 {:.1} s, k = 0 {:.1} s",
            off / bar,
            third.seconds,
            groups.seconds[0],
            groups.seconds[1],
            groups.seconds[2]
        );
        assert!(
            top > 0.0 && off <= bar,
            "root {root}: {:.2} of its bar",
            off / bar
        );
    }

    let (plain, averaged) = (
        &roots[0].1.e3,
        &plan.output(RootThirdS::<AVERAGED_ROOT, true>).e3,
    );
    let gap = max_abs_diff(plain, averaged);
    let path = PATH * max_abs(plain);
    println!(
        "k3_averaged at z = 0: off {gap:.3e} (bar {path:.3e}), {:.1} s",
        plan.output(RootThirdS::<AVERAGED_ROOT, true>).seconds
    );
    assert!(gap <= path, "k3_averaged at z = 0 is off by {gap:e}");
}

/// Slow (`docs/testing.md`, "Slow cases"): the shared plan's nineteen steps;
/// `k2_first_order_values_are_the_harness_g_xy_a` and
/// `k3_at_one_root_is_the_state_specific` are its family's representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_second_roots_third_matches_the_harness_in_the_shared_plan() {
    if fb_core::testing::fast_tests() {
        return;
    }
    the_roots_thirds_match(one_coordinate(), false);
}

/// Slow ("Slow cases"): the gate checks the entry in the shared plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_second_roots_third_matches_the_harness_at_beta_10_at_one_coordinate() {
    if fast_tests() {
        return;
    }
    the_roots_thirds_match_the_harness(10.0, (&[2], Thirds::One));
}

/// Slow ("Slow cases"): the gate runs β = 10 at one coordinate.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_second_roots_third_matches_the_harness_at_beta_10_over_two_coordinates() {
    if fast_tests() {
        return;
    }
    the_roots_thirds_match_the_harness(10.0, (&[2, 4], Thirds::One));
}

/// Slow ("Slow cases"): the gate runs β = 10 over two coordinates, at
/// [`AVERAGED_ROOT`] alone.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_thirds_match_the_harness_at_beta_10() {
    if fast_tests() {
        return;
    }
    the_roots_thirds_match_the_harness(10.0, (&(0..12).collect::<Vec<_>>(), Thirds::Every));
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_thirds_match_the_harness_at_beta_3() {
    if fast_tests() {
        return;
    }
    the_roots_thirds_match_the_harness(3.0, (&(0..12).collect::<Vec<_>>(), Thirds::Every));
}
