//! E_ρ's cubic at a ρ of either sign (tier 4, `docs/nevpt2_cubic.md`, "A
//! QD state", "The bars"): Σ_s ρ_s of each root's `df_cubic` k = 3 by
//! `fb_mcscf::df_cubic::k3` plus `fb_mcscf::df_cubic::mixture`'s groups
//! k = 2, 1 and 0, every pair's rotation a parameter, on
//! `dw_casscf_cubic.json`'s skew H₂CO SA-2 CAS(4,3), STO-3G over
//! cc-pVDZ-JKFIT, at its committed point, through
//! [`casscf_dw_plan`](crate::casscf_dw_plan)'s [`thirds_at`] at
//! [`Thirds::Rho`] (the plan's own λ^x, every pair rotating at the dynamic
//! weights), ρ the plan's seeded [`rho`](crate::casscf_dw_plan::rho).
//!
//! - **Check (a)**: the sum against the harness's per-root `de_xyz[s]`
//!   combined at ρ (`tools/emit/casscf_cubic_prototype.py`), each entry
//!   within Σ_s |ρ_s| times twice the array's error bar plus the
//!   harness's `residual_term`, plus the fit's rounding ε κ(M) max|term|,
//!   κ(M) = 2e6 for the JKFIT metric: `root_third_dynamic_device.rs`' bar
//!   at each root, combined at ρ.
//! - **Path agreement**: `mixture`'s groups equal Σ_s ρ_s of each root's
//!   by `k2_averaged`, `k1` and `k0` at z = 0 in the same run to [`PATH`]
//!   of their largest element.
//!
//! Every case is slow, the nightly's (`docs/testing.md`, "Slow cases"):
//! β = 10's one entry (2, 2, 2) at coordinate 2, the carbon's z, in the
//! plan the family shares ([`one_coordinate`]) and from a plan of its own,
//! coordinates 2 and 4, the carbon's z and the oxygen's y, and the `2³`
//! entries over them, and the whole tensor at β = 10.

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
    AVERAGED_ROOT, BODY_ROOT, CpS, ERhoS, RootCubicS, RootThirdS, Run, TOLERANCE, Thirds, case_of,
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

/// D_xyz E_ρ at `beta` over the entries whose indices are all in
/// `coordinates`, from a plan of its own.
fn e_rho_matches_the_harness(beta: f64, coordinates: &[usize]) {
    let start = Instant::now();
    let plan = thirds_at(
        "dw_casscf_derivatives.json",
        beta,
        ("sto-3g", HARNESS),
        (coordinates, Thirds::Rho),
    );
    println!("the plan in {:.1} s", start.elapsed().as_secs_f64());
    e_rho_matches(&plan);
}

/// D_xyz E_ρ in `plan` over the entries whose indices are all in its
/// coordinates, against the harness's roots at its β combined at ρ, and
/// `mixture`'s groups against the roots' own.
fn e_rho_matches(plan: &Plan<Run>) {
    let s = &plan.bus().shared;
    let (_, h) = case_of(HARNESS, s.beta);
    let (n3, r, coordinates) = (3 * s.n_atom(), s.roots(), &s.coordinates);
    let residual = max_abs(&plan.output(CpS).residuals);
    assert!(
        residual <= TOLERANCE,
        "a CP column's residual {residual:.3e}"
    );
    let e_rho = plan.output(ERhoS);
    let rho = &e_rho.rho;
    assert!(
        rho.iter().any(|&w| w > 0.0) && rho.iter().any(|&w| w < 0.0),
        "ρ {rho:?} holds both signs"
    );
    let thirds = [
        &plan.output(RootThirdS::<BODY_ROOT, false>).e3,
        &plan.output(RootThirdS::<AVERAGED_ROOT, false>).e3,
    ];
    let cubics = [
        &plan.output(RootCubicS::<BODY_ROOT>).got,
        &plan.output(RootCubicS::<AVERAGED_ROOT>).got,
    ];
    let roots = [BODY_ROOT, AVERAGED_ROOT];

    let entry = &h["arrays"]["de_xyz"];
    let want = read(entry["file"].as_str().expect("de_xyz"));
    let weight: f64 = rho.iter().map(|w| w.abs()).sum();
    let bar = weight
        * (2.0 * entry["error_bar"].as_f64().expect("its error bar")
            + h["residual_term"].as_f64().expect("residual_term"))
        + FIT * max_abs(&want);
    let [e2, e1, e0] = &e_rho.got;
    let (mut off, mut top, mut gap, mut groups) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for &x in coordinates {
        for &y in coordinates {
            for &z in coordinates {
                let at = (x * n3 + y) * n3 + z;
                let mixed = e2[at] + e1[at] + e0[at];
                let (mut third, mut own, mut w) = (0.0, 0.0, 0.0);
                for (k, &root) in roots.iter().enumerate() {
                    let [c2, c1, c0] = cubics[k];
                    third += rho[root] * thirds[k][at];
                    own += rho[root] * (c2[at] + c1[at] + c0[at]);
                    w += rho[root] * want[root + r * (x + n3 * (y + n3 * z))];
                }
                off = off.max((third + mixed - w).abs());
                top = top.max(w.abs());
                gap = gap.max((mixed - own).abs());
                groups = groups.max(own.abs());
            }
        }
    }
    println!(
        "ρ {rho:?}: off {off:.3e} of {top:.3e}, bar {bar:.3e}, {:.2} of the bar; \
         mixture {:.1} s",
        off / bar,
        e_rho.seconds
    );
    assert!(top > 0.0 && off <= bar, "{:.2} of its bar", off / bar);
    let path = PATH * groups;
    println!("the roots' own groups at ρ: off {gap:.3e} (bar {path:.3e})");
    assert!(
        groups > 0.0 && gap <= path,
        "mixture is off the roots' groups by {gap:e}"
    );
}

/// Slow (`docs/testing.md`, "Slow cases"): the shared plan's nineteen steps;
/// `k2_first_order_values_are_the_harness_g_xy_a` and
/// `k3_at_one_root_is_the_state_specific` are its family's representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn e_rho_matches_the_harness_in_the_shared_plan() {
    if fb_core::testing::fast_tests() {
        return;
    }
    e_rho_matches(one_coordinate());
}

/// Slow ("Slow cases"): the gate checks the entry in the shared plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn e_rho_matches_the_harness_at_beta_10_at_one_coordinate() {
    if fast_tests() {
        return;
    }
    e_rho_matches_the_harness(10.0, &[2]);
}

/// Slow ("Slow cases"): the gate runs β = 10 at one coordinate.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn e_rho_matches_the_harness_at_beta_10_over_two_coordinates() {
    if fast_tests() {
        return;
    }
    e_rho_matches_the_harness(10.0, &[2, 4]);
}

/// Slow ("Slow cases"): the gate runs β = 10 over two coordinates.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn e_rho_matches_the_harness_at_beta_10() {
    if fast_tests() {
        return;
    }
    e_rho_matches_the_harness(10.0, &(0..12).collect::<Vec<_>>());
}
