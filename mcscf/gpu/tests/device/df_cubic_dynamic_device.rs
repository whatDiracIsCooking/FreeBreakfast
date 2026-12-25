//! Root I's cubic at dynamic weights (tier 4, `docs/casscf_cubic.md`,
//! "Dynamic weights", "The bars"): eq. dw's total by
//! `fb_mcscf::df_cubic::dynamic` over the roots' runs, and its products by
//! `fb_mcscf::cubic::dynamic::products` over the roots' scalars, on
//! `dw_casscf_cubic.json`'s skew H₂CO SA-2 CAS(4,3), STO-3G over
//! cc-pVDZ-JKFIT, root 0, at its committed point, through
//! [`casscf_dw_plan`](crate::casscf_dw_plan) (the plan's own λ^x, z of
//! root I's mix and z^x, `Weighting::Dynamic`): the scalars from each
//! root's path ([`scalars`]), root I's term with z ([`ZThirdS`] and
//! [`ZCubicS`]) and each root's D_xyz E_s at z = 0 ([`RootThirdS`] and
//! [`RootCubicS`]).
//!
//! **Check (a)**, against the harness (`tools/emit/casscf_cubic_prototype.py`),
//! each entry within twice the array's error bar plus the harness's
//! `residual_term` plus the fit's rounding ε κ(M) max|term|, κ(M) = 2e6
//! for the JKFIT metric:
//!
//! - the products at a_s = 0 against `dw_splits`, and at a_{s,x} =
//!   a_{s,xy} = 0 against `dw_w` less Σ_s u_s `de_xyz`[s] (the products
//!   are linear in the three together);
//! - the total against `cubic`.
//!
//! Every case is slow, the nightly's (`docs/testing.md`, "Slow cases").
//! The products are host arithmetic on each root's path, checked at β = 10
//! over the whole tensor, in the plan the family shares
//! ([`one_coordinate`]: the paths do not depend on its coordinate) and from
//! a plan of its own. The total reads every root's runs over every
//! coordinate: the whole tensors at β = 3 and 10, which check the products
//! too.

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
use fb_mcscf::cubic::dynamic::{Roots, products};
use fb_mcscf::df_cubic::dynamic;
use fb_mcscf::dynamic_weights::DynamicWeights;
use serde_json::Value;

use crate::casscf_dw_plan::{
    AVERAGED_ROOT, BODY_ROOT, CpS, RootCubicS, RootThirdS, Run, Scalars, TOLERANCE, Thirds,
    ZCubicS, ZS, ZThirdS, ZxS, case_of, one_coordinate, paths_at, scalars, thirds_at,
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

/// `got`, at `(x n + y) n + z`, against the harness's `want`, at
/// `x + n (y + n z)`, within twice `bar` plus the residual term and the
/// fit's rounding, printed.
fn check(name: &str, (got, want): (&[f64], &[f64]), (bar, h): (f64, &Value)) {
    let n = (want.len() as f64).cbrt().round() as usize;
    assert_eq!((got.len(), want.len()), (n * n * n, n * n * n), "{name}");
    let bound =
        2.0 * bar + h["residual_term"].as_f64().expect("residual_term") + FIT * max_abs(want);
    let off = (0..n * n * n).fold(0.0_f64, |l, at| {
        let (x, y, z) = (at % n, at / n % n, at / (n * n));
        l.max((got[(x * n + y) * n + z] - want[at]).abs())
    });
    println!(
        "{name}: off {off:.3e} of {:.3e}, bar {bound:.3e}, {:.3} of the bar",
        max_abs(want),
        off / bound
    );
    assert!(off <= bound, "{name}: {:.2} of its bar", off / bound);
}

/// The harness's array `key` and its error bar.
fn array(h: &Value, key: &str) -> (Vec<f64>, f64) {
    let entry = &h["arrays"][key];
    let bar = entry["error_bar"].as_f64().expect(key);
    (read(entry["file"].as_str().expect(key)), bar)
}

/// The columns' residuals, each under [`TOLERANCE`].
fn converged(plan: &Plan<Run>) {
    let residual = max_abs(&plan.output(CpS).residuals).max(max_abs(&plan.output(ZxS).residuals));
    assert!(residual <= TOLERANCE, "a column's residual {residual:.3e}");
}

/// The products from `plan`'s scalars against the harness `h`.
fn products_match(plan: &Plan<Run>, h: &Value) {
    let s = &plan.bus().shared;
    let (z, got) = (&plan.output(ZS).got, scalars(plan));
    let Scalars {
        energy_x,
        energy_xy,
        a,
        a_x,
        a_xy,
    } = &got;
    let (r, n3) = (s.roots(), 3 * s.n_atom());
    let weights = DynamicWeights::new(s.beta).expect("a positive β");
    let (zero_r, zero_x, zero_xy) = (vec![0.0; r], vec![0.0; r * n3], vec![0.0; r * n3 * n3]);
    let at = |a: &[f64], a_x: &[f64], a_xy: &[f64]| {
        products(
            weights,
            &Roots {
                energies: &z.energies,
                energy_x,
                energy_xy,
                a,
                a_x,
                a_xy,
            },
        )
    };
    let ((splits, splits_bar), (dw_w, w_bar)) = (array(h, "dw_splits"), array(h, "dw_w"));
    let ((u, _), (de_xyz, _)) = (array(h, "u"), array(h, "de_xyz"));
    let less: Vec<f64> = (dw_w.iter().enumerate())
        .map(|(i, w)| w - (0..r).map(|s| u[s] * de_xyz[s + r * i]).sum::<f64>())
        .collect();
    check(
        "the splits",
        (&at(&zero_r, a_x, a_xy), &splits),
        (splits_bar, h),
    );
    check(
        "the weights' term",
        (&at(a, &zero_x, &zero_xy), &less),
        (w_bar, h),
    );
}

/// Slow (`docs/testing.md`, "Slow cases"): the shared plan's nineteen steps;
/// `the_dynamic_cubics_pieces_match_the_harness_at_beta_10` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_products_match_the_harness_in_the_shared_plan() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let plan = one_coordinate();
    let (_, h) = case_of(HARNESS, plan.bus().shared.beta);
    converged(plan);
    products_match(plan, &h);
}

/// Slow ("Slow cases"): the gate checks the products in the shared plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_products_match_the_harness_at_beta_10() {
    if fast_tests() {
        return;
    }
    let (_, h) = case_of(HARNESS, 10.0);
    let start = Instant::now();
    let plan = paths_at("dw_casscf_derivatives.json", 10.0, ("sto-3g", HARNESS));
    println!("the plan in {:.1} s", start.elapsed().as_secs_f64());
    converged(&plan);
    products_match(&plan, &h);
}

/// Eq. dw's total at `beta` over every coordinate against the harness's
/// `cubic`, and the products.
fn the_total_matches_the_harness(beta: f64) {
    let (_, h) = case_of(HARNESS, beta);
    let start = Instant::now();
    let coordinates: Vec<usize> = (0..12).collect();
    let plan = thirds_at(
        "dw_casscf_derivatives.json",
        beta,
        ("sto-3g", HARNESS),
        (&coordinates, Thirds::Whole),
    );
    println!("the plan in {:.1} s", start.elapsed().as_secs_f64());
    converged(&plan);
    products_match(&plan, &h);

    let sum = |e3: &[f64], groups: &[Vec<f64>; 3]| -> Vec<f64> {
        (0..e3.len())
            .map(|at| e3[at] + groups.iter().map(|e| e[at]).sum::<f64>())
            .collect()
    };
    let term = sum(&plan.output(ZThirdS).e3, &plan.output(ZCubicS).got);
    let thirds = [
        sum(
            &plan.output(RootThirdS::<BODY_ROOT, false>).e3,
            &plan.output(RootCubicS::<BODY_ROOT>).got,
        ),
        sum(
            &plan.output(RootThirdS::<AVERAGED_ROOT, false>).e3,
            &plan.output(RootCubicS::<AVERAGED_ROOT>).got,
        ),
    ];
    let got = scalars(&plan);
    let roots = Roots {
        energies: &plan.output(ZS).got.energies,
        energy_x: &got.energy_x,
        energy_xy: &got.energy_xy,
        a: &got.a,
        a_x: &got.a_x,
        a_xy: &got.a_xy,
    };
    let weights = DynamicWeights::new(beta).expect("a positive β");
    let total = dynamic(weights, &roots, (&term, &[&thirds[0], &thirds[1]]));
    let (cubic, bar) = array(&h, "cubic");
    check("the total", (&total, &cubic), (bar, &h));
}

/// Slow ("Slow cases"): the gate checks the products at β = 10.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_total_matches_the_harness_at_beta_10() {
    if fast_tests() {
        return;
    }
    the_total_matches_the_harness(10.0);
}

/// Slow ("Slow cases").
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_total_matches_the_harness_at_beta_3() {
    if fast_tests() {
        return;
    }
    the_total_matches_the_harness(3.0);
}
