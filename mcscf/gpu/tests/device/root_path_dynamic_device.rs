//! Each root's path Hessian and its ε derivatives at dynamic weights
//! (tier 4, `docs/casscf_cubic.md`, "Dynamic weights", "The bars"):
//! `fb_mcscf::df_hessian::root_path` and `path_hessian`, D_xy E_s, a_{s,xy}
//! and a_{s,x} of both roots, on `dw_casscf_cubic.json`'s skew H₂CO SA-2
//! CAS(4,3), STO-3G over cc-pVDZ-JKFIT, root 0, at its committed point,
//! through [`casscf_dw_plan`](crate::casscf_dw_plan)'s
//! [`paths_at`]: the plan's own λ^x, z and z^x
//! (`Weighting::Dynamic`), then each root's `df_hessian` at its one-hot
//! weights without and with z and its response terms over [Λ, Z^x].
//!
//! Against the harness's `de_xy`, `a_xy` and `a_x`
//! (`tools/emit/casscf_cubic_prototype.py`, its dense solves), each
//! element within twice its error bar, plus the harness's own vectors'
//! error, `z_error_bar` and twice `zx_error_bar`, against the paired
//! covector, plus what the plan's own columns leave: none of the three is
//! stationary in λ^x, z or z^x, so each column's error, under ‖J⁻¹‖ ρ
//! (`j_inv_norm`, ρ the run's largest unreduced residual of the CP
//! columns and z^x's, each under [`TOLERANCE`]), enters at most three
//! times against the paired covector, whose size the run takes as the
//! largest ‖G_s^y‖₁ of the roots' right-hand sides; plus the fit's
//! rounding ε κ(M) max|term|, κ(M) = 2e6 for the JKFIT metric.
//!
//! **Path agreement**, by linearity in the weights: the plan's own
//! dynamically weighted Hessian of root 0 less its W′ and W″ terms is
//! Σ_s v_s D_xy E_s + Σ_s w_s z·𝗀_s^xy, the mix v's and the converged
//! weights' sums of the roots', to [`PATH`] of the largest summand.
//!
//! Every case is slow, the nightly's (`docs/testing.md`, "Slow cases"):
//! β = 10 in the plan the family shares ([`one_coordinate`]: the paths do
//! not depend on its coordinate) and from a plan of its own, and β = 3.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use std::path::Path;
use std::time::Instant;

use fb_core::primitives::max_abs;
use fb_core::testing::fast_tests;
use fb_mcscf::df_hessian::path_hessian;
use fb_mcscf::hessian_response::RESPONSE_TERMS;

use fb_core_gpu::flow::Plan;

use crate::casscf_dw_plan::{
    BodyS, CpS, Run, TOLERANCE, ZS, ZxS, case_of, hessian, one_coordinate, paths_at, root_bodies,
    root_paths,
};

/// The harness.
const HARNESS: &str = "dw_casscf_cubic.json";
/// The fit's rounding, ε κ(M), κ(M) = 2e6 for the JKFIT metric.
const FIT: f64 = f64::EPSILON * 2e6;
/// Path agreement's bar, relative to the largest summand
/// (`docs/testing.md`, "Acceptance criteria").
const PATH: f64 = 1e-10;

fn read(file: &str) -> Vec<f64> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(file);
    fb_io::npy::read_npy(&path).expect(file).data
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn one_norm(a: &[f64]) -> f64 {
    a.iter().map(|v| v.abs()).sum()
}

/// `got` against `want` element by element within `bar`, printed.
fn check(name: &str, got: &[f64], want: &[f64], bar: f64) {
    assert_eq!(got.len(), want.len(), "{name}'s length");
    let off = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
    println!(
        "{name}: off {off:.3e} of {:.3e}, bar {bar:.3e}, {:.2} of the bar",
        max_abs(want),
        off / bar
    );
    assert!(off <= bar, "{name}: {:.2} of its bar", off / bar);
}

/// Each root's path at `beta` from a plan of its own.
fn the_roots_paths_match_the_harness(beta: f64) {
    let start = Instant::now();
    let plan = paths_at("dw_casscf_derivatives.json", beta, ("sto-3g", HARNESS));
    println!("the plan in {:.1} s", start.elapsed().as_secs_f64());
    the_roots_paths_match(&plan);
}

/// Each root's path in `plan` against the harness at its β, and the path
/// agreement.
fn the_roots_paths_match(plan: &Plan<Run>) {
    let s = &plan.bus().shared;
    let (_, h) = case_of(HARNESS, s.beta);
    let (z, cp, zx) = (&plan.output(ZS).got, plan.output(CpS), plan.output(ZxS));
    let (n3, r, count) = (3 * s.n_atom(), s.roots(), s.count());
    let x2 = n3 * n3;
    let residual = max_abs(&cp.residuals).max(max_abs(&zx.residuals));
    assert!(residual <= TOLERANCE, "a column's residual {residual:.3e}");

    // Each root's stacks from its two bodies and its terms.
    let zero = vec![0.0; x2];
    let (bodies, paths) = (root_bodies(plan), root_paths(plan));
    let (mut de_xy, mut a_xy, mut a_x) = (vec![0.0; r * x2], vec![0.0; r * x2], vec![0.0; r * n3]);
    let mut z_g_xy = vec![0.0; r * x2];
    for root in 0..r {
        let e0 = hessian(plan, &bodies[2 * root].body, &zero);
        let ez = hessian(plan, &bodies[2 * root + 1].body, &zero);
        let g_s = &z.gradients[root * count..][..count];
        let zx_g: Vec<f64> = (0..n3)
            .map(|x| dot(&zx.zx[0][x * count..][..count], g_s))
            .collect();
        let [g, lxl, third, square] = &paths[root].terms;
        path_hessian(
            root,
            (&e0, &ez),
            [g, lxl, third, square],
            (&zx.scalars[1], &zx_g),
            [&mut de_xy, &mut a_xy, &mut a_x],
        );
        // z·𝗀_s^xy alone, a_{s,xy} less its z^x terms.
        let n_y = 2 * n3;
        let zx_term = |x: usize, y: usize| g[y * n_y + n3 + x] + square[y * n_y + n3 + x];
        for x in 0..n3 {
            for y in 0..n3 {
                let at = root + r * (x + n3 * y);
                z_g_xy[at] = a_xy[at] - zx_term(x, y) - zx_term(y, x);
            }
        }
    }

    // The covectors' sizes the columns' errors meet: G_s^y's ‖·‖₁ from
    // each root's right-hand sides, and A_s's by Yᵀ∇²E_s Y's rows over Y's.
    let solves = h["j_inv_norm"].as_f64().expect("j_inv_norm") * residual;
    let vectors =
        h["z_error_bar"].as_f64().expect("z") + 2.0 * h["zx_error_bar"].as_f64().expect("z^x");
    let mut covector = 0.0_f64;
    for root in 0..r {
        let stacks = &bodies[2 * root + 1].body.stacks;
        let (o, c, t) = (&stacks[4], &stacks[5], &stacks[6]);
        for y in 0..n3 {
            let part = |v: &[f64]| one_norm(&v[y * (v.len() / (n3 + 3))..][..v.len() / (n3 + 3)]);
            covector = covector.max(part(o) + part(c) + part(t));
        }
    }
    println!("max ‖G_s^y‖₁ {covector:.3e}, ‖J⁻¹‖ ρ {solves:.3e}");

    let array = |key: &str| {
        let entry = &h["arrays"][key];
        let bar = entry["error_bar"].as_f64().expect(key);
        (read(entry["file"].as_str().expect(key)), bar)
    };
    for (key, got) in [("de_xy", &de_xy), ("a_xy", &a_xy), ("a_x", &a_x)] {
        let (want, bar) = array(key);
        let bound = 2.0 * bar + (vectors + 3.0 * solves) * covector + FIT * max_abs(&want);
        check(key, got, &want, bound);
    }

    // Path agreement against the plan's own Hessian of root 0.
    let body = plan.output(BodyS);
    let whole = hessian(plan, &body, &cp.response);
    let named = RESPONSE_TERMS.len() * x2;
    let (h_first, h_second) = (
        &cp.terms[named..named + x2],
        &cp.terms[named + x2..named + 2 * x2],
    );
    let (v, w) = (&z.mixes[0].0, &z.weights);
    let mut got = vec![0.0; x2];
    let mut summand = 0.0_f64;
    for (at, e) in got.iter_mut().enumerate() {
        let (x, y) = (at / n3, at % n3);
        let sum = |stack: &[f64], by: &[f64]| -> f64 {
            (0..r).map(|t| by[t] * stack[t + r * (x + n3 * y)]).sum()
        };
        *e = sum(&de_xy, v) + sum(&z_g_xy, w) + h_first[at] + h_second[at];
        for t in 0..r {
            summand = summand.max(de_xy[t + r * (x + n3 * y)].abs());
        }
    }
    let symmetric: Vec<f64> = (0..x2)
        .map(|at| 0.5 * (got[at] + got[(at % n3) * n3 + at / n3]))
        .collect();
    check("path agreement", &symmetric, &whole, PATH * summand);
}

/// Slow (`docs/testing.md`, "Slow cases"): the shared plan's nineteen steps;
/// `the_dynamic_cubics_pieces_match_the_harness_at_beta_10` and
/// `a_state_averages_root_matches_the_fixture` are its family's
/// representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_paths_match_the_harness_in_the_shared_plan() {
    if fb_core::testing::fast_tests() {
        return;
    }
    the_roots_paths_match(one_coordinate());
}

/// Slow ("Slow cases"): the gate checks β = 10 in the shared plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_paths_match_the_harness_at_beta_10() {
    if fast_tests() {
        return;
    }
    the_roots_paths_match_the_harness(10.0);
}

/// Slow ("Slow cases"): the gate checks β = 10 in the shared plan.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_paths_match_the_harness_at_beta_3() {
    if fast_tests() {
        return;
    }
    the_roots_paths_match_the_harness(3.0);
}
