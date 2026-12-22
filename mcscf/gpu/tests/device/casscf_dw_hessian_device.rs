//! The DF-CASSCF Hessian's pieces at a dynamically weighted root (tier 4,
//! `docs/casscf_hessian.md`, "Dynamic weights", "The bars"), composed from
//! `fb_mcscf`'s functions as `fb-steps`' `casscf_response` and
//! `casscf_df_hessian` call them: on `dw_casscf_derivatives.json`'s skew
//! H₂CO CAS(4,3), two singlets, cc-pVDZ over cc-pVDZ-JKFIT, at its
//! committed fixed point at β = 3 and β = 10 (`cases[].arrays.c`, the
//! tree's AO order, and `cases[].ci`), no CASSCF re-converged.
//!
//! The plan is [`casscf_dw_plan`](crate::casscf_dw_plan)'s: [`ZS`]'s
//! roots, weights and every root's Z-vector and mix, [`BodyS`]'s E_s^(x) +
//! V_nn^x and right-hand sides at root 0's mix, and [`CpS`]'s λ^x by the
//! block solve's Woodbury path, each root's g_s·λ^x among its outputs.
//!
//! **The check, by analysis, one run a β.** Each root s's dynamically
//! weighted gradient through its Z-vector, `E_s^(x) + V_nn^x + z_s·∂_x F`,
//! z_s root s's mix, against `dw_casscf_hessian.json`'s `gradient[s]`
//! element by element within [`LOOP_BAR`], 1e-8 hartree/bohr, the steps'
//! bar (`fb-steps`' `casscf_dw_hessian_device.rs`): the reference is the
//! dense prototype at its Newton fixed point (residual 1.3e-13), the
//! committed point within 1e-10 of it (its |g| 3.9e-11 and 8.9e-11, and the
//! gradient first order in it), and the Z-vectors' 1e-10 under it. Each
//! root's energy against the file's at 1e-8 first, the weights' bar, and
//! every root's solve under its tolerance.
//!
//! **λ^x by Woodbury, one run a β.** Each root's total derivative through
//! the CP columns, dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x, against the same
//! `gradient[s]` within the same [`LOOP_BAR`]: λ's error at the default
//! `response_tolerance` 1e-10 is under it (`docs/casscf_hessian.md`, "The
//! bound on the response tolerance"), and every CP column's unreduced
//! residual, `G W′ Gᵀ λ_o` in, is under that tolerance. **The control**: the
//! same at λ₀^x, the fixed-weight solve at the converged weights, whose
//! g_s·λ₀^x is (1 + M W′) Gᵀλ^x by Woodbury's own identity (Gᵀλ = b,
//! (1 + M W′) b = Gᵀλ₀, M = −Gᵀ Z_o over the roots' solves, W′ from
//! `DynamicWeights::jacobian`), misses by more than ten times the bar at
//! β = 10.
//!
//! Each β is a slow case, which returns at once under
//! `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core_gpu::device::fast_tests;
use fb_core_gpu::flow::Plan;
use fb_mcscf::df_hessian::stack_columns;

use crate::casscf_dw_plan::{
    BodyS, CpS, Run, TOLERANCE, ZS, case_of, fixed_point, gradients_through_lambda, rows,
};

/// What the loop's convergence leaves in a gradient element,
/// hartree/bohr: the steps' bar.
const LOOP_BAR: f64 = 1e-8;
/// The roots against the file's, hartree.
const ENERGY_BAR: f64 = 1e-8;

/// Root `root`'s dE/dx through its Z-vector, `E_s^(x) + V_nn^x + z_s·∂_x
/// F` over the coordinates, from the plan's pieces.
fn gradient_through_z(plan: &Plan<Run>, root: usize) -> Vec<f64> {
    let s = &plan.bus().shared;
    let (z, out) = (&plan.output(ZS).got, plan.output(BodyS));
    let (n3, nr) = (3 * s.n_atom(), s.roots());
    let nx = stack_columns(s.n_atom());
    let [_, orbital, ci, rotations, ..] = &out.stacks;
    let (count, block, pairs) = (orbital.len() / nx, ci.len() / nx, rotations.len() / nx);
    let (_, [z_o, z_c, theta]) = &z.mixes[root];
    assert_eq!(
        (count, block, pairs),
        (z_o.len(), z_c.len(), theta.len()),
        "z's parts against the right-hand sides'"
    );
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    (0..n3)
        .map(|x| {
            out.energy_x[root + nr * x]
                + dot(z_o, &orbital[x * count..(x + 1) * count])
                + dot(z_c, &ci[x * block..(x + 1) * block])
                + dot(theta, &rotations[x * pairs..(x + 1) * pairs])
        })
        .collect()
}

/// The largest |a_i − b_i|.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "3 n_atom elements");
    (a.iter().zip(b)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// At `beta`: the roots' energies, every root's solve, then each root's
/// gradient through its Z-vector and through λ against the reference's,
/// the CP columns' residuals, and at β = 10 the λ₀ control (the module
/// doc's checks).
fn each_roots_gradient_matches_the_reference(beta: f64) {
    let (_, reference) = case_of("dw_casscf_hessian.json", beta);
    let plan = fixed_point("dw_casscf_derivatives.json", beta, ("cc-pvdz", None));
    let got = &plan.output(ZS).got;
    for (r, e) in got.energies.iter().enumerate() {
        let miss = (e - reference["energies"][r].as_f64().expect("an energy")).abs();
        println!("beta {beta} root {r}: E {e:.12}, off the reference {miss:.2e}");
        assert!(miss <= ENERGY_BAR, "beta {beta}: root {r}'s energy");
    }
    println!("beta {beta}: the weights {:?}", got.weights);
    for (r, solved) in got.solved.iter().enumerate() {
        println!(
            "beta {beta} root {r}'s Z-vector: {} products, true residual {:.2e}",
            solved.products, solved.residual
        );
        assert!(
            solved.residual <= TOLERANCE,
            "beta {beta}: root {r}'s residual"
        );
    }
    for root in 0..got.energies.len() {
        let gradient = gradient_through_z(&plan, root);
        let want = rows(&reference["gradient"][root]);
        assert_eq!(gradient.len(), want.len(), "3 n_atom elements");
        let miss = (gradient.iter().zip(&want)).fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
        println!(
            "beta {beta} root {root}: v {:?}; the gradient through z off {miss:.2e} of max \
             {:.4e} hartree/bohr (bar {LOOP_BAR:.0e})",
            got.mixes[root].0,
            want.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
        );
        assert!(
            miss <= LOOP_BAR,
            "beta {beta} root {root}: the gradient through z"
        );
    }
    let cp = plan.output(CpS);
    let largest = cp.residuals.iter().fold(0.0_f64, |l, r| l.max(*r));
    println!(
        "beta {beta}: the CP columns' unreduced residuals, G W′ Gᵀ λ_o in, largest {largest:.2e} \
         (bar {TOLERANCE:.0e}), products {}, ρ = {:.3e}",
        cp.products.iter().sum::<usize>(),
        cp.rho
    );
    assert!(
        largest <= TOLERANCE,
        "beta {beta}: a CP column's unreduced residual {largest:e}"
    );
    let (through, control) = gradients_through_lambda(&plan);
    let (mut miss, mut missed) = (0.0_f64, 0.0_f64);
    for (root, (got, zero)) in through.iter().zip(&control).enumerate() {
        let want = rows(&reference["gradient"][root]);
        miss = miss.max(off(got, &want));
        missed = missed.max(off(zero, &want));
    }
    println!(
        "beta {beta}: every root's dE_s/dx through λ off {miss:.2e} (bar {LOOP_BAR:.0e}); \
         through λ₀ off {missed:.2e}"
    );
    assert!(miss <= LOOP_BAR, "beta {beta}: the gradients through λ");
    if beta >= 10.0 {
        assert!(
            missed > 10.0 * LOOP_BAR,
            "beta {beta}: the control at λ₀ meets the reference within ten bars"
        );
    }
}

/// β = 3: each root's gradient through its Z-vector and through λ
/// against the reference's. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_at_beta_3_each_roots_gradient_through_z_and_lambda() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    each_roots_gradient_matches_the_reference(3.0);
}

/// β = 10: each root's gradient through its Z-vector and through λ
/// against the reference's, and the λ₀ control. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_at_beta_10_each_roots_gradient_through_z_and_lambda() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    each_roots_gradient_matches_the_reference(10.0);
}
