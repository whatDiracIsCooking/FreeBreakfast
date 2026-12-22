//! The DF-CASSCF Hessian's λ^x at a dynamically weighted root beside a
//! QD-NEVPT2 (tier 4, `docs/casscf_hessian.md`, "Dynamic weights", "The
//! bars"), composed from `fb_mcscf`'s functions as `fb-steps`'
//! `nevpt2_response` and `casscf_hessian_response` call them: on
//! `dw_qd_nevpt2.json`'s skew H₂CO SA-3, CAS(4,3), cc-pVDZ over
//! cc-pVDZ-JKFIT, at β = 3, at its committed fixed point
//! (`dw_qd_nevpt2_fixed_point.json`'s orbitals and CI, the tree's AO order),
//! no CASSCF re-converged.
//!
//! The plan is [`casscf_dw_plan`](crate::casscf_dw_plan)'s, over three
//! roots: [`ZS`]'s roots, weights and every root's Z-vector at its own g_r
//! ([`dynamic_response::Tenants::solve`](fb_mcscf::dynamic_response::Tenants::solve),
//! which `nevpt2_response` keeps for a QD state with dynamic weights as
//! `casscf_response` does),
//! [`BodyS`](crate::casscf_dw_plan::BodyS)'s E_s^(x) + V_nn^x at root 0's
//! mix, and [`CpS`]'s λ^x by the block solve's Woodbury path over the
//! roots' z and G, each root's g_s·λ^x among its outputs.
//!
//! **The check, by analysis, one run.** Each root's energy against
//! `dw_casscf_root_gradients.json`'s `casscf_energies` within
//! [`ENERGY_BAR`] (the fixed point's own check: its generator wrote it
//! from one run of the binary, within 1e-8 of that file's source), every
//! root's solve and every CP column's unreduced residual under its
//! tolerance; then each root s's d · dE_s/dx through the CP columns,
//! dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x along the file's displacement d,
//! against its five-point difference of the converged roots' energies
//! within twice its recorded error estimate plus [`LOOP_BAR`], the steps'
//! bar. **The control**: the same at λ₀^x, the fixed-weight solve at the
//! converged weights, g_s·λ₀^x = ((1 + M W′) Gᵀλ^x)_s by Woodbury's own
//! identity (M = −Gᵀ Z_o over the roots' solves, W′ from
//! `DynamicWeights::jacobian`), misses some root's by more than ten such
//! bars.
//!
//! A slow case, which returns at once under `FREE_BREAKFAST_FAST_TESTS`
//! (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own plans and host arrays; it reads its results back, the harness waits"
)]

use fb_core_gpu::device::fast_tests;

use crate::casscf_dw_plan::{
    CpS, TOLERANCE, ZS, case_of, fixed_point, gradients_through_lambda, rows,
};

/// What the loop's convergence leaves in a derivative, hartree/bohr: the
/// steps' bar.
const LOOP_BAR: f64 = 1e-8;
/// The roots against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-8;

/// The fixed point's file and the reference's, under `tests/data`.
const FIXED_POINT: &str = "dw_qd_nevpt2/dw_qd_nevpt2_fixed_point.json";
const REFERENCE: &str = "dw_qd_nevpt2/dw_casscf_root_gradients.json";
/// The fixed point's β, Eh⁻¹.
const BETA: f64 = 3.0;

/// At β = 3: the roots' energies, every root's solve and the CP columns'
/// residuals, then each root's d · dE_s/dx through λ against the
/// reference's difference, and the λ₀ control (the module doc's). Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_sa3_at_beta_3_each_roots_derivative_is_the_energies_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (file, reference) = case_of(REFERENCE, BETA);
    let plan = fixed_point(FIXED_POINT, BETA, ("cc-pvdz", None));
    let got = &plan.output(ZS).got;
    for (r, e) in got.energies.iter().enumerate() {
        let miss = (e - reference["casscf_energies"][r].as_f64().expect("an energy")).abs();
        println!("qd beta {BETA} root {r}: E {e:.12}, off the reference {miss:.2e}");
        assert!(miss <= ENERGY_BAR, "root {r}'s energy");
    }
    println!("qd beta {BETA}: the weights {:?}", got.weights);
    for (r, solved) in got.solved.iter().enumerate() {
        println!(
            "qd beta {BETA} root {r}'s Z-vector: {} products, true residual {:.2e}",
            solved.products, solved.residual
        );
        assert!(solved.residual <= TOLERANCE, "root {r}'s residual");
    }
    let cp = plan.output(CpS);
    let largest = cp.residuals.iter().fold(0.0_f64, |l, r| l.max(*r));
    println!(
        "qd beta {BETA}: the CP columns' unreduced residuals, G W′ Gᵀ λ_o in, largest \
         {largest:.2e} (bar {TOLERANCE:.0e}), products {}, ρ = {:.3e}",
        cp.products.iter().sum::<usize>(),
        cp.rho
    );
    assert!(
        largest <= TOLERANCE,
        "a CP column's unreduced residual {largest:e}"
    );
    let direction = rows(&file["direction"]);
    let along = |g: &[f64]| -> f64 {
        assert_eq!(g.len(), direction.len(), "3 n_atom elements");
        g.iter().zip(&direction).map(|(x, d)| x * d).sum()
    };
    let (through, control) = gradients_through_lambda(&plan);
    let (mut worst, mut control_bars) = (0.0_f64, 0.0_f64);
    for (s, (got, zero)) in through.iter().zip(&control).enumerate() {
        let want = &reference["gradient"][s];
        let bar = 2.0 * want["error_estimate"].as_f64().expect("an estimate") + LOOP_BAR;
        let difference = want["directional"].as_f64().expect("a derivative");
        let (got, zero) = (along(got), along(zero));
        let (miss, off) = ((got - difference).abs(), (zero - difference).abs());
        (worst, control_bars) = (worst.max(miss / bar), control_bars.max(off / bar));
        println!(
            "qd beta {BETA} root {s}: d·dE_s/dx {got:.10e} against {difference:.10e}, off \
             {miss:.2e} (bar {bar:.2e}); through λ₀ off {off:.2e}"
        );
        assert!(miss <= bar, "root {s}: d·dE_s/dx off by {miss:e}");
    }
    println!("qd beta {BETA}: worst {worst:.3} bars, through λ₀ {control_bars:.1} bars");
    assert!(
        control_bars > 10.0,
        "the control at λ₀ meets the reference within ten bars"
    );
}
