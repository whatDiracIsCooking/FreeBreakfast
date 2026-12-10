//! `casscf_df_hessian` at a dynamically weighted root on a card (tier 4,
//! `docs/casscf_hessian.md`, "Dynamic weights", "The bars"): `fb-mcscf`'s
//! `dw_casscf_hessian.json`, the skew H₂CO CAS(4,3), two singlets, cc-pVDZ
//! over cc-pVDZ-JKFIT, through a plan built by hand ending at
//! `casscf_df_hessian`, `casscf_response` beside it and `[gradient] root`
//! the root (setup refuses `dynamic_weights_beta` beside `[hessian]` until
//! #3111), the CASSCF started from `dw_casscf_derivatives.json`'s orbitals
//! and CI through `[casscf] start = "input"`.
//!
//! **The bar, by analysis, one run a root and β.** At β = 3 and β = 10,
//! each root I's dynamically weighted gradient through z,
//! `E_I^(x) + V_nn^x + z·∂_x F`, E_I^(x) + V_nn^x the step's `energy_x` and ∂_x F its
//! average's right-hand sides (the orbital ones with the W′ term) against
//! `casscf_response`'s z of the mix, against the file's `gradient[I]`
//! element by element within [`LOOP_BAR`], 1e-8 hartree/bohr: the run
//! re-converges the loop to `conv_tol_grad` 1e-9 and the gradient is first
//! order in it (`casscf_dw_gradient_device.rs`' `LOOP_BAR`); the reference
//! is the dense prototype at its Newton fixed point (residual 1.3e-13), and
//! the Z-vector's 1e-10 is under it. The case holds every root's one-hot
//! walk, E_s^(x) and the W′ term together. The roots' energies against the
//! file's at 1e-8 first, the weights' bar.
//!
//! Each β is a slow case, which returns at once under
//! `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`, "Slow cases"). Not gated
//! here: E_xy at the mix, which the total's case holds (#3412).

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs, plans and host sums, outside any step's body; the harness waits"
)]

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::flow::{Bus, Dag, Executor};
use fb_steps::{
    CasscfDfHessianStep, CasscfResponseStep, CasscfStep, Config, CoreHamiltonianStep, EriStep,
    GuessStep, HessianShellStep, MainBus, MetricStep, OrthogonalizerStep, OverlapStep, ScfStep,
};

/// `[casscf] conv_tol_grad`: the gradient is first order in it.
const CONV_TOL_GRAD: f64 = 1e-9;
/// What the loop's convergence leaves in a gradient element,
/// hartree/bohr.
const LOOP_BAR: f64 = 1e-8;
/// The roots' energies against the file's, hartree.
const ENERGY_BAR: f64 = 1e-8;
/// `[casscf] response_tolerance`'s default.
const RESPONSE_TOLERANCE: f64 = 1e-10;

/// `fb-mcscf`'s test data.
fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data")
}

/// The JSON file `name`'s case at `beta`, and the file.
fn case_of(name: &str, beta: f64) -> (serde_json::Value, serde_json::Value) {
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data().join(name)).unwrap()).unwrap();
    let case = (file["cases"].as_array().unwrap().iter())
        .find(|c| c["beta"].as_f64() == Some(beta))
        .expect("the case")
        .clone();
    (file, case)
}

/// An `n_atom × 3` array of rows, flattened at `3 A + k`.
fn rows(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().unwrap().iter())
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// `dw_casscf_derivatives.json`'s orbitals and CI at `beta` written as a
/// `[casscf] start = "input"` directory, as `casscf_dw_gradient_device.rs`
/// writes it.
fn start(beta: f64) -> PathBuf {
    let (_, case) = case_of("dw_casscf_derivatives.json", beta);
    let c = fb_io::npy::read_npy(&data().join(case["arrays"]["c"].as_str().unwrap())).unwrap();
    let ci: Vec<Vec<f64>> = (case["ci"].as_array().unwrap().iter()).map(rows).collect();
    let input =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("casscf_dw_hessian_start_{beta}"));
    std::fs::create_dir_all(&input).unwrap();
    fb_io::npy::write_npy(&input.join("casscf_orbitals.npy"), &c.shape, &c.data).unwrap();
    let shape = [ci[0].len(), ci.len()];
    fb_io::npy::write_npy(&input.join("casscf_ci.npy"), &shape, &ci.concat()).unwrap();
    input
}

/// At `beta`, root `root` through the chain to `casscf_df_hessian`, built
/// by hand: its gradient through z against the file's, element by element.
// FULL CHAIN: the file's geometry has no committed run directory, and the
// CASSCF's start is the file's orbitals and CI.
fn root_matches_the_reference(beta: f64, root: usize) {
    let (file, case) = case_of("dw_casscf_hessian.json", beta);
    let reference = serde_json::json!({
        "name": file["name"],
        "atoms": file["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config: Config = common::reference_config(&reference, "casscf_dw_hessian_");
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = 2\ndynamic_weights_beta = {beta:?}\n\
         start = \"input\"\nconv_tol = 1e-12\nconv_tol_grad = {CONV_TOL_GRAD:e}\n",
        file["ncas"], file["nelecas"]
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    config
        .set_table("gradient", &format!("root = {root}\n"))
        .unwrap();
    config
        .set_table("casscf_response", "write = true\n")
        .unwrap();
    let output = common::fresh_output(&format!("casscf_dw_hessian_{beta}_{root}"));
    config.input = Some(start(beta));
    config.output = Some(output.clone());

    let _card = common::hold_the_card();
    let executor = Executor::new(config.resources.host_task_threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(HessianShellStep)
        .add(CasscfResponseStep)
        .add(CasscfDfHessianStep);
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Real).expect("setup");
    // The run's record, which makes the output directory, is `run`'s.
    std::fs::create_dir_all(&output).unwrap();
    let plan = dag.build(bus).expect("the plan");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");

    let casscf = plan.output(CasscfStep);
    for (r, e) in casscf.energies().iter().enumerate() {
        let miss = (e - case["energies"][r].as_f64().unwrap()).abs();
        assert!(
            miss <= ENERGY_BAR,
            "beta {beta}: root {r}'s |dE| = {miss:e}"
        );
    }
    let response = plan.output(CasscfResponseStep);
    println!(
        "beta {beta} root {root}: weights {:?}, v = {:?}, residuals {:?}",
        casscf.weights(),
        response.mix(),
        response.residuals()
    );
    for residual in response.residuals() {
        assert!(*residual <= RESPONSE_TOLERANCE, "a residual {residual:e}");
    }
    let read = |name: &str| fb_io::npy::read_npy(&output.join(name)).unwrap().data;
    let (z_o, z_c, theta) = (
        read("casscf_z_orbital.npy"),
        read("casscf_z_ci.npy"),
        response.theta().to_vec(),
    );
    let out = plan.output(CasscfDfHessianStep);
    let n3 = 3 * plan.bus().shared().dims.n_atom;
    let nr = casscf.weights().len();
    let (orbital, ci, rotations) = (out.rhs_orbital(), out.rhs_ci(), out.rhs_theta());
    let (count, block, pairs) = (orbital.len() / n3, ci.len() / n3, rotations.len() / n3);
    assert_eq!(
        (count, block, pairs),
        (z_o.len(), z_c.len(), theta.len()),
        "z's parts against the right-hand sides'"
    );
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let gradient: Vec<f64> = (0..n3)
        .map(|x| {
            out.energy_x()[root + nr * x]
                + dot(&z_o, &orbital[x * count..(x + 1) * count])
                + dot(&z_c, &ci[x * block..(x + 1) * block])
                + dot(&theta, &rotations[x * pairs..(x + 1) * pairs])
        })
        .collect();
    let want = rows(&case["gradient"][root]);
    let miss = (gradient.iter().zip(&want)).fold(0.0_f64, |l, (g, w)| l.max((g - w).abs()));
    println!(
        "beta {beta} root {root}: the gradient through z off {miss:.2e} of max {:.4e} \
         hartree/bohr (bar {LOOP_BAR:.0e})",
        common::max_abs(&want)
    );
    assert!(
        miss <= LOOP_BAR,
        "beta {beta} root {root}: the gradient through z"
    );
}

/// β = 3: each root's gradient through z against the reference's. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_at_beta_3_has_each_roots_dynamic_gradient() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    root_matches_the_reference(3.0, 0);
    root_matches_the_reference(3.0, 1);
}

/// β = 10: each root's gradient through z against the reference's. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_at_beta_10_has_each_roots_dynamic_gradient() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    root_matches_the_reference(10.0, 0);
    root_matches_the_reference(10.0, 1);
}
