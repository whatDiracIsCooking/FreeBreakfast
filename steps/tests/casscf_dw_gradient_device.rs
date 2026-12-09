//! `[casscf]` with `dynamic_weights_beta` and `[gradient]` on a card (tier
//! 4): `fb-mcscf`'s `dw_casscf_derivatives.json`, the skew H₂CO CAS(4,3),
//! two singlets, cc-pVDZ over cc-pVDZ-JKFIT, through [`fb_steps::run`], the
//! chain from the run's own DF-RHF to the dynamically weighted CASSCF,
//! started from the file's orbitals and CI through `[casscf] start =
//! "input"`, then `casscf_response` (one Z-vector a root, the correction u
//! and the mix v = e_I + u), `casscf_df_gradient` and `casscf_gradient`
//! (`docs/casscf_gradient.md`, "Dynamic weights", "The bars").
//!
//! **The bars, by analysis, one run each.** PySCF has no dynamically
//! weighted gradient, so the reference is a five-point difference of its
//! own outer loop along the file's displacement d, with an error estimate
//! recorded per root (under 1e-6 hartree/bohr).
//! - **At β = 3 and β = 10**, each root's d·∇E_I within twice that
//!   estimate plus 1e-8, what the loop's convergence leaves: the gradient
//!   is first order in the CASSCF's ‖g‖ (under [`CONV_TOL_GRAD`]) and in
//!   the weights' own 1e-8, and the Z-vectors' 1e-10 is under it. The
//!   roots' energies against the file's at 1e-8 first, the weights' bar.
//! - **v sums to 1** at 1e-12, and every root's true residual is under
//!   `[casscf] response_tolerance`, the default 1e-10.
//! - **The control, u = 0, at β = 10**: the same root through the
//!   fixed-weight Lagrangian at the converged weights, which is a
//!   fixed-weight `[casscf] weights` run at the dynamic run's final
//!   weights from the same start (the same stationary point, Σ w_r g_r =
//!   0 at those w), misses the difference by more than ten times the bar
//!   for at least one root: the correction is what the case tests. The
//!   gradient does not depend on the CI's phases.
//!
//! Each β is a slow case, which returns at once under
//! `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`, "Slow cases"). Not
//! gated: the β → 0 limit equal to the equal-weight gradient.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

mod common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::fast_tests;
use fb_steps::{CasscfGradientStep, CasscfResponseStep, CasscfStep, Config, run};

/// `[casscf] conv_tol_grad`: the gradient is first order in it.
const CONV_TOL_GRAD: f64 = 1e-9;
/// What the loop's convergence leaves in d·∇E, hartree/bohr.
const LOOP_BAR: f64 = 1e-8;
/// The roots' energies against the file's, hartree.
const ENERGY_BAR: f64 = 1e-8;
/// `[casscf] response_tolerance`'s default.
const RESPONSE_TOLERANCE: f64 = 1e-10;
/// v's sum against 1.
const SUM_BAR: f64 = 1e-12;
/// How far past the bar the control must miss.
const CONTROL_FACTOR: f64 = 10.0;

/// `fb-mcscf`'s test data.
fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data")
}

/// The file, and its case at `beta`.
fn reference(beta: f64) -> (serde_json::Value, serde_json::Value) {
    let path = data().join("dw_casscf_derivatives.json");
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(file["aux_basis"]["name"], "cc-pVDZ-JKFIT");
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

/// The case's orbitals and CI written as a `[casscf] start = "input"`
/// directory: `casscf_orbitals.npy` and `casscf_ci.npy`, `dim × nroots`,
/// root r's 3 × 3 (α by β strings) row-major its column r.
fn start(case: &serde_json::Value, beta: f64) -> PathBuf {
    let c = fb_io::npy::read_npy(&data().join(case["arrays"]["c"].as_str().unwrap())).unwrap();
    let ci: Vec<Vec<f64>> = (case["ci"].as_array().unwrap().iter()).map(rows).collect();
    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("casscf_dw_start_{beta}"));
    std::fs::create_dir_all(&input).unwrap();
    fb_io::npy::write_npy(&input.join("casscf_orbitals.npy"), &c.shape, &c.data).unwrap();
    let shape = [ci[0].len(), ci.len()];
    fb_io::npy::write_npy(&input.join("casscf_ci.npy"), &shape, &ci.concat()).unwrap();
    input
}

/// The file's CAS(4,3) of two roots from `input`, at `weights` (the
/// `[casscf]` key's line, dynamic or fixed), root `root`'s gradient: its
/// d·∇E along `along`, and the run's final weights.
// FULL CHAIN: the file's geometry has no committed run directory, and the
// CASSCF's start is the file's orbitals and CI.
fn directional(
    (file, case): (&serde_json::Value, &serde_json::Value),
    input: &Path,
    weights: &str,
    root: usize,
) -> (f64, Vec<f64>) {
    let name = file["name"].as_str().unwrap();
    let reference = serde_json::json!({
        "name": name,
        "atoms": file["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config: Config = common::reference_config(&reference, "casscf_dw_");
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = 2\n{weights}\nstart = \"input\"\nconv_tol = 1e-12\n\
         conv_tol_grad = {CONV_TOL_GRAD:e}\n",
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
    config.input = Some(input.to_path_buf());
    config.output = None;
    let ran = run(config, Backing::Real).expect("the chain runs");
    let casscf = ran.plan.output(CasscfStep);
    for (r, e) in casscf.energies().iter().enumerate() {
        let miss = (e - case["energies"][r].as_f64().unwrap()).abs();
        assert!(miss <= ENERGY_BAR, "{weights}: root {r}'s |dE| = {miss:e}");
    }
    let response = ran.plan.output(CasscfResponseStep);
    let mix = response.mix();
    if !mix.is_empty() {
        let sum: f64 = mix.iter().sum();
        println!(
            "{weights} root {root}: v = {mix:?}, residuals {:?}, products {:?}",
            response.residuals(),
            response.products()
        );
        assert!((sum - 1.0).abs() <= SUM_BAR, "v sums to {sum}");
    }
    for residual in response.residuals() {
        assert!(*residual <= RESPONSE_TOLERANCE, "a residual {residual:e}");
    }
    let along = rows(&file["direction"]);
    let gradient = ran.plan.output(CasscfGradientStep);
    let slope = gradient
        .total()
        .iter()
        .zip(&along)
        .map(|(g, d)| g * d)
        .sum();
    (slope, casscf.weights().to_vec())
}

/// At `beta`, each root's d·∇E_I against the difference; with `control`,
/// the u = 0 run's too, which must miss by ten times the bar for a root.
fn matches_the_difference(beta: f64, control: bool) {
    let (file, case) = reference(beta);
    let input = start(&case, beta);
    let mut lost = Vec::new();
    for want in case["gradient"].as_array().unwrap() {
        let root = usize::try_from(want["root"].as_u64().unwrap()).unwrap();
        let (value, estimate) = (
            want["directional"].as_f64().unwrap(),
            want["error_estimate"].as_f64().unwrap(),
        );
        let bar = 2.0 * estimate + LOOP_BAR;
        let dynamic = format!("dynamic_weights_beta = {beta:?}");
        let (slope, weights) = directional((&file, &case), &input, &dynamic, root);
        let miss = (slope - value).abs();
        println!(
            "beta {beta} root {root}: d.dE = {slope:.10}, the difference's {value:.10}, off \
             {miss:.2e} (bar {bar:.2e}) at weights {weights:?}"
        );
        assert!(miss <= bar, "beta {beta} root {root}: d·∇E");
        if control {
            let fixed = format!("weights = [{:?}, {:?}]", weights[0], weights[1]);
            let (slope, _) = directional((&file, &case), &input, &fixed, root);
            let miss = (slope - value).abs();
            println!(
                "beta {beta} root {root}, u = 0: d.dE = {slope:.10}, off {miss:.2e}, {:.0} \
                 times the bar",
                miss / bar
            );
            lost.push(miss > CONTROL_FACTOR * bar);
        }
    }
    assert!(
        !control || lost.contains(&true),
        "beta {beta}: u = 0 is within ten times the bar for every root: the case is too weak"
    );
}

/// β = 3: each root against the difference. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_at_beta_3_matches_the_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    matches_the_difference(3.0, false);
}

/// β = 10: each root against the difference, and u = 0 missing it. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_at_beta_10_matches_the_difference_and_u_matters() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    matches_the_difference(10.0, true);
}
