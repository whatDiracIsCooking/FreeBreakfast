//! The CASSCF Hessian's steps at a dynamically weighted root on a card
//! (tier 4, `docs/casscf_hessian.md`, "Dynamic weights", "The bars"):
//! `fb-mcscf`'s `dw_casscf_hessian.json`, the skew H₂CO CAS(4,3), two
//! singlets, cc-pVDZ over cc-pVDZ-JKFIT, from the config through
//! [`fb_steps::run`] with `[hessian] root = I, terms = true` beside a
//! `[casscf]` with `dynamic_weights_beta`, the plan's own chain to
//! `Hessian<Casscf>` with `casscf_response` in it, the CASSCF started from
//! `dw_casscf_derivatives.json`'s orbitals and CI through `[casscf] start
//! = "input"`.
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
//! **λ^x by Woodbury, one run a β** (root 0's: λ does not depend on the
//! root). Each root's total derivative through the CP columns,
//! dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x, the 2n+1 chain's gradient against
//! the Z-vector's, against the file's `gradient[s]` within the same
//! [`LOOP_BAR`]: λ's error at the default `response_tolerance` is under it
//! ("The bound on the response tolerance"). This is the first caller of
//! the block solve's `Dynamic` path. **The control**: the same at λ₀^x, the
//! fixed-weight solve at the converged weights, whose g_s·λ₀^x is
//! (1 + M W′) Gᵀλ^x by Woodbury's own identity (Gᵀλ = b, (1 + M W′) b =
//! Gᵀλ₀, M = −Gᵀ Z_o over `casscf_response`'s roots), misses by more than
//! ten times the bar at β = 10. The columns' unreduced residuals, with
//! `G W′ Gᵀ λ_o`, are each under [`RESPONSE_TOLERANCE`]: the block solve
//! refines a column for the roots' own residual (#3775,
//! `docs/casscf_hessian.md`, "The bound on the response tolerance").
//!
//! **The Hessian, one run a root and β.** H_I·d along each of the file's
//! two directions against its `hessian_direction`, within twice its
//! recorded `error_estimate` (each under 1e-7 hartree/bohr²) plus
//! [`DIRECTIONAL_BAR`], 1e-7, the bar of the page ("The bars") and the
//! fixed-weight cases' (`casscf_hessian_device.rs`): the total holds every
//! fixed-weight term at the mix v and z (E_xy, L_xλ, Σ_s v_s ∇²E_s and T)
//! and the W′ and W″ corrections, H′ and H″, together. Its asymmetry before
//! symmetrizing under 1e-8 and its sum rule under 1e-7, the fixed-weight
//! cases' bars. Not gated apart: H′, H″ and the terms at the mix, which
//! the total holds; their sizes, and H·d without H′ and H″, are printed.
//! `hessian.json`'s record: `terms` names the seven parts, β and the mix v
//! are `casscf_response`'s, and a load of root 0's files at β = 3 reads
//! them back, and refuses the record once it says another β.
//!
//! **The control, at β = 10** (`fb_steps::DYNAMIC_CORRECTIONS_OFF`): the
//! same run with the corrections off, W′ = W″ = 0, the fixed-weight
//! Hessian at the converged weights (its CP solve without the Woodbury
//! step, e_I in place of v), misses the reference by more than ten times
//! the bar for at least one root and direction.
//!
//! **The walk a root at a time, at β = 10's root 1**
//! (`fb_steps::DERIVATIVE_STACKS_CAP`): the run again under a cap on the
//! derivative stacks that holds one root's stacks and the roots' scalars
//! and not every root's (H₂CO's stacks are far under the host cap's MiB):
//! `DfHessian<Casscf>` walks the roots one at a time, its record says so,
//! and the Hessian equals the all-resident run's within [`WALKED_BAR`] of
//! its largest element.
//!
//! **Beside a QD `[nevpt2]`, at β = 3** (#4229, `docs/nevpt2_hessian.md`,
//! "Dynamic weights"): `dw_qd_nevpt2.json`'s skew H₂CO SA-3, CAS(4,3),
//! `[nevpt2] quasi_degenerate` SC, the chain by hand to
//! `casscf_hessian_response` (the config refuses `[hessian]` there until
//! #4158), the CASSCF converged from its SCF as the reference's was: each
//! root's d · dE_s/dx = d · (E_s^(x) + V_nn^x + g_s·λ^x), λ^x by Woodbury
//! over `nevpt2_response`'s roots' solves, against
//! `dw_qd_nevpt2/dw_casscf_root_gradients.json`'s five-point difference of
//! the converged roots' energies along its displacement d, within twice
//! its recorded estimate (each near 4e-7, the energies' 1e-10 over h) plus
//! [`LOOP_BAR`], what the loop's convergence leaves in the analytic side;
//! every CP column's unreduced residual under [`RESPONSE_TOLERANCE`]; and
//! each root's D_x a_r, `nroots × n_x`, there and finite. **The control**:
//! the same at λ₀, the fixed-weight solve, misses by more than ten bars
//! for at least one root.
//!
//! Each β, the walk and the QD case are slow cases, which return at once
//! under `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs, plans and host sums, outside any step's body; the harness waits"
)]

use crate::common;

use std::path::{Path, PathBuf};

use std::sync::atomic::Ordering;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::fast_tests;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_mcscf::dynamic_weights::DynamicWeights;
use std::marker::PhantomData;

use fb_steps::{
    Casscf, CasscfHessianResponseStep, CasscfResponseStep, CasscfStep, Config, CoreHamiltonianStep,
    DERIVATIVE_STACKS_CAP, DYNAMIC_CORRECTIONS_OFF, DfHessian, EriStep, GuessStep, Hessian,
    HessianShellStep, MainBus, MetricStep, Nevpt2ResponseStep, OrthogonalizerStep, OverlapStep,
    ScfStep,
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
/// H_I·d against the reference past twice its error estimate,
/// hartree/bohr² (`docs/casscf_hessian.md`, "The bars").
const DIRECTIONAL_BAR: f64 = 1e-7;
/// The asymmetry before symmetrizing, hartree/bohr².
const ASYMMETRY_BAR: f64 = 1e-8;
/// The sum rule, hartree/bohr².
const SUM_RULE_BAR: f64 = 1e-7;
/// The dipole derivative against the field's reference past twice each
/// element's error estimate, e (`docs/casscf_hessian.md`, "The bars").
const DIPOLE_BAR: f64 = 1e-7;
/// The dipole derivative's sum over the atoms per axis, less the charge
/// times the identity, e.
const DIPOLE_SUM_BAR: f64 = 1e-7;
/// The walked Hessian against the all-resident one, of its largest
/// element: the two runs differ in the order of no sum the step forms,
/// and the CASSCF, the Z-vector and the CP solve re-run to their
/// tolerances, which leave 1e-10 and under.
const WALKED_BAR: f64 = 1e-10;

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

/// At `beta`, root `root`'s config: `[hessian] root = I, terms = true`
/// beside the dynamically weighted `[casscf]`, `casscf_response`'s files
/// written to `output`, and with `files` the Hessian's steps' too; with
/// `load` the CASSCF loaded from `output` in place of the start.
// FULL CHAIN: a warm start: the CASSCF starts from the file's orbitals
// and CI, the start the reference took.
fn config_of(beta: f64, root: usize, output: &Path, (files, load): (bool, bool)) -> Config {
    let (file, _) = case_of("dw_casscf_hessian.json", beta);
    let reference = serde_json::json!({
        "name": file["name"],
        "atoms": file["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config: Config = common::reference_config(&reference, "casscf_dw_hessian_");
    let begin = if load {
        "load = true"
    } else {
        "start = \"input\""
    };
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = 2\ndynamic_weights_beta = {beta:?}\n\
         {begin}\nconv_tol = 1e-12\nconv_tol_grad = {CONV_TOL_GRAD:e}\n",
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
        .set_table("hessian", &format!("root = {root}\nterms = true\n"))
        .unwrap();
    if !load {
        config
            .set_table("casscf_response", "write = true\n")
            .unwrap();
    }
    if files {
        for table in ["df_hessian", "casscf_hessian_response"] {
            config.set_table(table, "write = true\n").unwrap();
        }
    }
    config.input = Some(start(beta));
    config.output = Some(output.to_path_buf());
    config
}

/// At `beta`, root `root` from the config through `run`: its gradient
/// through z against the file's, element by element, then its Hessian
/// along the file's directions; root 0's at β = 3 then its files' round
/// trip.
// FULL CHAIN: a warm start: the CASSCF starts from the file's orbitals
// and CI, the start the reference took.
fn root_matches_the_reference(beta: f64, root: usize) {
    let (_, case) = case_of("dw_casscf_hessian.json", beta);
    let output = common::fresh_output(&format!("casscf_dw_hessian_{beta}_{root}"));
    let round_trip = beta == 3.0 && root == 0;
    let _card = common::hold_the_card();
    let run = fb_steps::run(
        config_of(beta, root, &output, (round_trip, false)),
        Backing::Real,
    )
    .expect("the run");
    let plan = &run.plan;
    let names: Vec<&str> = plan.edges().into_iter().map(|(n, _)| n).collect();
    assert!(names.contains(&"casscf_response"), "planned: {names:?}");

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
    let out = plan.output(DfHessian::<Casscf>(PhantomData));
    // The coordinates' columns, then the field's three.
    let n3 = 3 * plan.bus().shared().dims.n_atom;
    let nx = n3 + 3;
    let nr = casscf.weights().len();
    let (orbital, ci, rotations) = (out.rhs_orbital(), out.rhs_ci(), out.rhs_theta());
    let (count, block, pairs) = (orbital.len() / nx, ci.len() / nx, rotations.len() / nx);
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
    if root == 0 {
        each_root_through_lambda(plan, &case, beta);
    }
    hessian_along_the_directions(plan, &case, (beta, root));
    let hessian = plan.output(Hessian::<Casscf>(PhantomData));
    let miss = dipole_misses(beta, root, hessian.dipole_derivative());
    assert!(
        miss <= 1.0,
        "beta {beta} root {root}: dμ/dx off by {miss:.2} bars"
    );
    assert_eq!(
        hessian.intensities().len(),
        hessian.frequencies().len(),
        "an intensity a frequency"
    );
    let record = hessian.casscf().expect("the CASSCF's record");
    let (dw_beta, mix) = record.dynamic().expect("a dynamically weighted record");
    assert_eq!(
        (dw_beta, mix),
        (beta, response.mix()),
        "hessian.json's β and v"
    );
    let parts: Vec<&str> = hessian.terms().map(|(name, _)| name).collect();
    assert_eq!(
        parts,
        [
            "exy",
            "lxlambda_lambda",
            "root_hessian",
            "third",
            "rotation",
            "dynamic_first",
            "dynamic_second"
        ],
        "hessian.json's terms"
    );
    let wrote = (hessian.total().to_vec(), mix.to_vec());
    drop((hessian, response, casscf, out));
    drop(run);
    if round_trip {
        loads_and_refuses_another_beta(&output, wrote);
    }
}

/// Root 0's files at β = 3 loaded: the total and v as written; then the
/// record edited to another β, refused.
fn loads_and_refuses_another_beta(output: &Path, (total, mix): (Vec<f64>, Vec<f64>)) {
    let loading = || {
        let mut config = config_of(3.0, 0, output, (false, true));
        config
            .set_table("hessian", "root = 0\nload = true\n")
            .unwrap();
        for table in ["casscf_response", "df_hessian", "casscf_hessian_response"] {
            config.set_table(table, "load = true\n").unwrap();
        }
        config.input = Some(output.to_path_buf());
        config.output = None;
        fb_steps::run(config, Backing::Real)
    };
    let run = loading().expect("the loading run");
    let hessian = run.plan.output(Hessian::<Casscf>(PhantomData));
    assert!(run.loaded("hessian"), "hessian loaded");
    let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    assert!(same(hessian.total(), &total), "the loaded total");
    assert_eq!(
        (hessian.casscf().and_then(|c| c.dynamic())).map(|(b, v)| (b, same(v, &mix))),
        Some((3.0, true))
    );
    drop(hessian);
    drop(run);
    let path = output.join("hessian.json");
    let mut record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    record["dynamic_weights_beta"] = 10.0.into();
    std::fs::write(&path, record.to_string()).unwrap();
    let Err(refused) = loading() else {
        panic!("a record of another β is loaded");
    };
    println!("another β: {refused}");
    assert!(
        refused
            .to_string()
            .contains("dynamic_weights_beta = Some(10.0)"),
        "{refused}"
    );
}

/// At `beta`, root `root`'s Hessian along each of the file's directions
/// against its H_I·d, its asymmetry and its sum rule (the module doc's).
fn hessian_along_the_directions(
    plan: &Plan<MainBus>,
    case: &serde_json::Value,
    (beta, root): (f64, usize),
) {
    let hessian = plan.output(Hessian::<Casscf>(PhantomData));
    let response = plan.output(CasscfHessianResponseStep);
    let h = hessian.total();
    let n3 = 3 * plan.bus().shared().dims.n_atom;
    let names: Vec<&str> = response.terms().map(|(name, _)| name).collect();
    assert_eq!(
        names,
        [
            "lxlambda_lambda",
            "root_hessian",
            "third",
            "rotation",
            "dynamic_first",
            "dynamic_second"
        ],
        "the response's terms by name"
    );
    let corrections: Vec<&[f64]> = (response.terms())
        .filter(|(name, _)| name.starts_with("dynamic"))
        .map(|(_, t)| t)
        .collect();
    let apply = |m: &[f64], d: &[f64]| -> Vec<f64> {
        (0..n3)
            .map(|x| (0..n3).map(|y| m[x * n3 + y] * d[y]).sum())
            .collect()
    };
    for direction in case["directions"].as_array().unwrap() {
        let d = rows(&direction["direction"]);
        let want_root = &direction["roots"][root];
        let want = rows(&want_root["hessian_direction"]);
        let hd = apply(h, &d);
        let off = (hd.iter().zip(&want)).fold(0.0_f64, |l, (a, b)| l.max((a - b).abs()));
        let estimate = want_root["error_estimate"].as_f64().unwrap();
        assert!(
            estimate < DIRECTIONAL_BAR,
            "the reference's estimate {estimate:e}"
        );
        let bar = 2.0 * estimate + DIRECTIONAL_BAR;
        let (first, second) = (apply(corrections[0], &d), apply(corrections[1], &d));
        let without = (hd.iter().zip(&want).zip(first.iter().zip(&second)))
            .fold(0.0_f64, |l, ((a, b), (p, q))| l.max((a - p - q - b).abs()));
        println!(
            "beta {beta} root {root}: H·d off {off:.3e} of max {:.4e} (bar {bar:.3e}, the \
             estimate {estimate:.1e}); |H′d| {:.2e}, |H″d| {:.2e}, without them off {without:.2e}",
            common::max_abs(&want),
            common::max_abs(&first),
            common::max_abs(&second)
        );
        assert!(off <= bar, "beta {beta} root {root}: H·d is off by {off:e}");
    }
    let (asymmetry, sum_rule) = (hessian.asymmetry(), hessian.sum_rule());
    println!("beta {beta} root {root}: asymmetry {asymmetry:.3e}, sum rule {sum_rule:.3e}");
    assert!(asymmetry < ASYMMETRY_BAR, "asymmetry {asymmetry:e}");
    assert!(sum_rule < SUM_RULE_BAR, "sum rule {sum_rule:e}");
}

/// At `beta`, every root's dE_s/dx = E_s^(x) + V_nn^x + g_s·λ^x of the
/// plan's CP columns against the file's `gradient[s]`, and the control at
/// λ₀ (the module doc's).
fn each_root_through_lambda(plan: &Plan<MainBus>, case: &serde_json::Value, beta: f64) {
    let (casscf, response) = (plan.output(CasscfStep), plan.output(CasscfResponseStep));
    let (cp, stacks) = (
        plan.output(CasscfHessianResponseStep),
        plan.output(DfHessian::<Casscf>(PhantomData)),
    );
    let energies = casscf.energies();
    let nr = energies.len();
    let n3 = 3 * plan.bus().shared().dims.n_atom;
    let largest = cp.residuals().iter().fold(0.0_f64, |l, r| l.max(*r));
    println!(
        "beta {beta}: the CP columns' unreduced residuals, G W′ Gᵀ λ_o in, largest {largest:.2e} \
         (bar {RESPONSE_TOLERANCE:.0e}), products {}, ρ = {:.3e}",
        cp.products().iter().sum::<usize>(),
        cp.rho()
    );
    assert!(
        largest <= RESPONSE_TOLERANCE,
        "beta {beta}: a CP column's unreduced residual {largest:e}"
    );
    // M = GᵀY = −Gᵀ Z_o, W′ at the converged energies, column-major.
    let [z_o, _, _, g] = response.roots();
    let count = g.len() / nr;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let m: Vec<f64> = (0..nr * nr)
        .map(|at| {
            let (row, col) = (at % nr, at / nr);
            -dot(&g[row * count..][..count], &z_o[col * count..][..count])
        })
        .collect();
    let w_prime = DynamicWeights::new(beta).unwrap().jacobian(energies);
    let g_lambda = cp.g_lambda();
    assert_eq!(
        g_lambda.len(),
        nr * (n3 + 3),
        "g_s·λ^x a root and column, the field's three past the coordinates"
    );
    let (mut miss, mut control) = (0.0_f64, 0.0_f64);
    for x in 0..n3 {
        let b = &g_lambda[x * nr..(x + 1) * nr];
        let wb: Vec<f64> = (0..nr)
            .map(|q| (0..nr).map(|t| w_prime[q + nr * t] * b[t]).sum())
            .collect();
        for s in 0..nr {
            let want = rows(&case["gradient"][s])[x];
            let e = stacks.energy_x()[s + nr * x];
            let b0 = b[s] + (0..nr).map(|q| m[s + nr * q] * wb[q]).sum::<f64>();
            miss = miss.max((e + b[s] - want).abs());
            control = control.max((e + b0 - want).abs());
        }
    }
    println!(
        "beta {beta}: every root's dE_s/dx through λ off {miss:.2e} (bar {LOOP_BAR:.0e}); \
         through λ₀ off {control:.2e}"
    );
    assert!(miss <= LOOP_BAR, "beta {beta}: the gradients through λ");
    if beta >= 10.0 {
        assert!(
            control > 10.0 * LOOP_BAR,
            "beta {beta}: the control at λ₀ meets the reference within ten bars"
        );
    }
}

/// β = 3: each root's gradient through z and Hessian against the
/// reference's. Slow.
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

/// Sets [`DYNAMIC_CORRECTIONS_OFF`] while it lives, and clears it when
/// dropped, a panic's unwinding among them.
struct CorrectionsOff;

impl CorrectionsOff {
    fn set() -> CorrectionsOff {
        DYNAMIC_CORRECTIONS_OFF.store(true, Ordering::Relaxed);
        CorrectionsOff
    }
}

impl Drop for CorrectionsOff {
    fn drop(&mut self) {
        DYNAMIC_CORRECTIONS_OFF.store(false, Ordering::Relaxed);
    }
}

/// At `beta`, root `root`'s run with the corrections off (the module
/// doc's control): its H_I·d's largest miss of the reference over the
/// file's directions, in units of each direction's bar, and its dipole
/// derivative's of the field's reference, in units of each element's.
fn control_misses(beta: f64, root: usize) -> (f64, f64) {
    let (_, case) = case_of("dw_casscf_hessian.json", beta);
    let output = common::fresh_output(&format!("casscf_dw_hessian_control_{beta}_{root}"));
    let _card = common::hold_the_card();
    let _off = CorrectionsOff::set();
    let run = fb_steps::run(
        config_of(beta, root, &output, (false, false)),
        Backing::Real,
    )
    .expect("the control's run");
    let hessian = run.plan.output(Hessian::<Casscf>(PhantomData));
    let h = hessian.total();
    let n3 = 3 * run.plan.bus().shared().dims.n_atom;
    let mut worst = 0.0_f64;
    for direction in case["directions"].as_array().unwrap() {
        let d = rows(&direction["direction"]);
        let want_root = &direction["roots"][root];
        let want = rows(&want_root["hessian_direction"]);
        let bar = 2.0 * want_root["error_estimate"].as_f64().unwrap() + DIRECTIONAL_BAR;
        let off = (0..n3)
            .map(|x| ((0..n3).map(|y| h[x * n3 + y] * d[y]).sum::<f64>() - want[x]).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "beta {beta} root {root}: with the corrections off H·d off {off:.3e}, {:.1} bars",
            off / bar
        );
        worst = worst.max(off / bar);
    }
    let dipole = dipole_misses(beta, root, hessian.dipole_derivative());
    println!("beta {beta} root {root}: with the corrections off dμ/dx off {dipole:.1} bars");
    (worst, dipole)
}

/// The dipole derivative's references at each β, `casscf_dipole_derivative.json`'s.
fn dipole_case(beta: f64) -> serde_json::Value {
    let file: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(data().join("casscf_dipole_derivative.json")).unwrap(),
    )
    .unwrap();
    let name = format!("h2co_skew_ccpvdz_dw2_beta{beta}");
    (file["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name.as_str())
        .unwrap_or_else(|| panic!("{name} in casscf_dipole_derivative.json"))
        .clone()
}

/// Root `root`'s dipole derivative `got`, `3 n_atom × 3`, against the
/// dynamically weighted finite-field reference at `beta`: its largest
/// miss in units of each element's bar, twice its recorded error estimate
/// plus [`DIPOLE_BAR`]; and, asserted, its sum over the atoms per axis,
/// the molecule neutral, under [`DIPOLE_SUM_BAR`].
fn dipole_misses(beta: f64, root: usize, got: &[f64]) -> f64 {
    let case = dipole_case(beta);
    let want = &case["roots"][root];
    assert_eq!(want["root"], root, "the case's roots in order");
    let flat = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect()
    };
    let (reference, estimate) = (
        flat(&want["dipole_derivative"]),
        flat(&want["error_estimate"]),
    );
    assert_eq!(got.len(), reference.len(), "3 n_atom rows of three");
    let (mut worst, mut off) = (0.0_f64, 0.0_f64);
    for ((g, w), e) in got.iter().zip(&reference).zip(&estimate) {
        worst = worst.max((g - w).abs() / (2.0 * e + DIPOLE_BAR));
        off = off.max((g - w).abs());
    }
    let atoms = got.len() / 9;
    let sum = (0..9)
        .map(|kc| (0..atoms).map(|a| got[9 * a + kc]).sum::<f64>().abs())
        .fold(0.0_f64, f64::max);
    println!(
        "beta {beta} root {root}: dμ/dx off by {off:.3e} at most, {worst:.2} bars, max |dμ| \
         {:.4e}; sum over atoms {sum:.2e} e",
        common::max_abs(&reference)
    );
    assert!(
        sum < DIPOLE_SUM_BAR,
        "beta {beta} root {root}: the sum over atoms {sum:e}"
    );
    worst
}

/// β = 10: each root's gradient through z and Hessian against the
/// reference's, and the control with the corrections off. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_at_beta_10_has_each_roots_dynamic_gradient() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    root_matches_the_reference(10.0, 0);
    root_matches_the_reference(10.0, 1);
    let (zero, one) = (control_misses(10.0, 0), control_misses(10.0, 1));
    let (worst, dipole) = (zero.0.max(one.0), zero.1.max(one.1));
    assert!(
        worst > 10.0,
        "beta 10: the control with the corrections off meets the reference within \
         {worst:.1} bars"
    );
    assert!(
        dipole > 10.0,
        "beta 10: the control's dipole derivative meets the reference within {dipole:.1} bars"
    );
}

/// Sets [`DERIVATIVE_STACKS_CAP`] while it lives, and clears it when
/// dropped, a panic's unwinding among them.
struct StacksCap;

impl StacksCap {
    fn set(bytes: u64) -> StacksCap {
        DERIVATIVE_STACKS_CAP.store(bytes, Ordering::Relaxed);
        StacksCap
    }
}

impl Drop for StacksCap {
    fn drop(&mut self) {
        DERIVATIVE_STACKS_CAP.store(0, Ordering::Relaxed);
    }
}

/// β = 10's root 1 all-resident, then under a cap on the derivative stacks
/// that holds one root's and the roots' scalars and not two roots': the
/// step walks a root at a time and says so, and the Hessian equals the
/// resident run's (the module doc's). Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_at_beta_10_walks_a_root_at_a_time_under_the_cap() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let (beta, root) = (10.0, 1);
    let _card = common::hold_the_card();
    let run_at = |name: &str| {
        let output = common::fresh_output(name);
        fb_steps::run(
            config_of(beta, root, &output, (false, false)),
            Backing::Real,
        )
        .expect("the run")
    };
    let run = run_at("casscf_dw_hessian_resident");
    let out = run.plan.output(DfHessian::<Casscf>(PhantomData));
    assert!(!out.walked(), "every root's stacks are resident uncapped");
    let nr = out.one_hot().len();
    let stack: usize = out.roots().iter().map(|s| s.len()).sum::<usize>() / nr;
    // One root's stacks with E_s^(x) and z·G_s^x, every root's and column's.
    let one = (stack + out.energy_x().len() + out.z_g_x().len()) * size_of::<f64>();
    let (resident, z_g_x) = (
        run.plan
            .output(Hessian::<Casscf>(PhantomData))
            .total()
            .to_vec(),
        out.z_g_x().to_vec(),
    );
    drop(out);
    drop(run);
    let _cap = StacksCap::set(one as u64);
    let run = run_at("casscf_dw_hessian_walked");
    let out = run.plan.output(DfHessian::<Casscf>(PhantomData));
    assert!(out.walked(), "one root's stacks under the cap: walked");
    assert!(
        out.roots().iter().all(|s| s.is_empty()),
        "no root's stacks kept"
    );
    let report = run.report();
    let said = report.iter().find(|l| l.starts_with("df_hessian:"));
    println!("{said:?}");
    assert!(
        said.is_some_and(|l| l.contains("walked a root at a time")),
        "the record says it walked: {report:?}"
    );
    let largest = common::max_abs(&resident);
    let off =
        |a: &[f64], b: &[f64]| (a.iter().zip(b)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()));
    let walked = run
        .plan
        .output(Hessian::<Casscf>(PhantomData))
        .total()
        .to_vec();
    let (miss, z_miss) = (off(&walked, &resident), off(out.z_g_x(), &z_g_x));
    println!(
        "beta {beta} root {root}: one root's stacks {one} bytes; walked against resident off \
         {miss:.2e} of max {largest:.4e} (bar {WALKED_BAR:.0e} of it); z·G_s^x off {z_miss:.2e}"
    );
    assert!(
        miss <= WALKED_BAR * largest,
        "the walked Hessian off the resident by {miss:e}"
    );
}

/// `dw_qd_nevpt2/dw_casscf_root_gradients.json`, the QD case's reference
/// (the module doc's "Beside a QD `[nevpt2]`").
const QD_REFERENCE: &str = "dw_qd_nevpt2/dw_casscf_root_gradients.json";

/// Beside a QD `[nevpt2]` at β = 3: each root's d · dE_s/dx through the CP
/// columns against the reference's difference of the converged roots'
/// energies, the columns' residuals and each root's D_x a_r (the module
/// doc's). Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is converged from its SCF as the
// reference's was, and this slow case is its one reader.
fn beside_a_qd_nevpt2_at_beta_3_each_roots_derivative_is_the_energies_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let file: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(data().join(QD_REFERENCE)).unwrap()).unwrap();
    let beta = 3.0;
    let case = (file["cases"].as_array().unwrap().iter())
        .find(|c| c["beta"].as_f64() == Some(beta))
        .expect("the case at beta");
    let mut config: Config = common::reference_config(&file, "casscf_dw_hessian_qd_");
    config
        .set_table(
            "eri",
            "aux_basis = \"cc-pvdz-jkfit\"\nschwarz_threshold = 0.0\n",
        )
        .unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = {}\ndynamic_weights_beta = {beta:?}\n\
         conv_tol = 1e-12\nconv_tol_grad = 1e-10\nmax_cycle = 200\n",
        file["ncas"], file["nelecas"], file["nroots"]
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table("nevpt2", "quasi_degenerate = true\ncontraction = \"sc\"\n")
        .unwrap();
    config.set_table("gradient", "root = 0\n").unwrap();
    let _card = common::hold_the_card();
    let executor = Executor::new(config.resources.host_task_threads + 1);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(Nevpt2ResponseStep)
        .add(HessianShellStep)
        .add(DfHessian::<Casscf>(PhantomData))
        .add(CasscfHessianResponseStep);
    let plan = dag
        .build(MainBus::setup(config, Backing::Real).expect("setup"))
        .expect("the plan");
    plan.budget(&executor).expect("the budget");
    plan.execute(&executor).expect("the run");

    let casscf = plan.output(CasscfStep);
    let energies = casscf.energies();
    let nr = energies.len();
    for (r, e) in energies.iter().enumerate() {
        let miss = (e - case["casscf_energies"][r].as_f64().unwrap()).abs();
        assert!(miss <= ENERGY_BAR, "root {r}'s |dE| = {miss:e}");
    }
    let response = plan.output(Nevpt2ResponseStep);
    let [z_o, _, _, g] = response.roots();
    assert!(!g.is_empty(), "nevpt2_response keeps the roots' solves");
    let (cp, stacks) = (
        plan.output(CasscfHessianResponseStep),
        plan.output(DfHessian::<Casscf>(PhantomData)),
    );
    let n3 = 3 * plan.bus().shared().dims.n_atom;
    let nx = n3 + 3;
    let largest = cp.residuals().iter().fold(0.0_f64, |l, r| l.max(*r));
    println!(
        "qd beta {beta}: weights {:?}, v = {:?}; the CP columns' unreduced residuals \
         largest {largest:.2e} (bar {RESPONSE_TOLERANCE:.0e}), products {}",
        casscf.weights(),
        stacks.one_hot(),
        cp.products().iter().sum::<usize>()
    );
    assert!(
        largest <= RESPONSE_TOLERANCE,
        "a CP column's unreduced residual {largest:e}"
    );
    let (g_lambda, d_a) = (cp.g_lambda(), cp.d_a());
    assert_eq!(
        (g_lambda.len(), d_a.len()),
        (nr * nx, nr * nx),
        "g_s·λ^x and D_x a_r a root and column"
    );
    assert!(d_a.iter().all(|x| x.is_finite()), "D_x a_r is finite");
    // The control at λ₀ (`each_root_through_lambda`'s): M = −Gᵀ Z_o.
    let count = g.len() / nr;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let m: Vec<f64> = (0..nr * nr)
        .map(|at| {
            let (row, col) = (at % nr, at / nr);
            -dot(&g[row * count..][..count], &z_o[col * count..][..count])
        })
        .collect();
    let w_prime = DynamicWeights::new(beta).unwrap().jacobian(energies);
    let direction = rows(&file["direction"]);
    let (mut worst, mut control_bars) = (0.0_f64, 0.0_f64);
    for s in 0..nr {
        let (mut got, mut control) = (0.0, 0.0);
        for x in 0..n3 {
            let b = &g_lambda[x * nr..(x + 1) * nr];
            let wb: Vec<f64> = (0..nr)
                .map(|q| (0..nr).map(|t| w_prime[q + nr * t] * b[t]).sum())
                .collect();
            let b0 = b[s] + (0..nr).map(|q| m[s + nr * q] * wb[q]).sum::<f64>();
            let e = stacks.energy_x()[s + nr * x];
            got += direction[x] * (e + b[s]);
            control += direction[x] * (e + b0);
        }
        let want = &case["gradient"][s];
        let bar = 2.0 * want["error_estimate"].as_f64().unwrap() + LOOP_BAR;
        let reference = want["directional"].as_f64().unwrap();
        let (miss, off) = ((got - reference).abs(), (control - reference).abs());
        (worst, control_bars) = (worst.max(miss / bar), control_bars.max(off / bar));
        println!(
            "qd beta {beta} root {s}: d·dE_s/dx {got:.10e} against {reference:.10e}, off \
             {miss:.2e} (bar {bar:.2e}); through λ₀ off {off:.2e}"
        );
        assert!(miss <= bar, "root {s}: d·dE_s/dx off by {miss:e}");
    }
    let moved = d_a.iter().fold(0.0_f64, |l, x| l.max(x.abs()));
    println!(
        "qd beta {beta}: worst {worst:.3} bars, through λ₀ {control_bars:.1} bars; max \
         |D_x a_r| {moved:.3e}"
    );
    assert!(
        control_bars > 10.0,
        "the control at λ₀ meets the reference within ten bars"
    );
}
