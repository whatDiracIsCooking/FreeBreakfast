//! A QD state's eigenvector response on a card (tier 4,
//! `docs/nevpt2_hessian.md`, "The QD Hessian", "Steps"): `[hessian] root`
//! beside `[nevpt2] quasi_degenerate`, planned with the state's sum
//! `nevpt2_hessian` and `nevpt2_hessian_response`, which read it, on
//! **`h2co_skew_ccpvdz_sa3`** (`fb-mcscf`'s carried case), SC, its every
//! coupling h_PQ against `qd_nevpt2_nac/coupling/`'s Richardson values of
//! `sc_h` over all 12 Cartesian components (the carried goldens, the
//! data README's "`qd_nevpt2_nac/`"), and the step's files read back.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars", the coupling's pieces; `docs/nevpt2_hessian.md`, "The bars":
//! term (ii)'s couplings are first derivatives at the gap-scaled
//! tolerance):
//! - **Every component within max(1e-6, twice the reference's error
//!   bar)** hartree/bohr: the oracle is a difference of energies each
//!   converged to about 1e-10, its Richardson error the reference's own
//!   bar (here at most 7.6e-8).
//! - **Up to the sign s_P s_Q** (the README's "The phase rule"): h_PQ
//!   changes sign with R's columns, which nothing fixes against the
//!   reference's; the sign is read once a pair off the values themselves
//!   and every component of that pair held at it.
//! - **Each pair's Z-vector residual under `[casscf] response_tolerance`**,
//!   the gap-scaled tolerance being at most it.
//! - **The CASSCF's roots at 1e-7 hartree** of the reference's, first.
//! - **The files round-trip**: a run that loads the step's files from the
//!   first run's directory holds the same doubles.
//!
//! **Under [`PairRequest::every_pair`]**, a plan built to the step alone ([`to_step`]):
//! every pair's h_PQ against the same references at the same bars, and
//! each state's h_QQ against `qd_nevpt2_gradient/`'s Richardson values of
//! that state's SC gradient (the data README's "`qd_nevpt2_gradient/`")
//! within max(1e-6, twice its error bar), the QD gradient's own bar
//! (`qd_nevpt2_gradient_device.rs`): the same functional at W^Q, its
//! Z-vector at `[casscf] response_tolerance`, its residual under it; and
//! its files read back, the states' gradients among them.
//!
//! Term (ii) itself is held to displaced-geometry H_eff by
//! `qd_nevpt2_term_p_device.rs`; its
//! closed forms are `fb_mcscf::nevpt2::hessian::eigenvector_response`'s.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor, Plan};
use fb_steps::{
    CasscfStep, Config, CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep,
    Nevpt2EigenvectorResponseStep, Nevpt2ResponseStep, OrthogonalizerStep, OverlapStep,
    PairRequest, ScfStep, run,
};

/// A compared value's least bar, hartree/bohr.
const BAR: f64 = 1e-6;
/// The CASSCF roots against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// The case.
const CASE: &str = "h2co_skew_ccpvdz_sa3";

/// The case's fragment, QD state 0's Hessian at SC with the step's files
/// written into `output` beside the SCF's and the CASSCF's: those two
/// loaded from the case's run directory (`common::loaded`), or with
/// `input` all three loaded from that run.
fn loaded(input: Option<&Path>, output: &Path) -> Config {
    let tables = format!(
        "{}contraction = \"sc\"\n[hessian]\nroot = 0\n\
         [nevpt2_eigenvector_response]\nwrite = true\n",
        common::from_casscf(
            &std::fs::read_to_string(common::data(&format!("nevpt2_gradient/{CASE}.toml")))
                .unwrap()
        )
    );
    let mut config = common::loaded(CASE, &tables);
    if let Some(input) = input {
        config.options_mut::<Nevpt2EigenvectorResponseStep>().load = true;
        config.input = Some(input.to_path_buf());
    }
    config.options_mut::<ScfStep>().write = Some(true);
    config.options_mut::<CasscfStep>().write = Some(true);
    config.output = Some(output.to_path_buf());
    config
}

/// What one run leaves: the roots, every pair's h_PQ, every state's h_QQ
/// (under [`PairRequest::every_pair`]), term (ii), dR_P, H_eff's spectrum and the
/// residuals.
#[derive(Debug, PartialEq)]
struct Got {
    roots: Vec<f64>,
    couplings: Vec<f64>,
    gradients: Vec<f64>,
    term: Vec<f64>,
    dr: Vec<f64>,
    spectrum: (Vec<f64>, Vec<f64>),
    residuals: Vec<f64>,
}

/// `config` run, `label` naming it.
fn eigenvector_response(label: &str, config: Config) -> Got {
    let started = std::time::Instant::now();
    let ran = run(config, Backing::Real).expect("the eigenvector response's run");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    for line in ran.report() {
        println!("{label}: {line}");
    }
    got(&ran.plan)
}

/// What `plan`'s run left.
fn got(plan: &Plan<MainBus>) -> Got {
    let out = plan.output(Nevpt2EigenvectorResponseStep);
    let (eigenvalues, eigenvectors) = out.spectrum();
    Got {
        roots: plan.output(CasscfStep).energies().to_vec(),
        couplings: out.couplings().to_vec(),
        gradients: out.gradients().to_vec(),
        term: out.term().to_vec(),
        dr: out.dr().to_vec(),
        spectrum: (eigenvalues.to_vec(), eigenvectors.to_vec()),
        residuals: out.residuals().to_vec(),
    }
}

/// [`loaded`]'s plan at `input` and `output` built to the step alone,
/// its readers' [`PairRequest::every_pair`] requested, run; `label` naming it.
fn to_step(label: &str, input: Option<&Path>, output: &Path) -> Got {
    let config = loaded(input, output);
    let executor =
        Executor::new(config.resources.host_task_threads + config.resources.devices.len());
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
        .add(Nevpt2EigenvectorResponseStep)
        .request(
            Nevpt2EigenvectorResponseStep,
            PairRequest {
                every_pair: true,
                coupling_pairs: false,
            },
        );
    let bus = MainBus::setup(config, Backing::Real).expect("the plan's setup");
    // `run` makes the fresh output directory after setup; a plan built by
    // hand does not.
    std::fs::create_dir_all(output).unwrap();
    let plan = dag.build(bus).expect("the plan");
    plan.budget(&executor).expect("the plan's budget");
    let started = std::time::Instant::now();
    plan.execute(&executor).expect("the plan's run");
    println!("{label}: ran in {:.1} s", started.elapsed().as_secs_f64());
    got(&plan)
}

/// `fb-mcscf`'s carried data file `file`.
fn carried(file: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(file);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The CASSCF's roots, every pair's residual and h_PQ of `got` against
/// the coupling's `reference` at the module's bars.
fn couplings_are_the_differences(got: &Got, reference: &serde_json::Value, tolerance: f64) {
    let want = doubles(&reference["reference"]["casscf_energies"]);
    println!(
        "{CASE}: the CASSCF's roots {:?} against {want:?}",
        got.roots
    );
    for (g, w) in got.roots.iter().zip(&want) {
        assert!((g - w).abs() <= ENERGY_BAR, "a CASSCF root at {g}, not {w}");
    }
    let pairs = reference["pairs"].as_array().unwrap();
    for (at, r) in got.residuals.iter().take(pairs.len()).enumerate() {
        assert!(*r <= tolerance, "pair {at}'s residual {r:e}");
    }
    let k = got.couplings.len() / pairs.len();
    let mut worst = (0.0_f64, String::new());
    for (at, pair) in pairs.iter().enumerate() {
        let h = &got.couplings[at * k..(at + 1) * k];
        let w = &reference["full"]["sc_h"][at];
        let (want, bars) = (doubles(&w["richardson"]), doubles(&w["error_bar"]));
        let sign = h
            .iter()
            .zip(&want)
            .map(|(g, w)| g * w)
            .sum::<f64>()
            .signum();
        println!("{CASE} h_{pair}: s_P s_Q = {sign}");
        for (c, ((g, w), e)) in h.iter().zip(&want).zip(&bars).enumerate() {
            let (bar, miss) = (BAR.max(2.0 * e), (sign * g - w).abs());
            println!(
                "{CASE} h_{pair} component {c}: {:.10} against {w:.10}, |d| {miss:.1e} (bar {bar:.1e})",
                sign * g
            );
            assert!(
                miss <= bar,
                "h_{pair} component {c}: |d| = {miss:e} past {bar:e}"
            );
            if miss > worst.0 {
                worst = (miss, format!("h_{pair} component {c}"));
            }
        }
    }
    println!(
        "{CASE}: the couplings' worst miss {:.1e} at {}",
        worst.0, worst.1
    );
}

/// The doubles of a JSON array, flattened.
fn doubles(value: &serde_json::Value) -> Vec<f64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().unwrap()]),
    }
}

/// Every pair's h_PQ of QD state 0's eigenvector response on
/// `h2co_skew_ccpvdz_sa3` at SC against the carried differences, and the
/// step's files read back. A slow case: each run plans the state's
/// `nevpt2_hessian_response` too, whose CP solve and QD product
/// take each run from about 3 s to about 80 s on the gfx1200 in debug.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_skew_sa3_couplings_are_the_differences_and_the_files_round_trip() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = carried(&format!("qd_nevpt2_nac/coupling/{CASE}.json"));
    let base = common::fresh_output(&format!("qd_nevpt2_eigenvector_{CASE}"));
    let first = loaded(None, &base.join("run"));
    let tolerance = first.options::<CasscfStep>().response_tolerance;
    let got = eigenvector_response(CASE, first);
    let pairs = reference["pairs"].as_array().unwrap().len();
    assert_eq!(got.residuals.len(), pairs, "a residual a pair");
    assert!(got.gradients.is_empty(), "no state's gradient unrequested");
    couplings_are_the_differences(&got, &reference, tolerance);

    let loaded = eigenvector_response(
        &format!("{CASE} loaded"),
        loaded(Some(&base.join("run")), &base.join("loaded")),
    );
    assert_eq!(loaded, got, "the step's files read back");
}

/// Under [`PairRequest::every_pair`] on `h2co_skew_ccpvdz_sa3` at SC: every pair's h_PQ
/// against the carried differences, each state's h_QQ against its QD
/// gradient's, and the step's files read back. Two runs of the plan to
/// the step alone, no Hessian behind it: about 4 s on a GH200 in debug,
/// so on the push gate.
///
/// Slow (`docs/testing.md`, "Slow cases"): every pair of three states'
/// couplings and gradients;
/// `the_qd_hessian_of_h4_matches_the_reference_at_state_zero` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2co_skew_sa3_every_pair_and_each_states_gradient_are_the_differences() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let reference = carried(&format!("qd_nevpt2_nac/coupling/{CASE}.json"));
    let gradient = carried(&format!("qd_nevpt2_gradient/{CASE}.json"));
    let base = common::fresh_output(&format!("qd_nevpt2_eigenvector_every_pair_{CASE}"));
    let tolerance = loaded(None, &base.join("run"))
        .options::<CasscfStep>()
        .response_tolerance;
    let got = to_step(CASE, None, &base.join("run"));
    couplings_are_the_differences(&got, &reference, tolerance);

    let states = got.spectrum.0.len();
    let pairs = states * (states - 1) / 2;
    assert_eq!(
        got.residuals.len(),
        pairs + states,
        "a pair's then a state's"
    );
    let k = got.gradients.len() / states;
    assert_eq!(k * states, got.gradients.len());
    let mut worst = (0.0_f64, String::new());
    for q in 0..states {
        let residual = got.residuals[pairs + q];
        println!("{CASE} h_{q}{q}: residual {residual:.1e}");
        assert!(residual <= tolerance, "state {q}'s residual {residual:e}");
        let w = &gradient["full"]["sc"][q];
        let (want, bars) = (doubles(&w["richardson"]), doubles(&w["error_bar"]));
        assert_eq!(want.len(), k);
        let h = &got.gradients[q * k..(q + 1) * k];
        for (c, ((g, w), e)) in h.iter().zip(&want).zip(&bars).enumerate() {
            let (bar, miss) = (BAR.max(2.0 * e), (g - w).abs());
            println!(
                "{CASE} h_{q}{q} component {c}: {g:.10} against {w:.10}, |d| {miss:.1e} (bar {bar:.1e})"
            );
            assert!(
                miss <= bar,
                "h_{q}{q} component {c}: |d| = {miss:e} past {bar:e}"
            );
            if miss > worst.0 {
                worst = (miss, format!("h_{q}{q} component {c}"));
            }
        }
    }
    println!(
        "{CASE}: the states' worst miss {:.1e} at {}",
        worst.0, worst.1
    );

    let loaded = to_step(
        &format!("{CASE} loaded"),
        Some(&base.join("run")),
        &base.join("loaded"),
    );
    assert_eq!(loaded, got, "the step's files read back");
}
