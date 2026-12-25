//! `DfCubic<Casscf>` on a card (tier 4, `docs/casscf_cubic.md`, "Steps",
//! "The bars"): the CASSCF cubic's harness (`fb-mcscf`'s
//! `casscf_cubic.json`, `tools/emit/casscf_cubic_prototype.py`) case
//! `h2o_631g`, the stretched water of `casscf_hessian.json`, 6-31G /
//! cc-pVDZ-JKFIT CAS(4,4) state-specific, root 0, through a plan built
//! by hand from the run's own RHF, the CASSCF started from the fixture's
//! orbitals and CI (`[casscf] start = "input"`).
//!
//! - **Check (a)**: the group k = 3 against the harness's `e3`, within
//!   twice its recorded error bar, plus the fit's rounding `ε κ(M)
//!   max|e|`, κ(M) = 2e6 the JKFIT metric's conditioning, plus the
//!   convergence term `S = 3 (τ + ‖g‖) ‖A⁻¹‖ (2 + ‖z‖) max|H|` of "The
//!   residuals", ‖z‖ = 0 state-specific, ‖g‖ the run's converged orbital
//!   gradient, ‖A⁻¹‖ the harness's and max|H| the fixture's Hessian's.
//! - **The round trip** (`docs/step_files.md`, "The round-trip tests"):
//!   the first run writes `casscf_df_cubic_e3.npy`, a second plan loads
//!   the step and the CASSCF from it, and the loaded group is the
//!   writer's bitwise.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs, plans and host checks, outside any step's body; the harness waits"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use fb_core::error_handling::Result;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};

use fb_core::primitives::max_abs;
use fb_steps::{
    Casscf, CasscfStep, Config, CoreHamiltonianStep, DfCubic, DfHessian, EriStep, GuessStep,
    HessianShellStep, MainBus, MetricStep, OrthogonalizerStep, OverlapStep, ScfStep,
};

/// The harness's case.
const CASE: &str = "h2o_631g";
/// The JKFIT set's metric conditioning, which a fitted term's rounding carries.
const KAPPA: f64 = 2e6;
/// `[casscf] response_tolerance`'s default, τ of "The residuals".
const TAU: f64 = 1e-10;
/// `[casscf] conv_tol_grad`, the device cases' (`docs/casscf_cubic.md`,
/// "The residuals").
const CONV_TOL_GRAD: f64 = 1e-9;
/// The step's file.
const FILE: &str = "casscf_df_cubic_e3.npy";

/// `fb-mcscf`'s test data file `file`'s path.
fn mcscf_data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(file)
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(mcscf_data(file)).unwrap()).unwrap()
}

/// The case `CASE` of the fixture `file`.
fn case_of(file: &str) -> serde_json::Value {
    let json = json(file);
    (json["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == CASE)
        .expect("the case")
        .clone()
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&mcscf_data(file)).unwrap().data
}

/// How a run meets the first run's directory.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The first: the CASSCF from the fixture's start, the step written.
    Write,
    /// The CASSCF and the step loaded from the first run's files.
    Load,
}

/// The case's config, meeting the first run's directory `output` by
/// `mode`; the CASSCF's start the fixture's orbitals, in the tree's AO
/// order, and CI.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the harness's point took.
fn config(point: &serde_json::Value, (output, mode): (&Path, Mode)) -> Config {
    let reference = serde_json::json!({
        "name": CASE,
        "atoms": point["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_df_cubic_");
    let npy = |key: &str| {
        let file = point["arrays"][key].as_str().unwrap();
        fb_io::npy::read_npy(&mcscf_data(file)).unwrap()
    };
    let (c, ci) = (npy("c"), npy("ci"));
    let n = c.shape[0];
    // The tree keeps the BSE document's shells, PySCF sorts each atom's by
    // l: 6-31G O is 1s 2s 2p 3s 3p here, 1s 2s 3s 2p 3p there.
    let tree = [0, 1, 3, 4, 5, 2, 6, 7, 8, 9, 10, 11, 12];
    assert_eq!(n, tree.len(), "6-31G water's AOs");
    let mut start = vec![0.0; n * n];
    for (to, &from) in tree.iter().enumerate() {
        for k in 0..n {
            start[to + n * k] = c.data[from + n * k];
        }
    }
    let start_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("casscf_df_cubic_start");
    std::fs::create_dir_all(&start_dir).unwrap();
    fb_io::npy::write_npy(&start_dir.join("casscf_orbitals.npy"), &[n, n], &start).unwrap();
    fb_io::npy::write_npy(&start_dir.join("casscf_ci.npy"), &ci.shape, &ci.data).unwrap();
    let (input, output, start, files) = match mode {
        Mode::Write => (
            start_dir,
            Some(output.to_path_buf()),
            "start = \"input\"",
            "write = true\n",
        ),
        Mode::Load => (output.to_path_buf(), None, "load = true", "load = true\n"),
    };
    config.input = Some(input);
    config.output = output;
    config.set_table("df_cubic", files).unwrap();
    let casscf = format!(
        "ncas = 4\nnelecas = 4\n{start}\nconv_tol = 1e-12\nconv_tol_grad = {CONV_TOL_GRAD:e}\n"
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    config
}

/// The chain to `DfCubic<Casscf>`, by hand, budgeted on `backing`.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the harness's point took.
fn budgeted(config: Config, backing: Backing) -> Result<(Plan<MainBus>, Executor)> {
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
        .add(DfHessian::<Casscf>(PhantomData))
        .add(DfCubic::<Casscf>(PhantomData));
    let bus: Arc<MainBus> = MainBus::setup(config, backing)?;
    // The run's record, which makes the output directory, is `run`'s.
    if let (Some(dir), Backing::Real) = (&bus.shared().config.output, backing) {
        std::fs::create_dir_all(dir).unwrap();
    }
    let plan = dag.build(bus)?;
    plan.budget(&executor)?;
    Ok((plan, executor))
}

/// The plan run on the card.
fn ran(config: Config) -> Plan<MainBus> {
    let (plan, executor) = budgeted(config, Backing::Real).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    plan
}

/// Check (a): the group against the harness's `e3`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_stretched_waters_k3_matches_the_harness() {
    let _card = common::hold_the_card();
    let (point, harness) = (case_of("casscf_hessian.json"), case_of("casscf_cubic.json"));
    assert_eq!(harness["root"], 0);
    assert_eq!(harness["weights"], serde_json::json!([1.0]));
    let dir = common::fresh_output("casscf_df_cubic_check");
    let start = Instant::now();
    let plan = ran(config(&point, (&dir, Mode::Write)));
    let seconds = start.elapsed().as_secs_f64();
    let n3 = 3 * plan.bus().shared().dims.n_atom;
    let ours = plan.output(DfCubic::<Casscf>(PhantomData)).k3().to_vec();
    let gradient = plan.output(CasscfStep).gradient_norm();

    let entry = &harness["arrays"]["e3"];
    let want = read(entry["file"].as_str().unwrap());
    let error_bar = entry["error_bar"].as_f64().unwrap();
    let a_inv = harness["a_inv_norm"].as_f64().unwrap();
    let hessian = read(point["roots"][0]["arrays"]["hessian"].as_str().unwrap());
    let max_h = max_abs(&hessian);
    let largest = max_abs(&want);
    let s = 3.0 * (TAU + gradient) * a_inv * 2.0 * max_h;
    let bar = 2.0 * error_bar + f64::EPSILON * KAPPA * largest + s;
    let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;
    let mut gap = 0.0_f64;
    for x in 0..n3 {
        for y in 0..n3 {
            for z in 0..n3 {
                gap = gap.max((ours[at(x, y, z)] - want[x + n3 * (y + n3 * z)]).abs());
            }
        }
    }
    println!(
        "{CASE} e3: {gap:.2e} of max {largest:.3e} (bar {bar:.2e}: error bar {error_bar:.1e}, \
         S {s:.1e} at ‖g‖ {gradient:.1e}); the chain {seconds:.1} s"
    );
    assert!(
        largest > 0.0 && gap <= bar,
        "check (a): e3 off by {gap:e} (bar {bar:e})"
    );
}

/// The round trip: the first run writes the step's file, a second loads
/// the step beside the CASSCF from the first run's files.
///
/// Slow (`docs/testing.md`, "Slow cases"): a second chain run, to load;
/// `the_stretched_waters_k3_matches_the_harness` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_k3_group_round_trips_through_its_file() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let point = case_of("casscf_hessian.json");
    let first = common::fresh_output("casscf_df_cubic_round_trip");
    let plan = ran(config(&point, (&first, Mode::Write)));
    let written = plan.output(DfCubic::<Casscf>(PhantomData)).k3().to_vec();
    drop(plan);
    assert!(first.join(FILE).is_file(), "{FILE} written");
    let plan = ran(config(&point, (&first, Mode::Load)));
    let loaded = plan.output(DfCubic::<Casscf>(PhantomData)).k3().to_vec();
    assert!(
        written
            .iter()
            .zip(&loaded)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the loaded group is the writer's"
    );
}
