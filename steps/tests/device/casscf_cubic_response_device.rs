//! `casscf_cubic_response` on a card (tier 4, `docs/casscf_cubic.md`,
//! "Steps", "The bars"): the CASSCF cubic's harness (`fb-mcscf`'s
//! `casscf_cubic.json`) case `h2o_631g`, `casscf_hessian.json`'s stretched
//! water, 6-31G / cc-pVDZ-JKFIT CAS(4,4) state-specific, through a plan
//! built by hand from the run's own RHF, the CASSCF started from the
//! fixture's orbitals and CI (`[casscf] start = "input"`) and converged to
//! `conv_tol_grad` 1e-9.
//!
//! - **Check (a)**: the step's groups k = 2, 1 and 0 against the
//!   harness's `e2`, `e1` and `e0`, each within twice the array's recorded
//!   error bar, plus the fit's rounding `ε κ(M) max|e|`, κ(M) = 2e6 the
//!   JKFIT set's metric conditioning, plus the convergence term of "The
//!   residuals": the harness's own `residual_term` (its λ's solve) and
//!   this run's `S = 3 (τ + ‖g‖) ‖A⁻¹‖ · 2 · max|H|`, τ the CP columns'
//!   largest unreduced residual, ‖g‖ the CASSCF's, ‖A⁻¹‖ the harness's
//!   `a_inv_norm` and max|H| the fixture's Hessian's largest element.
//! - **Its dry budget**: on a dry plan the three groups are `(3 n_atom)³`
//!   each, and the step declares the manager's lock and every GPU's.
//! - **Its round trip** (`docs/step_files.md`, "The round-trip tests"), by
//!   hand in that plan: the first run writes the step's three files, a
//!   second plan loads the step, the CASSCF and the Hessian's steps from
//!   them, and the loaded groups are the writer's bitwise.

#![allow(
    clippy::disallowed_macros,
    clippy::disallowed_methods,
    reason = "a test's own configs, plans and host sums, outside any step's body; the harness waits"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Backing, bytes};
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};

use fb_steps::{
    Casscf, CasscfCubicResponseStep, CasscfHessianResponseStep, CasscfStep, Config,
    CoreHamiltonianStep, DfHessian, EriStep, GuessStep, HessianShellStep, MainBus, MetricStep,
    OrthogonalizerStep, OverlapStep, ScfStep,
};

/// The harness's and the fixture's case.
const CASE: &str = "h2o_631g";
/// The JKFIT set's metric conditioning, which a fitted term's rounding carries.
const KAPPA: f64 = 2e6;
/// `[casscf] conv_tol_grad`.
const CONV_TOL_GRAD: f64 = 1e-9;
/// The step's groups, by the harness's names.
const GROUPS: [&str; 3] = ["e2", "e1", "e0"];
/// The step's files.
const FILES: [&str; 3] = [
    "casscf_cubic_response_e2.npy",
    "casscf_cubic_response_e1.npy",
    "casscf_cubic_response_e0.npy",
];

/// `fb-mcscf`'s test data file `file`'s path.
fn mcscf_data(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data")
        .join(file)
}

fn json(file: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(mcscf_data(file)).unwrap()).unwrap()
}

fn read(file: &str) -> Vec<f64> {
    fb_io::npy::read_npy(&mcscf_data(file)).unwrap().data
}

fn named<'a>(file: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    (file["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case")
}

/// How a run meets the first run's directory.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The first: the CASSCF from the fixture's start, the steps written.
    Write,
    /// The CASSCF, the Hessian's steps and the step loaded from them.
    Load,
}

/// The case's config meeting the first run's directory `output` by
/// `mode`; the CASSCF's start the fixture's orbitals, in the tree's AO
/// order, and CI.
// FULL CHAIN: a warm start: the stretched water's CASSCF starts from the
// fixture's orbitals and CI, the start the harness's point took.
fn config(case: &serde_json::Value, (output, mode): (&Path, Mode)) -> Config {
    let reference = serde_json::json!({
        "name": CASE,
        "atoms": case["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config = common::reference_config(&reference, "casscf_cubic_response_");
    let array = |key: &str| {
        let file = case["arrays"][key].as_str().unwrap();
        fb_io::npy::read_npy(&mcscf_data(file)).unwrap()
    };
    let (c, ci) = (array("c"), array("ci"));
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
    let start_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("casscf_cubic_response_start");
    std::fs::create_dir_all(&start_dir).unwrap();
    fb_io::npy::write_npy(&start_dir.join("casscf_orbitals.npy"), &[n, n], &start).unwrap();
    fb_io::npy::write_npy(&start_dir.join("casscf_ci.npy"), &ci.shape, &ci.data).unwrap();
    let (input, start, files) = match mode {
        Mode::Write => (start_dir, "start = \"input\"", "write = true\n"),
        Mode::Load => (output.to_path_buf(), "load = true", "load = true\n"),
    };
    config.input = Some(input);
    config.output = (mode == Mode::Write).then(|| output.to_path_buf());
    for table in [
        "df_hessian",
        "casscf_hessian_response",
        "casscf_cubic_response",
    ] {
        config.set_table(table, files).unwrap();
    }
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

/// The chain to `casscf_cubic_response`, by hand, budgeted on `backing`.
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
        .add(CasscfHessianResponseStep)
        .add(CasscfCubicResponseStep);
    let bus: Arc<MainBus> = MainBus::setup(config, backing)?;
    if let (Some(dir), Backing::Real) = (&bus.shared().config.output, backing) {
        std::fs::create_dir_all(dir).unwrap();
    }
    let plan = dag.build(bus)?;
    plan.budget(&executor)?;
    Ok((plan, executor))
}

/// The step's groups, in [`GROUPS`]' order.
fn groups(plan: &Plan<MainBus>) -> [Vec<f64>; 3] {
    let out = plan.output(CasscfCubicResponseStep);
    [out.e2().to_vec(), out.e1().to_vec(), out.e0().to_vec()]
}

/// Its dry budget: the three groups' lengths and the locks it declares.
#[test]
// FULL CHAIN: a dry plan of the hand-built chain, which touches no card.
fn its_dry_budget_holds_three_cubes_and_the_managers_lock() {
    let hessian = json("casscf_hessian.json");
    let case = named(&hessian, CASE);
    let output = common::fresh_output("casscf_cubic_response_dry");
    let (plan, _) = budgeted(config(case, (&output, Mode::Write)), Backing::Dry).unwrap();
    // A dry plan allocates nothing: the step's row of the table holds the
    // three groups' heap.
    let n3 = 3 * plan.bus().shared().dims.n_atom as u64;
    let table = plan.bus().ledger().table();
    let row = (table.lines())
        .find(|l| l.split_whitespace().next() == Some("casscf_cubic_response"))
        .unwrap_or_else(|| panic!("the step's row in\n{table}"));
    let heap = bytes(3 * n3.pow(3) * 8);
    assert!(row.ends_with(&heap), "{row}: the three groups are {heap}");
    for lock in ["Manager(Eri)", "Gpu(0)"] {
        let line = format!("casscf_cubic_response: {lock}");
        assert!(table.contains(&line), "{line} declared in\n{table}");
    }
}

/// Check (a), then the round trip (the module's list).
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain through the CASSCF Hessian
/// and the response twice, to write and to load;
/// `the_planned_cubic_is_the_harnesss_and_round_trips` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_groups_match_the_harness_and_round_trip() {
    if common::fast_tests() {
        return;
    }
    let (hessian, cubic) = (json("casscf_hessian.json"), json("casscf_cubic.json"));
    let case = named(&hessian, CASE);
    let harness = named(&cubic, CASE);
    assert_eq!(harness["root"], 0);
    assert_eq!(harness["point"]["case"], CASE);
    let output = common::fresh_output("casscf_cubic_response_ran");
    let started = std::time::Instant::now();
    let (plan, executor) = budgeted(config(case, (&output, Mode::Write)), Backing::Real).unwrap();
    plan.execute(&executor).unwrap();
    println!(
        "{CASE}: the chain in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let n3 = 3 * plan.bus().shared().dims.n_atom;
    let ran = groups(&plan);

    // The convergence term: the harness's λ and this run's solves.
    let tau =
        (plan.output(CasscfHessianResponseStep).residuals().iter()).fold(0.0_f64, |l, r| l.max(*r));
    let g = plan.output(CasscfStep).gradient_norm();
    let number = |key: &str| harness[key].as_f64().expect("a number");
    let h_max = read(case["roots"][0]["arrays"]["hessian"].as_str().unwrap())
        .iter()
        .fold(0.0_f64, |l, v| l.max(v.abs()));
    let s = number("residual_term") + 3.0 * (tau + g) * number("a_inv_norm") * 2.0 * h_max;
    let at = |x: usize, y: usize, z: usize| (x * n3 + y) * n3 + z;
    let mut failed = Vec::new();
    for (key, ours) in GROUPS.iter().zip(&ran) {
        let entry = &harness["arrays"][*key];
        let want = read(entry["file"].as_str().unwrap());
        let error_bar = entry["error_bar"].as_f64().unwrap();
        let largest = want.iter().fold(0.0_f64, |l, v| l.max(v.abs()));
        let bar = 2.0 * error_bar + f64::EPSILON * KAPPA * largest + s;
        let mut gap = 0.0_f64;
        for x in 0..n3 {
            for y in 0..n3 {
                for z in 0..n3 {
                    gap = gap.max((ours[at(x, y, z)] - want[x + n3 * (y + n3 * z)]).abs());
                }
            }
        }
        println!(
            "{CASE} {key}: {gap:.2e} of max {largest:.3e} (bar {bar:.2e}: error bar \
             {error_bar:.1e}, S {s:.1e} at τ {tau:.1e}, ‖g‖ {g:.1e})"
        );
        if !(largest > 0.0 && gap <= bar) {
            failed.push(format!("{key} off by {gap:e} (bar {bar:e})"));
        }
    }
    assert!(failed.is_empty(), "check (a): {}", failed.join("; "));
    for file in FILES {
        assert!(output.join(file).is_file(), "{file} written");
    }
    drop(plan);

    // The round trip: the step loaded, its groups the writer's bitwise.
    let (plan, executor) = budgeted(config(case, (&output, Mode::Load)), Backing::Real).unwrap();
    plan.execute(&executor).unwrap();
    for ((key, loaded), written) in GROUPS.iter().zip(groups(&plan)).zip(&ran) {
        assert!(
            loaded
                .iter()
                .zip(written)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the loaded {key} is the writer's"
        );
    }
}
