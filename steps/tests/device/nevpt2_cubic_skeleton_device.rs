//! The NEVPT2 cubic's k = 3 on a card (tier 4, `docs/nevpt2_cubic.md`,
//! "Steps", "The bars"): `nevpt2_cubic_skeleton` and `DfCubic<Casscf>`
//! beside `[nevpt2]` at `fb-mcscf`'s cubic harness point
//! (`tests/data/nevpt2_cubic_point/`), the skew water in cc-pVDZ /
//! cc-pVDZ-JKFIT, CAS(4,4) over [2, 3, 5, 6], one root, SC. The SCF and
//! the CASSCF are loaded from the `h2o_skew_ccpvdz` run directory, whose
//! CASSCF is the point's (its energy the point's guard's within 1e-8
//! hartree); `nevpt2_response`, the Hessian's `df_hessian` and the two
//! steps run, through a plan built by hand: `[cubic]` beside `[nevpt2]`
//! plans nothing yet past setup.
//!
//! - **Check (a)**: the skeleton against the harness's `k3_adjoint_sc`,
//!   and the group against `k3_relaxed_sc`, the moved term already out
//!   of it (`skeleton.json`'s record), each element within twice the arrays'
//!   recorded error bar at it, the fixture's own Richardson estimate. The
//!   solves' residuals (1e-10) move either far less: k = 3 is linear in
//!   the multipliers and the adjoint.
//! - **The round trip** (`docs/step_files.md`, "The round-trip tests"):
//!   the first run writes `nevpt2_cubic_skeleton.npy` and
//!   `casscf_df_cubic_e3.npy`, a second plan loads both from them beside
//!   the run directory's, and each loaded tensor is the writer's bitwise.
//!
//! The plan's budget holds at its peak: the ledger's own check, on every
//! run.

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

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};

use fb_core::primitives::max_abs;
use fb_core::testing::bits;
use fb_steps::{
    Casscf, CasscfStep, Config, CoreHamiltonianStep, DfCubic, DfHessian, EriStep, GuessStep,
    HessianShellStep, MainBus, MetricStep, Nevpt2CubicSkeletonStep, Nevpt2ResponseStep,
    OrthogonalizerStep, OverlapStep, ScfStep,
};

/// The run directory the SCF and the CASSCF load from.
const CASE: &str = "h2o_skew_ccpvdz";
/// The two steps' files.
const FILES: [&str; 2] = ["nevpt2_cubic_skeleton.npy", "casscf_df_cubic_e3.npy"];

/// `fb-mcscf`'s harness point's file `file`.
fn point(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/nevpt2_cubic_point")
        .join(file)
}

/// The harness array `name`, `[5][3 n_atom]³` in C order, read so: R(h)
/// and its bar, the first two blocks, each in the steps' order.
fn array(name: &str) -> (Vec<f64>, Vec<f64>) {
    let file = point(&format!("k3_{name}_sc.npy"));
    let shape = fb_io::npy::read_npy_shape(&file).unwrap();
    let mut a = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&file, &shape, &mut a).unwrap();
    let block = a.len() / 5;
    (a[..block].to_vec(), a[block..2 * block].to_vec())
}

/// The case's tables: the run directory's CASSCF, SC, the two steps'
/// tables holding `files` (`write = true`, `load = true` or none).
fn config(files: &str) -> Config {
    let tables = format!(
        "[casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\n\
         [nevpt2]\ncontraction = \"sc\"\n\
         [df_cubic]\n{files}[nevpt2_cubic_skeleton]\n{files}"
    );
    common::loaded(CASE, &tables)
}

/// The chain to the two steps, by hand, run on the card.
// FULL CHAIN: `[cubic]` beside `[nevpt2]` plans no step past setup yet, so
// the plan is built by hand over `common::loaded`'s config.
fn ran(config: Config) -> Plan<MainBus> {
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
        .add(Nevpt2ResponseStep)
        .add(HessianShellStep)
        .add(DfHessian::<Casscf>(PhantomData))
        .add(DfCubic::<Casscf>(PhantomData))
        .add(Nevpt2CubicSkeletonStep);
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Real).expect("setup");
    if let Some(dir) = &bus.shared().config.output {
        std::fs::create_dir_all(dir).unwrap();
    }
    let plan = dag.build(bus).expect("the plan builds");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    plan
}

/// The largest of `|ours − want| / (2 bar)` over the elements, and the
/// largest |want|.
fn worst(ours: &[f64], want: &[f64], bar: &[f64]) -> (f64, f64) {
    assert_eq!(ours.len(), want.len());
    let ratio = (ours.iter().zip(want).zip(bar))
        .map(|((o, w), b)| 0.5 * (o - w).abs() / b)
        .fold(0.0_f64, f64::max);
    (ratio, max_abs(want))
}

/// Check (a): the skeleton and the group against the harness's arrays.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain through both k = 3 steps
/// in cc-pVDZ;
/// `k2_over_two_coordinates_is_the_single_builds_and_the_rotations_difference`
/// and `the_stretched_waters_k3_matches_the_harness` are its family's
/// representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skeleton_and_k3_at_the_harness_point_are_its_arrays() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let start = Instant::now();
    let plan = ran(config(""));
    let seconds = start.elapsed().as_secs_f64();
    let guard: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(point("point.json")).unwrap()).unwrap();
    let e_cas = guard["guard"]["e_cas"][0].as_f64().unwrap();
    let energy = plan.output(CasscfStep).energies()[0];
    assert!(
        (energy - e_cas).abs() <= 1e-8,
        "the run's CASSCF is the point's: {energy} against {e_cas}"
    );

    let skeleton = plan.output(Nevpt2CubicSkeletonStep).skeleton().to_vec();
    let (adjoint, adjoint_bar) = array("adjoint");
    let (ratio, largest) = worst(&skeleton, &adjoint, &adjoint_bar);
    println!("skeleton: worst {ratio:.3} of the bar, max |R| {largest:.3e}");
    assert!(
        largest > 0.0 && ratio <= 1.0,
        "check (a): the skeleton off by {ratio} of twice the error bar"
    );

    let k3 = plan.output(DfCubic::<Casscf>(PhantomData)).k3().to_vec();
    let (relaxed, relaxed_bar) = array("relaxed");
    let (ratio, largest) = worst(&k3, &relaxed, &relaxed_bar);
    println!("k3: worst {ratio:.3} of the bar, max |R| {largest:.3e}; the chain {seconds:.1} s");
    assert!(
        largest > 0.0 && ratio <= 1.0,
        "check (a): k = 3 off by {ratio} of twice the error bar"
    );
}

/// The round trip: the first run writes the two files, a second loads
/// both steps from them beside the run directory's.
///
/// Slow, the nightly's (`docs/testing.md`, "Slow cases"): about 2.7 s alone on
/// the GH200, against the bar's 1.5 s;
/// [`k2_over_two_coordinates_is_the_single_builds_and_the_rotations_difference`]
/// is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skeleton_and_k3_round_trip_through_their_files() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let first = common::fresh_output("nevpt2_cubic_skeleton_ran");
    let mut writing = config("write = true\n");
    writing.output = Some(first.clone());
    let plan = ran(writing);
    let written = (
        plan.output(Nevpt2CubicSkeletonStep).skeleton().to_vec(),
        plan.output(DfCubic::<Casscf>(PhantomData)).k3().to_vec(),
    );
    drop(plan);
    let input = common::fresh_output("nevpt2_cubic_skeleton_input");
    std::fs::create_dir_all(&input).unwrap();
    for entry in std::fs::read_dir(common::runs().join(CASE)).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(&path, input.join(path.file_name().unwrap())).unwrap();
    }
    for file in FILES {
        assert!(first.join(file).is_file(), "{file} written");
        std::fs::copy(first.join(file), input.join(file)).unwrap();
    }
    let mut config = config("load = true\n");
    config.input = Some(input);
    let plan = ran(config);
    assert_eq!(
        bits(plan.output(Nevpt2CubicSkeletonStep).skeleton()),
        bits(&written.0),
        "the loaded skeleton is the writer's"
    );
    assert_eq!(
        bits(plan.output(DfCubic::<Casscf>(PhantomData)).k3()),
        bits(&written.1),
        "the loaded group is the writer's"
    );
}
