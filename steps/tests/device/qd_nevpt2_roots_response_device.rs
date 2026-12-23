//! Several QD states' `nevpt2_response` in one plan on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "Steps", "Config"): `[gradient] roots = [0,
//! 2]` beside `[nac] states = [0, 1]` over `[nevpt2] quasi_degenerate`, a
//! plan built to `nevpt2_response` ([`to_response`]), on `fb-mcscf`'s
//! carried **`h8_ring_sto3g_sa3`** (SC, the SCF and the CASSCF loaded from
//! its run directory), against the plans at `[gradient] root = 0` and
//! `root = 2` in the same process. The step's QD point is built once and
//! each state's Lagrangian solved on the same tenants, so a dry budget of
//! the two states' plan declares the scratch of the one state's.
//!
//! **The bars, by analysis, one run.** One functional a state over one
//! loaded CASSCF, each Z-vector solved apart to `[casscf]
//! response_tolerance` t in each plan, so the plans differ by the GPU's
//! reduction order and the solves' stops, ‖∂E‖ t / ρ, not bit for bit
//! (`qd_nevpt2_gradient_and_nac_device.rs`, "The bars", the same):
//! - **Each state's E_corr, H_eff's eigenvalues and the gate's blocks
//!   within [`APART`], 1e-8**, and each state's solve under t.
//! - **The coupling's report (E_Q − E_P, h_PQ's Φ, z^c's largest and
//!   gate) within 1e-8 / |E_1 − E_0|**, the numerator's error over the gap,
//!   and each of its solves under t.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::{Backing, Kind};
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    CasscfStep, CoreHamiltonianStep, EriStep, GuessStep, MainBus, MetricStep, Nevpt2ResponseStep,
    OrthogonalizerStep, OverlapStep, ScfStep,
};

/// The bar of each state's top level and the coupling's numerator (the
/// module's "The bars").
const APART: f64 = 1e-8;
/// The case.
const RING: &str = "h8_ring_sto3g_sa3";
/// The coupling beside every plan.
const NAC: &str = "contraction = \"sc\"\n[nac]\nstates = [0, 1]\n";

/// The plan to `nevpt2_response` of the ring's config, the SCF and the
/// CASSCF loaded, with `keys` in `[gradient]` after [`NAC`], budgeted on
/// `backing`, and run where it is real, made as `run` makes it.
fn to_response(keys: &str, backing: Backing) -> Plan<MainBus> {
    let path = common::data(&format!("nevpt2_gradient/{RING}.toml"));
    let text = std::fs::read_to_string(path).unwrap();
    let tables = format!("{}{NAC}[gradient]\n{keys}", common::from_casscf(&text));
    let mut config = common::loaded(RING, &tables);
    config.output = None;
    let threads = config.resources.host_task_threads + config.resources.devices.len();
    let executor = Executor::new(threads);
    let mut dag = Dag::new();
    dag.add(OverlapStep)
        .add(CoreHamiltonianStep)
        .add(GuessStep)
        .add(OrthogonalizerStep)
        .add(MetricStep)
        .add(EriStep)
        .add(ScfStep)
        .add(CasscfStep)
        .add(Nevpt2ResponseStep);
    let bus = MainBus::setup(config, backing).expect("the plan's setup");
    let plan = dag.build(bus).expect("the plan");
    plan.budget(&executor).expect("the plan's budget");
    if backing == Backing::Real {
        let started = std::time::Instant::now();
        plan.execute(&executor).expect("the plan's run");
        println!("ran in {:.1} s", started.elapsed().as_secs_f64());
    }
    plan
}

/// `nevpt2_response`'s scratch regions in `plan`'s ledger: each its GPU,
/// kind and bytes.
fn scratch(plan: &Plan<MainBus>) -> Vec<(usize, Kind, u64)> {
    let regions = plan.bus().ledger().regions();
    (regions.into_iter())
        .filter(|r| r.step == "nevpt2_response")
        .map(|r| (r.gpu, r.kind, r.bytes))
        .collect()
}

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `roots = [0, 2]` beside the coupling: on a dry budget the scratch of
/// `root = 0`'s plan, then each state's top level and spectrum, and the
/// coupling's report, the one-state plans' within the module's bars, every
/// solve under `[casscf] response_tolerance`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_states_and_the_coupling_are_each_one_states() {
    let dry = ["roots = [0, 2]\n", "root = 0\n"].map(|k| scratch(&to_response(k, Backing::Dry)));
    println!(
        "nevpt2_response's scratch: two states {:?}, one {:?}",
        dry[0], dry[1]
    );
    assert!(!dry[0].is_empty(), "the step declares its scratch");
    assert_eq!(dry[0], dry[1], "two states' scratch is one state's");

    let both = to_response("roots = [0, 2]\n", Backing::Real);
    let tolerance = both
        .bus()
        .shared()
        .config
        .options::<CasscfStep>()
        .response_tolerance;
    let both = both.output(Nevpt2ResponseStep);
    for (at, root) in [0, 2].into_iter().enumerate() {
        let alone = to_response(&format!("root = {root}\n"), Backing::Real);
        let alone = alone.output(Nevpt2ResponseStep);
        let (state, eigenvalues, _) = both.state(at).expect("a QD state");
        let (_, want, _) = alone.state(0).expect("a QD state");
        assert_eq!(state, root, "the list's order");
        let (residual, products) = both.residual(at);
        let e_corr = (both.correlation_energy(at) - alone.correlation_energy(0)).abs();
        let (spectrum, gate) = (
            worst(eigenvalues, want),
            worst(&both.asymmetry(at), &alone.asymmetry(0)),
        );
        println!(
            "state {root}: the Z-vector at {residual:.3e} in {products} products (alone {:?}); \
             E_corr |d| {e_corr:.1e}, H_eff's spectrum {spectrum:.1e}, the gate {gate:.1e}",
            alone.residual(0)
        );
        assert!(
            residual <= tolerance,
            "state {root}'s residual {residual:e}"
        );
        assert!(e_corr <= APART, "state {root}'s E_corr: |d| = {e_corr:e}");
        assert!(spectrum <= APART, "H_eff's spectrum: |d| = {spectrum:e}");
        assert!(gate <= APART, "state {root}'s gate: |d| = {gate:e}");

        let (ediff, phi, max_zc, asymmetry, [residuals, _]) =
            both.coupling_report().expect("the coupling");
        let (want_ediff, want_phi, want_zc, want_asymmetry, _) =
            alone.coupling_report().expect("the coupling");
        let bar = APART / ediff.abs();
        let miss = worst(
            &[[ediff, phi, max_zc].as_slice(), &asymmetry].concat(),
            &[[want_ediff, want_phi, want_zc].as_slice(), &want_asymmetry].concat(),
        );
        println!(
            "the coupling beside root {root}'s plan: residuals {residuals:?}, max |d| {miss:.1e} \
             (bar {bar:.1e})"
        );
        for (k, r) in residuals.iter().enumerate() {
            assert!(*r <= tolerance, "the coupling's solve {k}: residual {r:e}");
        }
        assert!(miss <= bar, "the coupling's report: |d| = {miss:e}");
    }
}
