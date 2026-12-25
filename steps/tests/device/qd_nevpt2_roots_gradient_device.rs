//! Several QD states' derivative passes in one plan on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "Steps"): `[gradient] roots = [0, 2]`
//! beside `[nac] states = [0, 1]` over `[nevpt2] quasi_degenerate`, a plan
//! built to `nac` and `one_electron_gradient` ([`to_nac`]), on `fb-mcscf`'s
//! carried **`h8_ring_sto3g_sa3`** (SC, the SCF and the CASSCF loaded from
//! its run directory), against the plans at `[gradient] root = 0` and
//! `root = 2` in the same process. `df_gradient` makes one pass a state in
//! the list's order, then the coupling's; `densities` carries every pass's
//! D and W and `one_electron_gradient` sweeps them once, each state's
//! terms apart.
//!
//! **The bars, by analysis, one run** (`qd_nevpt2_gradient_and_nac_device.rs`,
//! "The bars", the same): one functional a state over one loaded CASSCF,
//! each Z-vector solved apart to `[casscf] response_tolerance` t in each
//! plan, so a pass's term differs by ‖∂g‖ t / ρ and the GPU's reduction
//! order, not bit for bit:
//! - **Each state's three-centre term and its kinetic, potential and
//!   overlap terms within [`APART`], 1e-8 hartree/bohr**.
//! - **The coupling's total within 1e-8 / |E_1 − E_0|**, the numerator's
//!   error over the gap it divides by.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Dag, Executor, Plan};
use fb_steps::{
    Casscf, CasscfStep, CoreHamiltonianStep, Densities, DfGradient, EriStep, GuessStep, MainBus,
    MetricStep, Nac, Nevpt2, Nevpt2ResponseStep, OneElectronGradient, OrthogonalizerStep,
    OverlapStep, ScfStep,
};

/// A state's terms' bar and the coupling's numerator's (the module's "The
/// bars").
const APART: f64 = 1e-8;
/// The case.
const RING: &str = "h8_ring_sto3g_sa3";
/// The coupling beside every plan.
const NAC: &str = "contraction = \"sc\"\n[nac]\nstates = [0, 1]\n";

/// The plan to `nac` and `one_electron_gradient` of the ring's config, the
/// SCF and the CASSCF loaded, with `keys` in `[gradient]` after [`NAC`],
/// run as `run` makes it.
fn to_nac(keys: &str) -> Plan<MainBus> {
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
        .add(Nevpt2ResponseStep)
        .add(DfGradient::<Casscf>(PhantomData))
        .add(Densities::<Casscf>(PhantomData))
        .add(OneElectronGradient::<Casscf>(PhantomData))
        .add(Nac::<Nevpt2>(PhantomData));
    let bus = MainBus::setup(config, Backing::Real).expect("the plan's setup");
    let plan = dag.build(bus).expect("the plan");
    plan.budget(&executor).expect("the plan's budget");
    let started = std::time::Instant::now();
    plan.execute(&executor).expect("the plan's run");
    println!("{keys:?}: ran in {:.1} s", started.elapsed().as_secs_f64());
    plan
}

/// The largest |a − b|.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    (a.iter().zip(b)).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `roots = [0, 2]` beside the coupling: one pass a state then the
/// coupling's, each state's three-centre and one-electron terms and the
/// coupling's total the one-state plans' within the module's bars.
///
/// Slow (`docs/testing.md`, "Slow cases"): three plans;
/// `h8_rings_shared_pass_is_a_pass_an_adjoint` and
/// `a_roots_plans_gradient_json_loads_back_byte_for_byte` are its family's
/// representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_states_pass_and_terms_are_its_plans() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let both = to_nac("roots = [0, 2]\n");
    let (pass, one, nac) = (
        both.output(DfGradient::<Casscf>(PhantomData)),
        both.output(OneElectronGradient::<Casscf>(PhantomData)),
        both.output(Nac::<Nevpt2>(PhantomData)),
    );
    assert_eq!(pass.passes(), 3, "two states' passes, then the coupling's");
    let len = one.nuclear_repulsion().len();
    assert_eq!(
        one.kinetic().len(),
        2 * len,
        "a state's terms after another's"
    );
    assert_eq!(
        one.coupling().len(),
        1,
        "the coupling's terms from the sweep"
    );
    // The two states' terms apart, so a pass at the wrong state's multipliers fails.
    let states = worst(pass.pass(0).3, pass.pass(1).3);
    println!("the two states' three-centre terms: |d| {states:.1e}");
    assert!(
        states > 1e3 * APART,
        "the states' passes differ: |d| = {states:e}"
    );
    let ediff = (both.output(Nevpt2ResponseStep).coupling_report())
        .expect("the coupling")
        .0;
    for (at, root) in [0, 2].into_iter().enumerate() {
        let alone = to_nac(&format!("root = {root}\n"));
        let (pass_alone, one_alone, nac_alone) = (
            alone.output(DfGradient::<Casscf>(PhantomData)),
            alone.output(OneElectronGradient::<Casscf>(PhantomData)),
            alone.output(Nac::<Nevpt2>(PhantomData)),
        );
        assert_eq!(
            pass_alone.passes(),
            2,
            "the state's pass, then the coupling's"
        );
        let three_center = worst(pass.pass(at).3, pass_alone.pass(0).3);
        let state = |o: &[f64]| o[at * len..(at + 1) * len].to_vec();
        let terms = [
            worst(&state(one.kinetic()), one_alone.kinetic()),
            worst(&state(one.potential()), one_alone.potential()),
            worst(&state(one.overlap()), one_alone.overlap()),
        ];
        let (total, bar) = (worst(nac.total(), nac_alone.total()), APART / ediff.abs());
        println!(
            "state {root}: three-centre |d| {three_center:.1e}, kinetic, potential, overlap \
             {:.1e}, {:.1e}, {:.1e}; the coupling's total {total:.1e} (bar {bar:.1e})",
            terms[0], terms[1], terms[2]
        );
        assert!(
            three_center <= APART,
            "state {root}'s three-centre term: |d| = {three_center:e}"
        );
        for (name, d) in ["kinetic", "potential", "overlap"].into_iter().zip(terms) {
            assert!(d <= APART, "state {root}'s {name} term: |d| = {d:e}");
        }
        assert!(total <= bar, "the coupling's total: |d| = {total:e}");
    }
}
