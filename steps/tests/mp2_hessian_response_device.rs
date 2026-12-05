//! `mp2_hessian_response` on a card (tier 4, `docs/mp2_hessian.md`, "The
//! Hessian", "The bars"): the DF-MP2 Hessian's response part after the
//! SCF, the gradient's chain to `mp2_response`, `hessian_response` keeping
//! its whole stacks beside `[mp2]` and `mp2_hessian_amplitudes`,
//! `[mp2_hessian_response]` beside `calculation = "mp2_gradient"` standing
//! in for `"mp2_hessian"`.
//!
//! The SCF is loaded from `h2o_skew_ccpvdz`, the dense script's skew water
//! in cc-pVDZ / cc-pVDZ-JKFIT, converged to 1e-12 Eh and a commutator of
//! 1e-10; the CPHF at `common::TIGHT_CPHF`, 1e-10.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The response part against the dense script's
//!   (`mp2_hessian_terms.json`) within 1e-9 of its largest element**, the
//!   page's bar on each part (the fit's solves at the JKFIT set's
//!   conditioning). It holds #2633's 1e-7 hartree/bohr² (the CPHF's and the
//!   Z-vector's tolerances through right-hand sides of a few
//!   hartree/bohr, the part first order in U and z) on a part of 0.77.
//!   Every electron correlated and oxygen's 1s frozen.
//! - **The sum of the amplitudes' and the response parts symmetric within
//!   1e-9 of the two parts' largest elements summed**: the explicit part is
//!   symmetric term by term, and the dense script's sum of the two is
//!   symmetric to 5e-15 of max |H|, so the sum's asymmetry is bounded by
//!   the two parts' errors against it, each within the part bar. Neither
//!   part is symmetric alone (4e-2 of max |H|).
//! - **One atom a batch at the narrowest buffer, and two logical GPUs,
//!   against the plain run, within 1e-10 of the largest element**: the
//!   same arithmetic but for the order of the sums.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's run"
)]

mod common;

use std::sync::Arc;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Dag, Executor, Plan};
use fb_steps::{
    Calculation, Config, CoreHamiltonianStep, EriManager, EriStep, GradientTable, GuessStep,
    HessianResponseStep, HessianShellStep, MainBus, MetricStep, MoStoreStep, Mp2DensityStep,
    Mp2HessianAmplitudesStep, Mp2HessianResponseStep, Mp2LagrangianStep, Mp2PairsStep,
    Mp2ResponseStep, Mp2Table, OrthogonalizerStep, OverlapStep, ScfStep, StepTable,
};
use serde_json::Value;

/// The response part against the dense script's, of its largest element.
const PART_BAR: f64 = 1e-9;
/// A placement against the plain run, of the largest element.
const PLACEMENT_BAR: f64 = 1e-10;

/// The skew water's config, its SCF loaded, `frozen` orbitals out of the
/// correlation, `[hessian]` at the tight CPHF and `[mp2_hessian_amplitudes]`
/// and `[mp2_hessian_response]` set beside `calculation = "mp2_gradient"`.
fn water(frozen: usize) -> Config {
    let mut config = common::loaded("h2o_skew_ccpvdz", Calculation::Hessian);
    config.calculation = Some(Calculation::Mp2Gradient);
    config.gradient = Some(GradientTable::default());
    config.mp2.get_or_insert_with(Mp2Table::default).frozen_core = Some(frozen);
    config.mp2_hessian_amplitudes = Some(StepTable::default());
    config.mp2_hessian_response = Some(StepTable::default());
    assert_eq!(
        config.hessian.as_ref().unwrap().tolerance,
        common::TIGHT_CPHF
    );
    config
}

/// The chain to the SCF, the Hessian's response with its whole stacks, the
/// gradient's chain to the Z-vector, the amplitudes' loop and the step, a
/// `Dag` of their own, budgeted and run on the card.
// FULL CHAIN: the graph of a config its caller built, loaded from the skew water's run directory (`water`); no calculation plans mp2_hessian_response yet.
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
        .add(MoStoreStep)
        .add(HessianShellStep)
        .add(HessianResponseStep)
        .add(Mp2PairsStep)
        .add(Mp2DensityStep)
        .add(Mp2LagrangianStep)
        .add(Mp2ResponseStep)
        .add(Mp2HessianAmplitudesStep)
        .add(Mp2HessianResponseStep);
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Real).expect("setup");
    let plan = dag.build(bus).expect("the graph builds");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    plan
}

/// The dense script's case at `frozen`, its `key` row-major.
fn dense(frozen: usize, key: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(common::data("mp2_hessian_terms.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["frozen"] == frozen)
        .unwrap();
    case[key]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The skew water with every electron and with its 1s frozen: the response
/// part within [`PART_BAR`] of the dense script's largest element, and its
/// sum with the amplitudes' part symmetric.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_part_matches_the_dense_script_and_sums_symmetric() {
    let _card = common::hold_the_card();
    for frozen in [0, 1] {
        let plan = ran(water(frozen));
        let x_all = 3 * plan.bus().shared().dims.n_atom;
        let out = plan.output(Mp2HessianResponseStep);
        let part = dense(frozen, "response");
        assert_eq!(out.total().len(), part.len());
        assert!(out.total().iter().all(|h| h.is_finite()));
        for (name, term) in out.terms() {
            println!("frozen {frozen}: {name} max {:.3e}", common::max_abs(term));
        }
        let off = common::max_abs_difference(out.total(), &part);
        let largest = common::max_abs(&part);
        println!(
            "frozen {frozen}: the response part {off:.2e} off the dense script's, of \
             {largest:.3e} ({:.2e}; bar {PART_BAR:e} of it)",
            off / largest
        );
        assert!(off <= PART_BAR * largest, "frozen {frozen}: off by {off:e}");

        let amplitudes = plan.output(Mp2HessianAmplitudesStep).rows().to_vec();
        let sum: Vec<f64> = out
            .total()
            .iter()
            .zip(&amplitudes)
            .map(|(r, a)| r + a)
            .collect();
        let mut asymmetry = 0.0_f64;
        for x in 0..x_all {
            for y in 0..x {
                asymmetry = asymmetry.max((sum[x * x_all + y] - sum[y * x_all + x]).abs());
            }
        }
        let bar = PART_BAR * (largest + common::max_abs(&dense(frozen, "amplitudes")));
        println!(
            "frozen {frozen}: the two parts' sum asymmetric by {asymmetry:.2e} (bar {bar:.2e})"
        );
        assert!(asymmetry <= bar, "frozen {frozen}: asymmetry {asymmetry:e}");
    }
}

/// The least `[eri] mem_per_gpu` that holds every call of the chain of
/// `config` on `gpus` GPUs, read from a dry setup.
fn least_eri(config: &Config, gpus: usize) -> u64 {
    let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
    let shared = bus.shared();
    let (d, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let frozen = shared.config.mp2.as_ref().unwrap().frozen(d);
    let (n, o) = (d.n_ao, d.n_beta);
    let (a, v) = (o - frozen, n - o);
    [
        EriManager::jk_derivative_least(&d.eri, aux, o, 1),
        EriManager::jk_derivative_least(&d.eri, aux, 2 * n, 1),
        EriManager::lambda_derivative_least(&d.eri, aux, (a, v), 1),
        EriManager::jk_least(&d.eri, (Some(o), 1), (6, 2)),
        EriManager::transform_least(&d.eri, (a, v)),
        EriManager::transform_derivative_least(&d.eri, aux, (a, v)),
        EriManager::lambda_least(&d.eri, (v, a)),
        EriManager::lambda_least(&d.eri, (a, v)),
        EriManager::transform_least(&d.eri, (n, o)),
        EriManager::coulomb_vector_least(&d.eri),
        EriManager::three_center_least(&d.eri, aux, (o, n), 2, gpus),
        EriManager::three_center_least(&d.eri, aux, (v, a), 1, gpus),
    ]
    .into_iter()
    .map(|bytes| bytes.0 as u64)
    .fold(EriStep::least_mem_per_gpu(d, 2), u64::max)
}

/// Water with its core frozen at one atom a batch and the narrowest
/// buffer (the least `[eri] mem_per_gpu`), and at the plain limits on two
/// logical GPUs of one card, each against the plain run within
/// [`PLACEMENT_BAR`] of the largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain three times;
/// `waters_response_part_matches_the_dense_script_and_sums_symmetric` is
/// its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_atom_a_batch_and_two_gpus_give_the_plain_response_part() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let plain = ran(water(1));
    assert_eq!(plain.output(HessianResponseStep).atoms(), 3);
    let want = plain.output(Mp2HessianResponseStep).total().to_vec();
    let mut narrow = water(1);
    narrow.eri.as_mut().unwrap().mem_per_gpu = Some(least_eri(&narrow, 1));
    let mut two = water(1);
    two.resources.devices = vec![0, 0];
    for (what, config) in [("one atom a batch", narrow), ("two GPUs", two)] {
        let plan = ran(config);
        if what == "one atom a batch" {
            // The buffer is the derivative J/K's at P's factors and one
            // atom, so its runs are of one atom.
            let shared = plan.bus().shared();
            let (d, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
            let run = EriManager::jk_derivative_least(&d.eri, aux, 2 * d.n_ao, 1).0 as u64;
            assert_eq!(shared.config.eri.as_ref().unwrap().mem_per_gpu, Some(run));
        }
        let got = plan.output(Mp2HessianResponseStep).total().to_vec();
        let (off, largest) = (
            common::max_abs_difference(&got, &want),
            common::max_abs(&want),
        );
        println!("{what}: {off:.2e} off the plain run, of {largest:.3e}");
        assert!(off <= PLACEMENT_BAR * largest, "{what}: {off:e}");
    }
}
