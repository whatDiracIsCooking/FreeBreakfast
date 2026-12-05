//! `mp2_df_hessian` on a card (tier 4, `docs/mp2_hessian.md`, "The
//! Hessian", "The bars"): the DF-MP2 Hessian's explicit part after the
//! gradient's chain, `[mp2_df_hessian]` beside `calculation =
//! "mp2_gradient"` standing in for `"mp2_hessian"`, against the dense
//! script's (`data/mp2_hessian_dense.py`, `data/mp2_hessian_terms.json`:
//! every equation of the page in NumPy over PySCF's integrals and the same
//! fit).
//!
//! The SCF is loaded from `h2o_skew_ccpvdz`, the dense script's skew water
//! in cc-pVDZ / cc-pVDZ-JKFIT, converged to 1e-12 Eh and a commutator of
//! 1e-10.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The explicit part against the dense script's, 1e-9 of its largest
//!   element**, every electron correlated and oxygen's 1s frozen: the
//!   page's bar on each part, the fit's solves at the JKFIT set's
//!   conditioning, as `docs/hessian.md`'s explicit terms; the two SCFs'
//!   densities, converged to a commutator of 1e-10 and 1e-11, move it by
//!   less. The issue's 1e-7 hartree/bohr² (#2632) is the looser of the
//!   two.
//! - **The narrowest batches and two logical GPUs against the plain run,
//!   1e-10 of the largest element**: the same arithmetic but for the order
//!   of the sums (the pass's aux batches, the cross terms' column batches
//!   one column a side, the Gram matrix summed over the batches and the
//!   GPUs). No bitwise check.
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
    MainBus, MetricStep, Mp2DensityStep, Mp2DfGradientStep, Mp2DfHessianStep, Mp2LagrangianStep,
    Mp2PairsStep, Mp2ResponseStep, Mp2Step, Mp2Table, OrthogonalizerStep, OverlapStep, ScfStep,
    StepTable,
};
use serde_json::Value;

/// The bar on an element against the dense script's, of its largest.
const REFERENCE_BAR: f64 = 1e-9;
/// The bar on a placement against the plain run, of the largest element.
const PLACEMENT_BAR: f64 = 1e-10;

/// The dense script's explicit part at `frozen` orbitals, row-major.
fn reference(frozen: usize) -> Vec<f64> {
    let text = std::fs::read_to_string(common::data("mp2_hessian_terms.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    let case = all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["frozen"] == frozen)
        .unwrap_or_else(|| panic!("no case at {frozen} frozen"));
    case["explicit"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The skew water's config, its SCF loaded, `frozen` orbitals out of the
/// correlation and `[mp2_df_hessian]` set.
fn water(frozen: usize) -> Config {
    let mut config = common::loaded("h2o_skew_ccpvdz", Calculation::Mp2);
    config.calculation = Some(Calculation::Mp2Gradient);
    config.gradient = Some(GradientTable::default());
    config.mp2.get_or_insert_with(Mp2Table::default).frozen_core = Some(frozen);
    config.mp2_df_hessian = Some(StepTable::default());
    config
}

/// The gradient's chain to `mp2_df_gradient` and `mp2_df_hessian`, a
/// `Dag` of their own, budgeted and run on the card.
// FULL CHAIN: the graph of a config its caller built, loaded from the skew water's run directory (`water`); no calculation plans mp2_df_hessian yet.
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
        .add(Mp2PairsStep)
        .add(Mp2Step)
        .add(Mp2DensityStep)
        .add(Mp2LagrangianStep)
        .add(Mp2ResponseStep)
        .add(Mp2DfGradientStep)
        .add(Mp2DfHessianStep);
    let bus: Arc<MainBus> = MainBus::setup(config, Backing::Real).expect("setup");
    let plan = dag.build(bus).expect("the graph builds");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    plan
}

/// The explicit part, every electron correlated and oxygen's 1s frozen,
/// each within [`REFERENCE_BAR`] of the dense script's largest element;
/// each of its eight terms finite.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_explicit_part_matches_the_dense_script() {
    let _card = common::hold_the_card();
    for frozen in [0, 1] {
        let plan = ran(water(frozen));
        let out = plan.output(Mp2DfHessianStep);
        let want = reference(frozen);
        assert_eq!(out.total().len(), want.len(), "3 n_atom × 3 n_atom");
        let names: Vec<&str> = out.terms().map(|(name, _)| name).collect();
        assert_eq!(names.len(), 8, "{names:?}");
        for (name, term) in out.terms() {
            assert!(term.iter().all(|x| x.is_finite()), "{name}: finite");
            println!(
                "{frozen} frozen, {name}: largest {:.3e}",
                common::max_abs(term)
            );
        }
        let off = common::max_abs_difference(out.total(), &want);
        println!(
            "{frozen} frozen: the explicit part's largest {:.3e}, {off:.2e} off the dense \
             script's",
            common::max_abs(&want)
        );
        assert!(
            off <= REFERENCE_BAR * common::max_abs(&want),
            "{frozen} frozen: {off:e} off the reference"
        );
    }
}

/// The least `[eri] mem_per_gpu` that holds every call of the chain of
/// `config` on `gpus` GPUs, read from a dry setup: the gradient's
/// (`mp2_gradient_device.rs`'s `least_eri`) and the cross terms' batch of
/// one column a side.
fn least_eri(config: &Config, gpus: usize) -> u64 {
    let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
    let shared = bus.shared();
    let (d, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let frozen = shared.config.mp2.as_ref().unwrap().frozen(d);
    let (n, o) = (d.n_ao, d.n_beta);
    let (a, v) = (o - frozen, n - o);
    [
        EriManager::transform_least(&d.eri, (a, v)).0,
        EriManager::lambda_least(&d.eri, (v, a)).0,
        EriManager::lambda_least(&d.eri, (a, v)).0,
        EriManager::transform_least(&d.eri, (n, o)).0,
        EriManager::coulomb_vector_least(&d.eri).0,
        EriManager::three_center_least(&d.eri, aux, (o, n), 2, gpus).0,
        EriManager::hessian_least(&d.eri, aux, o, 2).0,
    ]
    .into_iter()
    .map(|bytes| bytes as u64)
    .fold(EriStep::least_mem_per_gpu(d, 2), u64::max)
}

/// Water with its core frozen at the least `[eri] mem_per_gpu` that holds
/// every call (every row of B streamed, the cross terms' column batches at
/// the narrowest that limit gives), and at the
/// plain limits on two logical GPUs of one card, each against the plain
/// run within [`PLACEMENT_BAR`] of its largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): the gradient's chain three
/// times; `waters_explicit_part_matches_the_dense_script` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batches_and_two_gpus_give_the_plain_explicit_part() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let plain = ran(water(1));
    let want = plain.output(Mp2DfHessianStep).total().to_vec();
    let largest = common::max_abs(&want);
    let mut narrow = water(1);
    narrow.eri.as_mut().unwrap().mem_per_gpu = Some(least_eri(&narrow, 1));
    let mut two = water(1);
    two.resources.devices = vec![0, 0];
    for (what, config) in [("the narrowest batches", narrow), ("two GPUs", two)] {
        let plan = ran(config);
        let got = plan.output(Mp2DfHessianStep).total().to_vec();
        let off = common::max_abs_difference(&got, &want);
        println!(
            "{what}: {off:.2e} off the plain run, of {largest:.3e}, {:.2e}",
            off / largest
        );
        assert!(got.iter().all(|x| x.is_finite()), "{what}: finite");
        assert!(off <= PLACEMENT_BAR * largest, "{what}: {off:e}");
    }
}
