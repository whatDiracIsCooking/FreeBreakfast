//! `[mp2]` with `[gradient]` on a card (tier 4, `docs/mp2_gradient.md`,
//! "The bars"): the closed-shell DF-MP2 gradient through the calculation's
//! own plan, `mp2_df_gradient` and `mp2_gradient` after the chain, against
//! the generated Richardson references of `data/mp2_gradient.json`
//! (`data/mp2_gradient_reference.py`, PySCF's DF-RHF + `DFMP2` energy over
//! the same fit and the tree's own basis documents).
//!
//! The SCF is loaded from the case's committed run directory
//! (`common::loaded`), converged to 1e-12 Eh and a commutator of 1e-10:
//! water's from `h2o_skew_ccpvdz`, the reference's skew geometry, and
//! carbon monoxide's from `co_ccpvtz`. The skew ammonium has no run
//! directory, so its case runs the chain at those tolerances.
//!
//! **The bars, by analysis, one run.**
//!
//! - **The gradient against the Richardson reference, 1e-7 hartree/bohr a
//!   component**: the reference's own error, the energy's 1e-12 Eh over
//!   h = 1e-3 bohr and the residual fourth-order truncation, the bar
//!   `docs/gradient.md` holds its central differences to.
//! - **Its sum over the atoms, 1e-8 per axis**: translational invariance
//!   holds only by the arithmetic (`docs/gradient.md`, "Which centre is
//!   derived"), so it checks every term's sign and factor together.
//! - **`[gradient] terms` on water: the six terms sum to the total within
//!   1e-13**, the adds' rounding.
//! - **The narrowest batches and two logical GPUs against the plain run,
//!   1e-11 hartree/bohr**, `√N ε` of the atomic adds: the least `[eri]
//!   mem_per_gpu` that holds every call of the plan, every row of B
//!   streamed, and the least `[mp2] mem_per_gpu`, blocks of one orbital;
//!   and the plain limits on two logical GPUs of one card. No bitwise
//!   check.
//! - **Every visible device against one GPU, 1e-11 hartree/bohr (tier
//!   5)**, the same bar: `√N ε` of the atomic adds, in another order on
//!   each card, at water's `N` of `n_aux n_ao²` ≈ 7·10⁴ terms an element,
//!   √N ε ≈ 6·10⁻¹⁴ of the terms' magnitudes; the passes' pieces summed
//!   across the devices add `n_gpus × ε` of theirs, far under it. The SCF
//!   is loaded, so both runs start from one D bitwise. No bitwise check.
//! - **The two steps' round trips** through their files
//!   (`docs/step_files.md`, "The round-trip tests"), the chain run on
//!   water in STO-3G over cc-pVDZ-JKFIT, the least basis the steps take:
//!   what a load reads from a file bitwise, the bytes the first run wrote
//!   read back with no arithmetic between them; `mp2_gradient` after a
//!   loaded `mp2_df_gradient` at the placement bar, 1e-11 hartree/bohr,
//!   since the loading run makes the chain again on the card, whose adds
//!   differ from the first run's only in their order. Nothing reads
//!   `mp2_gradient`, so its round trip is its whole test.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::{Bus, Executor, Plan};
use fb_steps::Run;
use fb_steps::{
    Config, EriManager, EriStep, GradientTable, MainBus, Mp2DensityStep, Mp2DfGradientStep,
    Mp2GradientStep, Mp2Step, ScfStep, plan,
};
use serde_json::Value;

/// The bar on a component against the Richardson reference, hartree/bohr.
const REFERENCE_BAR: f64 = 1e-7;
/// The bar on the sum over the atoms, an axis.
const SUM_BAR: f64 = 1e-8;
/// The bar on the six terms' sum against the total.
const TERMS_BAR: f64 = 1e-13;
/// The bar on a placement against the plain run.
const PLACEMENT_BAR: f64 = 1e-11;

/// Water in the least basis, every table but the method's and the
/// round trip's step's.
// FULL CHAIN: a round trip, which runs the chain to write its files.
const WATER: &str = "[scf]\n[molecule]\nxyz = \"h2o.xyz\"\n\
                     [basis]\nname = \"sto-3g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                     [resources]\nnan_fill = true\n";

/// The reference case `name` of `mp2_gradient.json`.
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data("mp2_gradient.json")).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    all["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// `config` as `[mp2]` with `[gradient]`, `frozen` orbitals out of
/// the correlation, `[gradient]` at its defaults.
// FULL CHAIN: a helper over its caller's config, loaded from a run directory (`loaded`) for every case but the skew ammonium, which has none.
fn mp2_gradient(mut config: Config, frozen: usize) -> Config {
    if !config.written::<fb_steps::Mp2Step>() {
        config.set_table("mp2", "").unwrap();
    }
    config.set_table("gradient", "").unwrap();
    *config.options_mut::<fb_steps::GradientStep>() = GradientTable::default();
    config.options_mut::<Mp2Step>().frozen_core = Some(frozen);
    config
}

/// The config over the run directory `fixture`, its SCF loaded.
fn loaded(fixture: &str, frozen: usize) -> Config {
    mp2_gradient(common::loaded(fixture, "[mp2]\n"), frozen)
}

/// The skew ammonium's config, its SCF run at the fixtures' tolerances,
/// unscreened, every electron correlated.
// FULL CHAIN: the gradient reference's skew ammonium has no run directory; its SCF runs at the fixtures' tolerances, 1e-12 Eh and a commutator of 1e-10, unscreened.
fn ammonium() -> Config {
    // The gradient's cases are closed shells and carry no multiplicity.
    let mut reference = case("nh4_ccpvdz");
    reference["multiplicity"] = 1.into();
    let mut config = common::reference_config(&reference, "mp2_gradient_");
    let scf = config.options_mut::<ScfStep>();
    (
        scf.max_iterations,
        scf.energy_tolerance,
        scf.commutator_tolerance,
    ) = (200, 1e-12, 1e-10);
    config.options_mut::<EriStep>().schwarz_threshold = 0.0;
    mp2_gradient(config, 0)
}

/// The calculation's plan of `config`, budgeted and run on the card.
// FULL CHAIN: the graph of a config its caller built: loaded from a run directory (`loaded`) for every case but the skew ammonium, which has none.
fn ran(config: Config) -> Plan<MainBus> {
    let executor = Executor::new(config.resources.host_task_threads);
    let plan = plan(MainBus::setup(config, Backing::Real).expect("setup")).expect("the plan");
    plan.budget(&executor).expect("the plan budgets");
    plan.execute(&executor).expect("the steps run");
    plan
}

/// The plan's gradient against the reference case `name`: every
/// component within [`REFERENCE_BAR`], the sum over the atoms within
/// [`SUM_BAR`] an axis.
fn check(name: &str, plan: &Plan<MainBus>) {
    let case = case(name);
    let g = plan.output(Mp2GradientStep);
    let reference: Vec<f64> = case["gradient"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect();
    assert_eq!(g.total().len(), reference.len(), "{name}: n_atom × 3");
    assert!(g.total().iter().all(|x| x.is_finite()), "{name}: finite");
    let off = common::max_abs_difference(g.total(), &reference);
    let n_atom = reference.len() / 3;
    let sums: Vec<f64> = (0..3)
        .map(|k| (0..n_atom).map(|a| g.total()[3 * a + k]).sum())
        .collect();
    println!(
        "{name}: largest {:.3e}, {off:.2e} off the Richardson reference; sums over atoms \
         {sums:?}; Z-vector residual {:.1e}",
        common::max_abs(&reference),
        g.response_residual()
    );
    assert!(off <= REFERENCE_BAR, "{name}: {off:e} off the reference");
    assert!(
        sums.iter().all(|s| s.abs() <= SUM_BAR),
        "{name}: the sum over atoms, {sums:?}"
    );
}

/// Water in cc-pVDZ at the skew geometry, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_gradient_matches_the_reference() {
    let _card = common::hold_the_card();
    check("h2o_ccpvdz", &ran(loaded("h2o_skew_ccpvdz", 0)));
}

/// Water in cc-pVDZ at the skew geometry, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_gradient_with_its_core_frozen_matches_the_reference() {
    let _card = common::hold_the_card();
    check("h2o_ccpvdz_fc", &ran(loaded("h2o_skew_ccpvdz", 1)));
}

/// The skew ammonium cation in cc-pVDZ, every electron correlated.
// FULL CHAIN: the gradient reference's skew ammonium has no run directory; its SCF runs here at the fixtures' tolerances.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammoniums_gradient_matches_the_reference() {
    let _card = common::hold_the_card();
    let plan = ran(ammonium());
    assert!(plan.output(ScfStep).converged(), "ammonium's SCF converges");
    check("nh4_ccpvdz", &plan);
}

/// Carbon monoxide in cc-pVTZ, f shells reached, both 1s cores frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxides_gradient_matches_the_reference() {
    let _card = common::hold_the_card();
    check("co_ccpvtz", &ran(loaded("co_ccpvtz", 2)));
}

/// `[gradient] terms` on water with its core frozen: the six terms by
/// name sum to the total within [`TERMS_BAR`], and the total is the
/// reference's.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_six_terms_sum_to_the_total() {
    let _card = common::hold_the_card();
    let mut config = loaded("h2o_skew_ccpvdz", 1);
    config.options_mut::<fb_steps::GradientStep>().terms = true;
    let plan = ran(config);
    let g = plan.output(Mp2GradientStep);
    let names: Vec<&str> = g.terms().map(|(name, _)| name).collect();
    assert_eq!(
        names,
        [
            "kinetic",
            "potential",
            "overlap",
            "coulomb",
            "exchange",
            "nuclear_repulsion"
        ]
    );
    let mut sum = vec![0.0; g.total().len()];
    for (_, term) in g.terms() {
        sum.iter_mut().zip(term).for_each(|(s, t)| *s += t);
    }
    let off = common::max_abs_difference(&sum, g.total());
    println!("terms: their sum {off:.1e} off the total");
    assert!(off <= TERMS_BAR, "the terms' sum, {off:e}");
    check("h2o_ccpvdz_fc", &plan);
}

/// The least `[eri] mem_per_gpu` that holds every call of the plan of
/// `config` on `gpus` GPUs, read from a dry setup: the build's and the J/K
/// pass's ([`EriStep::least_mem_per_gpu`]), `mp2_pairs`' transform, the
/// Lagrangian's two passes, the store's transforms, the Coulomb vector
/// and pass two at k = `n_mo`.
fn least_eri(config: &Config, gpus: usize) -> u64 {
    let bus = MainBus::setup(config.clone(), Backing::Dry).unwrap();
    let shared = bus.shared();
    let (d, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
    let frozen = shared.config.options::<Mp2Step>().frozen(d);
    let (n, o) = (d.n_ao, d.n_beta);
    let (a, v) = (o - frozen, n - o);
    [
        EriManager::transform_least(&d.eri, (a, v)).0,
        EriManager::lambda_least(&d.eri, (v, a)).0,
        EriManager::lambda_least(&d.eri, (a, v)).0,
        EriManager::transform_least(&d.eri, (n, o)).0,
        EriManager::coulomb_vector_least(&d.eri).0,
        EriManager::three_center_least(&d.eri, aux, (o, n), 2, gpus).0,
    ]
    .into_iter()
    .map(|bytes| bytes as u64)
    .fold(EriStep::least_mem_per_gpu(d, 2), u64::max)
}

/// Water with its core frozen at the narrowest batches, the least `[eri]
/// mem_per_gpu` (every row of B streamed) and the least `[mp2]
/// mem_per_gpu` (blocks of one orbital), and at the plain limits on two
/// logical GPUs of one card, each against the plain run within
/// [`PLACEMENT_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batches_and_two_gpus_give_the_plain_gradient() {
    let _card = common::hold_the_card();
    let plain = ran(loaded("h2o_skew_ccpvdz", 1));
    let want = plain.output(Mp2GradientStep).total().to_vec();
    let mut narrow = loaded("h2o_skew_ccpvdz", 1);
    narrow.options_mut::<EriStep>().mem_per_gpu = Some(least_eri(&narrow, 1));
    let (q, a, v) = {
        let d = &plain.bus().shared().dims;
        (d.eri.n_aux, d.n_beta - 1, d.n_ao - d.n_beta)
    };
    narrow.options_mut::<Mp2Step>().mem_per_gpu =
        Some(fb_mp2::DensityPhase::least_bytes(q, a, v) as u64);
    let mut two = loaded("h2o_skew_ccpvdz", 1);
    two.resources.devices = vec![0, 0];
    for (what, config) in [("the narrowest batches", narrow), ("two GPUs", two)] {
        let plan = ran(config);
        if what == "the narrowest batches" {
            let density = plan.output(Mp2DensityStep);
            assert!(density.block_width() == 1, "blocks of one orbital");
        }
        let out = plan.output(Mp2GradientStep);
        let g = out.total();
        let off = common::max_abs_difference(g, &want);
        println!(
            "{what}: pass two's batches of {} rows, {off:.1e} off the plain run",
            plan.output(Mp2DfGradientStep).aux_batch_width()
        );
        assert!(g.iter().all(|x| x.is_finite()), "{what}: finite");
        assert!(off <= PLACEMENT_BAR, "{what}: {off:e}");
    }
}

/// Needs two GPUs. Water with its core frozen on every visible device,
/// the plain limits, against the one-GPU run within [`PLACEMENT_BAR`]:
/// the Coulomb vector, the store's one-step scratch and the chain's
/// passes across real devices.
#[test]
#[ignore = "tier 5: needs two GPUs"]
fn tier5_every_device_gives_one_gpus_gradient() {
    let _card = common::hold_the_card();
    let n = fb_core_gpu::device::device_count().unwrap();
    assert!(n >= 2, "{n} devices");
    let one = ran(loaded("h2o_skew_ccpvdz", 1));
    let want = one.output(Mp2GradientStep).total().to_vec();
    let mut every = loaded("h2o_skew_ccpvdz", 1);
    every.resources.devices = (0..n).collect();
    let plan = ran(every);
    let out = plan.output(Mp2GradientStep);
    let g = out.total();
    let off = common::max_abs_difference(g, &want);
    println!("water on {n} devices: {off:.1e} off one GPU's gradient");
    assert!(g.iter().all(|x| x.is_finite()), "finite");
    assert!(off <= PLACEMENT_BAR, "{n} devices: {off:e}");
}

/// The bits of `a`.
fn bits(a: &[f64]) -> Vec<u64> {
    a.iter().map(|x| x.to_bits()).collect()
}

/// Water's `mp2_df_gradient` written, then loaded: the three-center term,
/// W, the fitted store and the batch width bitwise; the gradient after it
/// at [`PLACEMENT_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_loaded_mp2_df_gradient_gives_the_same_gradient() {
    let _card = common::hold_the_card();
    let (ran, loaded) = common::round_trip::<Mp2DfGradientStep>(
        &format!("{WATER}[mp2]\n[gradient]\n[mp2_df_gradient]\n"),
        Backing::Real,
        "mp2_gradient_device_df",
        &[
            "mp2_df_gradient.json",
            "mp2_three_center_gradient.npy",
            "mp2_metric_weight.npy",
            "mp2_fitted_store.npy",
        ],
    );
    let (a, b) = (
        ran.plan.output(Mp2DfGradientStep),
        loaded.plan.output(Mp2DfGradientStep),
    );
    assert_eq!(
        bits(b.three_center()),
        bits(a.three_center()),
        "the three-center term"
    );
    assert_eq!(bits(b.w()), bits(a.w()), "W");
    assert_eq!(bits(b.store()), bits(a.store()), "the fitted store");
    assert_eq!(b.aux_batch_width(), a.aux_batch_width(), "the batch width");
    let g = |run: &Run| run.plan.output(Mp2GradientStep).total().to_vec();
    let off = common::max_abs_difference(&g(&loaded), &g(&ran));
    println!("water, mp2_df_gradient loaded: its Output bitwise, the gradient {off:.1e} off");
    assert!(!off.is_nan() && off <= PLACEMENT_BAR, "{off:e}");
}

/// Water's `mp2_gradient` written, then loaded: the gradient and the two
/// residuals bitwise, no terms.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_mp2_gradient_round_trips_through_its_files() {
    let _card = common::hold_the_card();
    let (ran, loaded) = common::round_trip::<Mp2GradientStep>(
        &format!("{WATER}[mp2]\n[gradient]\n[mp2_gradient]\n"),
        Backing::Real,
        "mp2_gradient_device_gradient",
        &["gradient.json", "gradient.npy"],
    );
    let (a, b) = (
        ran.plan.output(Mp2GradientStep),
        loaded.plan.output(Mp2GradientStep),
    );
    assert_eq!(bits(b.total()), bits(a.total()), "the gradient");
    assert_eq!(b.residual().to_bits(), a.residual().to_bits(), "residual");
    assert_eq!(
        b.response_residual().to_bits(),
        a.response_residual().to_bits(),
        "the Z-vector's residual"
    );
    assert_eq!(b.terms().count(), 0, "no terms");
    println!("water, mp2_gradient loaded: its Output bitwise");
}
