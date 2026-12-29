//! The SCF over the conventional ERI on a card (tier 4), `[eri] mode =
//! "conventional"`: water's RHF and the water cation's ROHF doublet in
//! cc-pVDZ, from the SAD guess through [`fb_steps::run`], against PySCF's
//! exact (non-DF) RHF and ROHF over the same basis document and geometry,
//! `tests/data/conventional_scf.json`, written by
//! `tests/data/conventional_scf_reference.py` at `conv_tol = 1e-12`,
//! `conv_tol_grad = 1e-10`; on one GPU and on two logical GPUs sharing the
//! card. The cation is `df_rohf.json`'s, the case `rohf_device.rs` runs
//! over the fitted integrals.
//!
//! **The bars, by analysis, one run.** The energy: `|E - E_ref| <= 1e-9`
//! hartree. Both energies are stationary in the orbital rotations the
//! residual measures, so the convergence error is second order in
//! `‖e‖ < 1e-7`; the slabs are PySCF's `int2e_sph` to 1e-10 of their
//! largest element and the screen at its default 1e-12 drops at most 1.5
//! times that from an element (`fb-integrals`' build tests), a few 1e-11
//! hartree through a density of norm a few. Every orbital energy:
//! `|ε - ε_ref| <= 1e-6` hartree, `rohf_device.rs`'s bar and analysis. On
//! the same runs: the manager holds `X` exactly when the plan has an open
//! shell, and the metric holds nothing.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_integrals::conventional::Slab;
use fb_steps::{Eri, EriStep, MetricStep, ScfStep, ScfTable, run};

use common::{ENERGY_BAR, max_abs_difference};

/// The orbital energy bar, hartree.
const EPSILON_BAR: f64 = 1e-6;

/// The case `name` of `tests/data/conventional_scf.json`.
fn case(name: &str) -> serde_json::Value {
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(common::data("conventional_scf.json")).unwrap(),
    )
    .unwrap();
    json["scf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"))
        .clone()
}

/// The case `name` run on `devices` and held to the bars.
fn matches_pyscf(name: &str, devices: &[i32]) {
    let _card = common::hold_the_card();
    let case = case(name);
    let mut config = common::reference_config(&case, "conventional_");
    config.resources.devices = devices.to_vec();
    let run = run(config, Backing::Real).expect("the chain runs");
    let dims = &run.plan.bus().shared().dims;
    let n_alpha = case["n_alpha"].as_u64().unwrap() as usize;
    let n_beta = case["n_beta"].as_u64().unwrap() as usize;
    assert_eq!((dims.n_alpha, dims.n_beta), (n_alpha, n_beta), "{name}");
    let Eri::Conventional(manager) = &*run.plan.output(EriStep) else {
        panic!("{name}: the conventional manager");
    };
    assert_eq!(
        manager.holds(Slab::X),
        n_alpha > n_beta,
        "{name}: X exactly when the plan has an open shell"
    );
    assert!(run.plan.output(MetricStep).gpus().is_empty(), "no metric");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged(), "{name}: converged");
    let want = case["energy"].as_f64().unwrap();
    let mo: Vec<f64> = (case["mo_energies"].as_array().unwrap().iter())
        .map(|x| x.as_f64().unwrap())
        .collect();
    let miss = (scf.energy() - want).abs();
    let eps_miss = max_abs_difference(scf.epsilon(), &mo);
    println!(
        "{name} on {devices:?}: E = {:.12} against {want:.12}, |ΔE| = {miss:.1e}, max |Δε| = \
         {eps_miss:.1e}, {} iterations, ‖e‖ = {:.1e}",
        scf.energy(),
        scf.iterations(),
        scf.residual()
    );
    assert!(miss <= ENERGY_BAR, "{name}: |ΔE| = {miss:e}");
    assert_eq!(scf.epsilon().len(), mo.len(), "{name}: n_ao");
    assert!(eps_miss <= EPSILON_BAR, "{name}: max |Δε| = {eps_miss:e}");
    assert!(scf.residual() < ScfTable::default().commutator_tolerance);
}

/// Water's closed shell: `G` alone.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_rhf_is_pyscfs_exact_rhf() {
    matches_pyscf("h2o_ccpvdz", &[0]);
}

/// The water cation's doublet: `G` and `X`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cations_rohf_is_pyscfs_exact_rohf() {
    matches_pyscf("h2o_cation_ccpvdz", &[0]);
}

/// Both on two logical GPUs of one card: each GPU's rows built and its
/// fragments reduced onto gpu0, the same energies at the same bars.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn both_on_two_gpus_are_pyscfs() {
    matches_pyscf("h2o_ccpvdz", &[0, 0]);
    matches_pyscf("h2o_cation_ccpvdz", &[0, 0]);
}

/// With `[eri] fp32_copy`, water's RHF and the cation's ROHF over the
/// mode take their first turns by the fp32 pass, `scf`'s switch rule as
/// the density-fitted mode's (`[scf] fp32_until` at its default 1e-3,
/// `[scf] max_fp32_iterations` at 20), and converge to the energy of the
/// same run without the key within [`ENERGY_BAR`], 1e-9 hartree: the
/// loop is never declared converged on an fp32 turn, so both energies are
/// the fp64 loop's at a residual under 1e-7, second order in it. The
/// switch comes by the bar, before the cap: the fp32 pass's error is at
/// most `γ_{n_pp + 2} ≈ 1.8e-5` of each element's terms' magnitudes
/// (`fb-integrals`' `build_tests.rs`), so the residual's fp32 floor is
/// under the bar. Without the key no turn is fp32.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_fp32_early_iterations_give_the_fp64_energies() {
    let _card = common::hold_the_card();
    for name in ["h2o_ccpvdz", "h2o_cation_ccpvdz"] {
        let config = |fp32: bool| {
            let mut config = common::reference_config(&case(name), "conventional_");
            config.resources.devices = vec![0];
            config.options_mut::<EriStep>().fp32_copy = fp32;
            config
        };
        let plain = run(config(false), Backing::Real).expect("the chain runs");
        let plain = plain.plan.output(ScfStep);
        let mixed = run(config(true), Backing::Real).expect("the chain runs");
        let mixed = mixed.plan.output(ScfStep);
        assert!(plain.converged() && mixed.converged(), "{name}: converged");
        let (fp32, n) = (mixed.fp32_iterations(), mixed.iterations());
        let miss = (mixed.energy() - plain.energy()).abs();
        println!(
            "{name}: {fp32} fp32 and {} fp64 iterations against {} fp64 alone; E = {:.12}, \
             |E - fp64 run| = {miss:.1e}",
            n - fp32,
            plain.iterations(),
            mixed.energy()
        );
        assert_eq!(
            plain.fp32_iterations(),
            0,
            "{name}: no fp32 turn without the key"
        );
        let cap = ScfTable::default().max_fp32_iterations;
        assert!(0 < fp32 && fp32 < n, "{name}: {fp32} fp32 turns of {n}");
        assert!(fp32 < cap, "{name}: switched by the bar, {fp32} fp32 turns");
        assert!(miss <= ENERGY_BAR, "{name}: |E - fp64 run| = {miss:e}");
    }
}
