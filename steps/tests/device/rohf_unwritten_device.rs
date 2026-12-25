//! ROHF with `[scf] write = false` on a card (tier 4): an open shell that
//! writes nothing keeps no staging for its effective Fock matrix
//! (`fb_scf::layout`'s `staged`, 0), and its loop publishes C, ε and D
//! without it. The water cation's doublet in cc-pVDZ over cc-pVDZ-JKFIT
//! against PySCF's ROHF over the same documents (`tests/data/df_rohf.json`,
//! as `rohf_device.rs`), at [`common::ENERGY_BAR`].

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_steps::{ScfStep, run};

use common::ENERGY_BAR;

/// The water cation, writing nothing: converged to PySCF's energy.
///
/// Slow: `rohf_device.rs`' `the_water_cations_doublet_matches_pyscfs` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_writing_nothing_matches_pyscfs() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("df_rohf.json")).unwrap())
            .unwrap();
    let case = json["df_rohf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "h2o_cation_ccpvdz")
        .expect("the water cation is in the reference");
    let mut config = common::reference_config(case, "");
    config.options_mut::<ScfStep>().write = Some(false);
    let run = run(config, Backing::Real).expect("the chain runs");
    let scf = run.plan.output(ScfStep);
    let want = case["energy"].as_f64().unwrap();
    println!(
        "E = {:.12} against {want:.12}, {} iterations",
        scf.energy(),
        scf.iterations()
    );
    assert!(scf.converged());
    assert!((scf.energy() - want).abs() < ENERGY_BAR, "{}", scf.energy());
}
