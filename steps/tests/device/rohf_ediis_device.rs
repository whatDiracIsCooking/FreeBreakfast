//! `[scf] accelerator = "ediis+cdiis"` at an open shell on a card (tier
//! 4): the water cation's doublet and triplet CH₂, cc-pVDZ over
//! cc-pVDZ-JKFIT, from the SAD guess through [`fb_steps::run`], against
//! PySCF's DF-ROHF over the same documents and geometries,
//! `tests/data/df_rohf.json`, the reference `rohf_device.rs` holds the
//! default loop to (its provenance inside).
//!
//! **The bar, by analysis, one run.** `|E - E_ref| <= 1e-9` hartree,
//! `rohf_device.rs`'s: the option moves how the loop gets to the stationary
//! point, not the point, and the loop stops on the same tolerances, so the
//! convergence error is second order in `‖e‖ < 1e-7` and what is left is
//! the fitted integrals' agreement with PySCF's, about 1e-10 hartree. The
//! SAD start's residual is above `ediis_above`, so the first turns' steps
//! are EDIIS's alone over the spin densities and Fock matrices
//! (`ScfStep`'s module doc, "EDIIS at an open shell"); the run converges
//! on CDIIS's below `cdiis_below`. NaN-filled, so a half that reads a
//! column before it is filed fails here.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_scf::Accelerator;
use fb_steps::{ScfStep, ScfTable, run};

use common::ENERGY_BAR;

/// The case `name` of `tests/data/df_rohf.json`, run with the option on the
/// card and held to the bar.
fn converges_to_pyscf_with_ediis(name: &str) {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(common::data("df_rohf.json")).unwrap())
            .unwrap();
    let case = json["df_rohf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("{name} is in the reference"));
    let reference = case["energy"].as_f64().unwrap();
    let mut config = common::reference_config(case, "ediis_");
    config.options_mut::<ScfStep>().accelerator = Accelerator::EdiisCdiis;
    let run = run(config, Backing::Real).expect("the chain runs");
    let scf = run.plan.output(ScfStep);
    assert!(scf.converged(), "{name}: converged");
    let miss = (scf.energy() - reference).abs();
    println!(
        "{name}, ediis+cdiis: E = {:.12} against {reference:.12}, |ΔE| = {miss:.1e}, {} \
         iterations, ‖e‖ = {:.1e}",
        scf.energy(),
        scf.iterations(),
        scf.residual()
    );
    assert!(miss <= ENERGY_BAR, "{name}: |ΔE| = {miss:e}");
    assert!(scf.residual() < ScfTable::default().commutator_tolerance);
}

/// H₂O⁺, a doublet: one open orbital, the spin densities differing by it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_converges_with_ediis_to_pyscfs_energy() {
    converges_to_pyscf_with_ediis("h2o_cation_ccpvdz");
}

/// CH₂, a triplet: two open orbitals, so Dα and Dβ differ by a rank-2
/// block.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_triplet_methylene_converges_with_ediis_to_pyscfs_energy() {
    converges_to_pyscf_with_ediis("ch2_ccpvdz");
}
