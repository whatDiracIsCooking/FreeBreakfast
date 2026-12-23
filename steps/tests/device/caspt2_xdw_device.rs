//! `[caspt2] multistate = "xdw"` on a card (tier 4), the step as a
//! wrapper (`docs/step.md`, "What the steps crate tests"): one chain run
//! through [`fb_steps::run`], from the run's own DF-RHF through an SA-2
//! `[casscf]` at dynamic weights, β = 3, to the oracle's
//! `caspt2/h2o_skew_631g_cas44_sa2_dw` at ζ = 50, `xdw_caspt2_dw.toml`'s
//! form, by `caspt2_xms_device.rs`' `chain_is_the_oracles`, whose module
//! doc has the bar, 1e-10 hartree, and its analysis: the dynamic weights
//! are the roots' energies' function, quadratic in the reference's error
//! as the energies are, and XDW's ω reads H_ĨĨ, linear in it. And
//! `caspt2.json`'s round trip at XDW (`docs/step_files.md`, "The
//! round-trip tests"), its multistate answer with it.

use crate::caspt2_xms_device::chain_is_the_oracles;
use crate::common;

use fb_core_gpu::budget::Backing;
use fb_steps::Caspt2Step;

/// `caspt2.json` through [`common::round_trip`] on water's SA-2 CAS(4,4)
/// in 6-31G at XDW, ζ = 5: the loading run's states and energies the
/// writing run's, bitwise, since the record holds each number in its
/// shortest round-trip form.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn the_multistate_record_round_trips() {
    let text = "[casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n[molecule]\nxyz = \"h2o.xyz\"\n\
                [basis]\nname = \"6-31g\"\n[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[caspt2]\n\
                multistate = \"xdw\"\nzeta = 5.0\n";
    let (ran, loaded) =
        common::round_trip::<Caspt2Step>(text, Backing::Real, "caspt2_xdw", &["caspt2.json"]);
    let (a, b) = (ran.plan.output(Caspt2Step), loaded.plan.output(Caspt2Step));
    assert_eq!(a.results().len(), 2);
    assert_eq!(a.results(), b.results());
    assert_eq!(a.multistate_energies(), b.multistate_energies());
    assert_eq!(a.multistate_energies().map(<[f64]>::len), Some(2));
}

/// `xdw_caspt2_dw.toml`'s form: XDW at ζ = 50 over the dynamic weights.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case is the chain's own DF-RHF and dynamically weighted
// SA-CASSCF reaching the oracle's reference; in 6-31G they are under a
// second a run.
fn xdw_over_the_dynamic_casscf_is_the_oracles() {
    chain_is_the_oracles(
        "h2o_skew_631g_cas44_sa2_dw",
        "dynamic_weights_beta = 3.0\n",
        ("xdw50", "multistate = \"xdw\"\nzeta = 50.0\n"),
    );
}
