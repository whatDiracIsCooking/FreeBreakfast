//! `mp2_hessian_response` on a card (tier 4, `docs/mp2_hessian.md`, "The
//! Hessian", "The bars"): the DF-MP2 Hessian's response part through
//! `[mp2]` with `[hessian]`'s own plan, `hessian_response` keeping
//! its whole stacks for it.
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
//!   same arithmetic but for the order of the sums. The narrowest buffer
//!   holds no run at P's factors whole, so the derivative J/K at P takes
//!   their columns in blocks there, its K terms summed block by block.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs, outside any step's body"
)]

use crate::common;

use fb_core_gpu::flow::Bus;
use fb_steps::{
    Config, EriManager, EriStep, HessianResponseStep, Mp2HessianAmplitudesStep,
    Mp2HessianResponseStep,
};
use serde_json::Value;

/// The response part against the dense script's, of its largest element.
const PART_BAR: f64 = 1e-9;
/// A placement against the plain run, of the largest element.
const PLACEMENT_BAR: f64 = 1e-10;

/// The skew water's config under `[mp2]` with `[hessian]`, its SCF
/// loaded, `frozen` orbitals out of the correlation, `[hessian]` at the
/// tight CPHF.
fn water(frozen: usize) -> Config {
    let config = common::mp2_hessian(common::loaded("h2o_skew_ccpvdz", "[hessian]\n"), frozen);
    assert_eq!(
        config.options::<fb_steps::HessianResponseStep>().tolerance,
        Some(common::TIGHT_CPHF)
    );
    config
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
///
/// Slow (#4103): `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_response_part_matches_the_dense_script_and_sums_symmetric() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    for frozen in [0, 1] {
        let plan = common::planned_and_run(water(frozen));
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

/// Water with its core frozen at one atom a batch and the narrowest
/// buffer (the least `[eri] mem_per_gpu`), and at the plain limits on two
/// logical GPUs of one card, each against the plain run within
/// [`PLACEMENT_BAR`] of the largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain three times;
/// `mp2_hessian_device.rs`' `waters_hessian_matches_the_reference`, the
/// total over every part, is its family's representative (#4103).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn one_atom_a_batch_and_two_gpus_give_the_plain_response_part() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let plain = common::planned_and_run(water(1));
    assert_eq!(plain.output(HessianResponseStep).atoms(), 3);
    let want = plain.output(Mp2HessianResponseStep).total().to_vec();
    let mut narrow = water(1);
    narrow.options_mut::<EriStep>().mem_per_gpu = Some(common::mp2_hessian_least_eri(&narrow, 1));
    let mut two = water(1);
    two.resources.devices = vec![0, 0];
    for (what, config) in [("one atom a batch", narrow), ("two GPUs", two)] {
        let plan = common::planned_and_run(config);
        if what == "one atom a batch" {
            // The buffer holds no run of one atom at P's factors whole,
            // so the derivative J/K at P takes their columns in blocks.
            let shared = plan.bus().shared();
            let (d, aux) = (&shared.dims, shared.aux.as_ref().unwrap());
            let whole = EriManager::jk_derivative_least(&d.eri, aux, 2 * d.n_ao, 1).0 as u64;
            let limit = shared.config.options::<EriStep>().mem_per_gpu.unwrap();
            assert!(limit < whole, "{limit} holds P's factors whole, {whole}");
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
