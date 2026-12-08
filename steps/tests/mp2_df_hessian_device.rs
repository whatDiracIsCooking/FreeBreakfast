//! `mp2_df_hessian` on a card (tier 4, `docs/mp2_hessian.md`, "The
//! Hessian", "The bars"): the DF-MP2 Hessian's explicit part through
//! `calculation = "mp2_hessian"`'s own plan, against the dense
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

use fb_steps::{Calculation, Config, EriStep, Mp2DfHessianStep};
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

/// The skew water's config under `calculation = "mp2_hessian"`, its SCF
/// loaded, `frozen` orbitals out of the correlation.
fn water(frozen: usize) -> Config {
    common::mp2_hessian(
        common::loaded("h2o_skew_ccpvdz", Calculation::Hessian),
        frozen,
    )
}

/// The explicit part, every electron correlated and oxygen's 1s frozen,
/// each within [`REFERENCE_BAR`] of the dense script's largest element;
/// each of its eight terms finite.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn waters_explicit_part_matches_the_dense_script() {
    let _card = common::hold_the_card();
    for frozen in [0, 1] {
        let plan = common::planned_and_run(water(frozen));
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

/// Water with its core frozen at the least `[eri] mem_per_gpu` that holds
/// every call (every row of B streamed, the cross terms' column batches at
/// the narrowest that limit gives), and at the
/// plain limits on two logical GPUs of one card, each against the plain
/// run within [`PLACEMENT_BAR`] of its largest element.
///
/// Slow (`docs/testing.md`, "Slow cases"): the calculation's chain three
/// times; `waters_explicit_part_matches_the_dense_script` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_narrowest_batches_and_two_gpus_give_the_plain_explicit_part() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let plain = common::planned_and_run(water(1));
    let want = plain.output(Mp2DfHessianStep).total().to_vec();
    let largest = common::max_abs(&want);
    let mut narrow = water(1);
    narrow.options_mut::<EriStep>().mem_per_gpu = Some(common::mp2_hessian_least_eri(&narrow, 1));
    let mut two = water(1);
    two.resources.devices = vec![0, 0];
    for (what, config) in [("the narrowest batches", narrow), ("two GPUs", two)] {
        let plan = common::planned_and_run(config);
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
