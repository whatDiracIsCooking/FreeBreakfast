//! `[ccsd]` on a card (tier 4, `docs/ccsd.md`, "The bars"): the
//! closed-shell DF-CCSD energy against PySCF's `cc.rccsd.RCCSD` over the
//! SCF's own fit, `fb-cc`'s `tests/data/ccsd.json` (written by its
//! `ccsd_reference.py` over the tree's own basis documents), by the chain
//! for the all-electron water and for carbon monoxide, whose cc-pVTZ MO
//! store `fb-cc` does not carry; water's energy at the least
//! `[ccsd] mem_per_gpu` and on two logical GPUs against the widest
//! one-GPU run; and the amplitudes' round trip. The frozen-core water's
//! and the ammonium's cases and the refusal at `max_iterations` are
//! `fb-cc`'s `tests/ccsd_device.rs`, over the iteration itself (#3645). Each case loads its SCF
//! from the case's committed run directory (`common::loaded`), converged
//! to 1e-12 Eh and a commutator of 1e-10, and runs the chain to
//! `mo_store` and `ccsd` with `energy_tolerance` 1e-11 and
//! `amplitude_tolerance` 1e-9.
//!
//! **The bars, by analysis, one run.**
//!
//! - **Against PySCF, 1e-9 Eh** on the MP2 and CCSD correlation energies
//!   and the total. The SCF's orbital error, near 1e-10 Eh through the
//!   correlation energy's first-order dependence on the orbitals, and the
//!   two codes' stopping points, each near 1e-11 Eh in the energy at
//!   these tolerances, sum to near 1e-10; the bar is ten times that.
//! - **Between placements, 1e-10 Eh**, the run at the least `mem_per_gpu`
//!   (the narrowest blocks and batches it allows, `B̃_vv` streamed through
//!   the residual phase) against the widest. A placement reassociates
//!   sums inside an iteration converged to 1e-11 Eh, so the two stopping
//!   points differ near that; the bar is ten times it. No bitwise check.
//! - **Between GPU counts, 1e-10 Eh**, two logical GPUs of one card
//!   against one at the same `mem_per_gpu`: each slice is one task's and
//!   the host sums by index, so only the deal differs; the placements'
//!   bar.
//! - **The round trip, exactly**: `ccsd.json` and the amplitudes written,
//!   then loaded by a second run with no iteration, its energy the first's
//!   bit for bit.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's own configs and host reads, outside any step's body"
)]

use crate::common;

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{CcsdStep, Config, Run, ScfStep, run};
use serde_json::Value;

/// The bar against PySCF, hartree.
const BAR: f64 = 1e-9;
/// The bar between two placements or GPU counts of one calculation,
/// hartree.
const PLACEMENT_BAR: f64 = 1e-10;

/// `fb-cc`'s `ccsd.json`, from this test's data (a steps test reads a
/// method crate's data, never the reverse).
const CCSD: &str = "../../../cc/gpu/tests/data/ccsd.json";

/// The case `name` of `ccsd.json`.
fn case(name: &str) -> Value {
    let text = std::fs::read_to_string(common::data(CCSD)).unwrap();
    let all: Value = serde_json::from_str(&text).unwrap();
    (all["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
        .clone()
}

/// The CCSD over the run directory `fixture`, its SCF loaded, `frozen`
/// orbitals frozen, at the cases' tolerances.
fn ccsd(fixture: &str, frozen: usize) -> Config {
    let mut config = common::loaded(fixture, "[ccsd]\n");
    let options = config.options_mut::<CcsdStep>();
    options.frozen_core = Some(frozen);
    options.energy_tolerance = 1e-11;
    options.amplitude_tolerance = 1e-9;
    config
}

/// `config` run on the card, timed.
fn ran(config: Config) -> Run {
    let start = std::time::Instant::now();
    let run = run(config, Backing::Real).expect("the CCSD calculation runs");
    {
        let out = run.plan.output(CcsdStep);
        let ([dress, ladder, residual], [lad_res, res_res]) = out.widths();
        println!(
            "{} iterations in {:.1?}; dress batches of {dress}, ladder blocks of {ladder} \
             (B_vv resident: {lad_res}), residual blocks of {residual} (B_vv resident: \
             {res_res})",
            out.iterations(),
            start.elapsed()
        );
    }
    run
}

/// The reference case `name`, held to PySCF's three energies at [`BAR`].
fn check(name: &str) {
    let _card = common::hold_the_card();
    let case = case(name);
    let frozen = case["frozen"].as_u64().unwrap() as usize;
    let run = ran(ccsd(case["run"].as_str().unwrap(), frozen));
    let dims = &run.plan.bus().shared().dims;
    assert_eq!(dims.eri.n_aux as u64, case["naux"].as_u64().unwrap());
    let out = run.plan.output(CcsdStep);
    assert_eq!(out.frozen(), frozen);
    println!(
        "{name}: E_scf {:.12} against {:.12}",
        run.plan.output(ScfStep).energy(),
        case["scf_energy"].as_f64().unwrap()
    );
    for (what, got, key) in [
        ("E_corr(MP2)", out.mp2_correlation(), "e_mp2"),
        ("E_corr", out.correlation(), "e_corr"),
        ("E", out.energy(), "e_total"),
    ] {
        let want = case[key].as_f64().unwrap();
        let miss = (got - want).abs();
        println!("{name} {what}: {got:.12} against {want:.12}, {miss:.1e}");
        assert!(miss <= BAR, "{name} {what}: {got} against {want}");
    }
}

/// Water in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_all_electrons_matches_pyscf() {
    check("h2o_ccpvdz");
}

/// Carbon monoxide in cc-pVTZ, both 1s cores frozen.
///
/// Slow (#4103): `water_with_all_electrons_matches_pyscf` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxide_with_its_cores_frozen_matches_pyscf() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    check("co_ccpvtz");
}

/// Water's CCSD, every electron correlated, at `limit` on `devices`.
fn water(limit: Option<u64>, devices: &[i32]) -> (f64, Run) {
    let mut config = ccsd("h2o_ccpvdz", 0);
    config.options_mut::<CcsdStep>().mem_per_gpu = limit;
    config.resources.devices = devices.to_vec();
    let run = ran(config);
    let found = run.plan.output(CcsdStep).correlation();
    (found, run)
}

/// The least `[ccsd] mem_per_gpu` water's plan takes, by bisection over
/// dry budgets: the setup's refusal below it.
fn least() -> u64 {
    let takes = |limit: u64| {
        let mut config = ccsd("h2o_ccpvdz", 0);
        config.options_mut::<CcsdStep>().mem_per_gpu = Some(limit);
        config.output = None;
        run(config, Backing::Dry).is_ok()
    };
    let (mut lo, mut hi) = (0u64, 1u64 << 31);
    assert!(takes(hi), "2 GiB holds water");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if takes(mid) { hi = mid } else { lo = mid }
    }
    hi
}

/// `found` against `widest` at [`PLACEMENT_BAR`].
fn same(what: &str, found: f64, widest: f64) {
    let miss = (found - widest).abs();
    println!("{what}: E_corr {found:.14}, {miss:.1e} from the widest");
    assert!(miss <= PLACEMENT_BAR, "{what}: {miss:e}");
}

/// Water at the least `mem_per_gpu`, its phases at the narrowest the
/// grant allows and `B̃_vv` streamed through the residual phase, against
/// the widest run, every phase in one block and `B̃_vv` resident.
///
/// Slow (#4103): `water_with_all_electrons_matches_pyscf` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_least_grant_gives_the_widest_runs_energy() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    let (widest, run) = water(None, &[0]);
    let (_, resident) = run.plan.output(CcsdStep).widths();
    assert_eq!(resident, [true, true], "B_vv resident in the widest run");
    let least = least();
    let (found, run) = water(Some(least), &[0]);
    let ([dress, ladder, residual], resident) = run.plan.output(CcsdStep).widths();
    println!("[ccsd] mem_per_gpu = {least}: widths {dress}, {ladder}, {residual}, {resident:?}");
    assert!(
        !resident[1] && residual == 1,
        "the residual phase at its least"
    );
    same("the least grant", found, widest);
}

/// Water on two logical GPUs of one card against one, at the same
/// `mem_per_gpu`: the widest's and the least's.
///
/// Slow (#4250, `docs/testing.md`, "Slow cases"): four CCSDs, 1.8 s on the
/// gfx1200; `water_with_all_electrons_matches_pyscf` is its family's
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn two_logical_gpus_give_one_gpus_energy() {
    if common::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let _card = common::hold_the_card();
    for limit in [None, Some(least())] {
        let (one, _) = water(limit, &[0]);
        let (two, _) = water(limit, &[0, 0]);
        same(&format!("two logical GPUs at {limit:?}"), two, one);
    }
}

/// The amplitudes written, then loaded by a second run, `input` the
/// first's output: no iteration, and every energy and amplitude the
/// first's bit for bit.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_amplitudes_round_trip_with_no_iteration() {
    let _card = common::hold_the_card();
    let mut config = ccsd("h2o_ccpvdz", 1);
    config.options_mut::<CcsdStep>().write = Some(true);
    config.output = Some(common::fresh_output("ccsd_written"));
    let first = ran(config);
    let dir = first.plan.bus().shared().config.output.clone().unwrap();
    let mut config = ccsd("h2o_ccpvdz", 1);
    config.input = Some(dir);
    config.options_mut::<CcsdStep>().load = true;
    config.output = Some(common::fresh_output("ccsd_loaded"));
    let second = run(config, Backing::Real).expect("the load runs");
    assert!(second.loaded("ccsd"), "the amplitudes are the files'");
    let (a, b) = (first.plan.output(CcsdStep), second.plan.output(CcsdStep));
    assert_eq!(b.iterations(), a.iterations(), "the record's count");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a.t1()), bits(b.t1()));
    assert_eq!(bits(a.t2()), bits(b.t2()));
    for (x, y) in [
        (a.energy(), b.energy()),
        (a.correlation(), b.correlation()),
        (a.mp2_correlation(), b.mp2_correlation()),
    ] {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}
