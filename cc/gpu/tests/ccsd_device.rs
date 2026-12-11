//! The closed-shell DF-CCSD iteration on a card (tier 4, `docs/ccsd.md`,
//! "The bars"): `fb_cc::ccsd::iteration::iterate` on one GPU over each
//! case's committed MO store and orbital energies (`tests/common`'s
//! `ccsd_store`, `eom_mo_store_reference.py`'s CCSD rows, the tree's own
//! fitted tensor in the committed SCF's orbitals), its MP2 and CCSD
//! correlation energies and the total against PySCF's `cc.rccsd.RCCSD`
//! over the SCF's own fit, `tests/data/ccsd.json` (`ccsd_reference.py`);
//! and the iteration's refusal at `max_iterations`. Moved from `fb-steps`'
//! `tests/device/ccsd_device.rs` (#3645), each case under its name there;
//! the all-electron water's chain run, carbon monoxide's cc-pVTZ case and
//! the placements stay there. Each runs at the `ccsd` step's widest
//! default cut, `energy_tolerance` 1e-11 and `amplitude_tolerance` 1e-9.
//!
//! **The bar, by analysis, one run: 1e-9 Eh** on the MP2 and CCSD
//! correlation energies and the total, the step's. The SCF's orbital
//! error, near 1e-10 Eh through the correlation energy's first-order
//! dependence on the orbitals, and the two codes' stopping points, each
//! near 1e-11 Eh in the energy at these tolerances, sum to near 1e-10;
//! the bar is ten times that. The store is the one the chain builds at
//! those orbitals, written to the file by the binary as the MO store step
//! holds it, so nothing of the bar is the fixture's.

#![allow(
    clippy::disallowed_macros,
    reason = "a test builds its amplitudes on the plain heap: the harness allocates, not a step's body"
)]

mod common;

use common::{ccsd_case, ccsd_store};
use fb_cc::ccsd::iteration::{self, Context, Converged, Cut, Work, carve, carve_gpu0, tenants};
use fb_core::error_handling::Result;
use fb_core_gpu::budget::{Backing, Caps, Kind, Ledger};
use fb_core_gpu::device::{ForkStream, GpuResources};
use serde_json::Value;

/// The bar against PySCF, hartree.
const BAR: f64 = 1e-9;
/// The `ccsd` step's default DIIS ring (`[ccsd] diis_space`).
const SPACE: usize = 8;

/// The iteration over the CCSD row `row`'s store at `ccsd.json`'s case
/// `case`'s dimensions, stopped at `max_iterations`, on GPU 0 of card 0,
/// at the widest default cut: its result and the row's E_scf.
fn iterate(row: &str, case: &Value, max_iterations: usize) -> (Result<Converged>, f64) {
    fb_core_gpu::check_library().unwrap();
    fb_cc::check_library().unwrap();
    fb_recipes::check_library().unwrap();
    let (store, eps, scf) = ccsd_store(row);
    let n = |key: &str| case[key].as_u64().unwrap() as usize;
    let (f, o, v, q) = (n("frozen"), n("nocc"), n("nvir"), n("naux"));
    assert_eq!(eps.len(), f + o + v, "{row}: the orbitals");
    assert_eq!(store[1].len(), q * v * (f + o), "{row}: (ai|Q)");
    let cut = Cut::extents(q, (f, o, v)).expect("within 32 bits");
    let phases = cut.phases(cut.wide()).unwrap();
    let t = tenants(&cut, &phases, SPACE);

    let devices = vec![0];
    let caps = Caps::read(&devices, &[None], None, Backing::Real).unwrap();
    let ledger = Ledger::new(caps, Backing::Real, devices, false);
    let budget = ledger.budget("ccsd");
    let mut work = Work::budget(Work::lens(&cut, &phases, 1), &budget);
    budget.scratch(0, Kind::Device, t.device.bytes());
    budget.scratch(0, Kind::Pinned, t.pinned.bytes());
    ledger.finish(&["ccsd"], &[vec![]]).unwrap();
    let lease = ledger.lease("ccsd");
    let mut on = [carve(&lease, 0, tenants(&cut, &phases, SPACE))];
    let mut zero = carve_gpu0(&lease, t);

    let guard = GpuResources::new(0, 0);
    let mut gpu = guard.lock().unwrap();
    let ring = ForkStream::new(0);
    let ctx = Context {
        cut,
        phases,
        eps: &eps,
        store: [&store[0], &store[1], &store[2]],
    };
    let (mut t1, mut t2) = (vec![0.0; cut.o * cut.v], vec![0.0; cut.l2()]);
    let ended = iteration::iterate(
        &ctx,
        (&mut [&mut *gpu], &[&ring]),
        (&mut on, &mut zero),
        &mut work,
        (&mut t1, &mut t2),
        &iteration::Options {
            energy_tolerance: 1e-11,
            amplitude_tolerance: 1e-9,
            max_iterations,
            diis_space: SPACE,
        },
    );
    (ended, scf)
}

/// The case `name` of `ccsd.json` over the CCSD row `row`, held to
/// PySCF's three energies at [`BAR`].
fn check(name: &str, row: &str) {
    let case = ccsd_case(name);
    let (ended, scf) = iterate(row, &case, 100);
    let ended = ended.expect("the iteration converges");
    println!(
        "{name}: {} iterations; E_scf {scf:.12} against {:.12}",
        ended.iterations,
        case["scf_energy"].as_f64().unwrap()
    );
    for (what, got, key) in [
        ("E_corr(MP2)", ended.mp2, "e_mp2"),
        ("E_corr", ended.correlation, "e_corr"),
        ("E", scf + ended.correlation, "e_total"),
    ] {
        let want = case[key].as_f64().unwrap();
        let miss = (got - want).abs();
        println!("{name} {what}: {got:.12} against {want:.12}, {miss:.1e}");
        assert!(miss <= BAR, "{name} {what}: {got} against {want}");
    }
}

/// Water in cc-pVDZ, oxygen's 1s frozen.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_with_its_core_frozen_matches_pyscf() {
    check("h2o_ccpvdz_fc", "ccsd_h2o_ccpvdz");
}

/// The ammonium cation in cc-pVDZ, every electron correlated.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonium_with_all_electrons_matches_pyscf() {
    check("nh4_ccpvdz", "ccsd_nh4_ccpvdz");
}

/// Water stopped at `max_iterations = 3`, short of its tolerances: a
/// `Numerical` error naming the key and the last `|dE|` and `|dt|`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_run_at_max_iterations_is_an_error_naming_the_last_two() {
    let (ended, _) = iterate("ccsd_h2o_ccpvdz", &ccsd_case("h2o_ccpvdz_fc"), 3);
    let Err(error) = ended else {
        panic!("three turns do not converge water");
    };
    println!("{error}");
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::Numerical,
        "{error}"
    );
    for part in [
        "[ccsd] max_iterations = 3",
        "the last |dE| = ",
        "and |dt| = ",
    ] {
        assert!(error.message.contains(part), "{part}: {error}");
    }
}
