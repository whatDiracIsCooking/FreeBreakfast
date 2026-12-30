//! The closed-shell DF-CCSD iteration on a card (tier 4, `docs/ccsd.md`,
//! "The bars"): `fb_cc::ccsd::iteration::iterate` on one GPU over each
//! case's committed MO store and orbital energies (`tests/common`'s
//! `ccsd_store`, `eom_mo_store_reference.py`'s CCSD rows, the tree's own
//! fitted tensor in the committed SCF's orbitals; `tests/common`'s
//! `ccsd` runs it), its MP2 and CCSD
//! correlation energies and the total against PySCF's `cc.rccsd.RCCSD`
//! over the SCF's own fit, `tests/data/ccsd.json` (`ccsd_reference.py`);
//! and the iteration's refusal at `max_iterations`. `fb-steps`'
//! `tests/device/ccsd_device.rs` keeps the all-electron water's chain run,
//! carbon monoxide's cc-pVTZ case and the placements. Each runs at the `ccsd` step's widest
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

#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::use_debug,
    reason = "a test binary"
)]
#![expect(
    clippy::disallowed_macros,
    reason = "a test builds its amplitudes on the plain heap: the harness allocates, not a step's body"
)]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

mod common;

use common::{ccsd, ccsd_case};

/// The bar against PySCF, hartree.
const BAR: f64 = 1e-9;

/// The case `name` of `ccsd.json` over the CCSD row `row`, held to
/// PySCF's three energies at [`BAR`].
fn check(name: &str, row: &str) {
    let case = ccsd_case(name);
    let (ended, scf, _) = ccsd(row, &case, 100);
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
    let (ended, ..) = ccsd("ccsd_h2o_ccpvdz", &ccsd_case("h2o_ccpvdz_fc"), 3);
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
