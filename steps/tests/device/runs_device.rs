//! The committed run directories under `tests/data/runs` against the tree
//! that loads them (tier 4): one case per fixture, each an SCF over the
//! fixture's config seeded from its `orbitals.npy`
//! ([`common::stale`]) and, where the directory holds the CCSD's
//! amplitudes, the CCSD iterated afresh from the loaded SCF
//! ([`common::stale_ccsd`]); and a planted stale fixture of each kind
//! that the same checks refuse. A downstream step's device cases load
//! their upstream from these (`docs/testing.md`, "The steps' tests"), so a
//! change to the basis sets, the integrals, the SCF or the CCSD that moves
//! a fixture's files fails here, naming the command that writes it again,
//! before it moves a reference case's numbers through a load.
//!
//! **The bars, one run, by analysis.** At most
//! [`common::SEEDED_ITERATIONS`], 2: the fixtures' SCF converged to a
//! commutator of 1e-10 under the same config, so the first build from its
//! orbitals reproduces its energy, and the loop's energy test, 1e-12 Eh
//! between two builds, needs the second to compare it with; an open shell
//! seeded from C takes 2 as well (`docs/step_files.md`, "The guess's
//! paths"). The energy within [`common::ENERGY_BAR`], 1e-9 Eh, of the
//! `scf.json` it read: two converged energies of one config. A stale
//! fixture's orbitals are not this tree's stationary point, and the loop
//! needs more builds to reach it.
//!
//! **The CCSD's bars.** Within [`common::ENERGY_BAR`] of `ccsd.json`'s
//! energy and [`common::AMPLITUDE_BAR`], 1e-8, of its amplitudes in each
//! element: the fresh CCSD runs the fixture's own `[ccsd]` table, the
//! update stopped at 1e-10 in 2-norm, from the same SCF's bytes, so two
//! runs of it meet the fixed point within a few times that. The CCSD
//! takes no seed, so the guard iterates from the MP2 start: a CCSD's
//! card time per fixture, against one per case that loads it.
//!
//! The planted fixture is the skew water's, one orbital coefficient moved
//! by 1e-3: its density is then off the stationary point at first order,
//! so the seeded loop takes more than two builds, and the check says so.
//! An ordinary assertion on the check's answer, not a trip case.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's paths and host reads, outside any step's body"
)]

use crate::common;

/// The fixture `case` holds against the tree: its SCF, and its CCSD where
/// the directory holds the amplitudes.
fn holds(case: &str) {
    let _card = common::hold_the_card();
    let dir = common::runs().join(case);
    if let Some(why) = common::stale(case, &dir) {
        panic!("{why}");
    }
    if dir.join("ccsd_t1.npy").is_file()
        && let Some(why) = common::stale_ccsd(case, &dir)
    {
        panic!("{why}");
    }
}

/// Water in cc-pVDZ / cc-pVDZ-JKFIT, `gradient.json`'s, and its CCSD
/// with every electron, `ccsd.json`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_holds() {
    holds("h2o_ccpvdz");
}

/// The same water's SCF and its CCSD with oxygen's 1s frozen,
/// `ccsd_gradient.json`'s `h2o_ccpvdz_fc`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvdz_with_its_core_frozen_holds() {
    holds("h2o_ccpvdz_fc");
}

/// The ammonium cation, `gradient.json`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonium_in_cc_pvdz_holds() {
    holds("nh4_ccpvdz");
}

/// The distorted water, `gradient.json`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn distorted_water_in_cc_pvdz_holds() {
    holds("h2o_distorted_ccpvdz");
}

/// Water over cc-pVDZ-acCD-6-6, `gradient.json`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_over_cc_pvdz_accd_holds() {
    holds("h2o_ccpvdz_accd");
}

/// Water in cc-pVTZ / cc-pVTZ-JKFIT, `gradient.json`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pvtz_holds() {
    holds("h2o_ccpvtz");
}

/// Carbon monoxide in cc-pVTZ / cc-pVTZ-JKFIT, `mp2.json`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn carbon_monoxide_in_cc_pvtz_holds() {
    holds("co_ccpvtz");
}

/// Water in cc-pCVDZ / cc-pCVDZ-acCD-6-6, `mp2.json`'s all-electron case.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_in_cc_pcvdz_holds() {
    holds("h2o_ccpcvdz_accd");
}

/// The skew water in cc-pVDZ, `hessian.json`'s `h2o`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_in_cc_pvdz_holds() {
    holds("h2o_skew_ccpvdz");
}

/// The skew formaldehyde, `hessian.json`'s `h2co`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehyde_holds() {
    holds("h2co_skew_ccpvdz");
}

/// The skew water in cc-pVTZ, `hessian.json`'s `h2o_tz`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_water_in_cc_pvtz_holds() {
    holds("h2o_skew_ccpvtz");
}

/// The skew ZnH₂ in cc-pVTZ / cc-pVTZ-acCD-6-6, `gradient.json`'s
/// `znh2_ccpvtz_accd` and `hessian.json`'s `znh2_tz`.
///
/// Slow (`docs/testing.md`, "Slow cases"): the run directory's gradient and
/// Hessian over the larger sets; `the_skew_water_in_cc_pvdz_holds` is its
/// family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_zinc_hydride_in_cc_pvtz_holds() {
    if common::fast_tests() {
        return;
    }
    holds("znh2_ccpvtz_accd");
}

/// Water at its minimum, `frequencies.json`'s `h2o`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn water_at_its_minimum_holds() {
    holds("h2o_minimum_ccpvdz");
}

/// The water cation's doublet, ROHF, `localization_rohf.json`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_water_cation_holds() {
    holds("h2o_cation_ccpvdz");
}

/// Triplet CH₂, ROHF, `localization_rohf.json`'s.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn triplet_methylene_holds() {
    holds("ch2_ccpvdz");
}

/// The skew water's fixture with one orbital coefficient moved by 1e-3,
/// copied into a directory of its own: the check finds it stale and says
/// how to write it again.
///
/// Slow (`docs/testing.md`, "Slow cases"): it checks the guard's machinery,
/// not a fixture, so the nightly runs it;
/// `the_skew_water_in_cc_pvdz_holds` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_planted_stale_fixture_is_found() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let case = "h2o_skew_ccpvdz";
    let from = common::runs().join(case);
    let dir = common::fresh_output("runs_planted_stale");
    std::fs::create_dir(&dir).unwrap();
    for file in ["scf.json", "orbital_energies.npy"] {
        std::fs::copy(from.join(file), dir.join(file)).unwrap();
    }
    let mut c = fb_io::npy::read_npy(&from.join("orbitals.npy")).unwrap();
    // The first occupied orbital's largest coefficient, oxygen's 1s.
    let n = c.shape[0];
    let at = (0..n)
        .max_by(|&a, &b| c.data[a].abs().total_cmp(&c.data[b].abs()))
        .unwrap();
    c.data[at] += 1e-3;
    fb_io::npy::write_npy(&dir.join("orbitals.npy"), &c.shape, &c.data).unwrap();
    let why = common::stale(case, &dir).expect("a moved coefficient is stale");
    println!("{why}");
    assert!(why.contains(&common::rewrite_command(case)), "{why}");
}

/// Water's CCSD fixture with t2's largest element moved by 1e-3, copied
/// into a directory of its own with the SCF's files: the check finds it
/// stale and says how to write it again.
///
/// Slow (`docs/testing.md`, "Slow cases"): it checks the guard's machinery,
/// not a fixture, so the nightly runs it; `water_in_cc_pvdz_holds` is its
/// fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_planted_stale_ccsd_is_found() {
    if common::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let case = "h2o_ccpvdz";
    let from = common::runs().join(case);
    let dir = common::fresh_output("runs_planted_stale_ccsd");
    std::fs::create_dir(&dir).unwrap();
    for file in [
        "scf.json",
        "orbitals.npy",
        "orbital_energies.npy",
        "ccsd.json",
        "ccsd_t1.npy",
    ] {
        std::fs::copy(from.join(file), dir.join(file)).unwrap();
    }
    let path = from.join("ccsd_t2.npy");
    let shape = fb_io::npy::read_npy_shape(&path).unwrap();
    let mut t2 = vec![0.0; shape.iter().product()];
    fb_io::npy::read_npy_c_into(&path, &shape, &mut t2).unwrap();
    let at = (0..t2.len())
        .max_by(|&a, &b| t2[a].abs().total_cmp(&t2[b].abs()))
        .unwrap();
    t2[at] += 1e-3;
    fb_io::npy::write_npy_c(&dir.join("ccsd_t2.npy"), &shape, &t2).unwrap();
    let why = common::stale_ccsd(case, &dir).expect("a moved amplitude is stale");
    println!("{why}");
    assert!(why.contains(&common::rewrite_command(case)), "{why}");
}
