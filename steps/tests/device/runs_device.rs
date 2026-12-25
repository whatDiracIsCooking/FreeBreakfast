//! The committed run directories under `tests/data/runs` against the tree
//! that loads them (tier 4): one case per fixture, each an SCF over the
//! fixture's config seeded from its `orbitals.npy`
//! ([`common::stale`]) and, where the directory holds the CCSD's
//! amplitudes, the CCSD iterated afresh from the loaded SCF
//! ([`common::stale_ccsd`]), or where it holds the CASSCF's files, the
//! CASSCF restarted from them in the seeded SCF's run
//! ([`common::stale_casscf`]); and a planted stale fixture of each kind
//! that the same checks refuse. A downstream step's device cases load
//! their upstream from these (`docs/testing.md`, "The steps' tests"), so a
//! change to the basis sets, the integrals, the SCF, the CCSD or the
//! CASSCF that moves
//! a fixture's files fails here, naming the command that writes it again,
//! before it moves a reference case's numbers through a load.
//!
//! **The bars, one run, by analysis.** The seeded SCF's first build's
//! residual within [`common::SEEDED_RESIDUAL_FACTOR`], 10, times the
//! fixture's own `commutator_tolerance`: the fixture's SCF stopped at a
//! build under that tolerance under the same config, and its orbitals'
//! build is one step on from it, plus the rebuild's rounding (the
//! constant's doc). The iterations the seeded loop takes are printed, not
//! judged: where the plain Roothaan step amplifies the residual, as at
//! `fecl6_ccpvdz_accd`'s small gap, the loop takes several builds from a
//! sound fixture. The energy within [`common::ENERGY_BAR`], 1e-9 Eh, of the
//! `scf.json` it read: two converged energies of one config. A stale
//! fixture's orbitals are not this tree's stationary point, and its first
//! build's residual is first order in their distance from it.
//!
//! **The CCSD's bars.** Within [`common::ENERGY_BAR`] of `ccsd.json`'s
//! energy and [`common::AMPLITUDE_BAR`], 1e-8, of its amplitudes in each
//! element: the fresh CCSD runs the fixture's own `[ccsd]` table, the
//! update stopped at 1e-10 in 2-norm, from the same SCF's bytes, so two
//! runs of it meet the fixed point within a few times that. The CCSD
//! takes no seed, so the guard iterates from the MP2 start: a CCSD's
//! card time per fixture, against one per case that loads it.
//!
//! **The CASSCF's bars.** At most [`common::RESTART_MACRO_ITERATIONS`],
//! 2: the fixture's CASSCF converged to ‖g‖ < 1e-10 under the
//! same `[casscf]` table, so the first macro iteration from its orbitals
//! and CI reproduces its energy, and the loop's energy test needs a second
//! to compare it with. The energy within [`common::ENERGY_BAR`] of
//! `casscf.json`'s; the CI within [`common::CI_BAR`], 1e-9, of
//! `casscf_ci.npy` in each element, each root up to its sign: first order
//! in ‖g‖, held under 1e-10 at both ends. The CI is only the restart's
//! first guess, so a moved coefficient need not reach the iterations (on
//! the gfx1200 the planted one took 5) and never reaches the energy; the
//! written CI's comparison finds it whatever the loop does. One run holds the
//! SCF's check and the CASSCF's, the SCF seeded as the SCF's guard seeds
//! it.
//!
//! The planted fixture is the skew water's, one orbital coefficient moved
//! by 1e-3: its density is then off the stationary point at first order,
//! so the seeded first build's residual is far past the bar, and the check
//! says so.
//! An ordinary assertion on the check's answer, not a trip case.
//!
//! NaN-filled, under the allocation record every test binary of the steps
//! installs (`tests/common`).

#![allow(
    clippy::disallowed_macros,
    reason = "a test's paths and host reads, outside any step's body"
)]

use crate::common;

/// The fixture `case` holds against the tree: its SCF, its CCSD where
/// the directory holds the amplitudes, and its CASSCF where it holds the
/// CASSCF's files.
fn holds(case: &str) {
    let _card = common::hold_the_card();
    let dir = common::runs().join(case);
    // A CASSCF's check seeds the SCF in its own run, and holds it too.
    let scf = if dir.join("casscf.json").is_file() {
        common::stale_casscf(case, &dir)
    } else {
        common::stale(case, &dir)
    };
    if let Some(why) = scf {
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

/// Formaldehyde's SA-2 CAS(4e,3o) at equal weights,
/// `casscf_gradient.json`'s `h2co_ccpvdz_sa2`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn formaldehyde_with_its_sa2_casscf_holds() {
    holds("h2co_ccpvdz_sa2");
}

/// The skew formaldehyde's SA-3 CAS(4e,3o) at equal weights,
/// `casscf_nac.json`'s `h2co_skew_ccpvdz_sa3`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_skew_formaldehyde_with_its_sa3_casscf_holds() {
    holds("h2co_skew_ccpvdz_sa3");
}

/// The H₈ ring's SA-3 CAS(6e,4o) in STO-3G at equal weights,
/// `qd_nevpt2_gradient/`'s `h8_ring_sto3g_sa3` and `qd_nevpt2.json`'s
/// `h8_ring_sto3g_sa3_polished`.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_h8_ring_with_its_sa3_casscf_holds() {
    holds("h8_ring_sto3g_sa3");
}

/// H₂N–B's SA-2 CAS(4e,3o) in STO-3G at equal weights, `fb-mcscf`'s
/// `nevpt2_hessian/h2nb_sto3g_sa2.json`. A slow case: only the QD
/// Hessian's slow cases read it (`docs/testing.md`, "Slow cases");
/// `the_h8_ring_with_its_sa3_casscf_holds` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn h2nb_with_its_sa2_casscf_holds() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    holds("h2nb_sto3g_sa2");
}

/// The skew formaldehyde's SA-3 CAS(4e,3o) at weights (0.5, 0.3, 0.2),
/// `fb-mcscf`'s QD cubic point. A slow case: only
/// `qd_nevpt2_coupling_pairs_device.rs`'s slow case reads it;
/// `the_skew_formaldehyde_with_its_sa3_casscf_holds` is its fast
/// representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_weighted_skew_formaldehyde_holds() {
    if fb_core::testing::fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    holds("h2co_skew_ccpvdz_sa3_weighted");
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

/// The skew water in cc-pVDZ, `hessian.json`'s `h2o`, and its CAS(4,4),
/// `nevpt2_gradient.json`'s.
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
    if fb_core::testing::fast_tests() {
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

/// High-spin [FeCl₆]³⁻, ROHF, `fecl6_rohf.json`'s.
///
/// Slow (`docs/testing.md`, "Slow cases"): a sextet iron complex's SCF;
/// `the_skew_water_in_cc_pvdz_holds` is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_iron_chloride_trianion_holds() {
    if fb_core::testing::fast_tests() {
        return;
    }
    holds("fecl6_ccpvdz_accd");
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
    if fb_core::testing::fast_tests() {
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
    if fb_core::testing::fast_tests() {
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

/// Formaldehyde's SA-2 CASSCF fixture with its CI's largest coefficient moved
/// by 1e-3, copied into a directory of its own with the SCF's files: the
/// restart re-converges the CI from it, so the check finds the file's CI
/// off the tree's and says how to write it again.
///
/// Slow (`docs/testing.md`, "Slow cases"): it checks the guard's machinery,
/// not a fixture, so the nightly runs it;
/// `formaldehyde_with_its_sa2_casscf_holds` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_planted_stale_casscf_is_found() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let _card = common::hold_the_card();
    let case = "h2co_ccpvdz_sa2";
    let from = common::runs().join(case);
    let dir = common::fresh_output("runs_planted_stale_casscf");
    std::fs::create_dir(&dir).unwrap();
    for file in [
        "scf.json",
        "orbitals.npy",
        "orbital_energies.npy",
        "casscf.json",
        "casscf_orbitals.npy",
        "casscf_orbital_energies.npy",
        "casscf_rdm1.npy",
    ] {
        std::fs::copy(from.join(file), dir.join(file)).unwrap();
    }
    let mut ci = fb_io::npy::read_npy(&from.join("casscf_ci.npy")).unwrap();
    let at = (0..ci.data.len())
        .max_by(|&a, &b| ci.data[a].abs().total_cmp(&ci.data[b].abs()))
        .unwrap();
    ci.data[at] += 1e-3;
    fb_io::npy::write_npy(&dir.join("casscf_ci.npy"), &ci.shape, &ci.data).unwrap();
    let why = common::stale_casscf(case, &dir).expect("a moved CI coefficient is stale");
    println!("{why}");
    assert!(why.contains(&common::rewrite_command(case)), "{why}");
}
