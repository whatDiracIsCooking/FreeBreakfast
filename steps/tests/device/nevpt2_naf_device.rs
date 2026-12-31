//! `[nevpt2] naf_threshold` on a card (tier 4, `docs/nevpt2.md`, "Natural
//! auxiliary functions"): the H₈ ring's SA3 in STO-3G / cc-pVDZ-JKFIT, its
//! SCF and CASSCF loaded (`common::loaded`), PC, so no class depends on how
//! a degenerate pair of virtuals is split.
//!
//! **The bar, by analysis, one run**: a projection that keeps every
//! function rotates the auxiliary index of every block by one orthogonal
//! matrix, so each fitted integral moves by its gemm's rounding, about
//! 1e-15 hartree, and the energies by that through the metrics' solves. One
//! that drops eigenvalues under [`NULL`] moves an integral by at most their
//! sum, under 1e-10 hartree: the ring's 8 orbitals make 36 pairs, so W has
//! at most 36 eigenvalues that are not zero, and those between the zeros'
//! rounding and [`NULL`] sum to at most 36 of it.

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{Nevpt2Step, Run, run};

use crate::common;

/// The energies' bar against the whole set's, hartree (the module doc).
const BAR: f64 = 1e-10;
/// A threshold over the rounding of W's zeros and under what moves the
/// energies by [`BAR`], hartree.
const NULL: f64 = 1e-12;

/// The run of the ring at the `[nevpt2]` keys `keys`.
fn ring(keys: &str) -> fb_core::error_handling::Result<Run> {
    let tables = format!("[casscf]\nncas = 4\nnelecas = 6\nnroots = 3\n[nevpt2]\n{keys}");
    run(common::loaded("h8_ring_sto3g_sa3", &tables), Backing::Real)
}

/// Every energy the run holds: the roots' totals, their classes and, with
/// QD, the states'.
fn energies(keys: &str) -> Vec<f64> {
    let ran = ring(keys).expect("the chain runs");
    let out = ran.plan.output(Nevpt2Step);
    let mut all = out.energies();
    all.extend((0..3).flat_map(|r| out.class_energies(r).to_vec()));
    all.extend(out.qd_energies().unwrap_or_default());
    all
}

/// QD and state-specific, whose blocks are built and projected again for
/// each root: at 0 and at [`NULL`], which drops W's null space, every
/// energy is the whole set's; at 1e-2 one is not, so the key reaches the
/// walks.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn dropping_no_weight_leaves_every_energy() {
    for qd in ["quasi_degenerate = true\n", ""] {
        let whole = energies(qd);
        let miss = |t: f64| {
            (energies(&format!("{qd}naf_threshold = {t:e}\n")).iter())
                .zip(&whole)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
        };
        for t in [0.0, NULL] {
            let miss = miss(t);
            println!("{qd:?} at {t:e}: |d| {miss:.1e} hartree");
            assert!(miss <= BAR, "{qd:?} at {t:e}: |d| = {miss:e}");
        }
        let miss = miss(1e-2);
        println!("{qd:?} at 1e-2: |d| {miss:.1e} hartree");
        assert!(miss > 1e3 * BAR, "a real cut moves an energy: {miss:e}");
    }
}

/// A threshold over every eigenvalue is the step's `InvalidConfig`, naming
/// the key.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_threshold_that_keeps_nothing_is_refused_naming_the_key() {
    let Err(error) = ring("naf_threshold = 1e6\n") else {
        panic!("a threshold over every eigenvalue is refused")
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    assert!(error.message.contains("[nevpt2] naf_threshold"), "{error}");
}

/// The record of a projected energy says its threshold, and a load refuses
/// it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_projected_record_says_so_and_is_not_loaded() {
    let tables =
        |keys: &str| format!("[casscf]\nncas = 4\nnelecas = 6\nnroots = 3\n[nevpt2]\n{keys}");
    let mut config = common::loaded("h8_ring_sto3g_sa3", &tables("naf_threshold = 1e-3\n"));
    let input = config.input.clone().expect("the fixture's directory");
    let dir = common::fresh_output("nevpt2_naf");
    config.output = Some(dir.clone());
    let ran = run(config, Backing::Real).expect("the chain runs");
    ran.write().expect("the record is written");
    let text = std::fs::read_to_string(dir.join("nevpt2.json")).unwrap();
    let record: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(record["naf_threshold"], 1e-3, "{record}");
    for entry in std::fs::read_dir(input).unwrap() {
        let from = entry.unwrap().path();
        std::fs::copy(&from, dir.join(from.file_name().unwrap())).unwrap();
    }
    let mut config = common::loaded("h8_ring_sto3g_sa3", &tables("load = true\n"));
    config.input = Some(dir);
    let Err(error) = run(config, Backing::Real) else {
        panic!("a projected record is refused by a load")
    };
    println!("{error}");
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
    for name in ["[nevpt2] load = true", "nevpt2.json", "naf_threshold"] {
        assert!(error.message.contains(name), "{name}: {error}");
    }
}
