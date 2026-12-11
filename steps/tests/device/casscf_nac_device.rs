//! `[casscf]` with `[nac]` on a card (tier 4): `fb-mcscf`'s
//! `casscf_nac.json` through [`fb_steps::run`], the chain from the run's
//! own DF-RHF over the file's geometry, cc-pVDZ and cc-pVDZ-JKFIT to the
//! CASSCF, `casscf_response`, `casscf_df_gradient` and `casscf_nac`,
//! against PySCF's `nac.sacasscf` over the same aux set and the tree's
//! basis JSON (`docs/casscf_gradient.md`, "The coupling", "The bars").
//!
//! **The bars, by analysis, one run.**
//! - **The skew H₂CO SA-3 CAS(4,3) at equal weights** from the RHF,
//!   frontier, pairs (0, 1) and (1, 2): the numerator h_IJ, the CSF term
//!   and the total against the file's, each to 1e-8 of the total's largest
//!   element, the loop's first-order bar (the CASSCF's ‖g‖ under
//!   [`CONV_TOL_GRAD`]; the gap-scaled Z-vector's residual is under it).
//!   Each is up to the one sign s_I s_J the two roots' phases carry: the
//!   run's orbitals are its own RHF's, whose signs are not PySCF's, so the
//!   reference's CI sign rule cannot be applied to its CI. The sign is
//!   taken from h_IJ's overlap with the file's and held for the CSF term
//!   and the total, so the CSF term's sign against the numerator's is
//!   checked, not fitted. The roots' energies against the file's at 1e-9
//!   first (second order in ‖g‖).
//! - **d_IJ = −d_JI**: the (1, 0) total against minus the (0, 1) one to
//!   1e-9 of its largest, two runs in one process, each its own Z-vector
//!   at the scaled tolerance. Each is taken in the file's phases, its sign
//!   from its own h_IJ (h_IJ = h_JI): two runs need not share their roots'
//!   phases, and on the card they did not.
//! - **At (0.5, 0.3, 0.2)**, started from the file's orbitals and signed
//!   CI through `[casscf] start = "input"`: d·d_IJ for the pairs (0, 1),
//!   (0, 2) and (1, 2) along the file's direction against its overlap
//!   difference, within twice that pair's recorded error estimate. Each
//!   root's phase is the file's by the sign of its CI vector's overlap
//!   with the file's, which the orbitals, carried from the file's, make a
//!   number near ±1 (held above 0.99 in magnitude first).
//! - Each run's Z-vector true residual under `[casscf] response_tolerance`
//!   (the default 1e-10) times the gap in [1e-2, 1] hartree.
//!
//! The pair (1, 2) and the unequal weights are slow cases, which return at
//! once under `FREE_BREAKFAST_FAST_TESTS` (`docs/testing.md`, "Slow
//! cases"). The four combinations of `mult_ediff` and `use_etfs` are held
//! to the file's on the host (`casscf::gradient::nac`'s unit test), from
//! its numerator and CSF term.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_core_gpu::device::fast_tests;
use fb_steps::{CasscfNacStep, Config, Run, run};

/// The numerator, the CSF term and the total, of the total's largest.
const COUPLING_BAR: f64 = 1e-8;
/// d_IJ against −d_JI, of the total's largest.
const ANTISYMMETRY_BAR: f64 = 1e-9;
/// The roots' energies against the file's, hartree.
const ENERGY_BAR: f64 = 1e-9;
/// `[casscf] conv_tol_grad`: the coupling is first order in it.
const CONV_TOL_GRAD: f64 = 1e-9;
/// `[casscf] response_tolerance`'s default, before the gap scaling.
const RESPONSE_TOLERANCE: f64 = 1e-10;
/// A root's CI overlap with the file's, in magnitude, at the file's start.
const OVERLAP_FLOOR: f64 = 0.99;

/// `fb-mcscf`'s `casscf_nac.json` case `name`.
fn case(name: &str) -> serde_json::Value {
    let path = data().join("casscf_nac.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone();
    assert_eq!(case["aux_basis"]["name"], "cc-pVDZ-JKFIT", "{name}");
    case
}

/// `fb-mcscf`'s test data.
fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data")
}

/// An `n_atom × 3` array of rows, flattened at `3 A + k`.
fn rows(v: &serde_json::Value) -> Vec<f64> {
    (v.as_array().unwrap().iter())
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The largest |a_i − b_i|.
fn off(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b)).fold(0.0_f64, |l, (x, y)| l.max((x - y).abs()))
}

/// The largest |a_i|.
fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |l, x| l.max(x.abs()))
}

/// `case`'s CAS(4,3) at its weights, `[nac] states = states`, from the
/// run's own RHF or, with `input`, that directory's `[casscf] start`; its
/// output into `output` where given.
// FULL CHAIN: the file's geometries have no committed run directory, and
// the CASSCF's start is the run's own SCF or the file's orbitals.
fn coupling(
    case: &serde_json::Value,
    states: [usize; 2],
    input: Option<&Path>,
    output: Option<&Path>,
) -> Run {
    let name = case["name"].as_str().unwrap();
    let reference = serde_json::json!({
        "name": name,
        "atoms": case["atoms"],
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    });
    let mut config: Config = common::reference_config(&reference, "casscf_nac_");
    let weights: Vec<String> = (case["weights"].as_array().unwrap().iter())
        .map(ToString::to_string)
        .collect();
    let start = input.map_or("", |_| "start = \"input\"\n");
    let casscf = format!(
        "ncas = {}\nnelecas = {}\nnroots = {}\nweights = [{}]\n{start}conv_tol = 1e-12\n\
         conv_tol_grad = {CONV_TOL_GRAD:e}\n",
        case["ncas"],
        case["nelecas"],
        weights.len(),
        weights.join(", ")
    );
    config.set_table("casscf", &casscf).unwrap();
    config
        .set_table(
            "scf",
            "energy_tolerance = 1e-12\ncommutator_tolerance = 1e-10\n",
        )
        .unwrap();
    config
        .set_table("nac", &format!("states = [{}, {}]\n", states[0], states[1]))
        .unwrap();
    config.input = input.map(Path::to_path_buf);
    config.output = output.map(Path::to_path_buf);
    let ran = run(config, Backing::Real).expect("the chain runs");
    let ((e_bra, e_ket), (residual, products)) = {
        let out = ran.plan.output(CasscfNacStep);
        (out.energies(), out.response())
    };
    let gap = e_ket - e_bra;
    println!(
        "{name} {states:?}: E = ({e_bra:.12}, {e_ket:.12}), gap {gap:.6}, Z-vector residual \
         {residual:.1e} in {products} products"
    );
    for (root, e) in [(states[0], e_bra), (states[1], e_ket)] {
        let want = case["energies"][root].as_f64().unwrap();
        let miss = (e - want).abs();
        assert!(miss <= ENERGY_BAR, "{name} root {root}: |dE| = {miss:e}");
    }
    let tolerance = RESPONSE_TOLERANCE * gap.abs().clamp(1e-2, 1.0);
    assert!(residual <= tolerance, "{name} {states:?}: the residual");
    ran
}

/// The skew SA-3's pair (bra, ket) at equal weights against the file's,
/// up to the sign h_IJ's overlap with the file's gives; the run's total in
/// the file's phases, that sign times it.
fn matches_pyscf(bra: usize, ket: usize) -> Vec<f64> {
    let case = case("h2co_skew_ccpvdz_sa3");
    let ran = coupling(&case, [bra, ket], None, None);
    let out = ran.plan.output(CasscfNacStep);
    let want = (case["couplings"].as_array().unwrap().iter())
        .find(|c| c["bra"] == bra && c["ket"] == ket)
        .expect("the pair");
    let (h, csf, total) = (rows(&want["h"]), rows(&want["csf"]), rows(&want["total"]));
    let dot: f64 = out.numerator().iter().zip(&h).map(|(x, y)| x * y).sum();
    let sign = dot.signum();
    let size = largest(&total);
    for (what, got, want) in [
        ("the numerator", out.numerator(), &h),
        ("the CSF term", out.csf(), &csf),
        ("the total", out.total(), &total),
    ] {
        let signed: Vec<f64> = got.iter().map(|x| sign * x).collect();
        let miss = off(&signed, want);
        println!(
            "({bra}, {ket}) at s_I s_J = {sign}: {what:13} off {miss:.2e} (max {:.2e}, the \
             total's {size:.2e})",
            largest(want)
        );
        assert!(
            miss <= COUPLING_BAR * size,
            "({bra}, {ket}): {what} is off by {miss:e}"
        );
    }
    out.total().iter().map(|x| sign * x).collect()
}

/// The skew H₂CO SA-3 at equal weights from the RHF: (0, 1) against
/// PySCF's, and (1, 0) against minus it.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_coupling_matches_pyscfs_and_is_antisymmetric() {
    let forward = matches_pyscf(0, 1);
    let backward = matches_pyscf(1, 0);
    let minus: Vec<f64> = forward.iter().map(|x| -x).collect();
    let miss = off(&backward, &minus);
    println!("d_10 + d_01: {miss:.2e} (max {:.2e})", largest(&forward));
    assert!(miss <= ANTISYMMETRY_BAR * largest(&forward), "d_10 = −d_01");
}

/// The skew H₂CO SA-3 at equal weights from the RHF: (1, 2) against
/// PySCF's. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn skew_formaldehyde_upper_pair_matches_pyscfs() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    matches_pyscf(1, 2);
}

/// The skew SA-3 at (0.5, 0.3, 0.2) from the file's orbitals and signed
/// CI: each pair's d·d_IJ against the overlap difference, each root's
/// phase the file's by its CI's overlap with the file's. Slow.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn unequal_weights_match_the_overlap_difference() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let case = case("h2co_skew_ccpvdz_sa3_unequal");
    assert_eq!(case["weights"], serde_json::json!([0.5, 0.3, 0.2]));
    let c = fb_io::npy::read_npy(&data().join(case["arrays"]["c"].as_str().unwrap())).unwrap();
    // The CI, root r's 3 × 3 (α by β strings) row-major, the column r of
    // `dim × nroots`: `fci.direct_spin1`'s layout.
    let file_ci: Vec<Vec<f64>> = (case["ci"].as_array().unwrap().iter())
        .map(|root| {
            (root.as_array().unwrap().iter())
                .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
                .collect()
        })
        .collect();
    let dim = file_ci[0].len();
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let input = tmp.join("casscf_nac_unequal_start");
    std::fs::create_dir_all(&input).unwrap();
    fb_io::npy::write_npy(&input.join("casscf_orbitals.npy"), &c.shape, &c.data).unwrap();
    let flat: Vec<f64> = file_ci.concat();
    fb_io::npy::write_npy(&input.join("casscf_ci.npy"), &[dim, file_ci.len()], &flat).unwrap();
    let along = rows(&case["direction"]);
    for (bra, ket) in [(0, 1), (0, 2), (1, 2)] {
        let output = tmp.join(format!("casscf_nac_unequal_{bra}{ket}"));
        let _ = std::fs::remove_dir_all(&output);
        let ran = coupling(&case, [bra, ket], Some(&input), Some(&output));
        let out = ran.plan.output(CasscfNacStep);
        let ci = fb_io::npy::read_npy(&output.join("casscf_ci.npy")).unwrap();
        let phase = |root: usize| {
            let got = &ci.data[root * dim..(root + 1) * dim];
            let overlap: f64 = got.iter().zip(&file_ci[root]).map(|(x, y)| x * y).sum();
            println!("root {root}: the CI's overlap with the file's {overlap:.6}");
            assert!(overlap.abs() >= OVERLAP_FLOOR, "root {root}'s overlap");
            overlap.signum()
        };
        let sign = phase(bra) * phase(ket);
        let directional: f64 = sign
            * out
                .total()
                .iter()
                .zip(&along)
                .map(|(d, v)| d * v)
                .sum::<f64>();
        let want = (case["couplings"].as_array().unwrap().iter())
            .find(|c| c["bra"] == bra && c["ket"] == ket)
            .expect("the pair");
        let (value, estimate) = (
            want["directional"].as_f64().unwrap(),
            want["error_estimate"].as_f64().unwrap(),
        );
        let miss = (directional - value).abs();
        println!(
            "({bra}, {ket}): d·d_IJ = {directional:.10}, the difference's {value:.10}, off \
             {miss:.2e} (bar {:.2e})",
            2.0 * estimate
        );
        assert!(miss <= 2.0 * estimate, "({bra}, {ket}): d·d_IJ");
    }
}
