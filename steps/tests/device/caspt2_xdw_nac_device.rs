//! `[nac]` beside `[caspt2] multistate = "xdw"`, at ζ = 50, and `"rms"` on
//! a card (tier 4, `docs/caspt2_gradient.md`, "The coupling", "XDW and
//! RMS"), from the config on skewed H₂CO (cc-pVDZ / cc-pVDZ-JKFIT, CAS(4,3),
//! three roots) at the real shift of 0.2: both at equal weights, XDW at
//! β = 3. Every case is a slow one.
//!
//! **The bars** are [`super::caspt2_nac_device`]'s: h_PQ against the
//! committed differences of each form's own H_eff, and d^XMS against those
//! of U; the fold, whose d^XMS joins past each state's own z^c, against the
//! pieces' sum; and the swapped pair.

use std::marker::PhantomData;
use std::path::Path;

use fb_core::testing::{fast_tests, max_abs_diff};
use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2, Caspt2ResponseStep, Casscf, Config, Gradient, Nac, Run, run};

use super::caspt2_gradient_device::{RESPONSE_FILES, document, hold, reference};
use super::caspt2_nac_device::{are_the_differences, over};
use super::caspt2_nac_dynamic_device::{
    coupling, is_minus_the_swapped, read, signs, the_fold_is_the_sum,
};
use crate::common;

const XDW: &str = "multistate = \"xdw\"\nzeta = 50.0\n";
const RMS: &str = "multistate = \"rms\"\n";

/// The coupling of `states` of the `[caspt2]` lines `form` at equal
/// weights, `keys` after them.
fn level(form: &str, states: [usize; 2], keys: &str) -> Run {
    let tables = format!("[caspt2]\n{form}shift = 0.2\n[nac]\nstates = {states:?}\n{keys}");
    over(&tables, &[])
}

/// Each pair of `couple`'s has h_PQ of the differences `heff` and d^XMS of
/// `rotation`'s, and its fold is their sum; the swapped (0, 2), the states
/// U and R mix most, is minus it, folded and apart.
fn every_pair_holds(couple: impl Fn([usize; 2], &str) -> Run, heff: &str, rotation: &str) {
    let mut reference = document(&format!("caspt2_nac_dw/{heff}"));
    reference["rotation_coupling"] =
        document(&format!("caspt2_nac_dw/{rotation}"))["rotation_coupling"].take();
    for states in [[0, 1], [0, 2], [1, 2]] {
        let (apart, folded) = (couple(states, "pieces = true\n"), couple(states, ""));
        are_the_differences(&apart, &reference, states);
        the_fold_is_the_sum(&apart, &folded, states);
        if states == [0, 2] {
            is_minus_the_swapped(&apart, &couple([2, 0], "pieces = true\n"), states);
            is_minus_the_swapped(&folded, &couple([2, 0], ""), states);
        }
    }
}

/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_xdw_pair_is_the_differences_and_its_fold_the_sum() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let file = "h2co_skew_ccpvdz_sa3_xdw";
    every_pair_holds(|states, keys| level(XDW, states, keys), file, file);
}

/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn each_rms_pair_is_the_differences_and_its_fold_the_sum() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let file = "h2co_skew_ccpvdz_sa3_rms";
    every_pair_holds(|states, keys| level(RMS, states, keys), file, file);
}

/// U, and so d^XMS, is XMS's at the same weights.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is in no run directory.
fn each_xdw_pair_at_dynamic_weights_is_the_differences_and_its_fold_the_sum() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    every_pair_holds(
        |states, keys| coupling(XDW, states, keys).0,
        "h2co_skew_ccpvdz_sa3_dw_xdw",
        "h2co_skew_ccpvdz_sa3_dw_xms",
    );
}

/// One plan's gradient of XDW's state 2 and coupling at β = 3: the states'
/// Lagrangians leave the coupling the frames it turns D^PT2 back by.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the CASSCF at β = 3 is in no run directory.
fn beside_an_xdw_gradient_the_coupling_is_its_own_runs() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let reference = reference("caspt2_gradient_dw/h2co_skew_ccpvdz_sa3_dw", "xdw");
    let keys = "pieces = true\n";
    let (alone, own) = coupling(XDW, [0, 2], keys);
    let (both, beside) = coupling(XDW, [0, 2], &format!("{keys}[gradient]\nroot = 2\n"));
    let gradient = both.plan.output(Gradient::<Casscf>(PhantomData));
    hold(gradient.total(), &reference, 2);
    let (a, b) = (read(&alone), read(&both));
    let sign = signs(&a[2], &b[2], [0, 2]);
    for k in 0..2 {
        let turned: Vec<f64> = b[k].iter().map(|x| sign * x).collect();
        let miss = max_abs_diff(&a[k], &turned);
        println!("the coupling beside the gradient: |d| {miss:.1e}");
        assert!(miss <= 1e-8, "|d| = {miss:e}");
    }
    assert_eq!(
        (&own["zeta"], &beside["zeta"]),
        (&50.0.into(), &50.0.into())
    );
}

/// The XDW coupling's two sets of files at equal weights, each through
/// [`common::round_trip`], `nac.json` holding ω by rows; and a load of it
/// at another ζ refused, naming the file.
///
/// Slow: `the_ground_pairs_pieces_are_the_differences` is its fast representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn an_xdw_coupling_round_trips_through_its_files() {
    if fast_tests() {
        eprintln!("skipped: slow case (FREE_BREAKFAST_FAST_TESTS is set)");
        return;
    }
    let text = format!(
        "[molecule]\nxyz = \"../../examples/h2co_skew.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
         [casscf]\nncas = 3\nnelecas = 4\nnroots = 3\n\
         [caspt2]\n{XDW}shift = 0.2\n[nac]\nstates = [0, 2]\npieces = true\n"
    );
    let arrays = [
        "caspt2_nac_z_orbital.npy",
        "caspt2_nac_z_ci.npy",
        "caspt2_nac_motion.npy",
    ];
    let files: Vec<&str> = RESPONSE_FILES.into_iter().chain(arrays).collect();
    let (ran, loaded) = common::round_trip::<Caspt2ResponseStep>(
        &format!("{text}[caspt2_response]\n"),
        Backing::Real,
        "caspt2_xdw_nac_response",
        &files,
    );
    let miss = max_abs_diff(&read(&ran)[1], &read(&loaded)[1]);
    println!("the pieces past the loaded response: |d| {miss:.1e}");
    assert!(miss <= 1e-10, "|d| = {miss:e}");
    let (ran, loaded) = common::round_trip::<Nac<Caspt2>>(
        &text,
        Backing::Real,
        "caspt2_xdw_nac",
        &["nac.json", "nac.npy"],
    );
    assert_eq!(read(&ran), read(&loaded));

    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join("caspt2_xdw_nac_ran");
    let json = std::fs::read_to_string(input.join("nac.json")).expect("the record");
    let record: serde_json::Value = serde_json::from_str(&json).expect("the record parses");
    let rows = record["omega"].as_array().expect("ω by rows");
    assert_eq!(rows.len(), 3);
    for row in rows {
        let row: Vec<f64> = (row.as_array().expect("a row").iter())
            .map(|x| x.as_f64().expect("a number"))
            .collect();
        println!("ω {row:.4?}");
        assert!(row.len() == 3 && (row.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
    }

    let other = text.replace("zeta = 50.0", "zeta = 40.0");
    let mut config = Config::parse(&other, &common::geometry("")).expect("the config");
    (config.input, config.output) = (Some(input), None);
    config.options_mut::<Nac<Caspt2>>().load = true;
    let Err(error) = run(config, Backing::Real) else {
        panic!("a load at another ζ is refused");
    };
    println!("{error}");
    for name in ["[nac] load", "nac.json", "zeta"] {
        assert!(error.message.contains(name), "{name}: {error}");
    }
}
