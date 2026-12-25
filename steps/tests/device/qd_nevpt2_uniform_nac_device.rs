//! The uniform PC-QD-NEVPT2 derivative coupling on a card (tier 4,
//! `docs/nevpt2_gradient.md`, "The uniform perturber space", "The
//! coupling"): `[nac] states = [0, 2]` beside `[nevpt2] perturbers =
//! "uniform"` from the config, the step as a wrapper (`docs/step.md`,
//! "What the steps crate tests"), over the skew H₂CO SA-3 at equal
//! weights, the SCF and the CASSCF loaded from the run directory
//! `h2co_skew_ccpvdz_sa3`, against the `equal` case of `fb-mcscf`'s
//! `qd_nevpt2_uniform_gradient/h2co_skew_ccpvdz_sa3.json`
//! (`tools/emit/dw_qd_nevpt2_derivative_reference.py --case uniform`). Every
//! other pair and case is `fb-mcscf`'s (`nevpt2_qd_uniform_gradient_device.rs`'
//! `*_couples_as_the_reference`); dynamic weights from a config are
//! `examples.rs`' `qd_nevpt2_uniform_nac_example`.
//!
//! - **With `pieces`, d · h_PQ against `heff_coupling` and d · (d^NEV +
//!   d^CAS) against `overlap_coupling`**, up to the sign s_P s_Q, read off
//!   the latter; `nevpt2_response.json` says `"perturbers": "uniform"`.
//! - **Without, the one folded solve's total against the pieces'.**
//!
//! **The bars, by analysis, one run** (`docs/nevpt2_gradient.md`, "The
//! bars"):
//! - **A directional value within max(1e-6, twice its error estimate)**,
//!   the coupling's row: the oracle is a five-point difference of energies
//!   and overlaps each converged to about 1e-10.
//! - **The CASSCF roots at 1e-7 hartree**, the loaded fixture's.
//! - **The folded total within 1e-8 relative of the pieces'**, the
//!   `pieces = false` row: one solve at the tighter tolerance against three
//!   at theirs, each at most 1e-10 of its right-hand side.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::marker::PhantomData;
use std::path::Path;

use fb_core::primitives::max_abs;
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Nac, Nevpt2, Nevpt2ResponseStep, run};

/// The run directory the SCF and the CASSCF are loaded from.
const FIXTURE: &str = "h2co_skew_ccpvdz_sa3";
/// The pair, bra and ket.
const PAIR: (usize, usize) = (0, 2);
/// A directional value's least bar.
const BAR: f64 = 1e-6;
/// The CASSCF's roots against the reference's, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// The folded total against the pieces', relative.
const FOLD_BAR: f64 = 1e-8;

/// The JSON array `v` as doubles, flattened.
fn doubles(v: &serde_json::Value) -> Vec<f64> {
    match v {
        serde_json::Value::Array(items) => items.iter().flat_map(doubles).collect(),
        x => Vec::from([x.as_f64().expect("a number")]),
    }
}

/// ⟨x, u⟩.
fn along(x: &[f64], u: &[f64]) -> f64 {
    x.iter().zip(u).map(|(a, b)| a * b).sum()
}

/// The SA-3 over [`FIXTURE`], the SCF and the CASSCF loaded, uniform
/// PC-QD's coupling of [`PAIR`] at `pieces`, writing into `output`.
fn config(pieces: bool, output: &Path) -> Config {
    let mut config = common::loaded(
        FIXTURE,
        &format!(
            "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\n\
             [nevpt2]\nquasi_degenerate = true\nperturbers = \"uniform\"\n\
             [nac]\nstates = [{}, {}]\npieces = {pieces}\n",
            PAIR.0, PAIR.1
        ),
    );
    config.output = Some(output.to_path_buf());
    config.options_mut::<Nevpt2ResponseStep>().write = Some(true);
    config
}

/// `json`'s directional value of `family` at [`PAIR`] and its bar.
fn reference(case: &serde_json::Value, family: &str) -> (f64, f64) {
    let at = (case["pc"][family].as_array().unwrap().iter())
        .find(|r| r["bra"] == PAIR.0 && r["ket"] == PAIR.1)
        .unwrap_or_else(|| panic!("{family} carries the pair"));
    let error = at["error_estimate"].as_f64().unwrap();
    (at["directional"].as_f64().unwrap(), BAR.max(2.0 * error))
}

/// The pair's pieces against the references, and the fold's total against
/// theirs (the module's doc).
///
/// Slow (`docs/testing.md`, "Slow cases"): the pieces' run and the fold's;
/// `the_water_cation_couples_as_the_reference` and
/// `h8_ring_sc_folded_coupling_is_the_pieces_total` are its family's
/// representatives.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_coupling_is_the_differences_and_folds_to_its_pieces() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/qd_nevpt2_uniform_gradient")
        .join(format!("{FIXTURE}.json"));
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (json["cases"].as_array().unwrap().iter())
        .find(|c| c["variant"] == "equal")
        .expect("the equal-weight case");
    let direction = doubles(&json["direction"]);
    let base = common::fresh_output("qd_nevpt2_uniform_nac");

    let pieces = config(true, &base.join("pieces"));
    let tolerance = pieces.options::<CasscfStep>().response_tolerance;
    let started = std::time::Instant::now();
    let ran = run(pieces, Backing::Real).expect("the pieces' run");
    println!("pieces: ran in {:.1} s", started.elapsed().as_secs_f64());
    let roots = ran.plan.output(CasscfStep).energies().to_vec();
    for (got, want) in roots.iter().zip(doubles(&case["casscf_energies"])) {
        assert!(
            (got - want).abs() <= ENERGY_BAR,
            "a CASSCF root at {got}, not {want}"
        );
    }
    let out = ran.plan.output(Nac::<Nevpt2>(PhantomData));
    let record = out.nevpt2().expect("NEVPT2's record");
    println!("pieces: residuals {:?}", record.residuals());
    for (k, r) in record.residuals().iter().enumerate() {
        assert!(*r <= tolerance, "solve {k}'s residual {r:e}");
    }
    let eigenvalues = record.spectrum().0;
    let ediff = eigenvalues[PAIR.1] - eigenvalues[PAIR.0];
    let [h, cas, _] = record.pieces().expect("pieces = true");
    let zeroth = along(h, &direction) / ediff + along(cas, &direction);
    let (want, bar) = reference(case, "overlap_coupling");
    let sign = (zeroth * want).signum();
    println!("s_P s_Q = {sign}");
    let within = |label: &str, got: f64, (want, bar): (f64, f64)| {
        let miss = (got - want).abs();
        println!("{label}: {got:.10} against {want:.10}, |d| {miss:.1e} (bar {bar:.1e})");
        assert!(miss <= bar, "{label}: |d| = {miss:e} past {bar:e}");
    };
    within("d^NEV + d^CAS", sign * zeroth, (want, bar));
    let h_pq = sign * along(h, &direction);
    within("h_PQ", h_pq, reference(case, "heff_coupling"));
    let total = out.total().to_vec();
    drop(out);
    drop(ran);
    let text = std::fs::read_to_string(base.join("pieces/nevpt2_response.json")).unwrap();
    let response: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(response["perturbers"], "uniform", "{text}");

    let started = std::time::Instant::now();
    let folded = run(config(false, &base.join("folded")), Backing::Real).expect("the fold's run");
    println!("folded: ran in {:.1} s", started.elapsed().as_secs_f64());
    let summed = folded
        .plan
        .output(Nac::<Nevpt2>(PhantomData))
        .total()
        .to_vec();
    let largest = max_abs(&total);
    let worst = (summed.iter().zip(&total)).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!("folded against the pieces: max |d| {worst:.1e} of {largest:.3e}");
    assert!(
        worst <= FOLD_BAR * largest,
        "the folded total misses the pieces' by {worst:e}"
    );
}
