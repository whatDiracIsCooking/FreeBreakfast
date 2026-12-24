//! `[caspt2]` over an open shell on a card (tier 4, `docs/caspt2.md`,
//! "Open shells"), the step as a wrapper (`docs/step.md`, "What the steps
//! crate tests"): `examples/caspt2_doublet.toml` run through
//! [`fb_steps::run`], from its own DF-ROHF through an SA-2 `[casscf]` at
//! equal weights to XMS, reaching the oracle's
//! `caspt2/lih_cation_631g_cas12_sa2` (`caspt2_open_shell_multistate.json`,
//! the LiH cation at 4 bohr in 6-31G, CAS(1,2) over a core of one,
//! fitted in def2-universal-JKFIT; README "`caspt2/`" in
//! `mcscf/gpu/tests/data/README.md`), whose H_eff `fb-mcscf`'s
//! `caspt2_heff_device.rs` reproduces from its committed `(h, B)` and CI.
//! The step reads the manifest as committed: a step test computes nothing
//! of the crate's.
//!
//! **The bar, by analysis, one run** (`docs/caspt2.md`, "The bars": a
//! step from a config, the wrapper adds nothing): **1e-10 hartree** on
//! the CASSCF's root energies and H_eff's eigenvalues, as
//! `caspt2_xms_device.rs`' closed shell's: the example's `conv_tol_grad =
//! 1e-11` leaves the orbitals and the CI ~1e-11 off the oracle's (polished
//! to ‖g‖ < 1e-10) over the orbital Hessian's least eigenvalue, which moves
//! an element of H_eff, first order in the reference's error, by that times
//! an O(1) derivative; the root energies are quadratic in it. The
//! eigenvalues are invariant to each root's CI phase, so no vector is held.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2Step, CasscfStep, Config, run};

use common::ANGSTROM_PER_BOHR;

/// The bar on each energy, hartree (the module doc).
const BAR: f64 = 1e-10;
/// The oracle's case the example is.
const CASE: &str = "lih_cation_631g_cas12_sa2";

/// The doublet example's chain reaches the oracle's case: its geometry
/// the manifest's, then the CASSCF's energies and H_eff's eigenvalues,
/// each within [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case is the example's own DF-ROHF and SA-CASSCF reaching
// the oracle's reference; in 6-31G over eleven orbitals they are well
// under a second, less than a run directory's guard would cost.
fn the_doublet_example_is_the_oracles() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/caspt2/caspt2_open_shell_multistate.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = &json["cases"][CASE];
    assert_eq!(
        (case["basis"].as_str(), case["aux_basis"].as_str()),
        (Some("6-31g"), Some("def2-universal-JKFIT"))
    );
    let counts = ["ncore", "nfrozen", "nact", "nroots", "two_s"].map(|k| case[k].as_u64());
    assert_eq!(counts, [Some(1), Some(0), Some(2), Some(2), Some(1)]);
    // The example's geometry, Angstrom, is the manifest's in bohr.
    let xyz = std::fs::read_to_string(examples.join("lih_cation.xyz")).unwrap();
    let want = json["geometry_bohr"]["lih_cation"].as_array().unwrap();
    let atoms: Vec<&str> = xyz.lines().skip(2).collect();
    assert_eq!(atoms.len(), want.len(), "{xyz}");
    for (line, atom) in atoms.iter().zip(want) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(Some(fields[0]), atom[0].as_str(), "{line}");
        for (got, want) in fields[1..].iter().zip(atom[1].as_array().unwrap()) {
            let got: f64 = got.parse::<f64>().unwrap() / ANGSTROM_PER_BOHR;
            let miss = (got - want.as_f64().unwrap()).abs();
            assert!(miss <= 1e-12, "{line}: off the manifest's by {miss:e} bohr");
        }
    }
    let mut config = Config::read(&examples.join("caspt2_doublet.toml")).unwrap();
    config.output = None;
    let ran = run(config, Backing::Real).expect("the chain runs");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let energies = ran.plan.output(CasscfStep).energies().to_vec();
    let out = ran.plan.output(Caspt2Step);
    let heff = out.multistate_energies().expect("a multistate answer");
    let want = numbers(&case["forms"]["xms"]["shifts"]["none"]["energies"]);
    for (what, got, want) in [
        (
            "the CASSCF's energies",
            &energies[..],
            &numbers(&case["casscf_energies"])[..],
        ),
        ("H_eff's eigenvalues", heff, &want[..]),
    ] {
        assert_eq!(got.len(), want.len(), "{what}");
        for (k, (got, want)) in got.iter().zip(want).enumerate() {
            let miss = (got - want).abs();
            println!("{CASE}: {what} {k}: {got:.12} against {want:.12}, |d| {miss:.1e}");
            assert!(miss <= BAR, "{CASE}: {what} {k}: |d| = {miss:e}");
        }
    }
}
