//! `[caspt2] multistate = "xms"` over a state-averaged `[rasscf]` on a
//! card (tier 4, `docs/caspt2.md`, "The multistate forms", "The four
//! references"), the step as a wrapper (`docs/step.md`, "What the steps
//! crate tests"): `examples/xms_raspt2.toml` run through
//! [`fb_steps::run`], from its own DF-RHF through the two-root
//! `[rasscf]` at [0.5, 0.5] to XMS-RASPT2, reaching the RAS goldens'
//! `caspt2/raspt2/nh3_str2_631g_ras121_sa2_multistate` (`raspt2.json`,
//! the stretched ammonia in 6-31G, [1, 2, 1] at one hole and one electron
//! over a core of three, fitted in cc-pVDZ-JKFIT; README "`caspt2/`",
//! "The RAS cases", in `mcscf/gpu/tests/data/README.md`), whose H_eff
//! `fb-mcscf`'s `caspt2_ras_device.rs` reproduces from its committed
//! `(h, B)` and CI through the entry this step calls. The step reads the
//! manifest as committed: a step test computes nothing of the crate's.
//!
//! **The bar, by analysis, one run** (`docs/caspt2.md`, "The bars": a
//! step from a config, the wrapper adds nothing): **1e-10 hartree** on
//! each RASSCF root's energy and each of H_eff's eigenvalues. Neither is
//! stationary in the orbitals, only the average is: each is first order
//! in their error, with a coefficient of each root's own orbital
//! gradient at the average's minimum. The example's `conv_tol_grad =
//! 1e-12` and the goldens' route, at ‖g‖ = 3.4e-14 (`rasscf_df.json`'s
//! `nh3_str2_631g_ras121_sa2` minimum), leave each set of orbitals within
//! ‖g‖ over the orbital Hessian's least eigenvalue, 0.0083 hartree, of
//! the minimum, under 1.2e-10 radians. That moves a root's energy by it
//! times the root's own gradient there, 0.12 hartree per radian (‖g_I‖
//! from each root's RDMs at the goldens' orbitals; the average's is
//! 2e-14), so by under 1.5e-11, and an eigenvalue, a root's energy plus a
//! share of E2 whose own derivative is of E2's size, 0.12 hartree, by
//! under 3e-11. The CI is solved to the RASCI's
//! 1e-12 relative residual, which moves a root's energy at its square and
//! H_eff by ~1e-12, and the coupled solves' 1e-8 residual moves each
//! element by its square over the kept range's conditioning, far under.
//! The eigenvalues are invariant to each root's CI phase, which is the
//! solver's, so no vector is held.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2Step, Config, RasscfStep, Run, run};

/// The bar on each energy, hartree (the module doc).
const BAR: f64 = 1e-10;
/// The RAS goldens' case the example is.
const CASE: &str = "nh3_str2_631g_ras121_sa2_multistate";

/// The XMS-RASPT2 example's chain reaches the goldens' case: its space,
/// weights and form the multistate case's, then each RASSCF root's energy
/// and each of H_eff's eigenvalues within [`BAR`].
///
/// Slow (`docs/testing.md`, "Slow cases"): the RASSCF's route from the
/// RHF, 2.6 s on the GH200;
/// `caspt2_ras_xms_start_device.rs`'
/// `the_xms_raspt2_example_from_the_references_minimum_is_the_goldens` is
/// its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case is the example's own DF-RHF and SA-RASSCF reaching
// the goldens' reference; in 6-31G over fifteen orbitals they are a few
// seconds, less than a run directory's guard would cost.
fn the_xms_raspt2_example_is_the_goldens() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let root = root();
    let read = |path: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(root.join(path)).unwrap()).unwrap()
    };
    let manifest = read("mcscf/gpu/tests/data/caspt2/raspt2/raspt2.json");
    let case = &manifest["cases"][CASE];
    assert_eq!(case["kind"], "rasscf");
    assert_eq!(case["ras"], serde_json::json!([1, 2, 1]));
    assert_eq!(case["weights"], serde_json::json!([0.5, 0.5]));
    let counts = [
        "max_holes",
        "max_electrons",
        "ncore",
        "nfrozen",
        "nact",
        "nroots",
    ]
    .map(|k| case[k].as_u64());
    assert_eq!(
        counts,
        [Some(1), Some(1), Some(3), Some(0), Some(4), Some(2)]
    );
    // The goldens' molecule is `rasscf_df.json`'s average of the same
    // space, the example's geometry in Angstrom, basis and fit.
    let rasscf = read("mcscf/gpu/tests/data/rasscf_df.json");
    let molecule = (rasscf["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "nh3_str2_631g_ras121_sa2")
        .expect("the goldens' molecule");
    assert_eq!(
        (molecule["basis"].as_str(), molecule["aux_basis"].as_str()),
        (Some("6-31g"), Some("cc-pvdz-jkfit"))
    );
    let xyz = std::fs::read_to_string(root.join("examples/ammonia_stretched.xyz")).unwrap();
    let want = molecule["atoms"].as_array().unwrap();
    let atoms: Vec<&str> = xyz.lines().skip(2).collect();
    assert_eq!(atoms.len(), want.len(), "{xyz}");
    for (line, atom) in atoms.iter().zip(want) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(Some(fields[0]), atom[0].as_str(), "{line}");
        for (got, want) in fields[1..].iter().zip(&atom.as_array().unwrap()[1..]) {
            let got: f64 = got.parse().unwrap();
            assert_eq!(got, want.as_f64().unwrap(), "{line}");
        }
    }
    holds_the_goldens(&run(example(), Backing::Real).expect("the chain runs"));
}

/// The repository root.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// `examples/xms_raspt2.toml`, writing nothing.
pub(crate) fn example() -> Config {
    let mut config = Config::read(&root().join("examples/xms_raspt2.toml")).unwrap();
    config.output = None;
    config
}

/// Each RASSCF root's energy and each of H_eff's eigenvalues of `ran`
/// within [`BAR`] of the goldens' case's.
pub(crate) fn holds_the_goldens(ran: &Run) {
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("mcscf/gpu/tests/data/caspt2/raspt2/raspt2.json"))
            .unwrap(),
    )
    .unwrap();
    let case = &manifest["cases"][CASE];
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let energies = ran.plan.output(RasscfStep).energies().to_vec();
    let out = ran.plan.output(Caspt2Step);
    let heff = out.multistate_energies().expect("a multistate answer");
    let want = numbers(&case["forms"]["xms"]["shifts"]["none"]["energies"]);
    for (what, got, want) in [
        (
            "the RASSCF's energies",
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
