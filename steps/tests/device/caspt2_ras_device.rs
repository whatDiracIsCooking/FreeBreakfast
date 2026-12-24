//! `[caspt2]` over a `[rasscf]` on a card (tier 4, `docs/caspt2.md`, "The
//! four references"), the step as a wrapper (`docs/step.md`, "What the
//! steps crate tests"): `examples/raspt2.toml` run through
//! [`fb_steps::run`], from its own DF-RHF through the state-specific
//! `[rasscf]` to RASPT2, reaching the RAS goldens'
//! `caspt2/raspt2/nh3_str2_631g_ras121` (`raspt2.json`, the stretched
//! ammonia in 6-31G, [1, 2, 1] at one hole and one electron over a core
//! of three, fitted in cc-pVDZ-JKFIT; README "`caspt2/`", "The RAS cases",
//! in `mcscf/gpu/tests/data/README.md`), whose energies `fb-mcscf`'s
//! `caspt2_ras_device.rs` reproduces from its committed `(h, B)` and CI.
//! The step reads the manifest as committed: a step test computes nothing
//! of the crate's.
//!
//! **The bar, by analysis, one run** (`docs/caspt2.md`, "The bars": a
//! step from a config, the wrapper adds nothing): **1e-10 hartree** on the
//! RASSCF's energy, E2 and the total. The example's `conv_tol_grad =
//! 1e-11` and the goldens' own route, at ‖g‖ = 3.4e-11
//! (`rasscf_df.json`'s minimum), leave each set of orbitals within ‖g‖
//! over the orbital Hessian's least eigenvalue, 0.049 hartree, of the
//! minimum, under 7e-10 radians; E2 is first order in that with a
//! coefficient of E2's own size, 0.08 hartree, so it moves by under
//! 6e-11, and the RASSCF's energy, stationary, by its square. The CI is
//! solved to the RASCI's 1e-12 relative residual, which moves E2 by
//! ~1e-12, and the coupled solve's 1e-8 residual moves the Hylleraas
//! value by its square over the kept range's conditioning, far under.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{Caspt2Step, Config, RasscfStep, run};

/// The bar on each energy, hartree (the module doc).
const BAR: f64 = 1e-10;
/// The RAS goldens' case the example is.
const CASE: &str = "nh3_str2_631g_ras121";

/// The RASPT2 example's chain reaches the goldens' case: its geometry,
/// basis and space the RASSCF reference's, then the RASSCF's energy, E2
/// and the total, each within [`BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: the case is the example's own DF-RHF and RASSCF reaching
// the goldens' reference; in 6-31G over fifteen orbitals they are about a
// second, less than a run directory's guard would cost.
fn the_raspt2_example_is_the_goldens() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let read = |path: &str| -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(root.join(path)).unwrap()).unwrap()
    };
    let manifest = read("mcscf/gpu/tests/data/caspt2/raspt2/raspt2.json");
    let case = &manifest["cases"][CASE];
    assert_eq!(case["kind"], "rasscf");
    assert_eq!(case["ras"], serde_json::json!([1, 2, 1]));
    let counts =
        ["max_holes", "max_electrons", "ncore", "nfrozen", "nact"].map(|k| case[k].as_u64());
    assert_eq!(counts, [Some(1), Some(1), Some(3), Some(0), Some(4)]);
    // The goldens' molecule is `rasscf_df.json`'s case of the same name,
    // the example's geometry in Angstrom, basis and fit.
    let rasscf = read("mcscf/gpu/tests/data/rasscf_df.json");
    let molecule = (rasscf["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == CASE)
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
    let mut config = Config::read(&root.join("examples/raspt2.toml")).unwrap();
    config.output = None;
    let ran = run(config, Backing::Real).expect("the chain runs");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let (e_ref, e2) = (
        number(&case["e_ref"]),
        number(&case["energies"]["none"]["total"]),
    );
    let reference = ran.plan.output(RasscfStep).energies().to_vec();
    let out = ran.plan.output(Caspt2Step);
    assert_eq!((reference.len(), out.results().len()), (1, 1));
    let root = &out.results()[0];
    for (what, got, want) in [
        ("the RASSCF's energy", reference[0], e_ref),
        ("E2", root.e2, e2),
        ("the total", root.total, e_ref + e2),
    ] {
        let miss = (got - want).abs();
        println!("{CASE}: {what}: {got:.12} against {want:.12}, |d| {miss:.1e}");
        assert!(miss <= BAR, "{CASE}: {what}: |d| = {miss:e}");
    }
}
