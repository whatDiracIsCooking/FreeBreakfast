//! `[nevpt2] perturbers = "uniform"` on a card (tier 4) past its one
//! equal-weight example (`docs/nevpt2.md`, "The uniform perturber
//! space"), the step as a wrapper (`docs/step.md`, "What the steps crate
//! tests"), each run through [`fb_steps::run`]:
//!
//! - **Dynamic weights**: `h2co_skew_ccpvdz_sa3_dw`, the skew H₂CO SA-3
//!   at `[casscf] dynamic_weights_beta = 3`, the SCF loaded from the run
//!   directory `h2co_skew_ccpvdz_sa3` and the CASSCF the chain's own at β:
//!   its QD energies and its report's dropped counts against `fb-mcscf`'s
//!   `qd_nevpt2_uniform/qd_nevpt2_uniform.json`
//!   (`tools/emit/qd_nevpt2_uniform_reference.py`).
//! - **A frozen core**: the equal-weight SA-3 loaded whole, uniform at
//!   `frozen_core` 0 and 2 and state-specific at 2: the frozen classes
//!   sliced as the state-specific run's.
//! - **`nevpt2.json`** under `perturbers = "uniform"` through
//!   [`common::round_trip`], and a record of either space refused by a
//!   load of the other.
//!
//! **The bars, by analysis, one run** (`docs/nevpt2.md`, "The bars"):
//! - **The dynamically weighted QD energies at 1e-7 hartree**, the
//!   state-specific dw case's: each is H_eff's eigenvalue, linear in the
//!   reference's error. The reference's SA-CASSCF is polished to ‖g‖ =
//!   2.3e-11 and the chain's converged to `conv_tol_grad` 1e-10, which
//!   moves an element by about that over the orbital Hessian's least
//!   eigenvalue times an O(0.1) derivative, under 1e-9; the reference's
//!   own block-against-PC-QD check is 1.1e-11.
//! - **The dropped counts exactly**: the reference's cut and the step's
//!   are one rule over the same pencils, whose kept and dropped
//!   eigenvalues sit decades apart (the state-specific ones at least
//!   2.6e7, `qd_nevpt2.json`'s `min_kept_over_dropped`), so no rounding
//!   moves a mode across the cut.
//! - **The frozen-core identities at 1e-12 hartree**: Sr and Srs read no
//!   core orbital, and Sijrs no active one, so each is the same slabs'
//!   arithmetic over another slice of the same loaded orbitals, apart by
//!   rounding at a class energy of 0.1 hartree.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Nevpt2Step, Perturbers, run};

/// The equal-weight SA-3's run directory.
const FIXTURE: &str = "h2co_skew_ccpvdz_sa3";
/// The dynamically weighted case of `qd_nevpt2_uniform.json`.
const DW: &str = "h2co_skew_ccpvdz_sa3_dw";
/// `[casscf] dynamic_weights_beta` of [`DW`], inverse hartree.
const BETA: f64 = 3.0;
/// A dynamically weighted QD energy's bar, hartree.
const ENERGY_BAR: f64 = 1e-7;
/// A frozen-core identity's bar, hartree.
const FROZEN_BAR: f64 = 1e-12;
/// The classes' indices in `Class::ALL`'s order: Sr, Sijrs, Srs.
const SR: usize = 0;
const SIJRS: usize = 2;
const SRS: usize = 5;

/// The case `name` of `fb-mcscf`'s `qd_nevpt2_uniform.json`.
fn reference(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../mcscf/gpu/tests/data/qd_nevpt2_uniform/qd_nevpt2_uniform.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = json["cases"].as_array().unwrap();
    (cases.iter().find(|c| c["name"] == name))
        .expect("the case")
        .clone()
}

/// The SA-3 over [`FIXTURE`], the SCF and the CASSCF loaded, PC-QD at
/// `perturbers` with `frozen_core` frozen.
fn sa3(perturbers: &str, frozen: usize) -> Config {
    common::loaded(
        FIXTURE,
        &format!(
            "[casscf]\nncas = 3\nnelecas = 4\nnroots = 3\n\
             [nevpt2]\nquasi_degenerate = true\nperturbers = \"{perturbers}\"\n\
             frozen_core = {frozen}\n"
        ),
    )
}

/// The uniform space past one equal-weight run, one chain run of
/// `nevpt2` a part: [`at_dynamic_weights`], then [`under_a_frozen_core`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_uniform_space_holds_at_dynamic_weights_and_under_a_frozen_core() {
    at_dynamic_weights();
    under_a_frozen_core();
}

/// [`DW`]'s uniform QD energies against the reference's at
/// [`ENERGY_BAR`], and each root's dropped counts, the report's, the
/// reference's.
fn at_dynamic_weights() {
    let want = reference(DW);
    let mut config = sa3("uniform", 0);
    // The SCF loaded; the CASSCF at β, another shape than the run
    // directory's, iterated from it.
    let casscf = config.options_mut::<CasscfStep>();
    (casscf.load, casscf.dynamic_weights_beta) = (false, Some(BETA));
    (casscf.conv_tol, casscf.conv_tol_grad) = (1e-12, 1e-10);
    casscf.max_cycle = 200;
    let ran = run(config, Backing::Real).expect("the chain runs");
    assert!(ran.loaded("scf") && !ran.loaded("casscf"));
    let out = ran.plan.output(Nevpt2Step);
    let energies = out.qd_energies().expect("QD's energies");
    let eigenvalues = want["eigenvalues"].as_array().unwrap();
    assert_eq!(energies.len(), eigenvalues.len());
    for (k, (got, want)) in energies.iter().zip(eigenvalues).enumerate() {
        let want = want.as_f64().unwrap();
        let miss = (got - want).abs();
        println!("{DW} uniform state {k}: {got:.10} against {want:.10}, |d| {miss:.1e}");
        assert!(miss <= ENERGY_BAR, "{DW} state {k}: |d| = {miss:e}");
    }
    let dropped: Vec<u64> = (want["dropped"].as_array().unwrap().iter())
        .map(|d| d.as_u64().unwrap())
        .collect();
    let report = ran.report();
    for r in 0..energies.len() {
        assert_eq!(out.dropped(r), &dropped[..], "root {r}'s dropped counts");
        let line = (report.iter())
            .find(|l| l.starts_with(&format!("nevpt2: root {r}'s classes: ")))
            .unwrap_or_else(|| panic!("root {r}'s classes are reported: {report:?}"));
        let counts: Vec<u64> = (line.split(" dropped)"))
            .filter_map(|s| s.rsplit('(').next()?.parse().ok())
            .collect();
        assert_eq!(counts, dropped, "{line}");
    }
    assert!(
        report
            .iter()
            .any(|l| l.starts_with("nevpt2: uniform PC-QD state 0: ")),
        "{report:?}"
    );
}

/// A frozen core under the uniform space is sliced as the state-specific
/// run's: at `frozen_core = 2` each root's Sr and Srs are the unfrozen
/// uniform run's and its Sijrs the state-specific frozen run's, each at
/// [`FROZEN_BAR`].
fn under_a_frozen_core() {
    let classes = |config: Config| {
        let ran = run(config, Backing::Real).expect("the chain runs");
        assert!(ran.loaded("scf") && ran.loaded("casscf"));
        let out = ran.plan.output(Nevpt2Step);
        (0..3)
            .map(|r| out.class_energies(r).to_vec())
            .collect::<Vec<_>>()
    };
    let (whole, frozen) = (classes(sa3("uniform", 0)), classes(sa3("uniform", 2)));
    let state_specific = classes(sa3("state_specific", 2));
    let mut worst: f64 = 0.0;
    for r in 0..3 {
        for (class, against, what) in [
            (SR, &whole, "the unfrozen uniform run's Sr"),
            (SRS, &whole, "the unfrozen uniform run's Srs"),
            (
                SIJRS,
                &state_specific,
                "the state-specific frozen run's Sijrs",
            ),
        ] {
            let (got, want) = (frozen[r][class], against[r][class]);
            let miss = (got - want).abs();
            worst = worst.max(miss);
            assert!(
                miss <= FROZEN_BAR,
                "root {r}: {got:.14} against {what}, {want:.14}, |d| = {miss:e}"
            );
        }
        assert_ne!(
            frozen[r][SIJRS], whole[r][SIJRS],
            "root {r}: the frozen core moves Sijrs"
        );
    }
    println!("the frozen classes within {worst:.1e} of their slices");
}

/// `nevpt2.json` under `perturbers = "uniform"` through
/// [`common::round_trip`] on water's SA-2 CAS(4,4): the loading run's QD
/// energies, H_eff and classes the writing run's, bitwise, since the
/// record holds each in its shortest round-trip form; then the record
/// loaded under `perturbers = "state_specific"`, and a state-specific
/// record under `"uniform"`, each refused `InvalidConfig` naming the file
/// and both spaces.
///
/// Slow (`docs/testing.md`, "Slow cases"): the chain run twice, to write and to
/// load; `the_uniform_space_holds_at_dynamic_weights_and_under_a_frozen_core`
/// is its family's representative.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, its first run writing what the second reads.
fn the_uniform_record_round_trips_and_the_other_space_refuses_it() {
    if fb_core::testing::fast_tests() {
        return;
    }
    let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n\
                [casscf]\nncas = 4\nnelecas = 4\nactive = [2, 3, 5, 6]\nnroots = 2\n\
                [nevpt2]\nquasi_degenerate = true\n";
    let text = format!("{base}perturbers = \"uniform\"\n");
    let name = "nevpt2_uniform";
    let (ran, loaded) =
        common::round_trip::<Nevpt2Step>(&text, Backing::Real, name, &["nevpt2.json"]);
    let (a, b) = (ran.plan.output(Nevpt2Step), loaded.plan.output(Nevpt2Step));
    assert_eq!(a.qd_energies(), b.qd_energies());
    assert_eq!(a.effective_hamiltonian(), b.effective_hamiltonian());
    assert_eq!(a.class_energies(1), b.class_energies(1));
    assert_eq!(a.dropped(1), b.dropped(1));
    let written = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}_ran"));
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(written.join("nevpt2.json")).unwrap())
            .unwrap();
    assert_eq!(record["perturbers"], "uniform", "{record}");
    let mut other = record.clone();
    other.as_object_mut().unwrap().remove("perturbers");
    let state_specific = common::fresh_output(&format!("{name}_state_specific"));
    std::fs::create_dir_all(&state_specific).unwrap();
    std::fs::write(state_specific.join("nevpt2.json"), other.to_string()).unwrap();
    for (tables, input, asked) in [
        (base.to_owned(), &written, Perturbers::StateSpecific),
        (text.clone(), &state_specific, Perturbers::Uniform),
    ] {
        let mut config =
            Config::parse(&format!("{tables}load = true\n"), &common::geometry("")).unwrap();
        assert_eq!(config.options::<Nevpt2Step>().perturbers, asked);
        (config.input, config.output) = (Some(input.clone()), None);
        let Err(error) = run(config, Backing::Real) else {
            panic!("a record of the other space is loaded under {asked:?}");
        };
        println!("{asked:?}: {error}");
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{error}");
        for name in [
            "[nevpt2] load = true",
            "nevpt2.json",
            "Uniform",
            "StateSpecific",
        ] {
            assert!(error.message.contains(name), "{name}: {error}");
        }
    }
}
