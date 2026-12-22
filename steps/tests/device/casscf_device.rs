//! `[casscf]` on a card (tier 4): `fb-mcscf`'s `casscf_df.json` case
//! `h2o_631g` (carried from `cpp-final:test/gtest/data/casscf/`) through
//! [`fb_steps::run`], the chain from the run's own DF-RHF over the
//! fixture's geometry, basis and cc-pVDZ-JKFIT, against PySCF's DF-CASSCF
//! over the same aux set and the tree's basis JSON; the start from a run's
//! own files, and from them at another geometry; and the step's files' round trip (`docs/step_files.md`, "The
//! round-trip tests"). Every case of the fixture, `h2o_631g` and the ROHF
//! starts among them, is `fb_mcscf::solve`'s from committed orbitals, in
//! `fb-mcscf`'s `solve_device.rs`.
//!
//! **The bars, by analysis, one run** (`docs/casscf.md`, "The bars").
//! - **The weighted energy at 1e-8 hartree**, over PySCF's own 1e-9
//!   agreement of `mc1step` and `mc2step`: it is quadratic in the
//!   orbitals' error, ‖g‖ under the default `conv_tol_grad` 1e-6 leaving
//!   about ‖g‖² over H̃'s least eigenvalue, ~1e-11; the fitted integrals
//!   agree with PySCF's to about 1e-10. The start is the run's own SCF,
//!   not the fixture's exact or PySCF's ROHF one: the converged DF-CASSCF
//!   does not depend on the start, only on which stationary point it
//!   reaches. ⟨S²⟩ is S(S+1) within the CI's 1e-6, and ‖g‖ is under
//!   `conv_tol_grad`.
//! - **A start from the run's own files reaches its weighted energy at
//!   1e-10 hartree**: it starts at the converged point, and the energy is
//!   second order in what the `.npy` round trip (exact) and the re-solved
//!   CI (its floor's residual, 1e-12 relative) leave.
//!
//! Each run is well under a second on an RTX 3080.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{CasscfStep, Config, Run, run};

/// The weighted energy's bar, hartree.
const BAR: f64 = 1e-8;
/// A start from the run's own files against the run, hartree.
const RESTART_BAR: f64 = 1e-10;
/// ⟨S²⟩'s slack, the CI's.
const SPIN_BAR: f64 = 1e-6;

/// `fb-mcscf`'s `casscf_df.json` case `name`.
fn case(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/casscf_df.json");
    let text = std::fs::read_to_string(path).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let case = json["cases"].as_array().unwrap().iter();
    let case = case.clone().find(|c| c["name"] == name).expect("the case");
    assert_eq!(case["aux_basis"]["name"], "cc-pVDZ-JKFIT", "{name}");
    case.clone()
}

/// The config of `case` ([`common::reference_config`]: its geometry,
/// charge, multiplicity and basis, cc-pVDZ-JKFIT, `[scf]` at its
/// defaults) with `[casscf]` over its space, weights and `active`, and
/// `extra` keys of `[casscf]` after them; writing into `output` when
/// given.
// FULL CHAIN: the CASSCF is the step tested, from the SCF start the case
// names, and its SCF is that case's alone.
fn config_of(case: &serde_json::Value, extra: &str, output: Option<PathBuf>) -> Config {
    let mut reference = case.clone();
    reference["aux_basis"] = "cc-pvdz-jkfit".into();
    if reference["multiplicity"].is_null() {
        reference["multiplicity"] = 1.into();
    }
    let mut config = common::reference_config(&reference, "casscf_");
    let active: Vec<String> = match case["active"].as_array() {
        Some(list) => list.iter().map(ToString::to_string).collect(),
        None => Vec::new(),
    };
    let weights: Vec<String> = (case["weights"].as_array().unwrap().iter())
        .map(ToString::to_string)
        .collect();
    let table = format!(
        "ncas = {}\nnelecas = {}\nactive = [{}]\nnroots = {}\nweights = [{}]\n{extra}",
        case["ncas"],
        case["nelecas"],
        active.join(", "),
        weights.len(),
        weights.join(", ")
    );
    config.set_table("casscf", &table).unwrap();
    config.output = output;
    config
}

/// `case`'s run, writing into `output`: its weighted energy, each ⟨S²⟩
/// and ‖g‖ at the bars, and its stages its `loop`'s scopes.
// FULL CHAIN: the CASSCF is the step tested, from the SCF start the case
// names, and its SCF is that case's alone.
fn reaches_pyscf(case: &serde_json::Value, output: PathBuf) -> Run {
    let name = case["name"].as_str().unwrap();
    let ran = run(config_of(case, "", Some(output)), Backing::Real).expect("the chain runs");
    let out = ran.plan.output(CasscfStep);
    let want = case["casscf"]["energy"].as_f64().unwrap();
    let miss = (out.energy() - want).abs();
    let multiplicity = case["multiplicity"].as_f64().unwrap_or(1.0);
    let s = (multiplicity - 1.0) / 2.0;
    println!(
        "{name}: E = {:.12} in {} macro iterations, |g| = {:.1e}; |dE| = {miss:.1e}; roots {:?}, \
         <S^2> {:?}",
        out.energy(),
        out.macro_iterations(),
        out.gradient_norm(),
        out.energies(),
        out.spin_squares()
    );
    assert!(miss <= BAR, "{name}: |dE| = {miss:e} over {BAR:e}");
    assert!(out.gradient_norm() < 1e-6, "{name}: |g| over conv_tol_grad");
    for s2 in out.spin_squares() {
        assert!((s2 - s * (s + 1.0)).abs() <= SPIN_BAR, "{name}: <S^2> {s2}");
    }
    drop(out);
    for stage in [
        "loop",
        "canonicalization",
        "integrals",
        "ci",
        "fock",
        "step",
    ] {
        assert!(
            common::scope(&ran, "casscf", stage).is_some(),
            "the {stage} scope"
        );
    }
    ran
}

/// Water in 6-31G, CAS(4,4) over [2, 3, 5, 6], from the RHF: the weighted
/// energy at [`BAR`] and the run's stages its `loop`'s scopes; and a run
/// started from its own `casscf_orbitals.npy` and `casscf_ci.npy`
/// (`[casscf] start = "input"`, `active` left out, so the frontier over
/// the file, its own space) reaches the first run's weighted energy at
/// [`RESTART_BAR`], in the loop's fewest macro iterations, two. And at a
/// geometry 0.02 bohr away (the first H along y), a start from the same
/// files, carried into the displaced overlap, reaches the weighted energy
/// of a run there from its own SCF at [`BAR`]: both converge to
/// `conv_tol_grad` 1e-6 at one stationary point, the energy quadratic in
/// what each leaves, ~1e-11, so the bar is the CASSCF's own. One case, so
/// the file keeps one chain run for its target.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_start_from_its_own_files_reaches_its_energy() {
    // FULL CHAIN: the first run writes the files the second starts from.
    let case = case("h2o_631g");
    let first_dir = common::fresh_output("casscf_start_first");
    let first = reaches_pyscf(&case, first_dir.clone());
    first.write().unwrap();
    let mut config = config_of(
        &case,
        "start = \"input\"\n",
        Some(common::fresh_output("casscf_start_second")),
    );
    config.input = Some(first_dir.clone());
    // The file's columns are the first run's core, active space and
    // virtuals: the frontier over them is its own space.
    config.options_mut::<CasscfStep>().active.clear();
    let second = run(config, Backing::Real).expect("the start from the files");
    let (first, second) = (
        first.plan.output(CasscfStep),
        second.plan.output(CasscfStep),
    );
    let miss = (second.energy() - first.energy()).abs();
    println!(
        "from its own files: |dE| = {miss:.1e} in {} macro iterations (from the RHF: {})",
        second.macro_iterations(),
        first.macro_iterations()
    );
    assert!(miss <= RESTART_BAR, "|dE| = {miss:e} over {RESTART_BAR:e}");
    assert_eq!(second.macro_iterations(), 2, "it starts converged");
    drop((first, second));
    carried_from_another_geometry(&case, first_dir);
}

/// [`a_start_from_its_own_files_reaches_its_energy`]'s carried start: the
/// run from `case`'s files in `first_dir` at a geometry 0.02 bohr away
/// against a run there from its own SCF, at [`BAR`].
// FULL CHAIN: the first run wrote the files the warm start reads.
fn carried_from_another_geometry(case: &serde_json::Value, first_dir: PathBuf) {
    let mut moved = case.clone();
    moved["name"] = "h2o_631g_displaced".into();
    let y = moved["atoms"][1]["coord"][1].as_f64().unwrap();
    moved["atoms"][1]["coord"][1] = (y + 0.02).into();
    let cold = run(config_of(&moved, "", None), Backing::Real).expect("the cold run");
    let mut config = config_of(&moved, "start = \"input\"\n", None);
    config.input = Some(first_dir);
    config.options_mut::<CasscfStep>().active.clear();
    let warm = run(config, Backing::Real).expect("the carried start");
    let (cold, warm) = (cold.plan.output(CasscfStep), warm.plan.output(CasscfStep));
    let miss = (warm.energy() - cold.energy()).abs();
    println!(
        "carried 0.02 bohr: E = {:.12}, |dE| = {miss:.1e}; macro iterations {} carried, {} from \
         the SCF",
        warm.energy(),
        warm.macro_iterations(),
        cold.macro_iterations()
    );
    assert!(miss <= BAR, "carried: |dE| = {miss:e} over {BAR:e}");
    assert!(
        warm.gradient_norm() < 1e-6,
        "carried: |g| over conv_tol_grad"
    );
}

/// The step's files' round trip: the load reads them back into the same
/// `Output`, bitwise; and a `casscf.json` of one more root is refused at
/// the load.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_casscf_files_round_trip() {
    // FULL CHAIN: a round trip, which runs the chain to write its files.
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"6-31g\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n\
                [casscf]\nncas = 4\nnelecas = 4\nnroots = 2\n";
    let files = [
        "casscf.json",
        "casscf_orbitals.npy",
        "casscf_orbital_energies.npy",
        "casscf_ci.npy",
        "casscf_rdm1.npy",
    ];
    let (ran, loaded) = common::round_trip::<CasscfStep>(text, Backing::Real, "casscf", &files);
    let (ran, loaded) = (ran.plan.output(CasscfStep), loaded.plan.output(CasscfStep));
    assert_eq!(ran.energy().to_bits(), loaded.energy().to_bits());
    assert_eq!(ran.energies(), loaded.energies());
    assert_eq!(ran.spin_squares(), loaded.spin_squares());
    assert_eq!(ran.weights(), loaded.weights());
    assert_eq!(ran.orbital_energies(), loaded.orbital_energies());
    assert_eq!(ran.macro_iterations(), loaded.macro_iterations());
    assert_eq!(ran.start_gradient_norm(), loaded.start_gradient_norm());
    an_extra_root_is_refused(text, "casscf", "casscf.json");
}

/// `common::round_trip`'s written `{name}_ran` copied, its `record` given
/// one more root's energy, and loaded by `text` with `load = true`: the
/// load is refused, `InvalidConfig` naming the record, which the shapes
/// setup checks do not see.
fn an_extra_root_is_refused(text: &str, name: &str, record: &str) {
    let ran = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}_ran"));
    let input = common::fresh_output(&format!("{name}_extra_root"));
    std::fs::create_dir(&input).unwrap();
    for entry in std::fs::read_dir(&ran).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(&path, input.join(path.file_name().unwrap())).unwrap();
    }
    let at = input.join(record);
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&at).unwrap()).unwrap();
    value["energies"].as_array_mut().unwrap().push(0.0.into());
    std::fs::write(&at, value.to_string()).unwrap();
    let mut config = Config::parse(&format!("{text}load = true\n"), &common::geometry("")).unwrap();
    (config.input, config.output) = (Some(input), None);
    let Err(error) = run(config, Backing::Real) else {
        panic!("{record} of one more root is refused");
    };
    println!("{record} of one more root: {error}");
    assert_eq!(
        error.kind,
        fb_core::error_handling::ErrorKind::InvalidConfig,
        "{error}"
    );
    assert!(error.message.contains(record), "{error}");
}
