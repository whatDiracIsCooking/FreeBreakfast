//! `[casci]` on a card (tier 4): `fb-mcscf`'s `casci.json` case
//! `h2o_ccpvdz` through [`fb_steps::run`], against PySCF's density-fitted
//! CASCI over the same documents, aux set and geometry (`examples/`' XYZ
//! file), written by `tools/emit/casci_reference.py`, whose every case
//! `fb_mcscf::casci` is held to at committed orbitals in `fb-mcscf`'s
//! `casci_device.rs`; the step's files' round trip (`docs/step_files.md`,
//! "The round-trip tests"); and its start from a `[casscf]` run's written
//! orbitals (`docs/step_files.md`, "The CASSCF's start").
//!
//! **The bars, by analysis, one run** (`docs/casscf.md`, "The bars").
//! Each root's energy: `|E - E_ref| <= 1e-8` hartree. The start is the
//! run's own SCF, converged to `energy_tolerance` 1e-12 and
//! `commutator_tolerance` 1e-10, and a CASCI energy is first order in the
//! orbitals' error, a rotation of about 1e-10 over a gap of a few tenths of
//! a hartree; the fitted integrals agree with PySCF's to about 1e-10
//! (`rohf_device.rs`), and the CI's residual of 1e-12 relative to its
//! largest diagonal, about 1e-10 hartree, enters the energy at second
//! order. Each natural occupation: the same 1e-8, first order in the same
//! orbitals' error and in the CI vector's, the residual over the gap to
//! the next root, above 0.07 hartree in each case. The SCF's energy at
//! [`ENERGY_BAR`], and each ⟨S²⟩ at the solver's own 1e-6.
//!
//! Every run is NaN-filled and under the allocation record
//! (`tests/common`), well under a second on an RTX 3080.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

mod common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{CasciStep, CasscfStep, Config, ScfStep, run};

use common::{ENERGY_BAR, max_abs_difference};

/// The roots' and the occupations' bar, hartree and electrons.
const BAR: f64 = 1e-8;

/// ⟨S²⟩'s slack, the solver's.
const SPIN_BAR: f64 = 1e-6;

/// A CASCI at a `[casscf]` run's written orbitals against that run's
/// roots, hartree: the same orbitals (the written ones are the loop's
/// accepted C with the core and the virtuals canonicalized, a rotation
/// within each space, which leaves every CASCI energy as it is), the same
/// fitted integrals, and each CI at the 1e-12 relative residual floor, an
/// energy error at second order; what is left is the two runs' rounding,
/// about 1e-12. The bar is `[casscf]`'s own start from its files.
const START_BAR: f64 = 1e-10;

/// `fb-mcscf`'s `casci.json` case `name`.
fn case(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/casci.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = json["cases"].as_array().unwrap().iter();
    cases
        .clone()
        .find(|c| c["name"] == name)
        .expect("the case")
        .clone()
}

/// The numbers of a JSON array.
fn numbers(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The config of `case`: its molecule from `examples/`, the SCF tightened
/// as the example's, and its `[casci]`, writing nothing.
// FULL CHAIN: the reference's molecule has no committed run directory;
// the SCF is the CASCI's start.
fn config_of(case: &serde_json::Value) -> Config {
    let active: Vec<String> = match case["active"].as_array() {
        Some(list) => list.iter().map(|i| i.to_string()).collect(),
        None => Vec::new(),
    };
    let text = format!(
        "[molecule]\nxyz = {}\ncharge = {}\nmultiplicity = {}\n[basis]\nname = {}\n\
         [eri]\naux_basis = {}\n[scf]\nenergy_tolerance = 1e-12\n\
         commutator_tolerance = 1e-10\n[casci]\nncas = {}\nnelecas = {}\nactive = [{}]\n\
         nroots = {}\n",
        case["xyz"],
        case["charge"],
        case["multiplicity"],
        case["basis"],
        case["aux_basis"],
        case["ncas"],
        case["nelecas"],
        active.join(", "),
        case["nroots"]
    );
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    let mut config = Config::parse(&text, &examples).unwrap();
    config.output = None;
    config
}

/// Water's three roots, their ⟨S²⟩ and natural occupations, and its
/// SCF's energy, at the bars.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_roots_are_pyscfs_density_fitted_casci() {
    let case = case("h2o_ccpvdz");
    let name = case["name"].as_str().unwrap();
    let run = run(config_of(&case), Backing::Real).expect("the chain runs");
    let scf = run.plan.output(ScfStep).energy();
    let scf_miss = (scf - case["scf_energy"].as_f64().unwrap()).abs();
    let out = run.plan.output(CasciStep);
    let roots = case["roots"].as_array().unwrap();
    assert_eq!(out.energies().len(), roots.len(), "{name}: the roots");
    let energies: Vec<f64> = roots
        .iter()
        .map(|r| r["energy"].as_f64().unwrap())
        .collect();
    let miss = max_abs_difference(out.energies(), &energies);
    let mut occupation_miss = 0.0_f64;
    for (k, root) in roots.iter().enumerate() {
        let want = numbers(&root["natural_occupations"]);
        occupation_miss =
            occupation_miss.max(max_abs_difference(out.natural_occupations(k), &want));
        let s2 = root["spin_square"].as_f64().unwrap();
        assert!(
            (out.spin_squares()[k] - s2).abs() <= SPIN_BAR,
            "{name}: root {k}'s <S^2> {} against {s2}",
            out.spin_squares()[k]
        );
    }
    println!(
        "{name}: SCF |dE| = {scf_miss:.1e}; roots {:?}, max |dE| = {miss:.1e}; max |dn| = \
         {occupation_miss:.1e}",
        out.energies()
    );
    assert!(
        scf_miss <= ENERGY_BAR,
        "{name}: the SCF's |dE| = {scf_miss:e}"
    );
    assert!(miss <= BAR, "{name}: max |dE| = {miss:e} over {BAR:e}");
    assert!(
        occupation_miss <= BAR,
        "{name}: max |dn| = {occupation_miss:e} over {BAR:e}"
    );
}

/// The step's files' round trip: the load reads `casci.json` and
/// `casci_rdm1.npy` back into the same `Output`, bitwise; and a
/// `casci.json` of one more root is refused at the load.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_casci_files_round_trip() {
    // FULL CHAIN: a round trip, which runs the chain to write its files.
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n\
                [casci]\nncas = 4\nnelecas = 4\nnroots = 2\n";
    let (ran, loaded) = common::round_trip::<CasciStep>(
        text,
        Backing::Real,
        "casci",
        &["casci.json", "casci_rdm1.npy"],
    );
    let (ran, loaded) = (ran.plan.output(CasciStep), loaded.plan.output(CasciStep));
    assert_eq!(ran.energies(), loaded.energies());
    assert_eq!(ran.spin_squares(), loaded.spin_squares());
    assert_eq!(ran.rdm1(), loaded.rdm1());
    for k in 0..2 {
        assert_eq!(ran.natural_occupations(k), loaded.natural_occupations(k));
    }
    an_extra_root_is_refused(text, "casci", "casci.json");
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

/// `[casci] start = "input"` over a `[casscf]` run's written
/// `casscf_orbitals.npy` (water's SA-2 CAS(4,4) in 6-31G, `active` left
/// out, so the frontier over the file is the CASSCF's own space): each
/// root's energy is the CASSCF's at [`START_BAR`].
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_start_from_a_casscf_runs_orbitals_gives_its_roots() {
    // FULL CHAIN: the [casscf] run writes the orbitals the [casci] starts
    // from.
    let base = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"6-31g\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\nenergy_tolerance = 1e-12\n\
                commutator_tolerance = 1e-10\n";
    let space = "ncas = 4\nnelecas = 4\nnroots = 2\n";
    let parse =
        |tables: String| Config::parse(&format!("{base}{tables}"), &common::geometry("")).unwrap();
    let dir = common::fresh_output("casci_start_casscf");
    let mut config = parse(format!("[casscf]\n{space}"));
    config.output = Some(dir.clone());
    let casscf = run(config, Backing::Real).expect("the casscf run");
    casscf.write().unwrap();
    let mut config = parse(format!("[casci]\n{space}start = \"input\"\n"));
    (config.input, config.output) = (Some(dir), None);
    let casci = run(config, Backing::Real).expect("the casci from its orbitals");
    let (want, got) = (casscf.plan.output(CasscfStep), casci.plan.output(CasciStep));
    let miss = max_abs_difference(got.energies(), want.energies());
    println!(
        "casci at the casscf's orbitals: {:?} against {:?}, max |dE| = {miss:.1e}",
        got.energies(),
        want.energies()
    );
    assert!(miss <= START_BAR, "max |dE| = {miss:e} over {START_BAR:e}");
}
