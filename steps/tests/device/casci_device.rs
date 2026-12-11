//! `[casci]` on a card (tier 4): the step's files' round trip
//! (`docs/step_files.md`, "The round-trip tests"), and its start from a
//! `[casscf]` run's written orbitals (`docs/step_files.md`, "The CASSCF's
//! start"), the step's one chain run at its bar. The roots against
//! PySCF's DF-CASCI are `fb_mcscf::casci`'s, in `fb-mcscf`'s
//! `casci_device.rs`; `tests/device/examples.rs`' `casci_example` runs the
//! example through the binary against the same reference.
//!
//! Every run is NaN-filled and under the allocation record
//! (`tests/common`), well under a second on an RTX 3080.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::{CasciStep, CasscfStep, Config, run};

use common::max_abs_difference;

/// A CASCI at a `[casscf]` run's written orbitals against that run's
/// roots, hartree: the same orbitals (the written ones are the loop's
/// accepted C with the core and the virtuals canonicalized, a rotation
/// within each space, which leaves every CASCI energy as it is), the same
/// fitted integrals, and each CI at the 1e-12 relative residual floor, an
/// energy error at second order; what is left is the two runs' rounding,
/// about 1e-12. The bar is `[casscf]`'s own start from its files.
const START_BAR: f64 = 1e-10;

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
