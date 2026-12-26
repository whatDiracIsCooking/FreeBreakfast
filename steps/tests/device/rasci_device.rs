//! `[rasci]` on a card (tier 4): the example's space, water in 6-31G over
//! `ras = [2, 2, 2]` at two holes and two electrons, its two roots against
//! the DF RASCI reference (`docs/rasscf.md`, "The bars"), and the step's
//! files' round trip (`docs/step_files.md`, "The round-trip tests"), in
//! one run of the chain and one load. `tests/device/examples.rs`'
//! `rasci_example` runs the example through the binary against the same
//! reference. And the core-excited chain on ammonia, from its ground
//! state's files: the four roots with a hole in the 1s and their dipoles
//! (`[rasci] transition_dipoles`).
//!
//! Every run is NaN-filled and under the allocation record
//! (`tests/common`), about a second on an RTX A6000.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_steps::{Config, RasciStep, RasscfStep, run};

use common::max_abs_difference;

/// The roots against the reference's, hartree: the CASCI's bar, first
/// order in the run's own SCF's error (`docs/rasscf.md`, "The bars").
const ROOT_BAR: f64 = 1e-8;

/// The example's RASCI writes `rasci.json` and `rasci_rdm1.npy` and gives
/// `rasscf_df.json`'s two RASCI roots of the same water and space (its
/// two-root case's, at the SCF's orbitals) at [`ROOT_BAR`]; the load reads
/// the files back into the same `Output`, bitwise.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_rasci_gives_the_references_roots_and_its_files_round_trip() {
    // FULL CHAIN: the step's one chain run, its files' round trip.
    let text = "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"6-31g\"\n\
                [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\nenergy_tolerance = 1e-12\n\
                commutator_tolerance = 1e-10\n\
                [rasci]\nras = [2, 2, 2]\nnelecas = 6\nmax_holes = 2\nmax_electrons = 2\n\
                nroots = 2\n";
    let (ran, loaded) = common::round_trip::<RasciStep>(
        text,
        Backing::Real,
        "rasci",
        &["rasci.json", "rasci_rdm1.npy"],
    );
    let (ran, loaded) = (ran.plan.output(RasciStep), loaded.plan.output(RasciStep));
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/rasscf_df.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let case = (reference["cases"].as_array().unwrap().iter())
        .find(|c| c["name"] == "h2o_631g_ras222_sa2")
        .expect("the space is in the reference");
    let want: Vec<f64> = (case["rasci"]["roots"].as_array().unwrap().iter())
        .map(|r| r["energy"].as_f64().unwrap())
        .collect();
    let miss = max_abs_difference(ran.energies(), &want);
    println!(
        "rasci: {:?} against {want:?}, max |dE| = {miss:.1e}; <S^2> {:?}",
        ran.energies(),
        ran.spin_squares()
    );
    assert!(miss <= ROOT_BAR, "max |dE| = {miss:e} over {ROOT_BAR:e}");
    assert_eq!(ran.ras().map(|s| s.ras()), Some([2, 2, 2]));
    assert_eq!(ran.energies(), loaded.energies());
    assert_eq!(ran.spin_squares(), loaded.spin_squares());
    assert_eq!(ran.rdm1(), loaded.rdm1());
    for k in 0..2 {
        assert_eq!(ran.natural_occupations(k), loaded.natural_occupations(k));
    }
}

/// The core-excited reference's directory (`tools/emit/hexs_reference.py`).
fn hexs() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mcscf/gpu/tests/data/caspt2/hexs")
}

/// The energies of the reference's case `name`, hartree.
pub(crate) fn hexs_energies(name: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(hexs().join("hexs.json")).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    (doc["cases"][name]["energies"].as_array().unwrap().iter())
        .map(|e| e.as_f64().unwrap())
        .collect()
}

/// How far the examples' ground state at `energy` is off the reference's.
pub(crate) fn ground_off(energy: f64) -> f64 {
    (energy - hexs_energies("nh3_str2_631g_hexs114_ground")[0]).abs()
}

/// A core-excited root, hartree, and a dipole's component, a.u., from the
/// run's own ground state: first order in its orbitals' error
/// (`docs/rasscf.md`, "The bars").
const FROM_ITS_OWN_GROUND: f64 = 1e-6;

/// `rasci.json` of `examples/hexs.toml` against the reference: the four
/// roots and each dipole's components, a root's sign free, at
/// [`FROM_ITS_OWN_GROUND`], and each f and excitation energy the ones its
/// numbers give.
pub(crate) fn check_core_excited(json: &serde_json::Value) {
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        (v.as_array().unwrap().iter())
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let energies = numbers(&json["energies"]);
    let off = max_abs_difference(&energies, &hexs_energies("nh3_str2_631g_hexs114"));
    println!("the core-excited roots are off by {off:.1e}");
    assert!(off <= FROM_ITS_OWN_GROUND, "a root is off by {off:e}");
    let read = |file: &str| {
        let dir = hexs().join("nh3_str2_631g_hexs114_dipoles");
        fb_io::npy::read_npy(&dir.join(file)).unwrap().data
    };
    // Fortran order: root k's component x at k + 4 x.
    let (dipoles, overlaps) = (read("dipole.npy"), read("overlap.npy"));
    let pairs = json["transition_dipoles"].as_array().unwrap();
    assert_eq!(pairs.len(), 4, "one ground state, four roots");
    for (k, pair) in pairs.iter().enumerate() {
        assert_eq!(
            (pair["from"].as_u64(), pair["to"].as_u64()),
            (Some(0), Some(k as u64))
        );
        let got: Vec<f64> = (numbers(&pair["dipole"]).into_iter())
            .chain([pair["overlap"].as_f64().unwrap()])
            .collect();
        let want = [dipoles[k], dipoles[k + 4], dipoles[k + 8], overlaps[k]];
        let off = [1.0, -1.0]
            .map(|sign| {
                max_abs_difference(&got.iter().map(|x| sign * x).collect::<Vec<_>>(), &want)
            })
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        println!("0 -> {k}: {got:?}, off by {off:.1e}");
        assert!(off <= FROM_ITS_OWN_GROUND, "0 -> {k} is off by {off:e}");
        let (de, f) = (&pair["excitation_energy"], &pair["oscillator_strength"]);
        let (de, f) = (de.as_f64().unwrap(), f.as_f64().unwrap());
        let square: f64 = got[..3].iter().map(|x| x * x).sum();
        assert!(
            (f - 2.0 / 3.0 * de * square).abs() <= 1e-12 * f,
            "0 -> {k}: f = {f}"
        );
        assert!((13.0..17.0).contains(&de), "0 -> {k}: {de} hartree");
    }
}

/// `examples/hexs_ground.toml` as a run of the library into a fresh
/// directory, its ground state at [`ROOT_BAR`] of the reference's.
fn ammonias_ground_state() -> PathBuf {
    let dir = common::fresh_output("hexs_ground");
    let mut config = example("hexs_ground.toml");
    config.output = Some(dir.clone());
    let ground = run(config, Backing::Real).expect("the ground state");
    ground.write().unwrap();
    let off = ground_off(ground.plan.output(RasscfStep).energies()[0]);
    println!("the ground state is off by {off:.1e}");
    assert!(off <= ROOT_BAR, "the ground state is off by {off:e}");
    dir
}

/// The config of `examples/<file>`.
fn example(file: &str) -> Config {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples");
    Config::read(&examples.join(file)).unwrap()
}

/// The two core-excited examples as runs of the library: from the files of
/// ammonia's ground state, its 1s held, the four roots with a hole there
/// and their dipoles ([`check_core_excited`]).
#[test]
#[ignore = "tier 4: needs a GPU"]
fn ammonias_core_excited_states_follow_its_ground_state() {
    // FULL CHAIN: the ground state's files are the RASCI's start.
    let dir = common::fresh_output("hexs");
    let mut config = example("hexs.toml");
    config.input = Some(ammonias_ground_state());
    config.output = Some(dir.clone());
    let roots = run(config, Backing::Real).expect("the core-excited roots");
    roots.write().unwrap();
    let text = std::fs::read_to_string(dir.join("rasci.json")).unwrap();
    check_core_excited(&serde_json::from_str(&text).unwrap());
}
