//! `[rasci]` on a card (tier 4): the example's space, water in 6-31G over
//! `ras = [2, 2, 2]` at two holes and two electrons, its two roots against
//! the DF RASCI reference (`docs/rasscf.md`, "The bars"), and the step's
//! files' round trip (`docs/step_files.md`, "The round-trip tests"), in
//! one run of the chain and one load. `tests/device/examples.rs`'
//! `rasci_example` runs the example through the binary against the same
//! reference.
//!
//! Every run is NaN-filled and under the allocation record
//! (`tests/common`), about a second on an RTX A6000.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's reference and host checks, outside any step's body"
)]

use crate::common;

use std::path::Path;

use fb_core_gpu::budget::Backing;
use fb_steps::RasciStep;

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
