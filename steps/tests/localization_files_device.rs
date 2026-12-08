//! The localization's files on a card (tier 4): its round trip through
//! `common::round_trip` (`docs/step_files.md`, "The round-trip tests"),
//! water's DF-RHF in cc-pVDZ over cc-pVDZ-JKFIT under
//! `[scf.localization]`, under the NaN fill and the allocation
//! record every test binary of the steps installs (`tests/common`).
//!
//! **The bar, by analysis, one run: bitwise.** Everything the loaded
//! `Output` holds is read from a file: `C_local` is the bytes
//! `localized_orbitals.npy` holds, and L before and after and the sweeps
//! are `localization.json`'s, serde_json writing each double in its
//! shortest round-trip form and reading it back exactly, with no
//! arithmetic between them. Nothing reads the localization, so there is
//! no downstream product: the round trip is the whole test.

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's run"
)]

mod common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, LocalizationStep, run};

/// Water's localization, its table last.
const LOCALIZATION: &str = concat!(
    "[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n",
    "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[resources]\nnan_fill = true\n",
    // FULL CHAIN: a round trip, which runs the chain to write its files.
    "[scf.localization]\n",
);

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Water's localization written, then loaded: `localized_orbitals.npy`
/// the host copy `n_ao × n_alpha`, no `c_local.npy`; the loaded `Output`
/// the run's bitwise, field for field, and `Run::write` writing none of
/// the step's files, so those the helper read back were written by its
/// `run`. Then a `localization.json` that is not the record is refused at
/// a dry setup, naming the table and the file.
#[test]
#[ignore = "tier 4: needs a GPU"]
// FULL CHAIN: a round trip, which runs the chain to write its files.
fn waters_localization_round_trips_through_its_files() {
    let (ran, loaded) = common::round_trip::<LocalizationStep>(
        LOCALIZATION,
        Backing::Real,
        "localization_files_device",
        &["localization.json", "localized_orbitals.npy"],
    );
    let (a, b) = (
        ran.plan.output(LocalizationStep),
        loaded.plan.output(LocalizationStep),
    );
    let dims = &ran.plan.bus().shared().dims;
    let dir = ran.plan.bus().shared().config.output.clone().unwrap();
    let file = fb_io::npy::read_npy(&dir.join("localized_orbitals.npy")).unwrap();
    assert_eq!(file.shape, [dims.n_ao, dims.n_alpha], "C_local's shape");
    assert!(bitwise(&file.data, a.c()), "the file is the host copy");
    assert!(!dir.join("c_local.npy").exists(), "the old name is gone");
    assert!(bitwise(b.c(), a.c()), "the loaded C_local");
    assert_eq!(b.n_cols(), a.n_cols(), "the columns");
    assert_eq!(
        b.functional_before().to_bits(),
        a.functional_before().to_bits(),
        "L before"
    );
    assert_eq!(
        b.functional_after().to_bits(),
        a.functional_after().to_bits(),
        "L after"
    );
    assert_eq!(b.sweeps(), a.sweeps(), "the sweeps");
    println!(
        "water: loaded L {:.12} -> {:.12} in {} sweeps, C_local {} × {} bitwise",
        b.functional_before(),
        b.functional_after(),
        b.sweeps(),
        dims.n_ao,
        b.n_cols()
    );

    let input = common::fresh_output("localization_files_device_record");
    std::fs::create_dir(&input).unwrap();
    std::fs::copy(
        dir.join("localized_orbitals.npy"),
        input.join("localized_orbitals.npy"),
    )
    .unwrap();
    std::fs::write(input.join("localization.json"), "{ \"sweeps\": 1 }\n").unwrap();
    let mut config = Config::parse(
        &format!("{LOCALIZATION}[scf.localization]\nload = true\n"),
        &common::geometry(""),
    )
    .unwrap();
    config.output = None;
    config.input = Some(input.clone());
    let Err(error) = run(config, Backing::Dry) else {
        panic!("a localization.json that is not the record is refused");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with("[scf.localization] load = true")
            && error.message.contains("localization.json"),
        "{}",
        error.message
    );
    std::fs::remove_dir_all(&input).unwrap();
}
