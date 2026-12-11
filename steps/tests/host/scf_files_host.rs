//! The SCF's load refused at setup, with no device (tier 3): a dry budget
//! of water in cc-pVDZ over cc-pVDZ-JKFIT loading the SCF from files
//! written here, of the right shapes but no run's values
//! (`docs/step_files.md`, "Loading"). A load checks the files' sizes and
//! `scf.json`'s `n_alpha` and `n_beta` against the config; each refusal is
//! `InvalidConfig` naming `[scf]`, not a panic. The round trip itself
//! is `scf_files_device.rs`'s.

use crate::common;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, run};

/// Water's AOs in cc-pVDZ.
const N: usize = 24;

/// Water's chain loading the SCF from `input`, as the cation's doublet
/// when `cation`.
fn config(input: &std::path::Path, cation: bool) -> Config {
    let charge = if cation {
        "charge = 1\nmultiplicity = 2\n"
    } else {
        ""
    };
    let text = format!(
        "[molecule]\nxyz = \"h2o.xyz\"\n{charge}[basis]\nname = \"cc-pvdz\"\n\
         [eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\nload = true\n"
    );
    let mut config = Config::parse(&text, &common::geometry("")).unwrap();
    config.output = None;
    config.input = Some(input.to_path_buf());
    config
}

/// A fresh `input` holding the SCF's files: `scf.json` with occupations
/// `(n_alpha, n_beta)`, C and ε, and with `fock` the open shell's
/// `fock.npy`.
fn files(name: &str, (n_alpha, n_beta): (usize, usize), fock: bool) -> std::path::PathBuf {
    let dir = common::fresh_output(name);
    std::fs::create_dir(&dir).unwrap();
    let record = serde_json::json!({
        "energy": -76.0,
        "residual": 1e-8,
        "iterations": 9,
        "converged": true,
        "fp32_iterations": 0,
        "guess_rank": 7,
        "n_alpha": n_alpha,
        "n_beta": n_beta,
    });
    std::fs::write(dir.join("scf.json"), format!("{record:#}\n")).unwrap();
    fb_io::npy::write_npy(&dir.join("orbitals.npy"), &[N, N], &[0.0; N * N]).unwrap();
    fb_io::npy::write_npy(&dir.join("orbital_energies.npy"), &[N], &[0.0; N]).unwrap();
    if fock {
        fb_io::npy::write_npy(&dir.join("fock.npy"), &[N, N], &[0.0; N * N]).unwrap();
    }
    dir
}

/// `config`'s dry run refused at setup as a config error naming `[scf]`
/// and holding each of `words`.
fn refused(config: Config, words: &[&str]) {
    let Err(error) = run(config, Backing::Dry) else {
        panic!("refused at setup: {words:?}");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        error.message.starts_with("[scf] load = true:"),
        "{}",
        error.message
    );
    for word in words {
        assert!(error.message.contains(word), "{word}: {}", error.message);
    }
}

/// Files of the config's occupations pass a dry setup, closed and open;
/// `scf.json`'s `n_alpha` or `n_beta` not the config's is refused, each
/// way round.
#[test]
fn a_loaded_scfs_occupations_are_the_configs() {
    // The closed record beside a fock.npy, so the cation's load is
    // refused for its occupations, not the missing file.
    let closed = files("scf_files_host_closed", (5, 5), true);
    run(config(&closed, false), Backing::Dry).expect("water's own occupations");
    refused(
        config(&closed, true),
        &["scf.json", "n_alpha 5 and n_beta 5"],
    );
    let open = files("scf_files_host_open", (5, 4), true);
    run(config(&open, true), Backing::Dry).expect("the cation's own occupations");
    refused(
        config(&open, false),
        &["scf.json", "n_alpha 5 and n_beta 4"],
    );
    let beta = files("scf_files_host_beta", (5, 4), false);
    refused(config(&beta, false), &["n_beta 4", "the config 5 and 5"]);
    for dir in [closed, open, beta] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// Each of the open shell's four files missing, ε one longer than `n_ao`,
/// and a `scf.json` that is not the record are each refused at a dry
/// setup, naming the file.
#[test]
fn a_loaded_scfs_missing_or_misshapen_files_are_refused() {
    for file in [
        "scf.json",
        "orbitals.npy",
        "orbital_energies.npy",
        "fock.npy",
    ] {
        let dir = files("scf_files_host_missing", (5, 4), true);
        std::fs::remove_file(dir.join(file)).unwrap();
        refused(config(&dir, true), &[file, "missing"]);
        std::fs::remove_dir_all(dir).unwrap();
    }
    let dir = files("scf_files_host_shape", (5, 5), false);
    fb_io::npy::write_npy(&dir.join("orbital_energies.npy"), &[N + 1], &[0.0; N + 1]).unwrap();
    refused(config(&dir, false), &["orbital_energies.npy", "[25]"]);
    std::fs::write(dir.join("scf.json"), "{\"energy\": -76.0}\n").unwrap();
    fb_io::npy::write_npy(&dir.join("orbital_energies.npy"), &[N], &[0.0; N]).unwrap();
    refused(config(&dir, false), &["scf.json"]);
    std::fs::remove_dir_all(dir).unwrap();
}
