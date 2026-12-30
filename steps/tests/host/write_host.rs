//! The run's directories with no device (tier 3, `docs/step_files.md`,
//! "Config"): `input` and `output` read against the config's directory,
//! `output` defaulting to `fbf_output`; setup's refusals of an `input` that
//! is `output`, an `output` that exists and an `input` that does not, each
//! `InvalidConfig` naming the key; no output directory after a failed setup
//! or a dry budget, twice in a row against one config; and the tests'
//! configs writing nothing.

#![expect(
    clippy::disallowed_macros,
    reason = "a test's paths, outside any step's body"
)]

use std::path::PathBuf;

use fb_core::error_handling::ErrorKind;
use fb_core_gpu::budget::Backing;
use fb_steps::{Config, MainBus, run};

use crate::common;

/// A fresh, empty directory `name` in the target's scratch directory, a
/// config's own, with water's geometry beside it.
fn config_dir(name: &str) -> PathBuf {
    let dir = common::fresh_output(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(common::geometry("h2o.xyz"), dir.join("h2o.xyz")).unwrap();
    dir
}

/// Water in cc-pVDZ with the top-level keys `keys`, written to
/// `config.toml` in `dir` and read back as the file it is.
fn read(dir: &std::path::Path, keys: &str) -> Config {
    let path = dir.join("config.toml");
    std::fs::write(
        &path,
        format!("{keys}[molecule]\nxyz = \"h2o.xyz\"\n[basis]\nname = \"cc-pvdz\"\n"),
    )
    .unwrap();
    Config::read(&path).unwrap()
}

#[test]
fn input_and_output_are_read_against_the_configs_directory() {
    let dir = config_dir("directories_relative");
    assert!(
        !std::path::Path::new("h2o.xyz").exists(),
        "the working directory is not the config's"
    );
    let config = read(&dir, "");
    assert_eq!(config.output, Some(dir.join("fbf_output")));
    assert_eq!(config.input, None);
    let config = read(&dir, "input = \"run1\"\noutput = \"runs/run2\"\n");
    assert_eq!(config.input, Some(dir.join("run1")));
    assert_eq!(config.output, Some(dir.join("runs/run2")));
}

#[test]
fn setup_refuses_an_input_that_is_output_an_existing_output_and_a_missing_input() {
    let dir = config_dir("directories_refused");
    std::fs::create_dir(dir.join("run1")).unwrap();
    for (keys, named) in [
        ("input = \"run1\"\noutput = \"run1\"\n", "input = \""),
        ("input = \"run1\"\noutput = \"./run1/\"\n", "input = \""),
        ("output = \"run1\"\n", "output = \""),
        ("input = \"run0\"\n", "input = \""),
        ("input = \"h2o.xyz\"\n", "input = \""),
    ] {
        let Err(error) = MainBus::setup(read(&dir, keys), Backing::Dry) else {
            panic!("{keys:?} is set up");
        };
        println!("{keys:?}: {}", error.message);
        assert_eq!(error.kind, ErrorKind::InvalidConfig, "{keys:?}");
        assert!(
            error.message.starts_with(named),
            "{keys:?}: {}",
            error.message
        );
    }
    // Each refusal named its directory and made none.
    assert!(!dir.join("run0").exists() && !dir.join("fbf_output").exists());
}

#[test]
fn a_failed_setup_makes_no_output() {
    let dir = config_dir("directories_failed_setup");
    let mut config = read(&dir, "");
    // Water's ten electrons are no doublet: refused in setup, before any
    // device is read.
    config.molecule.multiplicity = 2;
    let Err(error) = run(config, Backing::Real) else {
        panic!("a neutral water doublet is set up");
    };
    assert_eq!(error.kind, ErrorKind::InvalidConfig, "{}", error.message);
    assert!(
        !dir.join("fbf_output").exists(),
        "a failed setup made output"
    );
}

/// A dry budget writes nothing, twice in a row against one config, and
/// reports nothing: no step ran, so [`fb_steps::Run::report`] reads no
/// `Output` (it alone catches a report that reads the unexecuted plan's
/// outputs). With `output` unset, [`fb_steps::Run::write`] writes nothing
/// either and is no error (a third turn).
#[test]
fn a_dry_budget_writes_nothing_twice_in_a_row() {
    let dir = config_dir("directories_dry");
    for turn in 0..3 {
        let mut config = read(&dir, "[eri]\naux_basis = \"cc-pvdz-jkfit\"\n[scf]\n");
        if turn == 2 {
            config.output = None;
        }
        let run = run(config, Backing::Dry).unwrap_or_else(|e| panic!("turn {turn}: {e}"));
        assert!(
            run.table.starts_with("memory budget: accepted\n"),
            "{}",
            run.table
        );
        assert!(run.report().is_empty(), "turn {turn} reported");
        run.write().unwrap();
        assert!(!dir.join("fbf_output").exists(), "turn {turn} wrote output");
    }
}

/// The tests' configs built in code unset `output`, so a test's run writes
/// nothing beside the geometries.
#[test]
fn the_tests_configs_write_nothing() {
    assert_eq!(common::config("h2o.xyz", "sto-3g", None).output, None);
    assert_eq!(common::chain("h2o.xyz").output, None);
    let case = serde_json::json!({
        "name": "h2", "charge": 0, "multiplicity": 1, "basis": "sto-3g",
        "aux_basis": "cc-pvdz-jkfit",
        "atoms": [
            {"symbol": "H", "coord": [0.0, 0.0, 0.0]},
            {"symbol": "H", "coord": [0.0, 0.0, 1.4]},
        ],
    });
    assert_eq!(common::reference_config(&case, "write_host_").output, None);
}
