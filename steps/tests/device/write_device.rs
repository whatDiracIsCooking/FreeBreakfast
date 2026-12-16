//! The run's record and the chain of loads on a card (tier 4): water's
//! DF-RHF in cc-pVDZ over cc-pVDZ-JKFIT, one run of three plans
//! (`docs/step_files.md`, "What is written", "The round-trip tests").
//!
//! 1. **The first** runs and writes: the SCF's files are in its `output`
//!    once `run` returns, before [`Run::write`], which then adds
//!    `timing.json` and writes `budget.txt` again; the directory is the
//!    record and the SCF's files, nothing else. `budget.txt` is the run's
//!    table after execute, `timing.json`
//!    names the profile that built it and the steps the run timed, in its
//!    order, and `config.toml` and `h2o.xyz` are the config's text and the
//!    geometry's bytes.
//! 2. **The second** loads the SCF from the first's directory and, writing
//!    by default, writes the SCF's files again: the same bytes.
//! 3. **The third** loads the SCF from the second's.
//!
//! **The bars, by analysis, one run.** What the third run's SCF read from
//! a file is the first run's bitwise: the scalars of `scf.json`, C and ε
//! are the bytes the first wrote, copied unchanged by the second, with no
//! arithmetic between them (serde_json writes each double in its shortest
//! round-trip form and reads it back exactly). D, which each load rebuilds
//! from C on gpu0, is held to `rohf_device.rs`'s density bar, `1e-12
//! max|D|`, as `scf_files_device.rs` holds one load's. The load runs no
//! loop. Three SCFs of water, about 5 s in a debug build; it is its
//! family's representative, the one case of the chain, so it is no slow
//! case (`docs/testing.md`, "Slow cases").

#![allow(
    clippy::disallowed_macros,
    reason = "a test's host checks, outside any step's body"
)]

use crate::common;

use std::path::{Path, PathBuf};

use fb_core_gpu::budget::Backing;
use fb_core_gpu::flow::Bus;
use fb_steps::{Config, Run, ScfStep, run};
use serde_json::Value;

use common::{max_abs, max_abs_difference};

/// D's bar, relative to its largest element: `rohf_device.rs`'s.
const DENSITY_BAR: f64 = 1e-12;

/// The SCF's files, a closed shell's.
const SCF_FILES: [&str; 3] = ["scf.json", "orbitals.npy", "orbital_energies.npy"];

/// Whether `a` and `b` hold the same bits.
fn bitwise(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The names in `dir`, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// `dir`'s `timing.json`.
fn timing(dir: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("timing.json")).unwrap()).unwrap()
}

/// Water's chain into a fresh `<name>`, loading the SCF from `input`
/// when given; run and its record written.
fn chain_run(name: &str, input: Option<&PathBuf>) -> (Run, PathBuf) {
    let dir = common::fresh_output(name);
    let mut config: Config = match input {
        Some(_) => common::chain_with("h2o.xyz", "[scf]\nload = true\n"),
        None => common::chain("h2o.xyz"),
    };
    config.input = input.cloned();
    config.output = Some(dir.clone());
    let run = run(config, Backing::Real).expect("the chain runs");
    for file in SCF_FILES {
        assert!(dir.join(file).is_file(), "{name}: {file} at the step's end");
    }
    assert!(
        !dir.join("timing.json").exists(),
        "{name}: before Run::write"
    );
    run.write().unwrap();
    (run, dir)
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_loaded_scf_writes_its_files_and_a_third_run_loads_them() {
    let (first, first_dir) = chain_run("write_device_first", None);

    // The directory is the record and the SCF's files: `Run::write` added
    // `timing.json` and wrote `budget.txt` again, the table after execute.
    let mut want: Vec<String> = ["budget.txt", "config.toml", "h2o.xyz", "timing.json"]
        .into_iter()
        .chain(SCF_FILES)
        .map(str::to_owned)
        .collect();
    want.sort();
    assert_eq!(names(&first_dir), want);
    assert_eq!(
        std::fs::read_to_string(first_dir.join("budget.txt")).unwrap(),
        first.table
    );
    let record = timing(&first_dir);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    assert_eq!(record["profile"], profile);
    let timed: Vec<&str> = record["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    let ran: Vec<&str> = first.steps.iter().map(|s| s.name).collect();
    assert_eq!(timed, ran);
    // The record's copies: the config's text, which names the geometry by
    // its path, and the geometry's bytes.
    let config = std::fs::read_to_string(first_dir.join("config.toml")).unwrap();
    assert!(config.contains("xyz = \"h2o.xyz\""), "{config}");
    assert_eq!(
        std::fs::read(first_dir.join("h2o.xyz")).unwrap(),
        std::fs::read(common::geometry("h2o.xyz")).unwrap()
    );

    let (second, second_dir) = chain_run("write_device_second", Some(&first_dir));
    assert!(second.loaded("scf"), "the second run loads the SCF");
    drop(second);
    for file in SCF_FILES {
        assert_eq!(
            std::fs::read(second_dir.join(file)).unwrap(),
            std::fs::read(first_dir.join(file)).unwrap(),
            "the loaded SCF writes {file}'s bytes as read"
        );
    }

    let (third, third_dir) = chain_run("write_device_third", Some(&second_dir));
    for s in timing(&third_dir)["steps"].as_array().unwrap() {
        let at = s["name"].as_str().unwrap();
        assert_eq!(s["loaded"], at == "scf", "the third run's {at}");
    }

    let (a, b) = (first.plan.output(ScfStep), third.plan.output(ScfStep));
    assert_eq!(a.energy().to_bits(), b.energy().to_bits(), "energy");
    assert_eq!(a.residual().to_bits(), b.residual().to_bits(), "residual");
    assert_eq!(a.iterations(), b.iterations(), "iterations");
    assert_eq!(a.converged(), b.converged(), "converged");
    assert_eq!(a.fp32_iterations(), b.fp32_iterations(), "fp32_iterations");
    assert_eq!(a.guess_rank(), b.guess_rank(), "guess_rank");
    assert!(bitwise(a.c(), b.c()), "C");
    assert!(bitwise(a.epsilon(), b.epsilon()), "ε");
    assert!(
        common::scope(&third, "scf", "loop").is_none(),
        "the load ran no loop"
    );
    let dims = &third.plan.bus().shared().dims;
    assert_eq!((dims.n_alpha, dims.n_beta), (5, 5), "water's closed shell");
    let error = max_abs_difference(b.d(), a.d()) / max_abs(a.d());
    println!(
        "chain: E = {} after three runs, max |D_third - D_first| / max |D| = {error:.2e} \
         (bar {DENSITY_BAR:e})",
        b.energy()
    );
    assert!(!error.is_nan() && error <= DENSITY_BAR, "D {error:e}");
    for dir in [first_dir, second_dir, third_dir] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// An output directory that cannot be made is an `Io` error naming it,
/// after budget mode and before any step runs: water in STO-3G with
/// `output` under a regular file, which setup's check that the directory
/// does not exist lets through. It alone catches the record's first write
/// failing silently (a run that goes on with nowhere to write) or as
/// another kind, which a run into a fresh directory never reaches. One
/// budget mode over the overlap's chain, well under a second.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn an_output_directory_that_cannot_be_made_is_an_io_error_naming_it() {
    let dir = common::fresh_output("output_under_a_file");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("a_file");
    std::fs::write(&file, "not a directory\n").unwrap();
    let mut config = common::config("h2o.xyz", "sto-3g", None);
    let output = file.join("out");
    config.output = Some(output.clone());
    let Err(error) = run(config, Backing::Real) else {
        panic!("a run into '{}' succeeded", output.display());
    };
    println!("{}", error.message);
    assert_eq!(error.kind, fb_core::error_handling::ErrorKind::Io);
    let named = format!("cannot make the output directory '{}'", output.display());
    assert!(error.message.starts_with(&named), "{}", error.message);
    std::fs::remove_dir_all(&dir).unwrap();
}
