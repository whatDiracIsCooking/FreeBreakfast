//! The `aims` and `spawn` binaries' wall-time limit, stop file, norm bounds and
//! siblings (#7077; README, "A wall-time limit and a stop file"): their exit
//! statuses, and an ensemble a loop of one command finishes.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fb_aims::run::POPULATIONS;
use fb_aims_pyscf::Pyscf;
use fb_aims_pyscf::analysis::OUTCOME;
use fb_aims_pyscf::config::{AT_FILE, AT_LIMIT};

const AIMS: &str = env!("CARGO_BIN_EXE_aims");
const SPAWN: &str = env!("CARGO_BIN_EXE_spawn");

/// A fresh directory for `test`, and the example to t = 20, two steps, in it.
fn config(test: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("fb-aims-pyscf-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let hessian = examples.join("ethylene-s0.hessian");
    let text = fs::read_to_string(examples.join("ethylene.toml"))
        .unwrap()
        .replace("time = 400.0", "time = 20.0")
        .replace("\"ethylene-s0.hessian\"", &format!("{hessian:?}"))
        .replace("\"ethylene-runs\"", "\"runs\"");
    let path = dir.join("ethylene.toml");
    fs::write(&path, text).unwrap();
    (dir, path)
}

fn aims(sub: &str, config: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(AIMS);
    command.arg(sub).arg(config).args(args);
    command.output().unwrap()
}

/// `(status, stdout and stderr)`.
fn said(out: &Output) -> (i32, String) {
    let text = [&out.stdout[..], &out.stderr[..]].concat();
    let text = String::from_utf8_lossy(&text).into_owned();
    (out.status.code().unwrap(), text)
}

/// Each flag is its key: a value the file would be refused for is refused by
/// `aims run`, `aims ensemble` and `spawn` alike, naming it, with no directory
/// made (no PySCF).
#[test]
fn a_flag_is_refused_as_its_key_is() {
    let (dir, path) = config("flags");
    for (flag, value, key, named) in [
        ("--wall", "0", "output.wall = 0", "--wall = 0"),
        (
            "--norm-step",
            "-1",
            "dynamics.norm_step = -1",
            "--norm-step = -1",
        ),
        (
            "--norm-run",
            "nan",
            "dynamics.norm_run = NaN",
            "--norm-run = NaN",
        ),
        (
            "--siblings",
            "3",
            "dynamics.siblings: refused",
            "--siblings: refused",
        ),
        (
            "--siblings",
            "0",
            "siblings.each_side = 0",
            "--siblings.each_side = 0",
        ),
        (
            "--siblings-overlap",
            "1",
            "siblings.overlap = 1",
            "siblings.overlap = 1",
        ),
    ] {
        for (sub, more) in [("run", &[][..]), ("ensemble", &["--samples", "2"])] {
            let (status, text) = said(&aims(sub, &path, &[&[flag, value], more].concat()));
            assert_eq!(status, 1, "{sub} {flag} {value}: {text}");
            assert!(text.contains(key), "{sub} {flag} {value}: {text}");
        }
        let mut spawn = Command::new(SPAWN);
        let out = spawn.args([flag, value]).current_dir(&dir).output();
        let (status, text) = said(&out.unwrap());
        assert_eq!(status, 1, "spawn {flag} {value}: {text}");
        assert!(text.contains(named), "spawn {flag} {value}: {text}");
    }
    assert!(!dir.join("runs").exists() && !dir.join("spawn-run").exists());
}

/// With the stop file there an ensemble starts nothing and exits with
/// `AT_FILE`, by the key and by the flag (no PySCF).
#[test]
fn an_ensemble_under_a_stop_file_starts_nothing() {
    let (dir, path) = config("stop-file");
    let stop = dir.join("stop");
    fs::write(&stop, "").unwrap();
    let samples = ["--samples", "2", "--jobs", "2"];
    let flag = [&samples[..], &["--stop-file", stop.to_str().unwrap()]].concat();
    let (status, text) = said(&aims("ensemble", &path, &flag));
    assert_eq!(status, i32::from(AT_FILE), "{text}");
    assert!(text.contains("[0, 1] not started"), "{text}");
    let keyed = fs::read_to_string(&path).unwrap();
    let keyed = keyed.replace("every = 5 ", "stop_file = \"stop\"\nevery = 5 ");
    fs::write(&path, keyed).unwrap();
    let (status, text) = said(&aims("ensemble", &path, &samples));
    assert_eq!(status, i32::from(AT_FILE), "{text}");
    assert!(!dir.join("runs").exists());
}

/// Two samples of two steps under a limit any step passes: the limit is the
/// invocation's, so each takes one step of one sample and leaves the other. The
/// same command exits with `AT_LIMIT` until the fourth, which has nothing left
/// for a fifth to do; every sample has its outcome and its three points.
#[test]
fn an_ensemble_under_a_wall_limit_ends_by_the_same_command() {
    if let Err(err) = Pyscf::new() {
        let test = "an_ensemble_under_a_wall_limit_ends_by_the_same_command";
        assert!(
            std::env::var_os("FB_AIMS_PYSCF_SKIP").is_some(),
            "{test} needs PySCF: {err}"
        );
        eprintln!("SKIP {test}: PySCF is not importable: {err}");
        return;
    }
    let (dir, path) = config("wall");
    let args = ["--samples", "2", "--cores", "2", "--wall", "1"];
    let runs: Vec<(i32, String)> = (0..5)
        .map(|_| said(&aims("ensemble", &path, &args)))
        .collect();
    for (_, text) in &runs {
        println!("{text}");
    }
    let limit = i32::from(AT_LIMIT);
    let statuses: Vec<i32> = runs.iter().map(|r| r.0).collect();
    assert_eq!(statuses, [limit, limit, limit, 0, 0]);
    assert!(runs[0].1.contains("[0] resumable, [1] not started"));
    assert!(runs[1].1.contains("[] resumable, [1] not started"));
    assert!(runs[2].1.contains("[1] resumable, [] not started"));
    assert!(runs[4].1.contains("2 already done"));
    for sample in ["sample-0", "sample-1"] {
        let run = dir.join("runs").join(sample);
        assert!(run.join(OUTCOME).exists());
        let points = fs::read_to_string(run.join(POPULATIONS)).unwrap();
        assert_eq!(points.lines().count(), 1 + 3, "{points}");
    }
    fs::remove_dir_all(&dir).unwrap();
}
