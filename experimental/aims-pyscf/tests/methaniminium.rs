//! `examples/methaniminium.toml` (README, "A second molecule"): its committed
//! minimum and Hessian, and `spawn` and `trajectory` on a file's `[system]`,
//! each run as the binary it is.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use fb_aims::hessian::Hessian;
use fb_aims::initial::NormalModes;
use fb_aims_pyscf::Pyscf;
use fb_aims_pyscf::config::Config;

const SPAWN: &str = env!("CARGO_BIN_EXE_spawn");
const TRAJECTORY: &str = env!("CARGO_BIN_EXE_trajectory");

fn example() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/methaniminium.toml")
}

fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fb-aims-pyscf-{test}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// What the command printed, if it ended well, or its error.
fn ran(command: &mut Command) -> Result<String, String> {
    let out = command.output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    if out.status.success() {
        Ok(text(&out.stdout))
    } else {
        Err(text(&out.stderr))
    }
}

/// The committed Hessian is the config's molecule's at its geometry file's
/// minimum, 12 = 3 · 6 − 6 real modes, and a sample is drawn from it.
#[test]
fn the_minimum_has_twelve_real_modes() {
    let config = Config::load(&example()).unwrap();
    assert_eq!(config.system.charge, 1);
    let hessian = Hessian::load(&config.sampling.hessian).unwrap();
    assert_eq!(hessian.geometry, config.geometry().unwrap());
    let modes = NormalModes::new(&hessian).unwrap();
    let w = modes.frequencies();
    let cm: Vec<f64> = w.iter().map(|w| (w * 219_474.63).round()).collect();
    println!("{cm:?} 1/cm");
    assert_eq!(w.len(), 12);
    assert!(w.iter().all(|w| *w > 0.0));
    assert_eq!(config.start(0).unwrap().masses.len(), 18);
}

/// A flag that does not fit, or a file that is not there, is refused by name
/// where there is no PySCF.
#[test]
fn a_wrong_system_is_refused_before_pyscf_is_missed() {
    let dir = scratch("system-refusals");
    let path = example();
    let file = path.to_str().unwrap();
    let refused = |bin: &str, args: &[&str], what: &str| {
        let mut command = Command::new(bin);
        command.args(args).env("VIRTUAL_ENV", dir.join("no-venv"));
        let e = ran(command.current_dir(&dir)).unwrap_err();
        assert!(e.contains(what), "{what:?} is not in {e}");
    };
    for bin in [SPAWN, TRAJECTORY] {
        refused(bin, &["--system", "absent.toml"], "absent.toml");
        refused(bin, &["--index", "0"], "--index is a sample of --system's");
        refused(bin, &["--system", file], "No module named 'pyscf'");
    }
    refused(
        TRAJECTORY,
        &["--system", file, "--pi", "0,6"],
        "--pi [0, 6]",
    );
    refused(TRAJECTORY, &["--system", file, "--state", "2"], "--state 2");
    // Ethylene's run is not gone on with as methaniminium's.
    fs::write(dir.join("system.txt"), "Problem { ethylene }\n").unwrap();
    let args = ["--system", file, "--resume", "--out", "."];
    refused(SPAWN, &args, "is a run of Problem { ethylene }");
}

/// Two steps of `spawn --system` with the flags that are the file's own
/// settings are the first two of `aims run`: the same start, state, masses and
/// curvature, each number of the three output files within 1e-7 of the other's
/// (PySCF's threads sum in no fixed order).
#[test]
fn spawn_on_a_file_starts_as_aims_run_does() {
    match Pyscf::new() {
        Ok(_) => {}
        Err(err) if std::env::var_os("FB_AIMS_PYSCF_SKIP").is_some() => {
            eprintln!("SKIP spawn_on_a_file_starts_as_aims_run_does: {err}");
            return;
        }
        Err(err) => panic!("spawn_on_a_file_starts_as_aims_run_does needs PySCF: {err}"),
    }
    let dir = scratch("spawn-system");
    let path = example();
    let mut text = fs::read_to_string(&path).unwrap();
    for (from, to) in [
        ("time = 2480.0", "time = 20.0"),
        ("methaniminium-runs", dir.to_str().unwrap()),
        (
            "methaniminium-s0",
            path.with_file_name("methaniminium-s0").to_str().unwrap(),
        ),
        (
            "methaniminium-start",
            path.with_file_name("methaniminium-start").to_str().unwrap(),
        ),
    ] {
        assert!(text.contains(from), "{from}");
        text = text.replace(from, to);
    }
    let file = dir.join("short.toml");
    fs::write(&file, text).unwrap();
    let mut aims = Command::new(env!("CARGO_BIN_EXE_aims"));
    ran(aims.arg("run").arg(&file).args(["--index", "4"])).unwrap();
    let hessian = path.with_file_name("methaniminium-s0.hessian");
    let mut spawn = Command::new(SPAWN);
    spawn.arg("--system").arg(&file).args(["--index", "4"]);
    spawn.args(["--mode", "crude", "--propagator", "orthonormal"]);
    spawn.args(["--substeps", "4", "--time", "20", "--dt", "10"]);
    spawn.arg("--curvature").arg(&hessian);
    let said = ran(spawn.arg("--out").arg(dir.join("spawn"))).unwrap();
    assert!(
        said.contains("SA-2-CASSCF(2,2)/6-31g*, sample 4 on S1"),
        "{said}"
    );
    for name in ["populations.txt", "tbfs.txt", "amplitudes.txt"] {
        let read = |d: &str| -> Vec<f64> {
            let text = fs::read_to_string(dir.join(d).join(name)).unwrap();
            let lines = text.lines().filter(|l| !l.starts_with('#'));
            lines
                .flat_map(str::split_whitespace)
                .map(|x| x.parse().unwrap())
                .collect()
        };
        let (a, b) = (read("sample-4"), read("spawn"));
        assert!(a.len() > 6 && a.len() == b.len(), "{name}: {}", a.len());
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() <= 1e-7, "{name}: {a} against {b}");
        }
    }
}
