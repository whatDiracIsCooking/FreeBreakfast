//! `free-breakfast-accd` run as a process (tier 3: it links no library): its
//! cc-pVDZ set at the defaults against the committed
//! `data/aux_basis/cc-pVDZ-acCD-6-6.json`, and its refusals, each its kind's
//! pinned exit code and a message naming the cause, with nothing written.
//!
//! The bar is not bitwise, for the reason `tests/stamps.rs` gives: the set
//! may be regenerated on another architecture, whose libm rounds `exp`,
//! `cosh` and `sqrt` its own way. On the machine that wrote it the document
//! is the same bytes. Elsewhere the metadata and every count match exactly,
//! each exponent within 1e-12 relative, and each coefficient within 1e-8 of
//! its function's largest: `fb-stamps`' `every_committed_set_is_the_generator_at_its_defaults`
//! holds every set in the Coulomb norm at 1e-8, of which this is the
//! coefficient-wise reading. One run each.
//!
//! Each case's directory is its own, under cargo's `CARGO_TARGET_TMPDIR`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fb_core::error_handling::ErrorKind;
use serde_json::Value;

/// A fresh, empty directory named `name`.
fn workdir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `free-breakfast-accd <args>`, its output printed.
fn accd(args: &[&str]) -> Output {
    let out = Command::new(env!("CARGO_BIN_EXE_free-breakfast-accd"))
        .args(args)
        .output()
        .expect("free-breakfast-accd starts");
    println!("{}", String::from_utf8_lossy(&out.stdout));
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    out
}

/// The JSON document at `path`.
fn read(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// The decimal strings of `value`, a JSON array of them.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e.as_str().unwrap().parse().unwrap())
        .collect()
}

#[test]
fn cc_pvdz_is_the_committed_set() {
    let dir = workdir("accd_cc_pvdz");
    let written = dir.join("set.json");
    let out = accd(&[
        "cc-pVDZ",
        "cc-pVDZ-acCD-6-6",
        "-o",
        written.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "the run succeeds");
    let committed =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/aux_basis/cc-pVDZ-acCD-6-6.json");
    let (mine, theirs) = (read(&written), read(&committed));
    let elements = theirs["elements"].as_object().unwrap();
    for key in theirs.as_object().unwrap().keys() {
        if key != "elements" {
            assert_eq!(mine[key], theirs[key], "{key}");
        }
    }
    assert_eq!(mine["elements"].as_object().unwrap().len(), elements.len());
    for (z, element) in elements {
        let want = element["electron_shells"].as_array().unwrap();
        let got = mine["elements"][z]["electron_shells"].as_array().unwrap();
        assert_eq!(got.len(), want.len(), "Z={z}: shells");
        assert_eq!(mine["elements"][z]["references"], element["references"]);
        for (a, b) in got.iter().zip(want) {
            for key in ["function_type", "region", "angular_momentum"] {
                assert_eq!(a[key], b[key], "Z={z}: {key}");
            }
            let l = &b["angular_momentum"];
            for (p, q) in numbers(&a["exponents"])
                .iter()
                .zip(numbers(&b["exponents"]))
            {
                assert!(
                    (p - q).abs() <= 1e-12 * q,
                    "Z={z} l={l}: exponent {p:e} against {q:e}"
                );
            }
            let (columns, theirs) = (
                a["coefficients"].as_array().unwrap(),
                b["coefficients"].as_array().unwrap(),
            );
            assert_eq!(columns.len(), theirs.len(), "Z={z} l={l}: functions");
            for (c, d) in columns.iter().zip(theirs) {
                let (c, d) = (numbers(c), numbers(d));
                assert_eq!(c.len(), d.len(), "Z={z} l={l}: primitives");
                let scale = d.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                for (x, y) in c.iter().zip(&d) {
                    assert!(
                        (x - y).abs() <= 1e-8 * scale,
                        "Z={z} l={l}: coefficient {x:e} against {y:e}"
                    );
                }
            }
        }
    }
}

/// `--max-l` caps every element and is recorded; the cap's log line names
/// each element it binds on, and only when no `--max-l` overrides it.
#[test]
fn max_l_is_recorded_and_the_cap_is_logged() {
    let dir = workdir("accd_max_l");
    let written = dir.join("set.json");
    let out = accd(&[
        "sto-3g",
        "t",
        "--max-l",
        "1",
        "-o",
        written.to_str().unwrap(),
    ]);
    assert!(out.status.success());
    let document = read(&written);
    assert!(
        document["revision_description"]
            .as_str()
            .unwrap()
            .ends_with("(primitive candidate threshold 1e-6, contraction threshold 1e-6, max l 1)"),
        "{}",
        document["revision_description"]
    );
    let top = document["elements"]
        .as_object()
        .unwrap()
        .values()
        .flat_map(|e| e["electron_shells"].as_array().unwrap().iter())
        .map(|s| s["angular_momentum"][0].as_i64().unwrap())
        .max();
    assert_eq!(top, Some(1));

    let out = accd(&["cc-pVTZ", "t", "-o", dir.join("tz.json").to_str().unwrap()]);
    assert!(out.status.success());
    let log = String::from_utf8_lossy(&out.stderr) + String::from_utf8_lossy(&out.stdout);
    assert!(
        log.contains("Fe: aux truncated at l=6 (full span 8)"),
        "the cap is logged"
    );
}

/// A refused run exits with `kind`'s code, its message naming each of
/// `named`, and writes nothing.
fn expect_refused(args: &[&str], kind: ErrorKind, named: &[&str], dir: &Path) {
    let out = accd(args);
    assert_eq!(out.status.code(), Some(kind.exit_code()), "{kind:?}'s code");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "no panic");
    for name in named {
        assert!(stderr.contains(name), "the message names {name}");
    }
    assert_eq!(
        std::fs::read_dir(dir).unwrap().count(),
        0,
        "nothing written"
    );
}

#[test]
fn bad_command_lines_are_refused_as_invalid_config() {
    let dir = workdir("accd_refused");
    let out = dir.join("set.json");
    let out = out.to_str().unwrap();
    for (args, named) in [
        (vec!["cc-pVDZ", "-o", out], vec!["<orbital> <name>"]),
        (
            vec!["cc-pVDZ", "n", "--max-l", "-1", "-o", out],
            vec!["--max-l"],
        ),
        (
            vec!["cc-pVDZ", "n", "--contraction-threshold", "0", "-o", out],
            vec!["--contraction-threshold"],
        ),
        (
            vec![
                "cc-pVDZ",
                "n",
                "--primitive-candidate-threshold",
                "nan",
                "-o",
                out,
            ],
            vec!["--primitive-candidate-threshold"],
        ),
        (
            vec!["cc-pVDZ", "n", "--threshold", "1e-6", "-o", out],
            vec!["unknown option --threshold"],
        ),
        (vec!["cc-pVDZ", "n", "-o"], vec!["-o takes a value"]),
    ] {
        expect_refused(&args, ErrorKind::InvalidConfig, &named, &dir);
    }
}

#[test]
fn an_unknown_orbital_set_is_refused_as_io() {
    let dir = workdir("accd_unknown");
    let out = dir.join("set.json");
    expect_refused(
        &["no-such-basis", "n", "-o", out.to_str().unwrap()],
        ErrorKind::Io,
        &["no-such-basis"],
        &dir,
    );
}
