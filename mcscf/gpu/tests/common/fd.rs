//! The finite-difference references (`docs/testing.md`, "Finite-difference
//! references are generated, not recomputed"): each test file's directional
//! differences, taken once by its generator case and committed under
//! `tests/data/`, with the command that writes them, the card and the
//! revision, and a guard value the checks hold the tree to, so a change to
//! the code the differences were taken from fails the check naming the
//! command.

#![allow(
    dead_code,
    reason = "each test binary uses its own part of the references' helper"
)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::{Value, json};

/// The variable that makes a generator case write its file; without it the
/// case returns at once, so no gate recomputes a difference.
pub const WRITE: &str = "FB_WRITE_FD_REFERENCES";

/// Whether this run writes the references.
pub fn writing() -> bool {
    std::env::var(WRITE).is_ok_and(|v| v == "1")
}

/// The command that writes `test`'s references: its generator case,
/// `writes_the_difference_references` of the module `test` of the device
/// binary, alone, in release, under [`WRITE`].
pub fn command(test: &str) -> String {
    format!(
        "{WRITE}=1 cargo test --release --locked -p {} --test device -- --include-ignored \
         --exact {test}::writes_the_difference_references --test-threads=1",
        env!("CARGO_PKG_NAME")
    )
}

/// `test`'s reference file, `tests/data/<test>_fd.json`.
pub fn path(test: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/data/{test}_fd.json"))
}

/// One case's reference: the guard value at the undisplaced geometry and
/// the difference along each direction.
pub struct Case {
    pub value: Vec<f64>,
    pub difference: Vec<Vec<f64>>,
}

/// The step, the seed of `Γ` (0 where the quantity is contracted with no
/// random one) and the directions' seeds a reference was taken at, which a
/// check must share.
pub struct Taken {
    pub h: f64,
    pub seed: u64,
    pub directions: [u64; 2],
}

/// A unit direction in `n` coordinates from `seed`: uniform entries in
/// [-1, 1) (splitmix64), normalized, so every atom moves along a skew line.
pub fn direction(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    let v: Vec<f64> = (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            2.0 * (z >> 11) as f64 / (1_u64 << 53) as f64 - 1.0
        })
        .collect();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.into_iter().map(|x| x / norm).collect()
}

/// `Σ_x m[x n + y] v[x]` for each `y`: the derivative of the differenced
/// vector along `v`, `m` the `n × n` derivative with the coordinate moved
/// first.
pub fn along(m: &[f64], v: &[f64]) -> Vec<f64> {
    let n = v.len();
    (0..n)
        .map(|y| (0..n).map(|x| m[x * n + y] * v[x]).sum())
        .collect()
}

/// The largest `|a_i - b_i|`.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "the lengths");
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

/// `test`'s committed reference for `key`, taken at `taken`.
///
/// # Panics
/// If the file, the case or its parameters are missing or differ, naming
/// the command that writes it again.
pub fn read(test: &str, taken: &Taken, key: &str) -> Case {
    let again = command(test);
    let path = path(test);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; write it with `{again}`", path.display()));
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert!(
        doc["h"].as_f64() == Some(taken.h)
            && doc["seed"].as_u64() == Some(taken.seed)
            && doc["directions"] == json!(taken.directions),
        "{} was taken at another step, seed or direction; write it again with `{again}`",
        path.display()
    );
    let case = &doc["cases"][key];
    assert!(
        case.is_object(),
        "{} has no case {key}; write it again with `{again}`",
        path.display()
    );
    let floats = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    Case {
        value: floats(&case["value"]),
        difference: case["difference"]
            .as_array()
            .unwrap()
            .iter()
            .map(floats)
            .collect(),
    }
}

/// The guard: `got`, the differenced quantity at the undisplaced geometry,
/// against the reference's `value` within `bar`.
///
/// # Panics
/// If it moved past `bar`, naming the command that writes the reference
/// again.
pub fn guard(test: &str, reference: &Case, got: &[f64], bar: f64) -> f64 {
    let moved_by = worst(got, &reference.value);
    assert!(
        moved_by <= bar,
        "the differenced quantity moved by {moved_by:e} (bar {bar:e}) since the reference was \
         taken: write it again with `{}`",
        command(test)
    );
    moved_by
}

/// Writes `test`'s reference file: `cases` by key, taken at `taken`, with
/// the command, the card and the revision.
pub fn write(test: &str, taken: &Taken, cases: &BTreeMap<String, Case>) {
    let doc = json!({
        "provenance": {
            "command": command(test),
            "revision": revision(),
            "card": card(),
        },
        "h": taken.h,
        "seed": taken.seed,
        "directions": taken.directions,
        "cases": cases
            .iter()
            .map(|(k, c)| (k.clone(), json!({"value": c.value, "difference": c.difference})))
            .collect::<serde_json::Map<String, Value>>(),
    });
    let path = path(test);
    std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}

/// The checkout's revision, `-dirty` when its tree differs from it.
fn revision() -> String {
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .unwrap_or_default()
    };
    let rev = git(&["rev-parse", "--short=12", "HEAD"]);
    if git(&["status", "--porcelain", "--untracked-files=no"]).is_empty() {
        rev
    } else {
        format!("{rev}-dirty")
    }
}

/// The card's name, as the vendor tool of the build's backend prints it
/// (`FB_KERNELS_BACKEND`, `kernel_lib.rs`): on a HIP build `rocm-smi`'s
/// "Card Series" of GPU 0, as `devtools/metrics.py` reads it; on a CUDA
/// build `nvidia-smi`'s name of GPU 0. On a host with both vendors' cards
/// it names the backend's card, not the first tool to answer. `host` where
/// the tool does not answer.
fn card() -> String {
    let run = |tool: &str, args: &[&str]| -> Option<String> {
        let out = std::process::Command::new(tool).args(args).output().ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let name = if env!("FB_KERNELS_BACKEND") == "HIP" {
        // A header row, then one row a card: `card0,<Card Series>,...`.
        run("rocm-smi", &["--showproductname", "--csv"]).and_then(|text| {
            let mut rows = text.lines().map(str::trim).filter(|l| !l.is_empty());
            let header: Vec<&str> = rows.next()?.split(',').collect();
            let at = header
                .iter()
                .position(|h| h.eq_ignore_ascii_case("Card Series"))?;
            rows.find(|r| r.starts_with("card0,"))
                .and_then(|r| r.split(',').nth(at))
                .map(|n| n.trim().to_owned())
        })
    } else {
        run(
            "nvidia-smi",
            &["--query-gpu=name", "--format=csv,noheader", "-i", "0"],
        )
        .and_then(|text| {
            text.lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(str::to_owned)
        })
    };
    name.filter(|n| !n.is_empty())
        .unwrap_or_else(|| "host".to_owned())
}
