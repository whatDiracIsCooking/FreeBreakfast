//! The kernel tests' finite-difference references (`docs/testing.md`,
//! "Finite-difference references are generated, not recomputed"): each
//! test file's directional differences, taken once by its generator case
//! and committed under `tests/data/`, with the command that writes them,
//! the card and the revision, and a guard value the checks hold the tree
//! to, so a change to the code the differences were taken from fails the
//! check naming the command.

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
/// `writes_the_difference_references`, alone, in release, under [`WRITE`].
pub fn command(test: &str) -> String {
    format!(
        "{WRITE}=1 cargo test --release --locked -p fb-integrals --test {test} -- --ignored \
         --exact writes_the_difference_references --test-threads=1"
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

/// The step, the seed of `Γ` and the directions' seeds a reference was
/// taken at, which a check must share.
pub struct Taken {
    pub h: f64,
    pub seed: u64,
    pub directions: [u64; 2],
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

/// The card's name, as its vendor's tool prints it.
fn card() -> String {
    for (tool, args) in [
        (
            "nvidia-smi",
            &["--query-gpu=name", "--format=csv,noheader", "-i", "0"][..],
        ),
        ("rocm-smi", &["--showproductname"][..]),
    ] {
        if let Ok(out) = std::process::Command::new(tool).args(args).output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().map(str::trim).find(|l| !l.is_empty()) {
                return line.to_owned();
            }
        }
    }
    "unknown".to_owned()
}
