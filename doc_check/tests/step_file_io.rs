//! Two rules of the register (`docs/rules/steps.md`, "The step contract") that a
//! scan of the steps' sources holds:
//!
//! - **No step tests whether it loads** (`docs/step.md`, "compute, load
//!   and write"): the wrapper picks `compute` or `load`, so no step file
//!   names `Shared::loads`, `Config::loads` or `shared.loads(`; the one
//!   reader of them, setup's check of a load and the generic load, is
//!   `steps/src/files.rs`, outside the steps' directory.
//! - **A step's files are walked by the generic load and write**
//!   (`docs/step.md`, "The file list"): no step file reads or writes a
//!   file of its own, an array through `fb_io::npy` or a record through
//!   `write_json` or `std::fs`. The steps' shared readers in
//!   `steps/src/steps/mod.rs` are no step's, and the `eri` step's slabs,
//!   its manager's, loaded by the manager and written whole from the list
//!   (`steps/src/files.rs`'s module doc), are the one exception, in
//!   [`EXCEPTIONS`].
//!
//! A file's code alone is scanned, comments and strings blanked and its
//! `#[cfg(test)]` modules cut, so a test's own fixture may read what it
//! likes. Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::{code_only, line_of, test_modules, workspace_sources};

/// The directory of the steps' sources, from the repository root.
const STEPS: &str = "steps/src/steps";

/// The steps' shared module, no step's file.
const SHARED: &str = "steps/src/steps/mod.rs";

/// What a step file names that the rules refuse, and which rule.
const REFUSED: &[(&str, &str)] = &[
    ("Shared::loads", "tests whether it loads"),
    ("Config::loads", "tests whether it loads"),
    ("shared.loads(", "tests whether it loads"),
    ("fb_io::npy", "reads or writes an array of its own"),
    ("write_json", "writes a record of its own"),
    ("std::fs", "reads or writes a file of its own"),
    ("File::create", "writes a file of its own"),
    ("OpenOptions", "writes a file of its own"),
];

/// The files allowed one of [`REFUSED`]'s names, with why: the `eri`
/// step's slabs are its manager's.
const EXCEPTIONS: &[(&str, &str)] = &[("steps/src/steps/eri.rs", "fb_io::npy")];

/// Each refused name in `files` (a path from the root and its text) outside
/// its test modules, at its line.
fn failures(files: &[(String, String)], exceptions: &[(&str, &str)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in files {
        let mut code = code_only(text);
        for (s, e) in test_modules(&code).into_iter().rev() {
            let blank: String = code[s..e]
                .chars()
                .map(|c| if c == '\n' { '\n' } else { ' ' })
                .collect();
            code.replace_range(s..e, &blank);
        }
        for (name, what) in REFUSED {
            if exceptions.contains(&(path.as_str(), name)) {
                continue;
            }
            for (at, _) in code.match_indices(name) {
                out.push(format!(
                    "{path}:{}: names `{name}`: a step that {what}; the wrapper picks \
                     `compute` or `load`, and the generic load and write walk its file list",
                    line_of(&code, at)
                ));
            }
        }
    }
    out
}

#[test]
fn no_step_file_tests_its_load_or_reads_or_writes_its_own_files() {
    let files: Vec<(String, String)> = workspace_sources()
        .into_iter()
        .filter(|(p, _)| p.strip_prefix(STEPS).is_some_and(|r| r.starts_with('/')) && p != SHARED)
        .collect();
    assert!(!files.is_empty(), "no source under {STEPS}");
    let failures = failures(&files, EXCEPTIONS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The check fails a planted step that tests its load and writes its own
/// array, and passes the same calls in a test module, in a comment or
/// under an exception.
#[test]
fn a_planted_step_reading_its_own_files_fails() {
    let path = "steps/src/steps/x.rs".to_owned();
    let step = "fn compute(shared: &Shared) {\n    if shared.loads(\"x\") {\n        \
                fb_io::npy::write_npy_c(p, s, h);\n    }\n}\n";
    let got = failures(&[(path.clone(), step.to_owned())], &[]);
    assert_eq!(got.len(), 2, "{got:?}");
    assert!(got[0].contains("x.rs:2: names `shared.loads(`"), "{got:?}");
    assert!(got[1].contains("x.rs:3: names `fb_io::npy`"), "{got:?}");
    let tested = format!("// shared.loads(\n#[cfg(test)]\nmod tests {{\n{step}}}\n");
    assert_eq!(failures(&[(path.clone(), tested)], &[]), [] as [String; 0]);
    let excepted = "fn write() { fb_io::npy::read_npy_c_into(p, s, h) }\n";
    let listed = [("steps/src/steps/x.rs", "fb_io::npy")];
    assert_eq!(
        failures(&[(path, excepted.to_owned())], &listed),
        [] as [String; 0]
    );
}
