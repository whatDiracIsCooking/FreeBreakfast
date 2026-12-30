//! One rule of the register (`docs/rules.md`) that a scan of the steps'
//! sources holds:
//!
//! - **A producer imports no downstream module** (`docs/step.md`,
//!   "Demands and requests"): `steps/src/steps/eri.rs`'s code outside its
//!   test modules names no module of `crate::steps` (as `crate::steps::…`
//!   or `super::…`, alone or in a `{…}` group) that holds a step whose
//!   `Reads` names `EriStep`, nor a module that contains one. Its readers
//!   declare their least of the ERI manager in `Step::demands`, and `eri`
//!   reads the fold from its `Budget`.
//!
//! Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::Path;

use fb_doc_check::{code_only, files_under, test_modules, words, workspace_root};

/// `source`'s code ([`code_only`]) with its test modules blanked.
fn non_test(source: &str) -> String {
    let mut code = code_only(source);
    for (start, end) in test_modules(&code).into_iter().rev() {
        code.replace_range(start..end, &" ".repeat(end - start));
    }
    code
}

/// Whether `code` holds a step whose `Reads` names `step`: the text from
/// a `type Reads` to its `;` holds the word.
fn reads(code: &str, step: &str) -> bool {
    code.match_indices("type Reads").any(|(at, _)| {
        let end = code[at..].find(';').map_or(code.len(), |e| at + e);
        words(&code[at..end]).iter().any(|&(_, w)| w == step)
    })
}

/// The module path under `crate::steps` of the file at `rel`, a path
/// under `steps/src/steps`: `mp2/gradient/df.rs` is `mp2::gradient::df`,
/// `mp2/mod.rs` is `mp2`.
fn module_of(rel: &str) -> String {
    let path = rel.trim_end_matches(".rs");
    let path = path.strip_suffix("/mod").unwrap_or(path);
    path.replace('/', "::")
}

/// Every module of `crate::steps` that holds a reader of `EriStep`, and
/// every module that contains one, from `(rel, source)` pairs.
fn readers(files: &[(String, String)]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (rel, source) in files {
        if !reads(&non_test(source), "EriStep") {
            continue;
        }
        let module = module_of(rel);
        let mut at = String::new();
        for segment in module.split("::") {
            if !at.is_empty() {
                at.push_str("::");
            }
            at.push_str(segment);
            out.insert(at.clone());
        }
    }
    out
}

/// The paths `code` names under `crate::steps`, each as written after
/// `crate::steps::` (or `super::`), a `{…}` group split into its items.
fn steps_paths(code: &str) -> Vec<String> {
    let code = code.replace("super::", "crate::steps::");
    let mut out = Vec::new();
    for (at, _) in code.match_indices("crate::steps::") {
        let rest = &code[at + "crate::steps::".len()..];
        if let Some(group) = rest.strip_prefix('{') {
            let mut depth = 0usize;
            let mut item = String::new();
            for c in group.chars() {
                match c {
                    '{' => depth += 1,
                    '}' if depth == 0 => break,
                    '}' => depth -= 1,
                    ',' if depth == 0 => {
                        out.push(std::mem::take(&mut item));
                        continue;
                    }
                    _ => {}
                }
                item.push(c);
            }
            out.push(item);
        } else {
            let end = rest
                .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':'))
                .unwrap_or(rest.len());
            out.push(rest[..end].to_owned());
        }
    }
    out.into_iter()
        .map(|p| p.split_whitespace().collect::<String>())
        .filter(|p| !p.is_empty())
        .collect()
}

/// The paths of `eri`'s non-test code that name a module of `readers`:
/// a path any of whose leading runs of segments is one.
fn downstream(eri: &str, readers: &BTreeSet<String>) -> Vec<String> {
    steps_paths(&non_test(eri))
        .into_iter()
        .filter(|p| {
            let segments: Vec<&str> = p.split("::").take_while(|s| !s.contains('{')).collect();
            (1..=segments.len()).any(|k| readers.contains(&segments[..k].join("::")))
        })
        .collect()
}

#[test]
fn eri_imports_no_module_of_a_step_that_reads_it() {
    let root = workspace_root();
    let dir = root.join("steps/src/steps");
    let mut paths = BTreeSet::new();
    files_under(&dir, &["rs"], &mut paths);
    let files: Vec<(String, String)> = paths
        .iter()
        .map(|p| {
            let rel = p.strip_prefix(&dir).expect("under the steps' directory");
            let rel = rel.to_string_lossy().replace('\\', "/");
            (
                rel,
                std::fs::read_to_string(p).expect("a step's source reads"),
            )
        })
        .collect();
    let readers = readers(&files);
    assert!(
        ["hessian_response", "mp2::gradient", "mo_store"]
            .iter()
            .all(|m| readers.contains(*m)),
        "the scan finds the ERI manager's readers: {readers:?}"
    );
    let eri = std::fs::read_to_string(Path::new(&dir).join("eri.rs")).expect("eri.rs reads");
    let found = downstream(&eri, &readers);
    assert!(
        found.is_empty(),
        "steps/src/steps/eri.rs names a module of a step that reads it: {found:?}; the reader \
         declares its least in `Step::demands` (docs/step.md, \"Demands and requests\")"
    );
}

#[test]
fn a_downstream_import_is_found_in_every_form() {
    let files = [
        (
            "hessian/df.rs".to_owned(),
            "impl S for D { type Reads = (EriStep, ScfStep); }".to_owned(),
        ),
        (
            "mp2/gradient/df.rs".to_owned(),
            "impl S for M { type Reads = (\n    EriStep,\n); }".to_owned(),
        ),
        (
            "metric.rs".to_owned(),
            "impl S for Metric { type Reads = (OverlapStep,); }".to_owned(),
        ),
    ];
    let readers = readers(&files);
    assert_eq!(
        readers,
        BTreeSet::from(
            [
                "hessian",
                "hessian::df",
                "mp2",
                "mp2::gradient",
                "mp2::gradient::df"
            ]
            .map(str::to_owned)
        )
    );
    let eri = "use crate::steps::hessian::cross_columns;\n\
               use crate::steps::{Entry, mp2::gradient, metric::MetricStep};\n\
               use super::mp2::gradient::df::least;\n\
               fn f() { crate::steps::mp2::gradient::least(); }\n\
               #[cfg(test)]\nmod tests { use crate::steps::hessian::df; }\n";
    assert_eq!(
        downstream(eri, &readers),
        [
            "hessian::cross_columns",
            "mp2::gradient",
            "mp2::gradient::df::least",
            "mp2::gradient::least"
        ]
    );
    let clean = "use crate::steps::metric::MetricStep;\nuse crate::steps::{Entry, table};\n";
    assert_eq!(downstream(clean, &readers), [] as [String; 0]);
}
