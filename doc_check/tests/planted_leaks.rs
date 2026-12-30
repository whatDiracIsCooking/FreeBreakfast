//! One rule of the register (`docs/rules/devtools.md`, "Testing") that a scan
//! of the sources holds:
//!
//! - **Only a test declares a leak planted** (`docs/testing.md`, "The
//!   steps' tests"): `fb_core_gpu::budget::planted` takes bytes off the
//!   count the leak check at exit reads, so a call of it, or a path that
//!   names it, is in a test path's file (`is_test_path`) or a
//!   `#[cfg(test)]` module. The two files of [`HOME`] define it and
//!   re-export it.
//!
//! A file's code alone is scanned, comments and strings blanked and its
//! `#[cfg(test)]` modules cut. A text scan: it sees the name called or
//! reached by a path, in any crate, so another function of that name
//! called outside test code fails too and is renamed. Tier 3: it reads
//! files and nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::{code_only, is_test_path, line_of, test_modules, words, workspace_sources};

/// The function's name.
const NAME: &str = "planted";

/// Where it is defined and re-exported.
const HOME: [&str; 2] = ["core/gpu/src/budget.rs", "core/gpu/src/budget/raw.rs"];

/// Each call of [`NAME`], or path ending in it, in the code of `files` (a
/// path from the root and its text) outside test code, at its line.
fn failures(files: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in files {
        if is_test_path(path) || HOME.contains(&path.as_str()) {
            continue;
        }
        let mut code = code_only(text);
        for (s, e) in test_modules(&code).into_iter().rev() {
            let blank: String = code[s..e]
                .chars()
                .map(|c| if c == '\n' { '\n' } else { ' ' })
                .collect();
            code.replace_range(s..e, &blank);
        }
        for (at, word) in words(&code) {
            let called = code[at + word.len()..].trim_start().starts_with('(');
            let reached = code[..at].trim_end().ends_with("::");
            if word == NAME && (called || reached) {
                out.push(format!(
                    "{path}:{}: names `{NAME}` outside test code: only a test declares a \
                     leak planted (`fb_core_gpu::budget::planted`)",
                    line_of(&code, at)
                ));
            }
        }
    }
    out
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn only_a_test_declares_a_leak_planted() {
    let sources = workspace_sources();
    let failures = failures(&sources);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // The scan has something to see: the function, and a test calling it.
    for home in HOME {
        let text = sources.iter().find(|(p, _)| p == home);
        assert!(
            text.is_some_and(|(_, t)| words(&code_only(t)).iter().any(|(_, w)| *w == NAME)),
            "{home} no longer names `{NAME}`"
        );
    }
    let called =
        |(p, t): &(String, String)| is_test_path(p) && code_only(t).contains("budget::planted(");
    assert!(sources.iter().any(called), "no test calls `{NAME}`");
}

/// The check fails a planted call and a planted import in a crate's code,
/// and passes them in a test module, in a test's file, in a comment, and
/// a local of the same name.
#[test]
fn a_planted_call_outside_a_test_fails() {
    let call = "fn run() {\n    fb_core_gpu::budget::planted(0, 64);\n}\n";
    let got = failures(&[("steps/src/run.rs".to_owned(), call.to_owned())]);
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(got[0].starts_with("steps/src/run.rs:2: names `planted`"));
    let import =
        "use fb_core_gpu::budget::{Ledger, planted};\nfn run() {\n    planted (0, 64);\n}\n";
    let got = failures(&[("scf/gpu/src/lib.rs".to_owned(), import.to_owned())]);
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(got[0].starts_with("scf/gpu/src/lib.rs:3:"), "{got:?}");
    let single = "use fb_core_gpu::budget::planted;\n";
    assert_eq!(
        failures(&[("scf/gpu/src/lib.rs".to_owned(), single.to_owned())]).len(),
        1
    );
    let tested = format!("// planted(0, 1)\n#[cfg(test)]\nmod tests {{\n{call}}}\n");
    assert_eq!(
        failures(&[("steps/src/run.rs".to_owned(), tested)]),
        [] as [String; 0]
    );
    assert_eq!(
        failures(&[("steps/tests/leak_device.rs".to_owned(), call.to_owned())]),
        [] as [String; 0]
    );
    let local = "fn f(planted: u64) -> u64 {\n    let planted = planted + 1;\n    planted\n}\n";
    assert_eq!(
        failures(&[("steps/src/run.rs".to_owned(), local.to_owned())]),
        [] as [String; 0]
    );
}
