//! One rule of the register (`docs/rules.md`) that a scan of the Rust
//! sources holds, as a ratchet:
//!
//! - **A step's file stays short** (`docs/design.md`, "A step's design"):
//!   a file under `steps/src/steps/` is at most [`CAP`] lines, its
//!   `#[cfg(test)]` modules (`test_modules`) not counted, and the
//!   computation a longer one holds moves to the method's crate. A file
//!   over the cap today is in [`CEILINGS`] with its length then as its
//!   ceiling, and the list may only shrink.
//!
//! A listed file longer than its ceiling fails, and so does an unlisted
//! file over the cap. A listed file at or under the cap, or gone, fails
//! too, so its entry is dropped in the PR that shortens or moves it; one
//! shorter than its ceiling and still over the cap passes, its ceiling not
//! lowered. A line is a line of the file's text, blank and comment lines
//! counted. Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::{code_only, line_of, test_modules, workspace_sources};

/// The directory of the steps' sources, from the repository root.
const STEPS: &str = "steps/src/steps";

/// The most lines a step's file holds, its test modules not counted.
const CAP: usize = 400;

/// The files over [`CAP`] today, from the repository root, each with its
/// length then as its ceiling. `localization.rs` is an exception kept:
/// its `localize_block` is the Pipek-Mezey loop, and the crate it would
/// move to is not agreed. It may only shrink.
const CEILINGS: &[(&str, usize)] = &[
    ("steps/src/steps/cubic.rs", 571),
    ("steps/src/steps/cubic_response.rs", 1083),
    ("steps/src/steps/df_cubic.rs", 966),
    ("steps/src/steps/eri.rs", 444),
    ("steps/src/steps/gradient.rs", 602),
    ("steps/src/steps/harmonic.rs", 433),
    ("steps/src/steps/hessian.rs", 1253),
    ("steps/src/steps/hessian_response.rs", 2410),
    ("steps/src/steps/localization.rs", 635),
    ("steps/src/steps/mod.rs", 563),
    ("steps/src/steps/mp2.rs", 760),
    ("steps/src/steps/mp2_df_hessian.rs", 460),
    ("steps/src/steps/mp2_gradient.rs", 2427),
    ("steps/src/steps/mp2_hessian.rs", 522),
    ("steps/src/steps/mp2_hessian_response.rs", 2470),
    ("steps/src/steps/multipoles.rs", 541),
    ("steps/src/steps/pcg.rs", 525),
    ("steps/src/steps/scf.rs", 703),
    ("steps/src/steps/stability.rs", 646),
];

/// The lines of `text` outside its test modules.
fn length(text: &str) -> usize {
    let code = code_only(text);
    let tests: usize = test_modules(&code)
        .iter()
        .map(|&(s, e)| line_of(&code, e.saturating_sub(1)) - line_of(&code, s) + 1)
        .sum();
    text.lines().count().saturating_sub(tests)
}

/// Each departure of `files` (a path from the root and its text) from
/// `ceilings`.
fn failures(files: &[(String, String)], ceilings: &[(&str, usize)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in files {
        let n = length(text);
        match ceilings.iter().find(|(p, _)| p == path) {
            None if n > CAP => out.push(format!(
                "{path} is {n} lines, over the cap of {CAP}: move its computation out"
            )),
            Some(&(_, ceiling)) if n > ceiling => out.push(format!(
                "{path} is {n} lines, over its ceiling of {ceiling} in CEILINGS, which only shrinks"
            )),
            Some(_) if n <= CAP => out.push(format!(
                "{path} is {n} lines, within the cap of {CAP}: drop its entry from CEILINGS"
            )),
            _ => {}
        }
    }
    for (p, _) in ceilings {
        if !files.iter().any(|(f, _)| f == p) {
            out.push(format!("{p} is in CEILINGS but is gone: drop its entry"));
        }
    }
    out
}

#[test]
fn a_step_file_is_within_the_cap_or_its_ceiling() {
    let files: Vec<(String, String)> = workspace_sources()
        .into_iter()
        .filter(|(p, _)| p.strip_prefix(STEPS).is_some_and(|r| r.starts_with('/')))
        .collect();
    assert!(!files.is_empty(), "no source under {STEPS}");
    let failures = failures(&files, CEILINGS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A planted step file of `lines` lines and a test module of 13 more.
fn planted(lines: usize) -> (String, String) {
    let text = format!(
        "{}#[cfg(test)]\nmod tests {{\n{}}}\n",
        "// x\n".repeat(lines),
        "    // t\n".repeat(10)
    );
    ("steps/src/steps/x.rs".to_owned(), text)
}

#[test]
fn a_file_one_line_over_its_ceiling_fails() {
    let at = |n| vec![planted(n)];
    assert_eq!(length(&planted(CAP).1), CAP);
    assert!(failures(&at(CAP), &[]).is_empty());
    let over = failures(&at(CAP + 1), &[]);
    assert!(over[0].contains("over the cap"), "{over:?}");
    let listed = [("steps/src/steps/x.rs", 500)];
    assert!(failures(&at(500), &listed).is_empty());
    assert!(failures(&at(450), &listed).is_empty());
    let grown = failures(&at(501), &listed);
    assert!(grown[0].contains("over its ceiling of 500"), "{grown:?}");
    let shrunk = failures(&at(CAP), &listed);
    assert!(shrunk[0].contains("drop its entry"), "{shrunk:?}");
    let gone = failures(&[], &listed);
    assert!(gone[0].contains("is gone"), "{gone:?}");
}
