//! Two rules of the register (`docs/rules.md`) that a scan of the steps'
//! sources holds (`docs/step.tmp.md`, "The step's side and the method
//! crate's"):
//!
//! - **A step's file stays short**, as a ratchet: a file under
//!   `steps/src/steps/` is at most [`CAP`] lines, its `#[cfg(test)]`
//!   modules (`test_modules`) not counted, and the computation a longer one
//!   holds moves to the method's crate. A file over the cap today is in
//!   [`CEILINGS`] with its length then as its ceiling, and the list may
//!   only shrink.
//! - **One step per file**: a file under `steps/src/steps/` holds at most
//!   one `impl Step<MainBus> for` outside its test modules, so a test's
//!   probe step beside the step it tests is no second one.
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
/// length then as its ceiling. `scf/localization.rs` is an exception kept:
/// its `localize_block` is the Pipek-Mezey loop, and the crate it would
/// move to is not agreed. It may only shrink.
const CEILINGS: &[(&str, usize)] = &[
    ("steps/src/steps/cubic.rs", 521),
    ("steps/src/steps/cubic_response.rs", 1035),
    ("steps/src/steps/df_cubic.rs", 853),
    ("steps/src/steps/hessian/sum.rs", 639),
    ("steps/src/steps/hessian_response.rs", 2016),
    ("steps/src/steps/mp2/gradient/df.rs", 541),
    ("steps/src/steps/mp2/gradient/response.rs", 489),
    ("steps/src/steps/mp2/hessian/amplitudes.rs", 1280),
    ("steps/src/steps/mp2/hessian/df.rs", 453),
    ("steps/src/steps/mp2/hessian/response.rs", 901),
    ("steps/src/steps/mp2/hessian/sum.rs", 498),
    ("steps/src/steps/scf/localization.rs", 607),
    ("steps/src/steps/scf/mod.rs", 686),
    ("steps/src/steps/scf/stability.rs", 640),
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

/// The sources under [`STEPS`], each a path from the root and its text.
fn step_files() -> Vec<(String, String)> {
    let files: Vec<(String, String)> = workspace_sources()
        .into_iter()
        .filter(|(p, _)| p.strip_prefix(STEPS).is_some_and(|r| r.starts_with('/')))
        .collect();
    assert!(!files.is_empty(), "no source under {STEPS}");
    files
}

#[test]
fn a_step_file_is_within_the_cap_or_its_ceiling() {
    let failures = failures(&step_files(), CEILINGS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The `impl Step<MainBus> for` items of `text` outside its test modules.
fn steps_in(text: &str) -> usize {
    let code = code_only(text);
    let tests = test_modules(&code);
    code.match_indices("impl Step<MainBus> for ")
        .filter(|&(at, _)| !tests.iter().any(|&(s, e)| (s..e).contains(&at)))
        .count()
}

#[test]
fn a_step_file_holds_one_step() {
    let two: Vec<String> = step_files()
        .iter()
        .filter(|(_, text)| steps_in(text) > 1)
        .map(|(path, text)| format!("{path} holds {} steps: one a file", steps_in(text)))
        .collect();
    assert!(two.is_empty(), "{}", two.join("\n"));
    // A planted file: two steps fail, a probe in its test module does not.
    let step = "impl Step<MainBus> for A {}\n";
    let probe = format!("#[cfg(test)]\nmod tests {{\n    {step}}}\n");
    assert_eq!(steps_in(&format!("{step}{probe}")), 1);
    assert_eq!(steps_in(&format!("{step}{step}{probe}")), 2);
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
