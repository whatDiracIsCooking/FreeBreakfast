//! A rule of the register (`docs/rules/core.md`, "Memory") that a scan of
//! the steps' sources holds: each step reaching `fb_mrpt`'s einsum holds
//! a `Lowerings` through its `mem_budget` and its body (`docs/memory.md`,
//! "The budget"), so the thread's lowering cache is forgotten as the step
//! ends.
//!
//! The scan is by a file's text and over-approximates: a file under
//! `steps/src/steps` whose code names a path of `fb_mrpt` calls
//! `Lowerings::scope()` in each `fn mem_budget` and `fn compute` it
//! defines. A guard held by a step that lowers nothing drops an empty
//! table. A file the rule should not reach is in [`EXCEPTIONS`] with its
//! reason, never let through by a looser pattern.
//!
//! A file's code alone is scanned, comments and strings blanked and its
//! `#[cfg(test)]` modules cut. Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::{code_only, fn_items, line_of, test_modules, workspace_sources};

/// The directory of the steps' sources, from the repository root.
const STEPS: &str = "steps/src/steps";

/// What a file names that reaches the einsum.
const REACHES: &str = "fb_mrpt::";

/// The functions of a step that hold the scope.
const HOLDERS: &[&str] = &["mem_budget", "compute"];

/// The call that holds it.
const SCOPE: &str = "Lowerings::scope()";

/// The files the scan reaches that hold no scope, each with why.
const EXCEPTIONS: &[(&str, &str)] = &[
    (
        "steps/src/steps/nevpt2/cubic/response/body.rs",
        "the body of `nevpt2/cubic/response.rs`'s `compute`, which holds the scope around it",
    ),
    (
        "steps/src/steps/nevpt2/cubic/sum.rs",
        "the cubic's sum on the host: `eigenvalue_third` and `project` call no einsum",
    ),
    (
        "steps/src/steps/nevpt2/hessian/kept_tests/probe.rs",
        "a test's step, its module under `#[cfg(test)]` in its parent: its thread ends with \
         the test",
    ),
];

/// Each `mem_budget` or `compute` in `files` (a path from the root and its
/// text) that holds no scope in a file reaching the einsum, at its line.
fn failures(files: &[(String, String)], exceptions: &[(&str, &str)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in files {
        if exceptions.iter().any(|(p, _)| p == path) {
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
        if !code.contains(REACHES) {
            continue;
        }
        for f in fn_items(&code) {
            let Some((from, to)) = f.body else { continue };
            if HOLDERS.contains(&f.name) && !code[from..to].contains(SCOPE) {
                out.push(format!(
                    "{path}:{}: `{}` holds no `{SCOPE}` in a file naming `{REACHES}`: a step \
                     reaching the einsum holds one through its `mem_budget` and its body \
                     (docs/memory.md, \"The budget\")",
                    line_of(&code, f.at),
                    f.name
                ));
            }
        }
    }
    out
}

#[test]
fn every_step_reaching_the_einsum_holds_a_lowerings_scope() {
    let files: Vec<(String, String)> = workspace_sources()
        .into_iter()
        .filter(|(p, _)| p.strip_prefix(STEPS).is_some_and(|r| r.starts_with('/')))
        .collect();
    assert!(!files.is_empty(), "no source under {STEPS}");
    for (path, _) in EXCEPTIONS {
        assert!(
            files.iter().any(|(p, _)| p == path),
            "{path} is excepted and is no file under {STEPS}"
        );
    }
    let failures = failures(&files, EXCEPTIONS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The check fails a planted step that names a path of `fb_mrpt`, a
/// theory's or a shared module's, defines `compute` and holds no scope,
/// and passes it with the scope held, under an exception, in a test
/// module, or naming nothing of `fb_mrpt`.
#[test]
fn a_planted_step_holding_no_scope_fails() {
    let path = "steps/src/steps/x.rs".to_owned();
    let step = |uses: &str, held: &str| {
        format!(
            "use {uses}::state::Reference;\nfn mem_budget() {{\n    let _lowerings = \
             Lowerings::scope();\n}}\nfn compute() {{\n{held}    run();\n}}\n"
        )
    };
    let bare = step("fb_mrpt::caspt2", "");
    let got = failures(&[(path.clone(), bare.clone())], &[]);
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(got[0].contains("x.rs:5: `compute` holds no"), "{got:?}");
    let commented = step("fb_mrpt::nevpt2", "    // Lowerings::scope()\n");
    assert_eq!(failures(&[(path.clone(), commented)], &[]).len(), 1);
    let shared = step("fb_mrpt::intermediates", "");
    assert_eq!(failures(&[(path.clone(), shared)], &[]).len(), 1);
    let held = step("fb_mrpt::caspt2", "    let _l = Lowerings::scope();\n");
    assert_eq!(failures(&[(path.clone(), held)], &[]), [] as [String; 0]);
    let listed = [("steps/src/steps/x.rs", "planted")];
    assert_eq!(
        failures(&[(path.clone(), bare.clone())], &listed),
        [] as [String; 0]
    );
    let tested = format!("#[cfg(test)]\nmod tests {{\n{bare}}}\n");
    assert_eq!(failures(&[(path.clone(), tested)], &[]), [] as [String; 0]);
    let other = step("fb_mcscf::casci", "");
    assert_eq!(failures(&[(path, other)], &[]), [] as [String; 0]);
}
