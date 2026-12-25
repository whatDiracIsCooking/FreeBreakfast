//! Eleven rules of the register (`docs/rules.md`) that a scan of the sources
//! holds, each failing with the file and line of every departure:
//!
//! - **`#[ignore]` is a device case's, and says so**: every `ignore` in an
//!   attribute is `ignore = "tier 4: needs a GPU"`, or `ignore = "tier 5:
//!   needs two GPUs"` on a case whose name starts `tier5_`, and a case so
//!   named carries that reason (`docs/testing.md`, "Selecting GPU tiers in
//!   cargo"). The one other: `#[cfg_attr(miri, ignore = "miri: …")]`, a
//!   case the weekly's Miri leg cannot run, with why, which no other run
//!   sees (`docs/testing.md`, "Sanitizers").
//! - **A case that re-runs its own binary checks the child ran one test**:
//!   from each `current_exe` in the code to the end of the block holding
//!   it, the text names `"running 1 test"`, what libtest prints when the
//!   name it was given matched one case; a name that matches nothing runs
//!   no test and exits 0 (`docs/testing.md`, "Selecting GPU tiers in
//!   cargo").
//! - **No Markdown beside a module**: the only `.md` in the workspace are the
//!   workspace's `README.md` and `CLAUDE.md`, the design documents under
//!   `docs/`, a crate's front page that its `src/lib.rs` includes, and a
//!   golden's provenance, a `README.md` in a `tests/data/` directory
//!   (`docs/design.md`, "Where a design lives"; `docs/documentation.md`,
//!   "Code: rustdoc"; `docs/testing.md`, "Correctness").
//! - **A doc example's marker**: no Rust block in a doc comment is
//!   `ignore`, a `compile_fail` names its error code, and a block that runs
//!   calls no device type's associated function and no binding (`docs/documentation.md`,
//!   "Code: rustdoc").
//! - **Nothing crosses from Rust into C++**: no `no_mangle` or
//!   `export_name`, no `pub` `extern` function, and no `cdylib` or
//!   `staticlib` crate (`docs/gpu_layer.md`, "What the port changes").
//! - **The library's triangular solves are not called**: no identifier
//!   in the workspace starts `wwr_` and holds `trsm`, `potrs` or `getrs`; a
//!   triangular solve is `fb_recipes::trsm` (`docs/gpu_layer.md`,
//!   "Layering").
//! - **The safe wrapper links down**: in a binding crate (a member whose
//!   `src/bindings.rs` declares functions), every `pub fn` that calls a
//!   binding links it in its doc comment (`docs/documentation.md`, "The C header").
//! - **A GPU's handles take their stream once, before the workspace**: in
//!   `core/gpu/src/device/`, each `SetStream` of the C ABI is named once, in
//!   `GpuResources::new`, and the BLAS `SetWorkspace` once, in
//!   `bind_workspace` (`docs/gpu_layer.md`, "The runtime").
//! - **A test that trips a contract is debug-only exactly when the
//!   contract is**: a `#[should_panic(expected = …)]` whose text is a
//!   `#[debug_requires]`, `#[debug_ensures]` or `#[debug_invariant]`
//!   message is under `#[cfg(debug_assertions)]`, and one whose text is only
//!   an always-on `#[requires]`, `#[ensures]` or `#[invariant]` message is
//!   not (`docs/testing.md`, "Contracts are part of the spec").
//! - **A function borrows the guard mutably only for a call that needs
//!   it**: a function with a parameter of type `&mut GpuResources`, or a
//!   tuple parameter holding one, names in
//!   its doc comment the guard's `&mut self` call it makes or reaches
//!   (`emulate_fp64`, read from `impl GpuResources` under
//!   `core/gpu/src/device/`); one that only enqueues takes `&GpuResources`
//!   (`docs/gpu_layer.md`, "The runtime").
//! - **A trip case is a rule's check**: a `#[should_panic(expected = …)]`
//!   test whose text is a contract's message, any of the six, is named
//!   `path::name` by a row of the register (`docs/rules.md`, "The areas"),
//!   the rule that rests on the contract firing (`docs/testing.md`, "Trip
//!   cases").
//!
//! Each is a text scan, so each sees only the spelling it looks for; the
//! register's row says what that misses. Tier 3: it reads files and
//! nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::{
    Attr, attributes, block_end, code_only, files_under, fn_items, is_ident, line_of, split_doc,
    string_literals, without_comments, word_at, words, workspace_dirs, workspace_members,
    workspace_root, workspace_sources,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The reason a device case's `#[ignore]` gives.
const DEVICE_REASON: &str = "tier 4: needs a GPU";
/// The reason a case that needs a second device gives, on a function whose
/// name starts [`TWO_DEVICE_PREFIX`], which the gates skip by.
const TWO_DEVICE_REASON: &str = "tier 5: needs two GPUs";
/// The name a tier-5 case starts with, and no other function.
const TWO_DEVICE_PREFIX: &str = "tier5_";
/// The one `cfg_attr` an ignore with [`MIRI_REASON`] may sit in, squeezed:
/// it ignores a case under Miri alone, which no gate runs.
const MIRI_CFG: &str = "#[cfg_attr(miri,ignore=";
/// What the reason of a case the Miri leg cannot run starts with.
const MIRI_REASON: &str = "miri: ";
/// The contract attributes compiled out of a release build.
const DEBUG_CONTRACTS: [&str; 3] = ["debug_requires", "debug_ensures", "debug_invariant"];
/// The contract attributes checked in every build.
const ALWAYS_CONTRACTS: [&str; 3] = ["requires", "ensures", "invariant"];
/// The types whose associated functions, called in a doc example
/// (`Stream::new(…)`), mean it reaches a device: `fb_core_gpu::device`'s stream,
/// event and GPU. A binding call (`…_sys::name(`) counts as well.
const DEVICE_NAMES: [&str; 3] = ["Stream", "Event", "GpuResources"];
/// The rustdoc attributes a Rust code block's info string may carry,
/// besides an error code; any other word makes the block not Rust.
const RUST_FENCE_WORDS: [&str; 10] = [
    "rust",
    "ignore",
    "no_run",
    "compile_fail",
    "should_panic",
    "test_harness",
    "standalone_crate",
    "edition2018",
    "edition2021",
    "edition2024",
];

/// Whether an attribute, as written, makes what it is on debug-only:
/// a `cfg` naming `debug_assertions` and not negating it.
fn debug_only(source: &str, a: &Attr) -> bool {
    let text: String = source[a.start..a.end]
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    a.name == "cfg" && text.contains("debug_assertions") && !text.contains("not(debug_assertions")
}

// ---------------------------------------------------------------- ignore

/// The name of the first function declared at or after `from` in `code`,
/// or "" if none is.
fn next_fn(code: &str, from: usize) -> &str {
    words(&code[from..])
        .windows(2)
        .find(|w| w[0].1 == "fn")
        .map_or("", |w| w[1].1)
}

/// Every `ignore` in an attribute of one file that is neither
/// `ignore = "tier 4: needs a GPU"` nor `ignore = "tier 5: needs two
/// GPUs"` on a `tier5_` function, `cfg_attr` included, nor `miri: …` as
/// the whole of a `cfg_attr(miri, …)`; and every `tier5_` function without
/// the tier-5 reason.
fn bad_ignores(path: &str, source: &str) -> Vec<String> {
    let code = code_only(source);
    let squeeze = |r: &str| format!("=\"{}\"", r.replace(' ', ""));
    let mut failures = Vec::new();
    let mut tier5 = Vec::new();
    for a in attributes(&code) {
        let whole: String = source[a.start..a.end]
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        if whole.starts_with(MIRI_CFG)
            && whole.ends_with("\")]")
            && whole[MIRI_CFG.len()..].starts_with(&format!("\"{}", MIRI_REASON.trim_end()))
            && whole.matches("ignore").count() == 1
        {
            continue;
        }
        for (at, w) in words(&code[a.start..a.end]) {
            if w != "ignore" {
                continue;
            }
            let after: String = source[a.start + at + w.len()..a.end]
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            let line = line_of(source, a.start + at);
            if after.starts_with(&squeeze(TWO_DEVICE_REASON)) {
                let name = next_fn(&code, a.end);
                tier5.push(name);
                if !name.starts_with(TWO_DEVICE_PREFIX) {
                    failures.push(format!(
                        "{path}:{line}: `{TWO_DEVICE_REASON}` on `{name}`, whose name does \
                         not start `{TWO_DEVICE_PREFIX}`: the gates skip a tier-5 case by it"
                    ));
                }
            } else if !after.starts_with(&squeeze(DEVICE_REASON)) {
                failures.push(format!(
                    "{path}:{line}: an ignore without the reason `{DEVICE_REASON}` or \
                     `{TWO_DEVICE_REASON}`; #[ignore] means a device case and nothing else"
                ));
            }
        }
    }
    for w in words(&code).windows(2) {
        let (at, name) = w[1];
        if w[0].1 == "fn" && name.starts_with(TWO_DEVICE_PREFIX) && !tier5.contains(&name) {
            failures.push(format!(
                "{path}:{}: `{name}` starts `{TWO_DEVICE_PREFIX}` without the reason \
                 `{TWO_DEVICE_REASON}`: the gates would skip it on one device",
                line_of(source, at)
            ));
        }
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn every_ignore_is_a_device_case() {
    let sources = workspace_sources();
    assert!(sources.len() > 50, "only {} sources found", sources.len());
    let failures: Vec<String> = sources
        .iter()
        .flat_map(|(p, s)| bad_ignores(p, s))
        .collect();
    assert!(
        failures.is_empty(),
        "{} ignore(s) that are not device cases:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn an_ignore_needs_the_device_reason() {
    let good = "#[test]\n#[ignore = \"tier 4: needs a GPU\"]\nfn f() {}\n\
                #[cfg_attr(not(x), ignore = \"tier 4:  needs a GPU\")]\nfn g() {}\n\
                #[test]\n#[ignore = \"tier 5: needs two GPUs\"]\nfn tier5_h() {}\n";
    assert_eq!(bad_ignores("a.rs", good), Vec::<String>::new());
    // The tier-5 reason on a case not named for it, and the name without
    // the reason.
    let bad = "#[ignore = \"tier 5: needs two GPUs\"]\nfn f() {}\n\
               #[ignore = \"tier 4: needs a GPU\"]\nfn tier5_g() {}\n";
    let f = bad_ignores("a.rs", bad);
    assert_eq!(f.len(), 2, "{f:#?}");
    assert!(
        f[0].starts_with("a.rs:1:") && f[1].starts_with("a.rs:4:"),
        "{f:#?}"
    );
    let bad = "#[ignore]\nfn f() {}\n#[ignore = \"slow\"]\nfn g() {}\n\
               #[cfg_attr(x, ignore)]\nfn h() {}\n";
    let f = bad_ignores("a.rs", bad);
    assert_eq!(f.len(), 3, "{f:#?}");
    assert!(
        f[0].starts_with("a.rs:1:") && f[2].starts_with("a.rs:5:"),
        "{f:#?}"
    );
    // In a comment or a string it is no attribute.
    let not_attrs = "// #[ignore]\nlet s = \"#[ignore]\";\n";
    assert_eq!(bad_ignores("a.rs", not_attrs), Vec::<String>::new());
}

#[test]
fn a_miri_ignore_is_one_under_miri_alone_with_its_reason() {
    let good = "#[test]\n#[cfg_attr(miri, ignore = \"miri: spawns a process\")]\nfn f() {}\n\
                #[cfg_attr(\n    miri,\n    ignore = \"miri: an hour interpreted\"\n)]\nfn g() {}\n";
    assert_eq!(bad_ignores("a.rs", good), Vec::<String>::new());
    // Not under Miri alone, no reason, a reason not Miri's, and the
    // reason on a bare ignore every run would skip by.
    let bad = "#[cfg_attr(not(miri), ignore = \"miri: x\")]\nfn f() {}\n\
               #[cfg_attr(miri, ignore)]\nfn g() {}\n\
               #[cfg_attr(miri, ignore = \"slow\")]\nfn h() {}\n\
               #[ignore = \"miri: x\"]\nfn i() {}\n";
    let f = bad_ignores("a.rs", bad);
    assert_eq!(f.len(), 4, "{f:#?}");
}

// --------------------------------------------------------- child re-runs

/// What libtest prints on stdout when the filter it was given selected one
/// case. With a name that matches nothing it prints `running 0 tests` and
/// exits 0, so a re-run that checks only the exit status passes.
const CHILD_RAN_ONE: &str = "running 1 test";

/// Each `current_exe` in the code of `source` whose block, from it to its
/// end, does not name [`CHILD_RAN_ONE`], as `path:line: …`.
fn unchecked_reruns(path: &str, source: &str) -> Vec<String> {
    let code = code_only(source);
    let text = without_comments(source);
    code.match_indices("current_exe")
        .filter(|&(at, _)| {
            !text[at..block_end(&code, at).unwrap_or(code.len())].contains(CHILD_RAN_ONE)
        })
        .map(|(at, _)| {
            format!(
                "{path}:{}: re-runs this binary without checking the child's stdout says \
                 {CHILD_RAN_ONE:?}",
                line_of(source, at)
            )
        })
        .collect()
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn a_rerun_checks_its_child_ran_one_test() {
    let sources = workspace_sources();
    let failures: Vec<String> = sources
        .iter()
        .flat_map(|(p, s)| unchecked_reruns(p, s))
        .collect();
    assert!(
        failures.is_empty(),
        "{} child re-run(s) that pass when the child runs no test:\n{}",
        failures.len(),
        failures.join("\n")
    );
    // The scan has something to see: the abort cases re-run themselves.
    let reruns = sources
        .iter()
        .filter(|(_, s)| code_only(s).contains("current_exe"))
        .count();
    assert!(reruns >= 5, "only {reruns} source(s) re-run their binary");
}

#[test]
fn a_rerun_that_reads_only_the_status_is_found() {
    let good = "fn run(name: &str) {\n    let out = Command::new(std::env::current_exe().unwrap())\n\
                .args([\"--exact\", name]).output().unwrap();\n    \
                let stdout = String::from_utf8_lossy(&out.stdout);\n    \
                assert!(stdout.contains(\"running 1 test\"), \"{stdout}\");\n}\n";
    assert_eq!(unchecked_reruns("a.rs", good), Vec::<String>::new());
    // The check in a comment, or after the block closes, is no check.
    let bad = "fn run(name: &str) {\n    let out = Command::new(std::env::current_exe().unwrap())\n\
               .output().unwrap();\n    // running 1 test\n    assert!(out.status.success());\n}\n\
               fn later() {\n    for c in [1] {\n        let _ = std::env::current_exe();\n    }\n    \
               let _ = \"running 1 test\";\n}\n";
    let f = unchecked_reruns("a.rs", bad);
    assert_eq!(f.len(), 2, "{f:#?}");
    assert!(
        f[0].starts_with("a.rs:2:") && f[1].starts_with("a.rs:9:"),
        "{f:#?}"
    );
    // In a string or a comment it is no re-run.
    let not_calls = "// current_exe()\nlet s = \"current_exe()\";\n";
    assert_eq!(unchecked_reruns("a.rs", not_calls), Vec::<String>::new());
}

// -------------------------------------------------------------- markdown

/// Whether a Markdown file, by its path from the workspace root, is one the docs
/// allow; `front_page` says whether its crate's `src/lib.rs` includes it.
fn markdown_allowed(rel: &str, front_page: bool) -> bool {
    let parts: Vec<&str> = rel.split('/').collect();
    match parts.as_slice() {
        ["README.md" | "CLAUDE.md"] | ["docs", ..] => true,
        [.., "tests", "data", "README.md"] => true,
        [.., "README.md"] => front_page,
        _ => false,
    }
}

/// The Markdown files of the workspace under `root` the docs do not allow:
/// its own directories', and the shared test data's and examples'.
fn stray_markdown(root: &Path) -> Vec<String> {
    let mut files = BTreeSet::new();
    for dir in workspace_dirs()
        .into_iter()
        .chain(["tests", "examples", "device_headers"].map(|d| root.join(d)))
    {
        files_under(&dir, &["md"], &mut files);
    }
    files
        .iter()
        .map(|p| p.strip_prefix(root).unwrap_or(p).display().to_string())
        .filter(|rel| {
            let dir = Path::new(rel).parent().unwrap_or(Path::new(""));
            let lib = std::fs::read_to_string(root.join(dir).join("src/lib.rs"));
            let front = lib.is_ok_and(|l| l.contains("include_str!(\"../README.md\")"));
            !markdown_allowed(rel, front)
        })
        .map(|rel| {
            format!(
                "{rel}:1: Markdown beside a module; the doc comment is the spec \
                 (a crate's README is allowed only as the front page its src/lib.rs includes)"
            )
        })
        .collect()
}

#[test]
fn no_markdown_sits_beside_a_module() {
    let failures = stray_markdown(&workspace_root());
    assert!(
        failures.is_empty(),
        "{} Markdown file(s) beside a module:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn only_the_allowed_markdown_passes() {
    for ok in [
        "README.md",
        "CLAUDE.md",
        "docs/memory.md",
        "integrals/sys/tests/data/README.md",
    ] {
        assert!(markdown_allowed(ok, false), "{ok}");
    }
    assert!(markdown_allowed("sad/README.md", true));
    for bad in [
        "sad/README.md",
        "stamps/src/README.md",
        "core/gpu/DESIGN.md",
        "core/gpu/src/budget/lease.md",
        "integrals/sys/tests/notes.md",
    ] {
        assert!(!markdown_allowed(bad, false), "{bad}");
    }
}

// ----------------------------------------------------------- doc examples

/// The departures of the doc examples of one file: an `ignore` block, a
/// `compile_fail` with no error code, and a block that runs but calls a
/// device type's associated function or a binding.
fn bad_examples(path: &str, source: &str) -> Vec<String> {
    let mut failures = Vec::new();
    // The open block: its fence line, its info words, and its code so far.
    let mut open: Option<(usize, Vec<String>, String)> = None;
    for (n, line) in source.lines().enumerate() {
        let t = line.trim_start();
        let doc = match t.strip_prefix("///").or_else(|| t.strip_prefix("//!")) {
            Some(d) if !t.starts_with("////") => d,
            _ => {
                open = None;
                continue;
            }
        };
        let body = doc.strip_prefix(' ').unwrap_or(doc);
        let Some(info) = body.trim_start().strip_prefix("```") else {
            if let Some((_, _, code)) = &mut open {
                code.push_str(body);
                code.push('\n');
            }
            continue;
        };
        if let Some((at, info, code)) = open.take() {
            failures.extend(judge(path, at, &info, &code));
            continue;
        }
        let info: Vec<String> = info
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect();
        open = Some((n + 1, info, String::new()));
    }
    failures
}

/// Whether `w` is a rustdoc error code, `E` and four digits.
fn error_code(w: &str) -> bool {
    w.len() == 5 && w.starts_with('E') && w[1..].bytes().all(|c| c.is_ascii_digit())
}

/// The departure of one closed doc block, if it is Rust and has one.
fn judge(path: &str, at: usize, info: &[String], code: &str) -> Option<String> {
    let rust = info.iter().all(|w| {
        RUST_FENCE_WORDS.contains(&w.as_str()) || error_code(w) || w.starts_with("ignore-")
    });
    if !rust {
        return None;
    }
    let has = |m: &str| info.iter().any(|w| w == m);
    if info.iter().any(|w| w.starts_with("ignore")) {
        return Some(format!(
            "{path}:{at}: an `ignore` doc example; an example compiles (`no_run` for a device), \
             and a block that is not a test is fenced `text`"
        ));
    }
    if has("compile_fail") {
        return (!info.iter().any(|w| error_code(w))).then(|| {
            format!(
                "{path}:{at}: a `compile_fail` example with no error code (`compile_fail,E0277`)"
            )
        });
    }
    if has("no_run") {
        return None;
    }
    let code = code_only(code);
    let ws = words(&code);
    // A device type made or called through (`Stream::new(`, at the end of
    // any path), not one named as a type or a variant (`Placement::Stream(0)`).
    let named = ws.iter().find_map(|(i, w)| {
        let head = DEVICE_NAMES.contains(w);
        let rest = code[i + w.len()..].trim_start();
        let call = rest.strip_prefix("::").is_some_and(|r| {
            let r = r.trim_start();
            let name = r.bytes().take_while(|&c| is_ident(c)).count();
            name > 0 && r[name..].trim_start().starts_with('(')
        });
        (head && call).then_some(*w)
    });
    let called = ws.iter().enumerate().find_map(|(k, (i, w))| {
        let sys = k > 0 && ws[k - 1].1.ends_with("_sys") && code[..*i].ends_with("::");
        (sys && code[i + w.len()..].trim_start().starts_with('(')).then_some(*w)
    });
    named.or(called).map(|what| {
        format!("{path}:{at}: a doc example that runs calls through `{what}`; a device example is `no_run`")
    })
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn every_doc_example_carries_its_marker() {
    let failures: Vec<String> = workspace_sources()
        .iter()
        .flat_map(|(p, s)| bad_examples(p, s))
        .collect();
    assert!(
        failures.is_empty(),
        "{} doc example(s) with the wrong marker:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_doc_example_marker_is_judged_by_its_block() {
    // Each fixture line opens with a quote, so no line of this file is a
    // doc comment holding the fence it shows.
    let clean = concat!(
        "/// ```\n/// let x = 1;\n/// ```\n//! ```compile_fail,E0277\n//! x\n//! ```\n",
        "/// ```no_run\n/// let s = Stream::new();\n/// ```\n/// ```text\n/// ignore\n/// ```\n",
        "/// ```toml\n/// a = 1\n/// ```\nfn f() {}\n",
        "/// ```\n/// fn f(_: &Stream, g: &mut GpuResources) {}\n",
        "/// f(stream, gpu);\n/// let e: Option<Event> = None;\n/// ```\n",
    );
    assert_eq!(bad_examples("a.rs", clean), Vec::<String>::new());
    let bad = concat!(
        "/// ```ignore\n/// x\n/// ```\n/// ```compile_fail\n/// x\n/// ```\n",
        "/// ```rust\n/// let g = GpuResources::new(0, 0);\n/// ```\n",
        "/// ```\n/// unsafe { fb_recipes_sys::fb_inverse_sqrt(s, 0, p, 0.0) };\n/// ```\n",
    );
    let f = bad_examples("a.rs", bad);
    assert_eq!(f.len(), 4, "{f:#?}");
    assert!(
        f[0].starts_with("a.rs:1:") && f[0].contains("`ignore`"),
        "{f:#?}"
    );
    assert!(
        f[1].starts_with("a.rs:4:") && f[1].contains("error code"),
        "{f:#?}"
    );
    assert!(
        f[2].starts_with("a.rs:7:") && f[2].contains("`GpuResources`"),
        "{f:#?}"
    );
    assert!(
        f[3].starts_with("a.rs:10:") && f[3].contains("`fb_inverse_sqrt`"),
        "{f:#?}"
    );
    // A device name in a comment of the example, or a binding type, runs.
    let host = "/// ```\n/// // a Block would need a card\n/// let x: fb_recipes_sys::fb_backend = 1;\n/// ```\n";
    assert_eq!(bad_examples("a.rs", host), Vec::<String>::new());
}

// ------------------------------------------------------------ exports to C

/// The words that may stand between a visibility and `extern`.
const QUALIFIERS: [&str; 3] = ["unsafe", "const", "async"];

/// What exports a symbol to C in one file: a `no_mangle` or `export_name`
/// attribute, and a `pub` `extern` function.
fn exports(path: &str, source: &str) -> Vec<String> {
    let code = code_only(source);
    let mut failures = Vec::new();
    for a in attributes(&code) {
        for (at, w) in words(&code[a.start..a.end]) {
            if w == "no_mangle" || w == "export_name" {
                failures.push(format!(
                    "{path}:{}: #[{w}] exports a symbol to C; nothing crosses from Rust back into C",
                    line_of(source, a.start + at)
                ));
            }
        }
    }
    let ws = words(&code);
    for (k, (i, w)) in ws.iter().enumerate() {
        if *w != "extern" || ws.get(k + 1).is_none_or(|(_, n)| *n != "fn") {
            continue;
        }
        // Back over the qualifiers, then a visibility's `(…)`, to `pub`.
        let mut before = code[..*i].trim_end();
        while let Some(q) = QUALIFIERS.iter().find(|q| {
            before.ends_with(**q)
                && !before[..before.len() - q.len()].ends_with(|c: char| is_ident(c as u8))
        }) {
            before = before[..before.len() - q.len()].trim_end();
        }
        if before.ends_with(')')
            && let Some(p) = before.rfind('(')
        {
            before = before[..p].trim_end();
        }
        let public = before.ends_with("pub")
            && !before[..before.len() - 3].ends_with(|c: char| is_ident(c as u8));
        if public {
            failures.push(format!(
                "{path}:{}: a pub extern fn is a C entry point; nothing crosses from Rust back \
                 into C (a callback a C API takes is a private extern fn)",
                line_of(source, *i)
            ));
        }
    }
    failures
}

/// A member manifest that builds a library C can link.
fn c_library(path: &str, manifest: &str) -> Option<String> {
    let line = manifest.lines().position(|l| {
        let l = l.split('#').next().unwrap_or("");
        l.contains("crate-type") && (l.contains("cdylib") || l.contains("staticlib"))
    })?;
    Some(format!(
        "{path}:{}: a cdylib or staticlib is a library C can link; nothing crosses from Rust \
         back into C",
        line + 1
    ))
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn nothing_is_exported_to_c() {
    let root = workspace_root();
    let mut failures: Vec<String> = workspace_sources()
        .iter()
        .flat_map(|(p, s)| exports(p, s))
        .collect();
    for (path, _) in workspace_sources()
        .iter()
        .filter(|(p, _)| p.ends_with("/build.rs"))
    {
        let manifest = Path::new(path).with_file_name("Cargo.toml");
        let text = std::fs::read_to_string(root.join(&manifest)).unwrap_or_default();
        failures.extend(c_library(&manifest.display().to_string(), &text));
    }
    for m in workspace_members() {
        let rel = m.strip_prefix(&root).unwrap_or(&m).display().to_string();
        let path = format!("{rel}/Cargo.toml");
        let text = std::fs::read_to_string(root.join(&path)).unwrap();
        failures.extend(c_library(&path, &text));
    }
    failures.sort();
    failures.dedup();
    assert!(
        failures.is_empty(),
        "{} export(s) to C:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn an_export_is_found_and_a_callback_is_not_one() {
    let bad = "#[no_mangle]\npub extern \"C\" fn a() {}\n#[unsafe(no_mangle)]\nfn b() {}\n\
               #[unsafe(export_name = \"c\")]\nfn c() {}\npub(crate) unsafe extern \"C-unwind\" fn d() {}\n\
               pub extern fn e() {}\n";
    let f = exports("a.rs", bad);
    assert_eq!(f.len(), 6, "{f:#?}");
    assert!(f.iter().any(|m| m.starts_with("a.rs:7:")), "{f:#?}");
    let ok = "extern \"C\" fn flush_at_exit() {}\nunsafe extern \"C\" {\n    pub fn fb_x();\n}\n\
              // #[no_mangle]\nlet s = \"pub extern fn\";\nfn republish() {}\n";
    assert_eq!(exports("a.rs", ok), Vec::<String>::new());
    assert!(c_library("a/Cargo.toml", "[lib]\ncrate-type = [\"cdylib\"]\n").is_some());
    assert!(c_library("a/Cargo.toml", "[lib]\n# crate-type = [\"cdylib\"]\n").is_none());
}

// ------------------------------------------- no library triangular solve

/// The identifiers of one source that name a library triangular solve of
/// the C ABI: a word that starts `wwr_` and holds `trsm`, `potrs` or
/// `getrs`, with its line.
fn library_triangular_solves(path: &str, source: &str) -> Vec<String> {
    let code = code_only(source);
    words(&code)
        .into_iter()
        .filter(|(_, w)| {
            w.starts_with("wwr_") && ["trsm", "potrs", "getrs"].iter().any(|r| w.contains(r))
        })
        .map(|(i, w)| {
            format!(
                "{path}:{}: {w} is a library triangular solve, whose workspace grows with \
                 its right-hand sides on ROCm; call fb_recipes::trsm",
                line_of(source, i)
            )
        })
        .collect()
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn the_librarys_triangular_solves_are_not_called() {
    let failures: Vec<String> = workspace_sources()
        .iter()
        .flat_map(|(p, s)| library_triangular_solves(p, s))
        .collect();
    assert!(
        failures.is_empty(),
        "{} library triangular solve(s) named in the workspace (docs/gpu_layer.md, \"Layering\"):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_library_triangular_solve_is_found_by_its_name() {
    let bad = "fn f() {\n    wwr_sys::wwr_blas_dtrsm();\n    wwr_solver_dpotrs();\n    \
               wwr_solver_sgetrs_buffer_size();\n}\n";
    let f = library_triangular_solves("a.rs", bad);
    assert_eq!(f.len(), 3, "{f:#?}");
    assert!(f[0].starts_with("a.rs:2: wwr_blas_dtrsm"), "{f:#?}");
    // The tree's own, a comment and a literal are not one.
    let good = "use fb_core_gpu::device::GpuResources;\n// wwr_blas_dtrsm\nconst S: &str = \"wwr_blas_dtrsm\";\n\
                fn g() {\n    trsm();\n    wwr_blas_dtrsv();\n}\n";
    assert!(library_triangular_solves("a.rs", good).is_empty());
}

// ----------------------------------- a runtime handle's stream, set once

/// The step layer's handle calls that must each sit in one function of
/// `GpuResources`: the two `SetStream`s in `new`, before any workspace can
/// be bound, and the BLAS `SetWorkspace` in `bind_workspace`, which runs
/// once. A `SetStream` after the bind resets cuBLAS's handle to its own
/// workspace (`docs/gpu_layer.md`, "The runtime").
const HANDLE_CALLS: [(&str, &str); 3] = [
    ("wwr_blas_set_stream", "new"),
    ("wwr_solver_dn_set_stream", "new"),
    ("wwr_blas_set_workspace", "bind_workspace"),
];

/// Each departure from [`HANDLE_CALLS`] in `core/gpu/src/device`'s
/// `sources`: a call named outside its function, or named other than
/// once, with the function each is in (the nearest `fn` above it).
fn misplaced_handle_calls(sources: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (call, home) in HANDLE_CALLS {
        let mut seen = 0;
        for (path, source) in sources
            .iter()
            .filter(|(p, _)| p.starts_with("core/gpu/src/device"))
        {
            let code = code_only(source);
            let ws = words(&code);
            for (k, (i, w)) in ws.iter().enumerate() {
                if *w != call {
                    continue;
                }
                seen += 1;
                let within = ws[..k]
                    .windows(2)
                    .rev()
                    .find(|p| p[0].1 == "fn")
                    .map_or("", |p| p[1].1);
                if within != home {
                    out.push(format!(
                        "{path}:{}: {call} is in `{within}`, not in GpuResources::{home}",
                        line_of(source, *i)
                    ));
                }
            }
        }
        if seen != 1 {
            out.push(format!(
                "{call} is named {seen} times under core/gpu/src/device, not once"
            ));
        }
    }
    out
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn a_gpus_handles_take_their_stream_once_before_the_workspace() {
    let failures = misplaced_handle_calls(&workspace_sources());
    assert!(
        failures.is_empty(),
        "{} handle call(s) out of place (docs/gpu_layer.md, \"The runtime\"):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_set_stream_outside_new_is_found() {
    let src = |body: &str| {
        vec![(
            "core/gpu/src/device/gpu.rs".to_owned(),
            format!(
                "fn new() {{ wwr_blas_set_stream(); wwr_solver_dn_set_stream(); }}\n\
                 fn bind_workspace() {{ wwr_blas_set_workspace(); }}\n{body}"
            ),
        )]
    };
    assert!(misplaced_handle_calls(&src("// wwr_blas_set_stream\n")).is_empty());
    let f = misplaced_handle_calls(&src("fn rebind() {\n    wwr_blas_set_stream();\n}\n"));
    assert_eq!(f.len(), 2, "{f:#?}");
    assert!(
        f[0].starts_with("core/gpu/src/device/gpu.rs:4: wwr_blas_set_stream is in `rebind`"),
        "{f:#?}"
    );
    assert!(f[1].contains("named 2 times"), "{f:#?}");
}

// ---------------------------------- the guard borrowed mutably, and why

/// The methods of `GpuResources` that take `&mut self` in `sources`, its
/// `impl GpuResources` blocks under `core/gpu/src/device/`: the calls
/// that change a handle's lasting state.
fn exclusive_calls(sources: &[(String, String)]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (_, source) in sources
        .iter()
        .filter(|(p, _)| p.starts_with("core/gpu/src/device"))
    {
        let code = code_only(source);
        let mut from = 0;
        while let Some(k) = code[from..].find("impl GpuResources {") {
            let open = from + k + "impl GpuResources ".len();
            let close = block_end(&code, open + 1).unwrap_or(code.len());
            for f in fn_items(&code[open..close]) {
                let params = &code[open + f.params.0..open + f.params.1];
                if params.trim_start().starts_with("&mut self") {
                    out.insert(f.name.to_string());
                }
            }
            from = close;
        }
    }
    out
}

/// Whether a parameter list, as written, borrows one guard mutably: a
/// parameter, or an element of a tuple parameter, of type `&mut
/// GpuResources`, by its name or a path to it. A slice or a `Vec` of them,
/// a fan-out's, is none, and so is a closure's argument (`impl
/// FnOnce(&mut GpuResources)`), which is the closure's to declare.
fn takes_the_guard_mutably(params: &str) -> bool {
    let squeezed: String = params.chars().filter(|c| !c.is_whitespace()).collect();
    squeezed.match_indices("&mut").any(|(i, m)| {
        let before = squeezed[..i].chars().next_back();
        let ty = squeezed[i + m.len()..]
            .split([',', ')', ']', '>'])
            .next()
            .unwrap_or("");
        let closure = ["Fn(", "FnMut(", "FnOnce("]
            .iter()
            .any(|f| squeezed[..i].ends_with(f));
        matches!(before, Some(':' | '(' | ','))
            && !closure
            && (ty == "GpuResources" || ty.ends_with("::GpuResources"))
    })
}

/// Every function of `sources` with a `&mut GpuResources` parameter whose
/// doc comment names none of `exclusive`, the `&mut self` calls of the
/// guard it makes or reaches.
fn unexplained_exclusive_guards(
    sources: &[(String, String)],
    exclusive: &BTreeSet<String>,
) -> Vec<String> {
    let mut out = Vec::new();
    for (path, source) in sources {
        let code = code_only(source);
        let lines: Vec<&str> = source.lines().collect();
        let attrs = attributes(&code);
        for f in fn_items(&code) {
            if !takes_the_guard_mutably(&code[f.params.0..f.params.1]) {
                continue;
            }
            let doc = doc_above(&lines, &code, &attrs, f.at);
            if !exclusive.iter().any(|c| doc.contains(c.as_str())) {
                out.push(format!(
                    "{path}:{}: `{}` takes `&mut GpuResources` and its doc names none of \
                     the guard's `&mut self` calls ({}); take `&GpuResources`",
                    line_of(source, f.at),
                    f.name,
                    exclusive.iter().cloned().collect::<Vec<_>>().join(", ")
                ));
            }
        }
    }
    out
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-09): scans the tree's sources"
)]
fn a_mutable_guard_names_the_exclusive_call_it_makes() {
    let sources = workspace_sources();
    let exclusive = exclusive_calls(&sources);
    assert!(
        exclusive.contains("emulate_fp64"),
        "the guard's `&mut self` calls are found: {exclusive:?}"
    );
    let failures = unexplained_exclusive_guards(&sources, &exclusive);
    assert!(
        failures.is_empty(),
        "{} function(s) borrow the guard mutably with no reason (docs/gpu_layer.md, \
         \"The runtime\"):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_mutable_guard_without_its_reason_is_found() {
    let device = (
        "core/gpu/src/device/gpu.rs".to_owned(),
        "impl GpuResources {\n    pub fn gemm(&self) {}\n    pub fn emulate_fp64(&mut self) {}\n}\n\
         impl Drop for GpuResources {\n    fn drop(&mut self) {}\n}\n"
            .to_owned(),
    );
    let exclusive = exclusive_calls(std::slice::from_ref(&device));
    assert_eq!(
        exclusive.into_iter().collect::<Vec<_>>(),
        ["emulate_fp64"],
        "`&self` methods and another impl's are not exclusive"
    );
    let exclusive = BTreeSet::from(["emulate_fp64".to_owned()]);
    let src = "/// Enqueues.\nfn a(gpu: &mut GpuResources, n: usize) {}\n\
               /// Exclusive: switches `GpuResources::emulate_fp64`.\n#[track_caller]\n\
               fn b(gpu: &mut GpuResources) {}\n\
               fn c(x: u8, g: &mut device::GpuResources) -> Status;\n\
               fn d(gpus: &mut [&mut GpuResources], all: Vec<&mut GpuResources>) {}\n\
               fn e(gpu: &GpuResources, mut m: &mut GpuResourcesLike) {}\n\
               // fn f(gpu: &mut GpuResources) {}\n\
               fn g(n: usize, (gpu, s): (&S, &mut GpuResources)) {}\n\
               fn h(f: impl FnOnce(&mut GpuResources) -> u8) {}\n";
    let f = unexplained_exclusive_guards(&[("a.rs".to_owned(), src.to_owned())], &exclusive);
    assert_eq!(f.len(), 3, "{f:#?}");
    assert!(f[0].starts_with("a.rs:2: `a` takes"), "{f:#?}");
    assert!(f[1].starts_with("a.rs:6: `c` takes"), "{f:#?}");
    assert!(f[2].starts_with("a.rs:10: `g` takes"), "{f:#?}");
}

// ------------------------------------------------------- safe wrapper links

/// One function of a binding crate's safe layer.
struct Func {
    path: String,
    line: usize,
    /// The module its file is, from the path under `src/`
    /// ([`module_of`]).
    module: Vec<String>,
    name: String,
    public: bool,
    doc: String,
    /// What it calls, as `name(` not after a `.`.
    calls: BTreeSet<Call>,
}

/// One call of a function: the name called, and the module the name
/// resolves to through the file's own module and its `use` declarations,
/// or `None` when it does not resolve (a type's associated function, an
/// external crate's, a glob import's).
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Call {
    name: String,
    module: Option<Vec<String>>,
}

/// The module a source file is, from its path under the crate's `src/`:
/// `lib.rs` and `main.rs` are the crate root, `a/mod.rs` and `a.rs` are
/// `a`.
fn module_of(path: &str) -> Vec<String> {
    let rel = path.split_once("/src/").map_or(path, |(_, r)| r);
    let mut segs: Vec<String> = rel
        .strip_suffix(".rs")
        .unwrap_or(rel)
        .split('/')
        .map(str::to_string)
        .collect();
    if segs.len() == 1 && (segs[0] == "lib" || segs[0] == "main")
        || segs.last().is_some_and(|s| s == "mod")
    {
        segs.pop();
    }
    segs
}

/// A path as written (`crate::a`, `super::b`, `self::c`) made absolute
/// from `module`, the module it is written in; `None` for a path that
/// starts anywhere else (an external crate, a type, a glob's name).
fn absolute(module: &[String], segs: &[&str]) -> Option<Vec<String>> {
    let (first, rest) = segs.split_first()?;
    let mut out = match *first {
        "crate" => Vec::new(),
        "self" | "Self" => module.to_vec(),
        "super" => {
            let mut m = module.to_vec();
            m.pop()?;
            m
        }
        _ => return None,
    };
    for s in rest {
        if *s == "super" {
            out.pop()?;
        } else {
            out.push((*s).to_string());
        }
    }
    Some(out)
}

/// The names a file's `use` declarations bind within its own crate, each
/// to the absolute path it names (its item last): `use crate::a::b as c;`
/// binds `c` to `[a, b]`. A glob, an external crate's path and an
/// `impl Trait + use<…>` bound bind nothing.
fn uses(code: &str, module: &[String]) -> BTreeMap<String, Vec<String>> {
    fn expand(prefix: &[&str], tree: &str, out: &mut Vec<(Vec<String>, String)>) {
        let tree = tree.trim();
        if let Some(open) = tree.find('{') {
            let close = tree.rfind('}').unwrap_or(tree.len());
            let mut p: Vec<&str> = prefix.to_vec();
            p.extend(
                tree[..open]
                    .split("::")
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
            );
            let inner = &tree[open + 1..close];
            let (mut depth, mut from) = (0, 0);
            for (i, c) in inner.char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    ',' if depth == 0 => {
                        expand(&p, &inner[from..i], out);
                        from = i + 1;
                    }
                    _ => {}
                }
            }
            expand(&p, &inner[from..], out);
            return;
        }
        let (path, alias) = match tree.split_once(" as ") {
            Some((p, a)) => (p.trim(), Some(a.trim())),
            None => (tree, None),
        };
        let mut segs: Vec<&str> = prefix.to_vec();
        segs.extend(path.split("::").map(str::trim).filter(|s| !s.is_empty()));
        if segs.last() == Some(&"self") {
            segs.pop();
        }
        let Some(last) = segs.last().copied() else {
            return;
        };
        let bound = alias.unwrap_or(last);
        if last == "*" || bound == "_" {
            return;
        }
        out.push((
            segs.iter().map(|s| (*s).to_string()).collect(),
            bound.to_string(),
        ));
    }
    let mut out = Vec::new();
    for (at, w) in words(code) {
        let from = at + w.len();
        if w != "use" || code[from..].trim_start().starts_with('<') {
            continue;
        }
        let Some(end) = code[from..].find(';') else {
            continue;
        };
        expand(&[], &code[from..from + end], &mut out);
    }
    out.into_iter()
        .filter_map(|(segs, bound)| {
            let segs: Vec<&str> = segs.iter().map(String::as_str).collect();
            absolute(module, &segs).map(|p| (bound, p))
        })
        .collect()
}

/// The module a call to `name` at byte `at` of `code` names: the path
/// written before it, its first segment resolved through `uses`, or, with
/// none written, the module `uses` imports the name from, else the
/// file's own.
fn call_module(
    code: &str,
    at: usize,
    name: &str,
    module: &[String],
    uses: &BTreeMap<String, Vec<String>>,
) -> Option<Vec<String>> {
    let b = code.as_bytes();
    let mut segs: Vec<&str> = Vec::new();
    let mut i = at;
    while code[..i].ends_with("::") {
        let end = i - 2;
        let start = (0..end).rev().take_while(|&j| is_ident(b[j])).last()?;
        segs.push(&code[start..end]);
        i = start;
    }
    segs.reverse();
    let Some((first, rest)) = segs.split_first() else {
        return Some(
            uses.get(name)
                .map_or_else(|| module.to_vec(), |p| p[..p.len() - 1].to_vec()),
        );
    };
    let mut m = match uses.get(*first) {
        Some(p) => p.clone(),
        None => absolute(module, &[first])?,
    };
    for s in rest {
        if *s == "super" {
            m.pop()?;
        } else {
            m.push((*s).to_string());
        }
    }
    Some(m)
}

/// The doc comment of the item whose code starts at byte `at` of `code`:
/// up the lines over attributes, doc lines, and the plain comments between
/// attributes (a `// RELEASE:`).
fn doc_above(lines: &[&str], code: &str, attrs: &[Attr], at: usize) -> String {
    let mut doc = Vec::new();
    let mut n = line_of(code, at) - 1;
    while n > 0 {
        let above = lines[n - 1].trim_start();
        if let Some(d) = above.strip_prefix("///") {
            doc.push(d);
            n -= 1;
        } else if above.starts_with("//") && !above.starts_with("//!") {
            n -= 1;
        } else if let Some(a) = attrs.iter().find(|a| line_of(code, a.end - 1) == n) {
            n = a.line - 1;
        } else {
            break;
        }
    }
    doc.reverse();
    doc.join("\n")
}

/// The functions of one source, with their doc comments and calls.
fn functions(path: &str, source: &str) -> Vec<Func> {
    let code = code_only(source);
    let lines: Vec<&str> = source.lines().collect();
    let attrs = attributes(&code);
    let module = module_of(path);
    let uses = uses(&code, &module);
    let mut out = Vec::new();
    for f in fn_items(&code) {
        let Some((open, close)) = f.body else {
            continue;
        };
        let (i, name) = (f.at, f.name);
        let body = &code[open..close];
        let calls = words(body)
            .into_iter()
            .filter(|(at, w)| {
                !body[..*at].ends_with('.') && body[at + w.len()..].trim_start().starts_with('(')
            })
            .map(|(at, w)| Call {
                name: w.to_string(),
                module: call_module(&code, open + at, w, &module, &uses),
            })
            .collect();
        let head = code[..i].rfind('\n').map_or(0, |p| p + 1);
        let vis = code[head..i].trim();
        let public = vis.split_whitespace().next() == Some("pub");
        out.push(Func {
            path: path.to_string(),
            line: line_of(&code, i),
            module: module.clone(),
            name: name.to_string(),
            public,
            doc: doc_above(&lines, &code, &attrs, i),
            calls,
        });
    }
    out
}

/// Whether a doc comment links to `name` as an intra-doc link.
fn links(doc: &str, name: &str) -> bool {
    [
        format!("[`{name}`]"),
        format!("[{name}]"),
        format!("({name})"),
        format!("::{name})"),
    ]
    .iter()
    .any(|l| doc.contains(l.as_str()))
}

/// The bindings' function names, from a `bindings.rs`: each `pub fn`, and
/// each `pub safe fn` or `pub unsafe fn` of an `unsafe extern` block (the
/// ABI entries are bound safe).
fn binding_names(bindings: &str) -> BTreeSet<String> {
    let code = code_only(bindings);
    let ws: Vec<&str> = words(&code).into_iter().map(|w| w.1).collect();
    let mut names = BTreeSet::new();
    for (i, w) in ws.iter().enumerate() {
        if *w != "pub" {
            continue;
        }
        let at = match ws.get(i + 1) {
            Some(&"safe" | &"unsafe") => i + 2,
            _ => i + 1,
        };
        if let (Some(&"fn"), Some(name)) = (ws.get(at), ws.get(at + 1)) {
            names.insert((*name).to_string());
        }
    }
    names
}

/// Every public function of a safe layer that reaches a binding and does
/// not link down to it: each binding it calls itself, or, when it calls
/// none itself, one it reaches through the layer's private functions.
///
/// A call reaches the private functions of its name in the module it
/// resolves to ([`Call`]), so two same-named functions of two modules are
/// two; one that does not resolve, or resolves to no private function,
/// reaches every private function of its name.
fn unlinked(bindings: &BTreeSet<String>, funcs: &[Func]) -> Vec<String> {
    type Key<'f> = (&'f [String], &'f str);
    let mut private: BTreeMap<Key, Vec<&Func>> = BTreeMap::new();
    for f in funcs.iter().filter(|f| !f.public) {
        private
            .entry((f.module.as_slice(), f.name.as_str()))
            .or_default()
            .push(f);
    }
    // The private functions a call reaches.
    let targets = |c: &Call| {
        let named = private.keys().filter(|(_, n)| *n == c.name).copied();
        let exact: Vec<Key> = named
            .clone()
            .filter(|(m, _)| c.module.as_deref() == Some(*m))
            .collect();
        if exact.is_empty() {
            named.collect()
        } else {
            exact
        }
    };
    let binds = |f: &Func| -> BTreeSet<String> {
        f.calls
            .iter()
            .filter(|c| bindings.contains(&c.name))
            .map(|c| c.name.clone())
            .collect()
    };
    // What each private function reaches, to a fixed point.
    let mut reach: BTreeMap<Key, BTreeSet<String>> = private
        .iter()
        .map(|(k, fs)| (*k, fs.iter().flat_map(|f| binds(f)).collect()))
        .collect();
    loop {
        let mut grew = false;
        for (k, fs) in &private {
            let more: BTreeSet<String> = fs
                .iter()
                .flat_map(|f| &f.calls)
                .flat_map(&targets)
                .filter_map(|t| reach.get(&t))
                .flatten()
                .cloned()
                .collect();
            let mine = reach.get_mut(k).unwrap();
            let before = mine.len();
            mine.extend(more);
            grew |= mine.len() > before;
        }
        if !grew {
            break;
        }
    }
    let mut failures = Vec::new();
    for f in funcs.iter().filter(|f| f.public) {
        let direct = binds(f);
        let missing: Vec<&String> = direct.iter().filter(|b| !links(&f.doc, b)).collect();
        if !missing.is_empty() {
            failures.push(format!(
                "{}:{}: {} calls {} but its doc comment does not link it; the safe wrapper \
                 links down to the -sys item",
                f.path,
                f.line,
                f.name,
                missing
                    .iter()
                    .map(|m| format!("`{m}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            continue;
        }
        if !direct.is_empty() {
            continue;
        }
        let via: BTreeSet<&String> = f
            .calls
            .iter()
            .flat_map(&targets)
            .filter_map(|t| reach.get(&t))
            .flatten()
            .collect();
        if !via.is_empty() && !via.iter().any(|b| links(&f.doc, b)) {
            failures.push(format!(
                "{}:{}: {} reaches {} but its doc comment links none of them; the safe wrapper \
                 links down to the -sys item",
                f.path,
                f.line,
                f.name,
                via.iter()
                    .map(|m| format!("`{m}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn every_safe_wrapper_links_down_to_its_binding() {
    let sources = workspace_sources();
    let crates: Vec<&str> = sources
        .iter()
        // A bindings file with no extern block is a shared header's
        // (`fb-kernel-abi`'s), which binds no function to wrap.
        .filter(|(_, s)| s.contains("extern \"C\""))
        .filter_map(|(p, _)| p.strip_suffix("/src/bindings.rs"))
        .collect();
    assert!(crates.len() >= 2, "binding crates found: {crates:?}");
    let mut failures = Vec::new();
    for c in crates {
        let prefix = format!("{c}/src/");
        let bindings = sources
            .iter()
            .find(|(p, _)| *p == format!("{prefix}bindings.rs"))
            .map(|(_, s)| binding_names(s))
            .unwrap_or_default();
        assert!(!bindings.is_empty(), "{c}: no binding functions read");
        let funcs: Vec<Func> = sources
            .iter()
            .filter(|(p, _)| p.starts_with(&prefix) && !p.ends_with("/bindings.rs"))
            .flat_map(|(p, s)| functions(p, s))
            .collect();
        failures.extend(unlinked(&bindings, &funcs));
    }
    assert!(
        failures.is_empty(),
        "{} safe wrapper(s) not linking down:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_wrapper_links_what_it_calls_or_what_its_helper_does() {
    let bindings = binding_names(
        "unsafe extern \"C\" {\n    pub fn fb_a(n: u32);\n    pub fn fb_b();\n    \
         pub safe fn fb_c_abi_version() -> u32;\n    pub unsafe fn fb_d();\n}\n",
    );
    assert_eq!(
        bindings.iter().map(String::as_str).collect::<Vec<_>>(),
        ["fb_a", "fb_b", "fb_c_abi_version", "fb_d"]
    );
    let src = concat!(
        "/// [`fb_a`], checked.\n// RELEASE: x.\n#[track_caller]\npub fn a() { unsafe { fb_a(1) } }\n",
        "/// Calls it.\n#[debug_requires(\n    x,\n    \"m\"\n)]\npub fn b() { unsafe { fb_b() } }\n",
        "/// [`a`] by another name.\npub fn c() { helper() }\n",
        "/// [`fb_b`](crate::fb_b), through a helper.\npub fn d() { helper() }\n",
        "fn helper() { inner() }\nfn inner() { unsafe { fb_b() } }\n",
        "/// No binding.\npub fn e(x: &X) { x.fb_a() }\n",
    );
    let f = unlinked(&bindings, &functions("lib.rs", src));
    assert_eq!(f.len(), 2, "{f:#?}");
    assert!(f[0].starts_with("lib.rs:10: b calls `fb_b`"), "{f:#?}");
    assert!(f[1].starts_with("lib.rs:12: c reaches `fb_b`"), "{f:#?}");
}

#[test]
fn a_precise_capturing_bound_is_no_use_item() {
    let src = concat!(
        "use crate::a::b;\n",
        "fn f(&self) -> impl Iterator<Item = (usize, usize)> + use<> {\n",
        "    g(0..self.n, self.w).map(|r| (r.start, r.len()))\n",
        "}\n",
        "fn h(&self) -> impl Iterator<Item = (usize, usize)> + use<> {\n",
        "    g(0..self.m, self.w).map(|r| (r.start, r.len()))\n",
        "}\n",
        "fn k(n: usize, lens: impl Iterator<Item = usize>) {\n",
        "    let (a, b) = (n, 1);\n",
        "}\n",
    );
    let bound = uses(&code_only(src), &module_of("x/gpu/src/c.rs"));
    assert_eq!(
        bound.into_iter().collect::<Vec<_>>(),
        [("b".to_string(), vec!["a".to_string(), "b".to_string()])]
    );
}

#[test]
fn same_named_helpers_of_two_modules_are_told_apart() {
    let bindings =
        binding_names("unsafe extern \"C\" {\n    pub fn fb_a();\n    pub fn fb_b();\n}\n");
    let files = [
        (
            "x/gpu/src/launch/a/mod.rs",
            "fn gather() { unsafe { fb_a() } }\n",
        ),
        (
            "x/gpu/src/launch/b.rs",
            concat!(
                "fn gather() { unsafe { fb_b() } }\n",
                "/// [`fb_b`].\npub fn own() { gather() }\n",
                "/// [`fb_a`].\npub fn own_wrong() { self::gather() }\n",
                "/// [`fb_a`].\npub fn sibling() { super::a::gather() }\n",
            ),
        ),
        (
            "x/gpu/src/rdm.rs",
            concat!(
                "use crate::launch::b as launch;\n",
                "use crate::launch::{a::gather as ga, b};\n",
                "/// [`fb_a`].\npub fn aliased_wrong() { launch::gather() }\n",
                "/// [`fb_a`].\npub fn renamed() { ga() }\n",
                "/// [`fb_a`].\npub fn grouped_wrong() { b::gather() }\n",
                "/// [`fb_a`].\npub fn absolute() { crate::launch::a::gather() }\n",
            ),
        ),
    ];
    let funcs: Vec<Func> = files.iter().flat_map(|(p, s)| functions(p, s)).collect();
    let f = unlinked(&bindings, &funcs);
    assert_eq!(f.len(), 3, "{f:#?}");
    assert!(
        f[0].starts_with("x/gpu/src/launch/b.rs:5: own_wrong reaches `fb_b`"),
        "{f:#?}"
    );
    assert!(
        f[1].starts_with("x/gpu/src/rdm.rs:4: aliased_wrong reaches `fb_b`"),
        "{f:#?}"
    );
    assert!(
        f[2].starts_with("x/gpu/src/rdm.rs:8: grouped_wrong reaches `fb_b`"),
        "{f:#?}"
    );
}

// ------------------------------------------------ contract-tripping tests

/// The messages of every contract in the workspace whose attribute is one
/// of `kinds`.
fn contract_messages(sources: &[(String, String)], kinds: &[&str]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (_, source) in sources {
        let code = code_only(source);
        for a in attributes(&code) {
            if kinds.contains(&a.name.as_str()) {
                out.extend(string_literals(&source[a.start..a.end]).pop());
            }
        }
    }
    out.retain(|m| !m.trim().is_empty());
    out
}

/// One `#[should_panic(expected = …)]` test: the line of its attribute,
/// its function's name, the expected text, and whether it is under `#[cfg(debug_assertions)]`,
/// on itself or on a module, `impl` or file around it.
struct PanicTest {
    line: usize,
    name: String,
    expected: String,
    debug: bool,
}

/// Every `#[should_panic(expected = …)]` test of one file.
fn panic_tests(source: &str) -> Vec<PanicTest> {
    let code = code_only(source);
    let b = code.as_bytes();
    let attrs = attributes(&code);
    let mut out = Vec::new();
    // One flag per open brace: whether what it opens is debug-only.
    let mut frames = vec![false];
    let mut pending: Vec<&Attr> = Vec::new();
    let mut next_brace = false;
    let mut ai = 0;
    let mut i = 0;
    while i < b.len() {
        if let Some(a) = attrs.get(ai).filter(|a| a.start == i) {
            if a.inner {
                if debug_only(source, a) {
                    *frames.last_mut().unwrap() = true;
                }
            } else {
                pending.push(a);
            }
            ai += 1;
            i = a.end;
            continue;
        }
        let here_debug = *frames.last().unwrap();
        match b[i] {
            b'{' => {
                frames.push(here_debug || next_brace);
                next_brace = false;
                pending.clear();
            }
            b'}' => {
                if frames.len() > 1 {
                    frames.pop();
                }
                pending.clear();
            }
            b';' => {
                next_brace = false;
                pending.clear();
            }
            c if is_ident(c) && (i == 0 || !is_ident(b[i - 1])) => {
                let w = word_at(b, i);
                let debug = pending.iter().any(|a| debug_only(source, a));
                match w {
                    "pub" | "crate" | "super" | "self" | "in" | "async" | "unsafe" | "const"
                    | "extern" => {}
                    "mod" | "impl" | "trait" => {
                        next_brace = debug;
                        pending.clear();
                    }
                    "fn" => {
                        for a in pending.iter().filter(|a| a.name == "should_panic") {
                            let expected = string_literals(&source[a.start..a.end])
                                .pop()
                                .unwrap_or_default();
                            if !expected.is_empty() {
                                out.push(PanicTest {
                                    line: a.line,
                                    name: next_fn(&code, i).to_string(),
                                    expected,
                                    debug: here_debug || debug,
                                });
                            }
                        }
                        next_brace = debug;
                        pending.clear();
                    }
                    _ => pending.clear(),
                }
                i += w.len();
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// The message of `messages` a test's expected text trips: one that holds
/// it, or that it holds.
fn tripped<'m>(messages: &'m BTreeSet<String>, expected: &str) -> Option<&'m String> {
    messages
        .iter()
        .find(|m| m.contains(expected) || expected.contains(m.as_str()))
}

/// Every `#[should_panic(expected = …)]` test in one file whose text is a
/// debug contract's message and that is not under `#[cfg(debug_assertions)]`,
/// on itself or on a module, `impl` or file around it.
fn undebugged(path: &str, source: &str, messages: &BTreeSet<String>) -> Vec<String> {
    panic_tests(source)
        .into_iter()
        .filter(|t| !t.debug)
        .filter_map(|t| {
            tripped(messages, &t.expected).map(|m| {
                format!(
                    "{path}:{}: a test that trips the contract \"{m}\" is not \
                     #[cfg(debug_assertions)]; a release build compiles the contract out",
                    t.line
                )
            })
        })
        .collect()
}

/// Every `#[should_panic(expected = …)]` test in one file whose text is an
/// always-on contract's message, and no debug contract's, and that is under
/// `#[cfg(debug_assertions)]`: the contract holds in release too, so its
/// test runs there.
fn needlessly_debug(
    path: &str,
    source: &str,
    always: &BTreeSet<String>,
    debug: &BTreeSet<String>,
) -> Vec<String> {
    panic_tests(source)
        .into_iter()
        .filter(|t| t.debug && tripped(debug, &t.expected).is_none())
        .filter_map(|t| {
            tripped(always, &t.expected).map(|m| {
                format!(
                    "{path}:{}: a test that trips the always-on contract \"{m}\" is \
                     #[cfg(debug_assertions)]; the contract holds in release, so its test \
                     runs there",
                    t.line
                )
            })
        })
        .collect()
}

/// Every contract-tripping test of one file, as `(path::name, line, the
/// message it trips)`.
fn trip_cases(
    path: &str,
    source: &str,
    messages: &BTreeSet<String>,
) -> Vec<(String, usize, String)> {
    panic_tests(source)
        .into_iter()
        .filter_map(|t| {
            tripped(messages, &t.expected)
                .map(|m| (format!("{path}::{}", t.name), t.line, m.clone()))
        })
        .collect()
}

/// The trip cases `register` does not name.
fn uncited_trips(trips: &[(String, usize, String)], register: &str) -> Vec<String> {
    trips
        .iter()
        .filter(|(key, _, _)| !register.contains(&format!("`{key}`")))
        .map(|(key, line, m)| {
            format!(
                "{key} (line {line}): trips the contract \"{m}\" and no row of the register, \
                 docs/rules.md and docs/rules/, names it; a trip case is kept only as the check of a rule resting on the \
                 contract firing, so cite it there or delete it"
            )
        })
        .collect()
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn a_trip_case_is_a_rules_check() {
    let sources = workspace_sources();
    let kinds: Vec<&str> = DEBUG_CONTRACTS
        .iter()
        .chain(&ALWAYS_CONTRACTS)
        .copied()
        .collect();
    let messages = contract_messages(&sources, &kinds);
    let trips: Vec<(String, usize, String)> = sources
        .iter()
        .flat_map(|(p, s)| trip_cases(p, s, &messages))
        .collect();
    assert!(trips.len() > 3, "only {} trip cases found", trips.len());
    let register: String = split_doc("rules").into_iter().map(|(_, t)| t).collect();
    let failures = uncited_trips(&trips, &register);
    assert!(
        failures.is_empty(),
        "{} trip case(s) no rule names:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_trip_case_is_found_by_its_message_and_cited_by_its_path() {
    let src = "#[debug_ensures(ret > 0, \"the runs tile the records\")]\nfn f() -> u32 { 1 }\n";
    let messages = contract_messages(&[("c.rs".to_string(), src.to_string())], &DEBUG_CONTRACTS);
    let tests = "#[cfg(debug_assertions)]\nmod tests {\n    #[test]\n    \
                 #[should_panic(expected = \"the runs tile\")]\n    fn cited() {}\n    \
                 #[test]\n    #[should_panic(expected = \"the runs tile the records\")]\n    \
                 fn kept() {}\n    #[test]\n    #[should_panic(expected = \"tile\")]\n    \
                 fn bare() {}\n    #[test]\n    #[should_panic(expected = \"a body assert\")]\n    \
                 fn other() {}\n}\n";
    let trips = trip_cases("t.rs", tests, &messages);
    let keys: Vec<&str> = trips.iter().map(|(k, _, _)| k.as_str()).collect();
    assert_eq!(keys, ["t.rs::cited", "t.rs::kept", "t.rs::bare"]);
    let register = "| a rule | stated | `t.rs::cited` (the cut) |\n| other | | t.rs::bare |\n";
    let f = uncited_trips(&trips, register);
    assert_eq!(f.len(), 2, "{f:#?}");
    assert!(f[0].starts_with("t.rs::kept (line 7)"), "{f:#?}");
    assert!(f[1].starts_with("t.rs::bare (line 10)"), "{f:#?}");
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn a_test_that_trips_a_contract_is_debug_only() {
    let sources = workspace_sources();
    let messages = contract_messages(&sources, &DEBUG_CONTRACTS);
    assert!(
        messages.len() > 10,
        "only {} contract messages",
        messages.len()
    );
    let failures: Vec<String> = sources
        .iter()
        .flat_map(|(p, s)| undebugged(p, s, &messages))
        .collect();
    assert!(
        failures.is_empty(),
        "{} contract-tripping test(s) built in release:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_contract_test_is_debug_by_its_own_cfg_or_its_modules() {
    let messages = contract_messages(
        &[(
            "c.rs".to_string(),
            "#[debug_requires(n > 0, \"a matrix of at least one row\")]\nfn f(n: usize) {}\n"
                .to_string(),
        )],
        &DEBUG_CONTRACTS,
    );
    assert_eq!(messages.len(), 1);
    let ok = "#[test]\n#[cfg(debug_assertions)] // compiled out\n\
              #[should_panic(expected = \"at least one row\")]\nfn a() {}\n\
              #[cfg(all(test, debug_assertions))]\nmod tests {\n    #[test]\n    \
              #[should_panic(expected = \"a matrix of at least one row\")]\n    fn b() { {} }\n}\n\
              #[test]\n#[should_panic(expected = \"count is 5, but data holds 4\")]\nfn c() {}\n";
    assert_eq!(undebugged("t.rs", ok, &messages), Vec::<String>::new());
    let bad = "#[cfg(test)]\nmod tests {\n    #[test]\n    #[should_panic(\n        expected = \
               \"a matrix of at least one row\"\n    )]\n    fn a() {}\n}\n\
               #[cfg(not(debug_assertions))]\n#[test]\n#[should_panic(expected = \"one row\")]\nfn b() {}\n\
               #[cfg(debug_assertions)]\nfn helper() {}\n#[test]\n#[should_panic(expected = \"one row\")]\nfn c() {}\n";
    let f = undebugged("t.rs", bad, &messages);
    assert_eq!(f.len(), 3, "{f:#?}");
    assert!(f[0].starts_with("t.rs:4:"), "{f:#?}");
    let whole =
        "#![cfg(debug_assertions)]\n#[test]\n#[should_panic(expected = \"one row\")]\nfn a() {}\n";
    assert_eq!(undebugged("t.rs", whole, &messages), Vec::<String>::new());
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn a_test_that_trips_an_always_on_contract_runs_in_release() {
    let sources = workspace_sources();
    let always = contract_messages(&sources, &ALWAYS_CONTRACTS);
    let debug = contract_messages(&sources, &DEBUG_CONTRACTS);
    let failures: Vec<String> = sources
        .iter()
        .flat_map(|(p, s)| needlessly_debug(p, s, &always, &debug))
        .collect();
    assert!(
        failures.is_empty(),
        "{} always-on contract test(s) built in debug only:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn an_always_on_contract_test_is_found_under_a_debug_cfg() {
    let src = "#[requires(n > 0, \"a matrix of at least one row\")]\nfn f(n: usize) {}\n\
               #[debug_requires(m > 0, \"m is positive\")]\nfn g(m: usize) {}\n";
    let sources = [("c.rs".to_string(), src.to_string())];
    let always = contract_messages(&sources, &ALWAYS_CONTRACTS);
    let debug = contract_messages(&sources, &DEBUG_CONTRACTS);
    assert_eq!(always.len(), 1);
    assert_eq!(debug.len(), 1);
    let ok = "#[test]\n#[should_panic(expected = \"at least one row\")]\nfn a() {}\n\
              #[test]\n#[cfg(debug_assertions)]\n#[should_panic(expected = \"m is positive\")]\nfn b() {}\n";
    assert_eq!(
        needlessly_debug("t.rs", ok, &always, &debug),
        Vec::<String>::new()
    );
    let bad = "#[test]\n#[cfg(debug_assertions)]\n#[should_panic(expected = \"one row\")]\nfn a() {}\n\
               #[cfg(all(test, debug_assertions))]\nmod tests {\n    #[test]\n    \
               #[should_panic(expected = \"a matrix of at least one row\")]\n    fn b() {}\n}\n";
    let f = needlessly_debug("t.rs", bad, &always, &debug);
    assert_eq!(f.len(), 2, "{f:#?}");
    assert!(f[0].starts_with("t.rs:3:"), "{f:#?}");
    // And the debug-only check does not take an always-on message for one.
    assert_eq!(undebugged("t.rs", ok, &debug), Vec::<String>::new());
}
