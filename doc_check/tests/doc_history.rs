//! **A doc comment holds no issue number, and no line of where its code
//! came from** (`docs/documentation.md`, "What a comment and a page
//! hold"): git and the issues hold history, and a ported module's one
//! `cpp-final:<path>` line is the only home of a port citation.
//!
//! Every `.rs` under the root is read but `experimental/`, `vendor/` and
//! the submodules under `deps/` ([`NOT_SCANNED`]), and `core/gpu/src/budget/`
//! until milestone 85 closes ([`BUDGET_UNTIL_M85`]). The prose of its `///`
//! and `//!` lines ([`doc_prose`]: fenced code skipped, so a `#[requires]`
//! or a hex colour in an example is no match) fails on:
//!
//! - **an issue number**: `#` and three to five digits with no letter, digit
//!   or `_` after them, this repository's or another's (`FelizJueves#` and
//!   a number); an HTML entity's `&#` is none;
//! - **a move**: "moved" or "ported", then " from", at a word's start,
//!   case ignored, unless the line holds a `cpp-final:` citation.
//!
//! A line a human judged no history is listed in [`EXEMPT`] with why, and an
//! entry that matches no line fails, so the list only shrinks. Plain `//`
//! comments are not read, nor block doc comments, nor a phrase broken across
//! two lines. Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fb_doc_check::{doc_prose, files_under, is_ident, workspace_root};

/// The top-level directories not scanned: the prototypes, the vendored
/// sources, and the submodules, none of them the workspace's.
const NOT_SCANNED: [&str; 3] = ["experimental", "vendor", "deps"];

/// Exempt until milestone 85 (the budget's rework) closes, which owns its
/// doc comments; drop this line then.
const BUDGET_UNTIL_M85: &str = "core/gpu/src/budget/";

/// The lines a human judged no history, as `(file, a phrase of the line,
/// why)`.
const EXEMPT: &[(&str, &str, &str)] = &[(
    "integrals/host/src/s_overlap_cubic.rs",
    "derivative moved from the bra's center to the ket's",
    "the mathematics: a derivative's center, not code's origin",
)];

/// Whether `text` holds `#` and three to five digits, ended by no
/// identifier character, not an HTML entity's `&#`.
fn issue_number(text: &str) -> bool {
    let b = text.as_bytes();
    b.iter().enumerate().any(|(at, &c)| {
        if c != b'#' || (at > 0 && b[at - 1] == b'&') {
            return false;
        }
        let digits = b[at + 1..]
            .iter()
            .take_while(|d| d.is_ascii_digit())
            .count();
        let after = b.get(at + 1 + digits).copied();
        (3..=5).contains(&digits) && !after.is_some_and(is_ident)
    })
}

/// Whether `text` says where code came from: "moved" or "ported", then
/// " from", at a word's start, case ignored.
fn move_line(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    let b = low.as_bytes();
    ["moved from", "ported from"].iter().any(|p| {
        low.match_indices(p)
            .any(|(at, _)| at == 0 || !b[at - 1].is_ascii_alphabetic())
    })
}

/// The offences of one source, each `path:line: text`, before [`EXEMPT`].
fn offences(path: &str, source: &str) -> Vec<String> {
    doc_prose(source)
        .into_iter()
        .filter(|(_, text)| issue_number(text) || (move_line(text) && !text.contains("cpp-final:")))
        .map(|(n, text)| format!("{path}:{n}: {}", text.trim()))
        .collect()
}

#[test]
fn no_doc_comment_holds_an_issue_number_or_a_move() {
    let root = workspace_root();
    let mut files = BTreeSet::new();
    for e in std::fs::read_dir(&root).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !NOT_SCANNED.contains(&name) {
            files_under(&p, &["rs"], &mut files);
        }
    }
    let mut found = Vec::new();
    let mut used = vec![false; EXEMPT.len()];
    for f in files {
        let path = f.strip_prefix(&root).unwrap().display().to_string();
        if path.starts_with(BUDGET_UNTIL_M85) {
            continue;
        }
        let source = std::fs::read_to_string(&f).unwrap();
        for line in offences(&path, &source) {
            let hit = EXEMPT
                .iter()
                .position(|(file, phrase, _)| *file == path && line.contains(phrase));
            match hit {
                Some(i) => used[i] = true,
                None => found.push(line),
            }
        }
    }
    let stale: Vec<_> = EXEMPT
        .iter()
        .zip(&used)
        .filter(|(_, u)| !**u)
        .map(|((file, phrase, _), _)| format!("{file}: \"{phrase}\""))
        .collect();
    assert!(
        found.is_empty(),
        "a doc comment holds an issue number or a line of where its code \
         came from (docs/documentation.md, \"What a comment and a page \
         hold\"); git and the issues hold history, so cut it and keep what \
         is true now:\n{}",
        found.join("\n")
    );
    assert!(
        stale.is_empty(),
        "an EXEMPT entry matches no line; drop it:\n{}",
        stale.join("\n")
    );
}

#[test]
fn the_scan_fails_its_planted_strings_and_passes_the_rest() {
    let fails = [
        "/// Bars from the analysis (#1234).\nfn f() {}\n",
        "//! The packed order, as FelizJueves#768 fixed it.\n",
        "//! Moved from `fb-steps`' `casscf/hessian.rs`.\n",
        "/// Its kernel was ported from the prototype.\nfn f() {}\n",
    ];
    for source in fails {
        assert_eq!(offences("x.rs", source).len(), 1, "{source}");
    }
    let passes = [
        "// FULL CHAIN: kept for #1234.\nfn f() {}\n",
        "/// ```\n/// #[requires(le!(n, 4096))]\n/// fn g(n: usize) {}\n/// ```\nfn f() {}\n",
        "/// ```text\n/// #12345 moved from here\n/// ```\nfn f() {}\n",
        "//! `cpp-final:src/core/log`, ported from the C++ tree.\n",
        "/// The colour #4d4d4d, entity &#8212;, issue-like #12 and #123456.\nfn f() {}\n",
        "//! The macros imported from `fb_core`.\n",
        "//// Not a doc comment: #1234.\n",
    ];
    for source in passes {
        assert_eq!(offences("x.rs", source), Vec::<String>::new(), "{source}");
    }
}
