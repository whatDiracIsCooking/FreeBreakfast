//! **New prose writes "J/K call", never its retired word**
//! (`docs/glossary.md`, "Retired words"): one `build_jk` is a J/K call.
//!
//! Read are every page under `docs/` but the verbatim records of
//! `docs/measured/`, `CLAUDE.md`, and every source, figure, manifest and
//! page of the workspace's directories ([`workspace_dirs`]), whole: the
//! word is no identifier, so a match is prose wherever it sits. The retired
//! word is "J/K", then a gap of spaces, line breaks, hyphens and comment
//! markers (`//`, `///`, `//!`, `#`, `*`, `%`), then "pass" or "passes"
//! ending a word, case ignored, so a phrase broken across two comment lines
//! is a match. The glossary's own row
//! naming the retired word ([`glossary_row`]) is the one line passed. The
//! identifiers and the written `jk_passes` key keep the old word and hold
//! no "J/K". Tier 3: it reads files and nothing else.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fb_doc_check::{files_under, workspace_dirs, workspace_root};

/// The extensions read under the workspace's directories.
const EXTENSIONS: [&str; 10] = [
    "rs", "cu", "cuh", "h", "svg", "md", "tex", "toml", "py", "html",
];

/// The glossary's row naming the retired word, built so this file holds
/// no match of its own.
fn glossary_row() -> String {
    format!("| **J/K {}** |", "pass")
}

/// The 1-based lines of `text` where a retired-word match starts.
fn matches(text: &str) -> Vec<usize> {
    let low = text.to_ascii_lowercase();
    let b = low.as_bytes();
    low.match_indices("j/k")
        .filter_map(|(at, _)| {
            let mut i = at + 3;
            while let Some(&c) = b.get(i) {
                match c {
                    b' ' | b'\t' | b'\n' | b'\r' | b'-' | b'/' | b'!' | b'#' | b'*' | b'%' => {}
                    _ => break,
                }
                i += 1;
            }
            let rest = &low[i..];
            let word = rest
                .strip_prefix("passes")
                .or_else(|| rest.strip_prefix("pass"))?;
            let ends = !word
                .bytes()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric());
            ends.then(|| low[..at].matches('\n').count() + 1)
        })
        .collect()
}

/// The offences of one file, each `path:line: text`.
fn offences(path: &str, text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let row = glossary_row();
    matches(text)
        .into_iter()
        .map(|n| (n, lines.get(n - 1).copied().unwrap_or("")))
        .filter(|(_, line)| !(path == "docs/glossary.md" && line.starts_with(&row)))
        .map(|(n, line)| format!("{path}:{n}: {}", line.trim()))
        .collect()
}

#[test]
fn no_page_or_source_writes_the_retired_jk_word() {
    let root = workspace_root();
    let mut files = BTreeSet::new();
    files_under(&root.join("docs"), &EXTENSIONS, &mut files);
    files.insert(root.join("CLAUDE.md"));
    for dir in workspace_dirs() {
        files_under(&dir, &EXTENSIONS, &mut files);
    }
    let found: Vec<String> = files
        .iter()
        .filter_map(|f| {
            let path = f.strip_prefix(&root).unwrap_or(f).display().to_string();
            if path.starts_with("docs/measured/") {
                return None;
            }
            std::fs::read_to_string(f).ok().map(|t| offences(&path, &t))
        })
        .flatten()
        .collect();
    assert!(
        found.is_empty(),
        "one `build_jk` is a J/K call; its retired word is written here \
         (docs/glossary.md, \"Retired words\"):\n{}",
        found.join("\n")
    );
}

#[test]
fn the_scan_fails_its_planted_strings_and_passes_the_rest() {
    let p = "pass";
    let fails = [
        format!("# A page\n\nOne J/K {p} a sweep.\n"),
        format!("/// Two J/K {p}es of a density each.\nfn f() {{}}\n"),
        format!("/// the derivative J/K\n/// {p}'s width.\nfn f() {{}}\n"),
        format!("// the SCF's J/K {p}\n"),
        format!("the j/k {p}, lower case\n"),
        format!("a J/K-{p}\n"),
    ];
    for text in &fails {
        assert_eq!(offences("docs/x.md", text).len(), 1, "{text}");
    }
    let passes = [
        "One J/K call a sweep.\n".to_owned(),
        format!("let jk_{p}es = outcome.jk_{p}es;\n"),
        format!("the J/K {p}word\n"),
        format!("{}\n", glossary_row()),
    ];
    assert_eq!(
        offences("docs/glossary.md", &passes[3]),
        Vec::<String>::new()
    );
    for text in &passes[..3] {
        assert_eq!(offences("docs/x.md", text), Vec::<String>::new(), "{text}");
    }
}
