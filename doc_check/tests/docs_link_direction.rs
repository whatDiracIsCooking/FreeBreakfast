//! `docs/` never links into `.claude` (`docs/documentation.md`, "What a
//! comment and a page hold"): `docs/` is the design and its rules, and
//! `.claude` cites it, never the reverse. This fails any file under `docs/`,
//! whatever its kind, that holds a `.claude/` path.
//!
//! Tier 3: it reads text and links nothing.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use fb_doc_check::{line_of, workspace_root};

/// The path that points into the agents' tree.
const AGENT_PATH: &str = ".claude/";

/// Every file under `dir`, at any depth.
fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            files(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// The 1-based line of each `.claude/` path in `text`.
fn agent_paths(text: &str) -> Vec<usize> {
    text.match_indices(AGENT_PATH)
        .map(|(at, _)| line_of(text, at))
        .collect()
}

#[test]
fn no_page_under_docs_links_into_claude() {
    let root = workspace_root();
    let mut all = Vec::new();
    files(&root.join("docs"), &mut all);
    all.sort();
    let mut bad = Vec::new();
    for path in &all {
        let text = String::from_utf8_lossy(&std::fs::read(path).unwrap()).into_owned();
        for line in agent_paths(&text) {
            let rel = path.strip_prefix(&root).unwrap().display();
            bad.push(format!("{rel}:{line}"));
        }
    }
    assert!(
        bad.is_empty(),
        "docs/ links into .claude (docs/documentation.md, \"What a comment and a page hold\"); \
         cite docs/ from .claude instead:\n  {}",
        bad.join("\n  ")
    );
}

#[test]
fn a_planted_claude_path_is_caught() {
    let page = "# A page\n\nSee the `worktree` skill.\n\
                Run [`it`](../.claude/skills/worktree/SKILL.md) first.\n\
                The `.claude` tree is the agents'.\n";
    assert_eq!(agent_paths(page), vec![4]);
}
