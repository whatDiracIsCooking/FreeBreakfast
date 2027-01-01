//! The layers of `fb-mrpt` (`docs/crates/mrpt.md`, "What the two theories
//! share"): a file under `caspt2/` names nothing of `nevpt2`, one under
//! `nevpt2/` nothing of `caspt2`, and every other file of the crate, the
//! shared modules at its top, names neither.
//!
//! A site is the theory's name, in any case, anywhere in a file's code or
//! in a string: a shared module's message names the piece that failed, and
//! a caller adds its method by `with_context`. Comments are blanked, so a
//! page may compare the theories, and test modules and test files are left
//! out. `lib.rs`'s `mod` lines are no site. Tier 3: it reads files and
//! nothing else.

#![forbid(unsafe_code)]

use fb_doc_check::{
    code_only, is_test_path, line_of, test_modules, without_comments, workspace_sources,
};

/// The crate's sources, from the repository root.
const SRC: &str = "mrpt/gpu/src/";

/// The modules of the two theories.
const THEORIES: [&str; 2] = ["caspt2", "nevpt2"];

/// The lines of `text`, the file at `path` from [`SRC`], that name a theory
/// the file may not, in order, one for each site.
fn sites(path: &str, text: &str) -> Vec<usize> {
    let named = without_comments(text).to_ascii_lowercase();
    let tests = test_modules(&code_only(text));
    let mut out = Vec::new();
    for theory in THEORIES {
        let own = path
            .strip_prefix(theory)
            .is_some_and(|r| r.starts_with(['/', '.']));
        if own {
            continue;
        }
        for (at, _) in named.match_indices(theory) {
            let declared = path == "lib.rs" && named[..at].ends_with("mod ");
            if !declared && !tests.iter().any(|&(from, to)| (from..to).contains(&at)) {
                out.push(line_of(&named, at));
            }
        }
    }
    out.sort_unstable();
    out
}

/// The failure of each file of `files` (a path from [`SRC`] and its text)
/// that names a theory it may not.
fn failures(files: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (path, text) in files {
        if is_test_path(path) {
            continue;
        }
        let lines = sites(path, text);
        if !lines.is_empty() {
            out.push(format!(
                "{SRC}{path}: names a theory it may not, in code or a string, at lines \
                 {lines:?}: what both use lives at the crate's top, which names neither \
                 (docs/crates/mrpt.md, \"What the two theories share\")"
            ));
        }
    }
    out
}

#[test]
fn neither_theory_names_the_other_nor_the_shared_modules_either() {
    let files: Vec<(String, String)> = workspace_sources()
        .into_iter()
        .filter_map(|(p, t)| Some((p.strip_prefix(SRC)?.to_owned(), t)))
        .collect();
    assert!(!files.is_empty(), "no source under {SRC}");
    let failures = failures(&files);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// That a planted file fails by name at exactly `lines`, or passes for none.
#[track_caller]
fn planted(path: &str, text: &str, lines: &[usize]) {
    let got = failures(&[(path.to_owned(), text.to_owned())]);
    if lines.is_empty() {
        assert!(got.is_empty(), "{got:?}");
        return;
    }
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(
        got[0].starts_with(&format!("{SRC}{path}: names a theory")),
        "{got:?}"
    );
    assert!(got[0].contains(&format!("at lines {lines:?}:")), "{got:?}");
}

#[test]
fn a_planted_caspt2_file_naming_nevpt2_fails() {
    let text = "use crate::caspt2::x;\nuse crate::nevpt2::pc::Walk;\n\
                fn f() { crate::nevpt2::pc::g() }\n";
    planted("caspt2/x.rs", text, &[2, 3]);
    let text = "fn f() {\n    e.with_context(\"nevpt2::pc: state 1\")\n}\n";
    planted("caspt2/x.rs", text, &[2]);
}

#[test]
fn a_planted_nevpt2_file_naming_caspt2_fails() {
    for path in ["nevpt2/x.rs", "nevpt2.rs"] {
        planted(path, "use crate::{caspt2::y, nevpt2::z};\n", &[1]);
    }
}

#[test]
fn a_planted_shared_file_naming_either_fails() {
    for theory in THEORIES {
        let text = format!("pub mod {theory};\npub use crate::{theory}::x;\n");
        planted("lib.rs", &text, &[2]);
        let text = format!("use crate::{theory}::x;\n");
        planted("integrals/x.rs", &text, &[1]);
    }
}

#[test]
fn a_planted_shared_string_naming_either_fails() {
    for name in ["caspt2", "nevpt2", "[nevpt2] tile_mib", "PC-NEVPT2"] {
        let text =
            format!("fn f() {{\n    Error::config(\"a slab \\\n        of {name}: x\")\n}}\n");
        planted("integrals/x.rs", &text, &[3]);
    }
}

#[test]
fn a_mention_in_a_comment_a_test_or_the_theory_itself_passes() {
    let text = "//! Beside [`crate::nevpt2::pc`].\n/* nevpt2 */\nconst S: &str = \"caspt2\";\n\
                #[cfg(test)]\nmod tests {\n    use crate::nevpt2::x;\n    \
                const S: &str = \"nevpt2\";\n}\n";
    planted("caspt2/x.rs", text, &[]);
    planted("caspt2/x_tests.rs", "use crate::nevpt2::x;\n", &[]);
}
