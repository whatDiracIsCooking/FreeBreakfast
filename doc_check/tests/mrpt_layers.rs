//! The layers of `fb-mrpt` (`docs/crates/mrpt.md`, "What the two theories
//! share"): a file under `caspt2/` names nothing of `nevpt2`, one under
//! `nevpt2/` nothing of `caspt2`, and every other file of the crate, the
//! shared modules at its top, names neither.
//!
//! A site is the module's name as a whole identifier of a file's code:
//! comments and strings are blanked, so a page may compare the theories,
//! and test modules and test files are left out. `lib.rs`'s `mod` lines
//! are no site. Today's sites are in [`SITES`], exact both ways: a file
//! over its count fails, and so does one under it until its entry is
//! lowered or removed. The failure's `now:` is the entry to paste. Tier 3:
//! it reads files and nothing else.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use fb_doc_check::{code_only, is_test_path, line_of, test_modules, words, workspace_sources};

/// The crate's sources, from the repository root.
const SRC: &str = "mrpt/gpu/src/";

/// The modules of the two theories.
const THEORIES: [&str; 2] = ["caspt2", "nevpt2"];

/// Today's sites, one entry a line in path order: the file from [`SRC`]
/// and its count. It may only shrink.
const SITES: &str = "\
caspt2/adjoint/reverse.rs 3
caspt2/classes/block.rs 2
caspt2/classes/energy.rs 2
caspt2/classes/layout.rs 1
caspt2/classes/metric.rs 3
caspt2/classes/pairs.rs 2
caspt2/classes.rs 1
caspt2/classes_adjoint/dressing.rs 3
caspt2/classes_adjoint/pairs.rs 1
caspt2/classes_adjoint/transition.rs 1
caspt2/classes_adjoint/turn.rs 1
caspt2/classes_adjoint/walk.rs 2
caspt2/classes_adjoint.rs 2
caspt2/lagrangian/xdw.rs 3
caspt2/lagrangian/xms.rs 2
caspt2/lagrangian.rs 8
caspt2/nac/fold.rs 2
caspt2/nac/rotation.rs 2
caspt2/nac.rs 2
caspt2/sigma_ia_adjoint.rs 2
caspt2/sigma_it_adjoint.rs 2
caspt2/sigma_ta_adjoint.rs 2
caspt2/solve/walks.rs 2
caspt2/xms.rs 3
caspt2/xms_adjoint/couplings.rs 1
integrals/source.rs 1
intermediates/builds.rs 2
intermediates.rs 1
";

/// The lines of `text`, the file at `path` from [`SRC`], that name a theory
/// the file may not, one for each site.
fn sites(path: &str, text: &str) -> Vec<usize> {
    let code = code_only(text);
    let tests = test_modules(&code);
    let own = THEORIES.into_iter().find(|t| {
        path.strip_prefix(t)
            .is_some_and(|r| r.starts_with(['/', '.']))
    });
    let mut out = Vec::new();
    let mut before = "";
    for (at, word) in words(&code) {
        let declared = path == "lib.rs" && before == "mod";
        before = word;
        if THEORIES.contains(&word)
            && own != Some(word)
            && !declared
            && !tests.iter().any(|&(from, to)| (from..to).contains(&at))
        {
            out.push(line_of(&code, at));
        }
    }
    out
}

/// Each file of `files` (a path from [`SRC`] and its text) whose sites are
/// not `table`'s count, and each entry of `table` with no site left.
fn failures(files: &[(String, String)], table: &str) -> Vec<String> {
    let mut listed = BTreeMap::new();
    let mut out = Vec::new();
    for line in table.lines() {
        let entry = line.split_once(' ');
        let (path, count) = entry.unwrap_or_else(|| panic!("no entry: {line}"));
        let count: usize = count.parse().unwrap_or_else(|_| panic!("no count: {line}"));
        if listed.insert(path, count).is_some() {
            out.push(format!("{path}: listed twice"));
        }
    }
    for (path, text) in files {
        if is_test_path(path) {
            continue;
        }
        let lines = sites(path, text);
        let held = listed.remove(path.as_str()).unwrap_or(0);
        let now = lines.len();
        if now > held {
            out.push(format!(
                "{SRC}{path}: names a theory it may not at {now} site(s), over its {held}, \
                 at lines {lines:?}: what both use lives at the crate's top, which names neither \
                 (docs/crates/mrpt.md, \"What the two theories share\")"
            ));
        } else if now == 0 && held > 0 {
            out.push(format!("{SRC}{path}: no site is left, so remove its entry"));
        } else if now < held {
            out.push(format!("{SRC}{path}: under its {held}, now: {path} {now}"));
        }
    }
    for path in listed.keys() {
        out.push(format!(
            "{SRC}{path}: listed, and is no source of the crate"
        ));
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
    let failures = failures(&files, SITES);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The one failure of a planted file against `table`, or "" for none.
fn planted(path: &str, text: &str, table: &str) -> String {
    let mut got = failures(&[(path.to_owned(), text.to_owned())], table);
    assert!(got.len() < 2, "{got:?}");
    got.pop().unwrap_or_default()
}

#[test]
fn a_planted_caspt2_file_naming_nevpt2_fails() {
    let text = "use crate::caspt2::x;\nuse crate::nevpt2::pc::Walk;\n";
    let got = planted("caspt2/x.rs", text, "");
    assert!(
        got.contains("caspt2/x.rs: names a theory it may not at 1 site"),
        "{got}"
    );
    assert!(got.contains("[2]"), "{got}");
    let more = format!("{text}fn f() {{ crate::nevpt2::pc::g() }}\n");
    let got = planted("caspt2/x.rs", &more, "caspt2/x.rs 1\n");
    assert!(got.contains("at 2 site(s), over its 1"), "{got}");
    assert_eq!(planted("caspt2/x.rs", text, "caspt2/x.rs 1\n"), "");
}

#[test]
fn a_planted_nevpt2_file_naming_caspt2_fails() {
    for path in ["nevpt2/x.rs", "nevpt2.rs"] {
        let got = planted(path, "use crate::{caspt2::y, nevpt2::z};\n", "");
        assert!(got.contains(&format!("{path}: names a theory")), "{got}");
    }
}

#[test]
fn a_planted_shared_file_naming_either_fails() {
    for theory in THEORIES {
        let text = format!("pub mod {theory};\npub use crate::{theory}::x;\n");
        let got = planted("lib.rs", &text, "");
        assert!(
            got.contains("lib.rs: names a theory it may not at 1 site") && got.contains("[2]"),
            "{got}"
        );
        let got = planted("integrals/x.rs", &format!("use crate::{theory}::x;\n"), "");
        assert!(
            got.contains("integrals/x.rs: names a theory it may not at 1 site"),
            "{got}"
        );
    }
}

#[test]
fn a_planted_entry_with_no_site_left_fails() {
    let clean = "use crate::class::Class;\n";
    let got = planted("caspt2/x.rs", clean, "caspt2/x.rs 1\n");
    assert!(got.contains("caspt2/x.rs: no site is left"), "{got}");
    let one = "use crate::nevpt2::x;\n";
    let got = planted("caspt2/x.rs", one, "caspt2/x.rs 2\n");
    assert!(got.contains("now: caspt2/x.rs 1"), "{got}");
    let got = failures(&[], "caspt2/gone.rs 1\n");
    assert!(
        got.len() == 1 && got[0].contains("caspt2/gone.rs: listed"),
        "{got:?}"
    );
}

#[test]
fn a_mention_in_a_comment_a_string_or_a_test_passes() {
    let text = "//! Beside [`crate::nevpt2::pc`].\n/* nevpt2 */\nconst S: &str = \"nevpt2\";\n\
                #[cfg(test)]\nmod tests {\n    use crate::nevpt2::x;\n}\n";
    assert_eq!(planted("caspt2/x.rs", text, ""), "");
    assert_eq!(
        planted("caspt2/x_tests.rs", "use crate::nevpt2::x;\n", ""),
        ""
    );
}
