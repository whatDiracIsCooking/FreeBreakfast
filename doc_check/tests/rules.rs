//! Every check the rules register names exists (`docs/rules.md`, "Reading
//! the register"). The register is the tables of `docs/rules.md` and of its
//! area files under `docs/rules/` (`docs/rules.md`, "The areas") whose
//! header is `| Rule | Stated | Checked by |`; each row's last cell is a
//! list joined by `;` of: ``lint `name` ``, configured in
//! `[workspace.lints]` of `Cargo.toml` or in `clippy.toml`;
//! ``type `krate::path::Name` ``, a type its path names: a workspace
//! member's crate, then modules (private ones too) to one that defines it or
//! re-exports it, as [`items::resolves`] walks them, and defined in that
//! crate's sources, so a same-named type elsewhere does not satisfy it; a
//! path in backticks, a file in the workspace
//! or else the repository root, with `::name` for a test or function the
//! file must define; or `**unenforced**`, alone. An item may end in a
//! parenthesised note. The `Stated` cell must cite a document beside the
//! register's index (or a file of the register itself), a link resolved
//! against the citing file's directory, which `section_citations.rs` then
//! checks heading by heading, and every document beside it must be cited by
//! some row. Each document split by area, the register and
//! `docs/crates.md`, links every file of its directory from its index.
//!
//! It checks that a named check exists, not that it checks its rule. Tier 3:
//! it reads files and nothing else.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fb_doc_check::items::{self, Crates};
use fb_doc_check::{files_under, is_ident, split_doc, workspace_root};

/// The register's index, relative to the workspace root.
const REGISTER: &str = "docs/rules.md";
/// The documents split by area, by [`split_doc`]'s name.
const SPLIT: [&str; 2] = ["rules", "crates"];
/// The header of a register table, cells trimmed.
const HEADER: [&str; 3] = ["Rule", "Stated", "Checked by"];
/// The one item that stands for no check.
const UNENFORCED: &str = "**unenforced**";

/// One parsed item of a `Checked by` cell.
#[derive(Debug, PartialEq, Eq)]
enum Check {
    Lint(String),
    Type(String),
    File { path: String, item: Option<String> },
    Unenforced,
}

/// What the register's checks are looked up in.
struct Tree<'a> {
    /// The lints `Cargo.toml` and `clippy.toml` configure, as lint names.
    lints: BTreeSet<String>,
    /// Whether a struct, enum, trait or type alias is defined at this path,
    /// its segments split at `::`.
    has_type: &'a dyn Fn(&[&str]) -> bool,
    /// A file's text, by its path as written in the register.
    read: &'a dyn Fn(&str) -> Option<String>,
    /// The documents beside the register's index, by file name.
    docs: BTreeSet<String>,
}

/// How many rows named each kind of check, so a parser that stopped
/// matching fails rather than passes.
#[derive(Default, Debug)]
struct Counts {
    rows: usize,
    lint: usize,
    ty: usize,
    file: usize,
    unenforced: usize,
}

/// The rows of every register table in `text`: (line number, cells).
fn rows(text: &str) -> Vec<(usize, Vec<String>)> {
    let mut out = Vec::new();
    let mut fenced = false;
    let mut in_register = false;
    for (i, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if fenced || !t.starts_with('|') {
            in_register = false;
            continue;
        }
        let cells: Vec<String> = t
            .trim_matches('|')
            .split('|')
            .map(|c| c.trim().to_owned())
            .collect();
        if cells.iter().map(String::as_str).eq(HEADER) {
            in_register = true;
        } else if in_register && !cells.iter().all(|c| c.chars().all(|ch| ch == '-')) {
            out.push((i + 1, cells));
        }
    }
    out
}

/// `s` split at each `;` outside parentheses.
fn items(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, 0);
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ';' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(s[start..].trim());
    out
}

/// One item, its trailing note dropped.
fn parse(item: &str) -> Result<Check, String> {
    let head = match item.find(" (") {
        Some(i) if item.ends_with(')') => item[..i].trim(),
        _ => item,
    };
    let quoted = |s: &str| {
        s.strip_prefix('`')
            .and_then(|s| s.strip_suffix('`'))
            .filter(|s| !s.is_empty() && !s.contains('`'))
            .map(str::to_owned)
    };
    if head == UNENFORCED {
        return Ok(Check::Unenforced);
    }
    if let Some(name) = head.strip_prefix("lint ").and_then(quoted) {
        return Ok(Check::Lint(name));
    }
    if let Some(path) = head.strip_prefix("type ").and_then(quoted) {
        let segs: Vec<&str> = path.split("::").collect();
        if segs.len() > 1
            && segs
                .iter()
                .all(|s| !s.is_empty() && s.bytes().all(is_ident))
        {
            return Ok(Check::Type(path));
        }
        return Err(format!(
            "\"{item}\" names no crate: a type is written `krate::path::Name`"
        ));
    }
    if let Some(p) = quoted(head) {
        let (path, item) = match p.split_once("::") {
            Some((path, item)) => (path.to_owned(), Some(item.to_owned())),
            None => (p, None),
        };
        if path.contains('.') {
            return Ok(Check::File { path, item });
        }
    }
    Err(format!(
        "\"{item}\" is not lint `x`, type `X`, a `path` or {UNENFORCED}"
    ))
}

/// Whether `text` defines a function, Rust's or Python's, named `name`.
fn defines_fn(text: &str, name: &str) -> bool {
    ["fn ", "def "].iter().any(|kw| {
        let pat = format!("{kw}{name}");
        text.match_indices(&pat).any(|(i, _)| {
            let before = text.as_bytes()[..i].last();
            let after = text[i + pat.len()..].chars().next();
            !before.is_some_and(|&c| is_ident(c)) && matches!(after, Some('(' | '<'))
        })
    })
}

/// A link `target` of the file `from` (both from the root, `from` under
/// `docs/`) as a path from `docs/`: `../x.md` from `docs/rules/a.md` is
/// `x.md`, and `b.md` from it `rules/b.md`.
fn from_docs(from: &str, target: &str) -> String {
    let mut dir: Vec<&str> = from.split('/').skip(1).collect();
    dir.pop();
    for seg in target.split('/') {
        match seg {
            ".." => {
                dir.pop();
            }
            "." => {}
            s => dir.push(s),
        }
    }
    dir.join("/")
}

/// The failures of the register's `files` (each its path from the root and
/// its text) against `tree`, and the counts.
fn check(files: &[(String, String)], tree: &Tree<'_>) -> (Vec<String>, Counts) {
    let mut failures = Vec::new();
    let mut counts = Counts::default();
    let mut cited = BTreeSet::new();
    // The register's own files, from `docs/`: a row may cite them.
    let register: BTreeSet<String> = files
        .iter()
        .map(|(p, _)| p.strip_prefix("docs/").unwrap_or(p).to_owned())
        .collect();
    for (file, text) in files {
        for (line, cells) in rows(text) {
            let mut fail = |why: String| failures.push(format!("{file}:{line}: {why}"));
            let [rule, stated, checked] = cells.as_slice() else {
                fail(format!("{} cells, not 3", cells.len()));
                continue;
            };
            counts.rows += 1;
            if rule.is_empty() {
                fail("no rule".to_owned());
            }
            let docs: Vec<String> = stated
                .match_indices("](")
                .filter_map(|(i, _)| {
                    let rest = &stated[i + 2..];
                    Some(&rest[..rest.find(')')?]).filter(|t| t.ends_with(".md"))
                })
                .map(|t| from_docs(file, t))
                .collect();
            if docs.is_empty() || !stated.contains('"') {
                fail(format!(
                    "Stated \"{stated}\" cites no [`x.md`](x.md), \"Section\""
                ));
            }
            for d in docs {
                if tree.docs.contains(&d) {
                    cited.insert(d);
                } else if !register.contains(&d) {
                    fail(format!("Stated cites {d}, which is not beside {REGISTER}"));
                }
            }
            let parsed: Vec<Result<Check, String>> =
                items(checked).into_iter().map(parse).collect();
            if parsed.len() > 1 && parsed.iter().any(|p| p == &Ok(Check::Unenforced)) {
                fail(format!("{UNENFORCED} beside a check: \"{checked}\""));
            }
            for p in parsed {
                match p {
                    Err(why) => fail(why),
                    Ok(Check::Unenforced) => counts.unenforced += 1,
                    Ok(Check::Lint(name)) => {
                        counts.lint += 1;
                        if !tree.lints.contains(&name) {
                            fail(format!(
                                "lint `{name}` is configured in neither Cargo.toml's [workspace.lints] nor clippy.toml"
                            ));
                        }
                    }
                    Ok(Check::Type(path)) => {
                        counts.ty += 1;
                        if !(tree.has_type)(&path.split("::").collect::<Vec<_>>()) {
                            fail(format!("type `{path}` is defined at no such path"));
                        }
                    }
                    Ok(Check::File { path, item }) => {
                        counts.file += 1;
                        match ((tree.read)(&path), item) {
                            (None, _) => fail(format!("`{path}`: no such file")),
                            (Some(text), Some(item)) if !defines_fn(&text, &item) => {
                                fail(format!("`{path}` defines no `{item}`"));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    for d in tree.docs.difference(&cited) {
        failures.push(format!("{REGISTER}: no row cites {d}"));
    }
    (failures, counts)
}

/// The lint names configured: every key of a `[workspace.lints.*]` table in
/// `manifest`, and every key of `clippy_toml`, with `-` read as `_`.
fn configured_lints(manifest: &str, clippy_toml: &str) -> BTreeSet<String> {
    let key = |line: &str| {
        let t = line.trim();
        (!t.starts_with('#') && !t.starts_with('[') && t.contains('='))
            .then(|| t.split('=').next().unwrap().trim().replace('-', "_"))
            .filter(|k| !k.is_empty() && k.bytes().all(|c| is_ident(c) || c == b':'))
    };
    let mut lints = BTreeSet::new();
    let mut in_lints = false;
    for line in manifest.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            in_lints = t.starts_with("[workspace.lints");
        } else if in_lints {
            lints.extend(key(t));
        }
    }
    lints.extend(clippy_toml.lines().filter_map(key));
    lints
}

/// Whether some line of `text` defines a struct, enum, trait or type alias
/// named `name`.
fn defines_type(text: &str, name: &str) -> bool {
    text.lines().any(|line| {
        let mut t = line.trim_start();
        for prefix in ["pub(crate) ", "pub(super) ", "pub ", "unsafe "] {
            t = t.strip_prefix(prefix).unwrap_or(t);
        }
        ["struct ", "enum ", "trait ", "type "].iter().any(|kw| {
            t.strip_prefix(kw)
                .and_then(|rest| rest.strip_prefix(name))
                .is_some_and(|rest| !rest.bytes().next().is_some_and(is_ident))
        })
    })
}

/// Whether `path` (a crate of `crates`, then modules, then a name) names a
/// struct, enum, trait or type alias: [`items::resolves`] finds it, and a
/// source of that crate, beside its root or below, defines a type by that
/// name.
fn defines_type_at(path: &[&str], crates: &Crates) -> bool {
    let (Some(krate), Some(name)) = (path.first(), path.last()) else {
        return false;
    };
    let Some(dir) = crates.get(*krate).and_then(|root| root.parent()) else {
        return false;
    };
    let mut files = BTreeSet::new();
    files_under(dir, &["rs"], &mut files);
    items::resolves(path, crates)
        && files
            .iter()
            .any(|f| defines_type(&std::fs::read_to_string(f).unwrap(), name))
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn every_check_the_register_names_exists() {
    let root = workspace_root();
    let register = split_doc("rules");
    assert!(register.len() > 1, "no area file under docs/rules/");
    let read_root = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_default();
    let crates = items::crates();
    let docs = std::fs::read_dir(root.join("docs"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".md") && format!("docs/{n}") != REGISTER)
        .collect();
    let tree = Tree {
        lints: configured_lints(&read_root("Cargo.toml"), &read_root("clippy.toml")),
        has_type: &|path| defines_type_at(path, &crates),
        read: &|p| std::fs::read_to_string(root.join(p)).ok(),
        docs,
    };
    let (failures, counts) = check(&register, &tree);
    assert!(
        failures.is_empty(),
        "{} broken register row(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        counts.rows > 0
            && counts.lint > 0
            && counts.ty > 0
            && counts.file > 0
            && counts.unenforced > 0,
        "a kind of check matched no row: the parser has stopped matching ({counts:?})"
    );
}

/// A tree of in-memory files: lints `disallowed_methods`, type `fake::Block`,
/// files `t/a.rs` (defining `fn real`) and `t/b.py` (`def real`), and the
/// documents `a.md` and `b.md`.
fn check_fake(rows: &str) -> Vec<String> {
    let files = [
        ("t/a.rs", "#[test]\nfn real() {}\n"),
        ("t/b.py", "def real() -> None:\n    pass\n"),
    ];
    let tree = Tree {
        lints: configured_lints(
            "[workspace.lints.clippy]\ndisallowed_methods = \"deny\"\n[profile.dev]\nopt-level = 3\n",
            "disallowed-methods = []\n",
        ),
        has_type: &|path| {
            path == ["fake", "Block"] && defines_type("pub struct Block<K: Kind> {", "Block")
        },
        read: &|p| {
            files
                .iter()
                .find(|(f, _)| *f == p)
                .map(|(_, t)| (*t).to_owned())
        },
        docs: ["a.md", "b.md"].map(str::to_owned).into(),
    };
    let text = format!(
        "| Rule | Stated | Checked by |\n|---|---|---|\n\
         | Cover b | [`b.md`](b.md), \"B\" | **unenforced** |\n{rows}"
    );
    check(&[(REGISTER.to_owned(), text)], &tree).0
}

fn row(checked: &str) -> String {
    format!("| A rule | [`a.md`](a.md), \"A\" | {checked} |\n")
}

#[test]
fn every_form_of_check_resolves() {
    let f = check_fake(&row(
        "lint `disallowed_methods`; type `fake::Block`; `t/a.rs`; `t/a.rs::real` (a note; with a semicolon); `t/b.py::real`",
    ));
    assert!(f.is_empty(), "{f:?}");
}

#[test]
fn a_missing_file_or_test_is_reported() {
    let f = check_fake(&row("`t/gone.rs`; `t/a.rs::gone`; `t/a.rs::rea`"));
    assert_eq!(
        f,
        [
            "docs/rules.md:4: `t/gone.rs`: no such file",
            "docs/rules.md:4: `t/a.rs` defines no `gone`",
            "docs/rules.md:4: `t/a.rs` defines no `rea`",
        ]
    );
}

#[test]
fn an_unconfigured_lint_or_unknown_type_is_reported() {
    let f = check_fake(&row(
        "lint `undocumented_unsafe_blocks`; lint `opt_level`; type `fake::Blo`",
    ));
    assert_eq!(f.len(), 3, "{f:?}");
    assert!(f[0].contains("lint `undocumented_unsafe_blocks` is configured in neither"));
    assert!(
        f[1].contains("lint `opt_level`"),
        "a [profile] key is no lint"
    );
    assert!(f[2].contains("type `fake::Blo` is defined at no such path"));
}

#[test]
fn a_cell_in_no_form_is_reported() {
    for bad in [
        "",
        "unenforced",
        "a test somewhere",
        "`nodot`",
        "lint disallowed_methods",
        "type `Block`",
        "type `fake::`",
    ] {
        let f = check_fake(&row(bad));
        assert_eq!(f.len(), 1, "{bad:?}: {f:?}");
        assert!(
            f[0].contains("is not lint") || f[0].contains("names no crate"),
            "{bad:?}: {f:?}"
        );
    }
    let f = check_fake(&row("**unenforced**; `t/a.rs`"));
    assert_eq!(f.len(), 1, "{f:?}");
    assert!(f[0].contains("beside a check"), "{f:?}");
}

#[test]
fn a_row_must_cite_a_document_beside_the_register() {
    let f = check_fake(
        "| R | nowhere | **unenforced** |\n| R | [`c.md`](c.md), \"C\" | **unenforced** |\n| R | [`a.md`](a.md), \"A\" | **unenforced** | extra |\n",
    );
    assert_eq!(f.len(), 4, "{f:?}");
    assert!(f[0].contains("cites no"), "{f:?}");
    assert!(f[1].contains("cites c.md, which is not beside"), "{f:?}");
    assert!(f[2].contains("4 cells, not 3"), "{f:?}");
    assert!(f[3].contains("no row cites a.md"), "{f:?}");
}

#[test]
fn only_register_tables_are_read() {
    let f = check_fake(&format!(
        "{}\n| Other | table |\n|---|---|\n| `t/gone.rs` | x |\n\n```\n{}```\n",
        row("**unenforced**"),
        row("`t/gone.rs`")
    ));
    assert!(f.is_empty(), "{f:?}");
}

/// An area file's links resolve from its own directory: `../a.md` is the
/// document beside the index, and a sibling area file or the index is the
/// register's own, citable but owed no row.
#[test]
fn an_area_files_links_resolve_from_its_directory() {
    assert_eq!(from_docs("docs/rules/core.md", "../a.md"), "a.md");
    assert_eq!(
        from_docs("docs/rules/core.md", "steps.md"),
        "rules/steps.md"
    );
    assert_eq!(from_docs("docs/rules.md", "a.md"), "a.md");
    let tree_rows = |area: &str| {
        let files = [
            (
                REGISTER.to_owned(),
                "| Rule | Stated | Checked by |\n|---|---|---|\n\
                 | Cover b | [`b.md`](b.md), \"B\" | **unenforced** |\n"
                    .to_owned(),
            ),
            (
                "docs/rules/x.md".to_owned(),
                format!("| Rule | Stated | Checked by |\n|---|---|---|\n{area}"),
            ),
        ];
        let tree = Tree {
            lints: BTreeSet::new(),
            has_type: &|_| false,
            read: &|_| None,
            docs: ["a.md", "b.md"].map(str::to_owned).into(),
        };
        check(&files, &tree).0
    };
    let ok = tree_rows(
        "| R | [`a.md`](../a.md), \"A\", [`rules.md`](../rules.md), \"R\", [`x.md`](x.md), \"X\" | **unenforced** |\n",
    );
    assert!(ok.is_empty(), "{ok:?}");
    let f = tree_rows("| R | [`a.md`](a.md), \"A\" | **unenforced** |\n");
    assert_eq!(f.len(), 2, "{f:?}");
    assert!(
        f[0].starts_with("docs/rules/x.md:3: Stated cites rules/a.md"),
        "{f:?}"
    );
    assert!(f[1].contains("no row cites a.md"), "{f:?}");
}

/// The area files of the document `name` (its [`split_doc`] files but the
/// index) that its index, `index`, does not link as `name/<file>`.
fn unlisted(name: &str, index: &str, files: &[(String, String)]) -> Vec<String> {
    files
        .iter()
        .skip(1)
        .filter_map(|(path, _)| {
            let file = path.rsplit('/').next().unwrap_or(path);
            (!index.contains(&format!("]({name}/{file})"))).then(|| path.clone())
        })
        .collect()
}

#[test]
fn each_split_documents_index_links_its_every_area_file() {
    for name in SPLIT {
        let files = split_doc(name);
        assert!(files.len() > 1, "docs/{name}/ holds no area file");
        let missing = unlisted(name, &files[0].1, &files);
        assert!(
            missing.is_empty(),
            "docs/{name}.md links no area file {missing:?}"
        );
    }
    let files = [
        ("docs/r.md".to_owned(), String::new()),
        ("docs/r/a.md".to_owned(), String::new()),
        ("docs/r/b.md".to_owned(), String::new()),
    ];
    let index = "| [`r/a.md`](r/a.md) | A |\n| `r/b.md` |\n";
    assert_eq!(unlisted("r", index, &files), ["docs/r/b.md"]);
}

/// A type's row is satisfied at its own path alone: the two crates whose
/// sealed modules each define a `Launch` (a row once passed on a
/// same-named type of another crate), read from the tree.
#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn a_same_named_type_elsewhere_does_not_satisfy_a_row() {
    let crates = items::crates();
    let at = |p: &str| defines_type_at(&p.split("::").collect::<Vec<_>>(), &crates);
    for here in [
        "fb_recipes::launch::sealed::Launch",
        "fb_integrals_sys::packed_gather::sealed::Launch",
        "fb_core_gpu::device::Stream",
        "fb_core_gpu::device::stream::Stream",
    ] {
        assert!(at(here), "{here} is defined there");
    }
    for elsewhere in [
        "fb_steps::Launch",
        "fb_recipes::Launch",
        "fb_scf::Stream",
        "fb_core_gpu::Stream",
        "fb_core_gpu::budget::Stream",
        "fb_core_gpu::flow::fan_out",
        "fb_nowhere::Stream",
    ] {
        assert!(!at(elsewhere), "{elsewhere} is not defined there");
    }
}
