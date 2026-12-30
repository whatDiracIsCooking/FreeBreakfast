//! `unsafe` is where `docs/programming_model.md` says it is
//! (`docs/programming_model.md`, "Capabilities are enforced by lints"). That
//! section lists what is allowed `unsafe` as a bulleted list after its
//! `**`unsafe`.**` paragraph, every entry in backticks: a crate by its
//! package name, or a top-level module of one as `package::module`. This
//! test reads that list, so the document and the enforcement are one list.
//!
//! Every workspace member (the `members` of `Cargo.toml`) is checked.
//! A member listed whole may hold `unsafe` anywhere, and must still hold it
//! somewhere under `src/`, outside comments and string literals, so the
//! list only shrinks. A member with a listed module may hold it only in the
//! listed modules' files, each of which must still hold it; every other
//! top-level module file (`src/<m>.rs`, `src/<m>/mod.rs`) carries
//! `#![forbid(unsafe_code)]`, and so does every crate root but `src/lib.rs`.
//! A module declared inline in the root is not seen as a module, but
//! `unsafe` in it is `unsafe` in the root. Every other member's crate roots
//! (`src/lib.rs`, `src/main.rs`, `src/bin/*.rs` and every `[[bin]]` path)
//! carry the forbid. Every listed crate must be a member's package name and
//! every listed module a top-level module of it, and no crate is listed
//! both whole and by module.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use fb_doc_check::{
    UNSAFE_ANCHOR, files_under, holds_unsafe, unsafe_list, workspace_members, workspace_root,
};

/// The document holding the list, relative to the workspace root.
const DOC: &str = "docs/programming_model.md";
/// The attribute every other crate root carries, on a line of its own.
const FORBID: &str = "#![forbid(unsafe_code)]";

/// One member, as the check sees it.
struct Crate {
    name: String,
    /// Each crate root, with whether it forbids `unsafe_code`.
    roots: Vec<(PathBuf, bool)>,
    /// Each source under `src/`, relative to it.
    files: Vec<Source>,
}

/// One source file of a member.
struct Source {
    /// The path under `src/`.
    path: PathBuf,
    /// Whether it carries the forbid.
    forbids: bool,
    /// Whether it holds `unsafe` in code.
    has_unsafe: bool,
}

/// The top-level module `path` (under `src/`) belongs to, and whether it is
/// that module's own file; `None` for a crate root or a binary's source.
fn top_module(path: &Path) -> Option<(String, bool)> {
    let mut parts = path.iter().map(|p| p.to_string_lossy());
    let first = parts.next()?;
    let rest: Vec<_> = parts.collect();
    if rest.is_empty() {
        let module = first.strip_suffix(".rs")?;
        (!matches!(module, "lib" | "main")).then(|| (module.to_owned(), true))
    } else if first == "bin" {
        None
    } else {
        Some((first.into_owned(), rest == ["mod.rs"]))
    }
}

/// The failures: an unlisted crate with a root that does not forbid
/// `unsafe_code`, a listed crate or module with no `unsafe`, a listed name
/// that is no member or no module of one, and in a crate with a listed
/// module, a sibling module without the forbid or `unsafe` outside the
/// listed modules.
#[expect(
    clippy::too_many_lines,
    reason = "one list of failures, each rule a loop over the same crates and allowed names"
)]
fn check(crates: &[Crate], allowed: &[String]) -> Vec<String> {
    let mut failures = Vec::new();
    if allowed.is_empty() {
        failures.push(format!("{DOC}: no list of crates after {UNSAFE_ANCHOR}"));
    }
    for entry in allowed {
        let (name, module) = match entry.split_once("::") {
            Some((n, m)) => (n, Some(m)),
            None => (entry.as_str(), None),
        };
        let Some(c) = crates.iter().find(|c| c.name == name) else {
            failures.push(format!(
                "{entry}: listed in {DOC}, but no member is named {name}"
            ));
            continue;
        };
        if let Some(m) = module {
            if allowed.iter().any(|a| a == name) {
                failures.push(format!(
                    "{entry}: listed in {DOC}, but {name} is listed whole as well"
                ));
            }
            let files: Vec<&Source> = c
                .files
                .iter()
                .filter(|f| top_module(&f.path).is_some_and(|(t, _)| t == m))
                .collect();
            if files.is_empty() {
                failures.push(format!(
                    "{entry}: listed in {DOC}, but {name} has no top-level module {m}"
                ));
            } else if !files.iter().any(|f| f.has_unsafe) {
                failures.push(format!(
                    "{entry}: listed in {DOC} but holds no unsafe; take it off the list and add {FORBID} to it"
                ));
            }
        }
    }
    for c in crates {
        let prefix = format!("{}::", c.name);
        let modules: Vec<&str> = allowed
            .iter()
            .filter_map(|a| a.strip_prefix(&prefix))
            .collect();
        if allowed.contains(&c.name) {
            if !c.files.iter().any(|f| f.has_unsafe) {
                failures.push(format!(
                    "{}: listed in {DOC} but holds no unsafe; take it off the list and add {FORBID} to its root",
                    c.name
                ));
            }
        } else if modules.is_empty() {
            for (root, forbids) in &c.roots {
                if !forbids {
                    failures.push(format!(
                        "{}: {} lacks {FORBID}, and the crate is not listed in {DOC}",
                        c.name,
                        root.display()
                    ));
                }
            }
            if c.roots.is_empty() {
                failures.push(format!("{}: no crate root found", c.name));
            }
        } else {
            for (root, forbids) in &c.roots {
                if !forbids && !root.ends_with("src/lib.rs") {
                    failures.push(format!(
                        "{}: {} lacks {FORBID}; only the library of a crate with a listed module may",
                        c.name,
                        root.display()
                    ));
                }
            }
            for f in &c.files {
                let top = top_module(&f.path);
                if top
                    .as_ref()
                    .is_some_and(|(t, _)| modules.contains(&t.as_str()))
                {
                    continue;
                }
                if f.has_unsafe {
                    failures.push(format!(
                        "{}: src/{} holds unsafe outside the modules {DOC} lists for it",
                        c.name,
                        f.path.display()
                    ));
                }
                if let Some((t, true)) = top
                    && !f.forbids
                {
                    failures.push(format!(
                        "{}: src/{} lacks {FORBID}, and {}::{t} is not listed in {DOC}",
                        c.name,
                        f.path.display(),
                        c.name
                    ));
                }
            }
        }
    }
    failures
}

/// Whether a root carries the attribute on a line of its own.
fn forbids(source: &str) -> bool {
    source.lines().any(|l| l.trim() == FORBID)
}

/// A member's package name and its crate roots, read from its manifest:
/// `src/lib.rs`, `src/main.rs`, each `.rs` of `src/bin/` and each
/// `src/bin/*/main.rs` that exists, and the `path` of its `[lib]` and of
/// each `[[bin]]`.
fn manifest(member: &Path) -> (String, Vec<PathBuf>) {
    let text = std::fs::read_to_string(member.join("Cargo.toml")).unwrap();
    let manifest: toml::Table = text
        .parse()
        .unwrap_or_else(|e| panic!("{}: {e}", member.display()));
    let mut roots: Vec<PathBuf> = ["src/lib.rs", "src/main.rs"]
        .iter()
        .map(|r| member.join(r))
        .filter(|r| r.is_file())
        .collect();
    let bin = member.join("src/bin");
    let mut bins = BTreeSet::new();
    files_under(&bin, &["rs"], &mut bins);
    roots.extend(
        bins.into_iter()
            .filter(|p| p.parent() == Some(&bin) || p.ends_with("main.rs")),
    );
    let path = |t: &toml::Value| {
        t.get("path")
            .and_then(toml::Value::as_str)
            .map(str::to_owned)
    };
    roots.extend(manifest.get("lib").and_then(path).map(|p| member.join(p)));
    let bin_tables = manifest.get("bin").and_then(toml::Value::as_array);
    roots.extend(
        bin_tables
            .into_iter()
            .flatten()
            .filter_map(path)
            .map(|p| member.join(p)),
    );
    roots.sort();
    roots.dedup();
    let name = manifest
        .get("package")
        .and_then(|p| p.get("name"))
        .and_then(toml::Value::as_str)
        .unwrap_or_else(|| panic!("{}: no package name", member.display()))
        .to_owned();
    (name, roots)
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn unsafe_is_only_in_the_crates_the_doc_lists() {
    let root = workspace_root();
    let crates: Vec<Crate> = workspace_members()
        .iter()
        .map(|m| {
            let (name, roots) = manifest(m);
            let roots = roots
                .into_iter()
                .map(|r| {
                    let text = std::fs::read_to_string(&r)
                        .unwrap_or_else(|e| panic!("{}: {e}", r.display()));
                    (
                        r.strip_prefix(&root).unwrap_or(&r).to_owned(),
                        forbids(&text),
                    )
                })
                .collect();
            let src = m.join("src");
            let mut paths = BTreeSet::new();
            files_under(&src, &["rs"], &mut paths);
            let files = paths
                .into_iter()
                .map(|f| {
                    let text = std::fs::read_to_string(&f).unwrap();
                    Source {
                        path: f.strip_prefix(&src).unwrap().to_owned(),
                        forbids: forbids(&text),
                        has_unsafe: holds_unsafe(&text),
                    }
                })
                .collect();
            Crate { name, roots, files }
        })
        .collect();
    assert!(crates.len() > 1, "no members found");
    let allowed = unsafe_list(&std::fs::read_to_string(root.join(DOC)).unwrap());
    let failures = check(&crates, &allowed);
    assert!(
        failures.is_empty(),
        "{} unsafe_code failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn fake(name: &str, forbids: bool, has_unsafe: bool) -> Crate {
    fake_files(name, &[("lib.rs", forbids, has_unsafe)])
}

/// A fake member whose `files` are `(path under src/, forbids,
/// has_unsafe)`, its root `lib.rs`'s entry among them.
fn fake_files(name: &str, files: &[(&str, bool, bool)]) -> Crate {
    let files: Vec<Source> = files
        .iter()
        .map(|&(path, forbids, has_unsafe)| Source {
            path: PathBuf::from(path),
            forbids,
            has_unsafe,
        })
        .collect();
    let roots = files
        .iter()
        .filter(|f| top_module(&f.path).is_none())
        .map(|f| (Path::new(name).join("src").join(&f.path), f.forbids))
        .collect();
    Crate {
        name: name.to_owned(),
        roots,
        files,
    }
}

#[test]
fn the_list_is_read_from_the_bullets_after_the_anchor() {
    let doc = "# T\n\nSee `x`.\n\n**`unsafe`.** Prose with `y`.\n\n\
               - **Core:** `a`, `b`,\n  `c`.\n- **More:** `d`.\n\nAfter `e`.\n";
    assert_eq!(unsafe_list(doc), ["a", "b", "c", "d"]);
}

#[test]
fn each_drift_is_reported() {
    let crates = [
        fake("ok-forbids", true, false),
        fake("ok-listed", false, true),
        fake("unlisted", false, false),
        fake("listed-clean", false, false),
    ];
    let allowed = ["ok-listed", "listed-clean", "gone"].map(String::from);
    let f = check(&crates, &allowed);
    assert_eq!(f.len(), 3, "{f:#?}");
    assert!(f[0].starts_with("gone: listed"));
    assert!(f[1].starts_with("unlisted: unlisted/src/lib.rs lacks"));
    assert!(f[2].starts_with("listed-clean: listed"));
}

#[test]
fn the_list_reads_a_module_entry() {
    let doc = "**`unsafe`.** Prose.\n\n- **Core:** `a`, `b::log`.\n";
    assert_eq!(unsafe_list(doc), ["a", "b::log"]);
}

#[test]
fn a_file_belongs_to_its_top_level_module() {
    let top = |p: &str| top_module(Path::new(p));
    assert_eq!(top("lib.rs"), None);
    assert_eq!(top("main.rs"), None);
    assert_eq!(top("bin/tool.rs"), None);
    assert_eq!(top("log.rs"), Some(("log".to_owned(), true)));
    assert_eq!(top("log/mod.rs"), Some(("log".to_owned(), true)));
    assert_eq!(top("log/sink.rs"), Some(("log".to_owned(), false)));
}

/// A crate with a listed module passes when its siblings forbid and only
/// the listed module holds `unsafe`, a submodule of it included.
#[test]
fn a_listed_module_passes_when_its_siblings_forbid() {
    let crates = [fake_files(
        "core",
        &[
            ("lib.rs", false, false),
            ("log.rs", false, false),
            ("log/sys.rs", false, true),
            ("units.rs", true, false),
            ("ids/mod.rs", true, false),
            ("ids/raw.rs", false, false),
        ],
    )];
    let f = check(&crates, &["core::log".to_owned()]);
    assert!(f.is_empty(), "{f:#?}");
}

#[test]
fn a_sibling_of_a_listed_module_without_the_forbid_fails() {
    let crates = [fake_files(
        "core",
        &[
            ("lib.rs", false, false),
            ("log.rs", false, true),
            ("units.rs", false, false),
        ],
    )];
    let f = check(&crates, &["core::log".to_owned()]);
    assert_eq!(f.len(), 1, "{f:#?}");
    assert!(f[0].starts_with("core: src/units.rs lacks"), "{f:#?}");
}

#[test]
fn a_listed_module_with_no_unsafe_left_fails() {
    let crates = [fake_files(
        "core",
        &[("lib.rs", false, false), ("log/mod.rs", false, false)],
    )];
    let f = check(&crates, &["core::log".to_owned()]);
    assert_eq!(f.len(), 1, "{f:#?}");
    assert!(f[0].starts_with("core::log: listed in"), "{f:#?}");
    assert!(f[0].contains("holds no unsafe"), "{f:#?}");
}

#[test]
fn unsafe_outside_the_listed_module_fails() {
    let crates = [fake_files(
        "core",
        &[
            ("lib.rs", false, true),
            ("log.rs", false, true),
            ("units.rs", true, false),
            ("units/raw.rs", false, true),
        ],
    )];
    let f = check(&crates, &["core::log".to_owned()]);
    assert_eq!(f.len(), 2, "{f:#?}");
    assert!(f[0].starts_with("core: src/lib.rs holds unsafe"), "{f:#?}");
    assert!(
        f[1].starts_with("core: src/units/raw.rs holds unsafe"),
        "{f:#?}"
    );
}

#[test]
fn a_module_entry_that_names_nothing_fails() {
    let crates = [
        fake_files("core", &[("lib.rs", false, false), ("log.rs", false, true)]),
        fake_files("both", &[("lib.rs", false, false), ("log.rs", false, true)]),
    ];
    let allowed = [
        "core::log",
        "core::gone",
        "nobody::log",
        "both",
        "both::log",
    ]
    .map(String::from);
    let f = check(&crates, &allowed);
    assert_eq!(f.len(), 3, "{f:#?}");
    assert!(f[0].starts_with("core::gone: listed in"), "{f:#?}");
    assert!(f[0].contains("no top-level module gone"), "{f:#?}");
    assert!(f[1].starts_with("nobody::log: listed in"), "{f:#?}");
    assert!(f[2].starts_with("both::log: listed in"), "{f:#?}");
    assert!(f[2].contains("listed whole as well"), "{f:#?}");
}

#[test]
fn unsafe_in_comments_and_strings_does_not_count() {
    assert!(!holds_unsafe(
        "// unsafe\n/* unsafe */ let s = \"unsafe\"; let r = r#\"unsafe\"#;\n\
         let c = '\"'; fn f<'a>(x: &'a u8) {} #![forbid(unsafe_code)]\n"
    ));
    assert!(holds_unsafe("let c = '\"'; let x = unsafe { f() };"));
    assert!(holds_unsafe("unsafe impl Sync for D {}"));
}
