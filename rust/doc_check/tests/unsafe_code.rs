//! `unsafe` is where `docs/programming_model.md` says it is
//! (`docs/programming_model.md`, "Capabilities are enforced by lints"). That
//! section lists what is allowed `unsafe` as a bulleted list after its
//! `**`unsafe`.**` paragraph, every entry in backticks: a crate by its
//! package name, or a top-level module of one as `package::module`. This
//! test reads that list, so the document and the enforcement are one list.
//!
//! Every workspace member (the `members` of `rust/Cargo.toml`) is checked.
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

#![forbid(unsafe_code)]

use fb_doc_check::{code_only, is_ident, workspace_members};
use std::path::{Path, PathBuf};

/// The document holding the list, relative to the workspace root.
const DOC: &str = "docs/programming_model.md";
/// The line the list follows.
const ANCHOR: &str = "**`unsafe`.**";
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

/// The entries the list in `doc` names, in order.
fn allowlist(doc: &str) -> Vec<String> {
    let mut lines = doc.lines().skip_while(|l| !l.starts_with(ANCHOR));
    assert!(
        lines.next().is_some(),
        "{DOC} has no line starting {ANCHOR}"
    );
    let list: Vec<&str> = lines
        .skip_while(|l| !l.starts_with("- "))
        .take_while(|l| l.starts_with("- ") || l.starts_with("  "))
        .collect();
    let mut names = Vec::new();
    for line in list {
        let mut parts = line.split('`');
        parts.next();
        while let Some(name) = parts.next() {
            names.push(name.to_owned());
            parts.next();
        }
    }
    names
}

/// The failures: an unlisted crate with a root that does not forbid
/// `unsafe_code`, a listed crate or module with no `unsafe`, a listed name
/// that is no member or no module of one, and in a crate with a listed
/// module, a sibling module without the forbid or `unsafe` outside the
/// listed modules.
fn check(crates: &[Crate], allowed: &[String]) -> Vec<String> {
    let mut failures = Vec::new();
    if allowed.is_empty() {
        failures.push(format!("{DOC}: no list of crates after {ANCHOR}"));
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

/// Whether `source` holds the keyword `unsafe` in code: comments, string and
/// character literals are skipped ([`code_only`]).
fn holds_unsafe(source: &str) -> bool {
    code_only(source)
        .split(|c: char| !is_ident(c as u8) || !c.is_ascii())
        .any(|word| word == "unsafe")
}

/// Whether a root carries the attribute on a line of its own.
fn forbids(source: &str) -> bool {
    source.lines().any(|l| l.trim() == FORBID)
}

/// Every `.rs` under `dir`, sorted.
fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut entries: Vec<_> = entries.map(|e| e.unwrap().path()).collect();
        entries.sort();
        for e in entries {
            if e.is_dir() {
                out.extend(rust_files(&e));
            } else if e.extension().is_some_and(|x| x == "rs") {
                out.push(e);
            }
        }
    }
    out
}

/// A member's package name and its crate roots, read from its manifest.
fn manifest(member: &Path) -> (String, Vec<PathBuf>) {
    let text = std::fs::read_to_string(member.join("Cargo.toml")).unwrap();
    let mut section = "";
    let mut name = None;
    let mut roots: Vec<PathBuf> = ["src/lib.rs", "src/main.rs"]
        .iter()
        .map(|r| member.join(r))
        .filter(|r| r.is_file())
        .collect();
    roots.extend(
        rust_files(&member.join("src/bin"))
            .into_iter()
            .filter(|p| p.parent() == Some(&member.join("src/bin")) || p.ends_with("main.rs")),
    );
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            section = line;
        } else if let Some((key, value)) = line.split_once('=') {
            let value = value.trim().trim_matches('"');
            match (section, key.trim()) {
                ("[package]", "name") => name = Some(value.to_owned()),
                ("[[bin]]" | "[lib]", "path") => roots.push(member.join(value)),
                _ => {}
            }
        }
    }
    roots.sort();
    roots.dedup();
    let name = name.unwrap_or_else(|| panic!("{}: no package name", member.display()));
    (name, roots)
}

#[test]
fn unsafe_is_only_in_the_crates_the_doc_lists() {
    let root = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
    let root = root.canonicalize().unwrap_or(root);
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
            let files = rust_files(&src)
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
    let allowed = allowlist(&std::fs::read_to_string(root.join(DOC)).unwrap());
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
    assert_eq!(allowlist(doc), ["a", "b", "c", "d"]);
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
    assert_eq!(allowlist(doc), ["a", "b::log"]);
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
