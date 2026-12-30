//! No umbrella crate (`docs/testing.md`, "Selection: the workspace graph is
//! the selection graph"; `docs/design.md`, "What it depends on, and what
//! depends on it"). It reads the package graph
//! ([`fb_doc_check::graph::read_graph`]) and each member's sources under
//! `src/`, and fails when:
//!
//! - a member's reverse dependents pass the bar ([`bar`]), unless [`GLOBAL`]
//!   names it as allowed to be global;
//! - a member is an umbrella: it re-exports a whole workspace crate, or
//!   items of two or more of them, or its crate root holds nothing but
//!   re-exports of them;
//! - a crate that only logs ([`LOG_ONLY`]), or one that offers the logging
//!   macros by re-exporting them ([`LOG_MACROS`]), reaches a handle crate
//!   ([`HANDLES`]) through any edge.
//!
//! Tier 3: it reads text and runs `cargo metadata`, and links nothing.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fb_doc_check::code_only;
use fb_doc_check::graph::{Graph, Sources, read_graph, read_sources};

/// The members allowed any number of reverse dependents. `fb-core` is
/// depended on by nearly every crate because nearly every crate logs or
/// returns an error, which is the C++ tree's `core` without its handles,
/// and it reaches no handle type ([`LOG_ONLY`]).
const GLOBAL: &[&str] = &["fb-core"];

/// The crates that only log, which must not depend on the handle types
/// (`docs/testing.md`, "Selection": "`core` is split so that a crate which
/// only logs does not depend on the handle types"). `fb-core` holds the
/// logger and the error value over it, and links nothing.
const LOG_ONLY: &[&str] = &["fb-core"];

/// The logging macros' paths, as [`reexports`] flattens them. A crate that
/// re-exports any of them offers itself as a way to log, so a crate that
/// only logs may come to depend on it, and it is held to [`LOG_ONLY`]'s
/// rule: one that also depends on a handle crate would hand the handles to
/// every crate that logs through it. The macros are imported from where
/// they are defined.
const LOG_MACROS: &[&str] = &[
    "log::*",
    "log::trace",
    "log::debug",
    "log::info",
    "log::warn",
    "log::error",
    "log::log",
    "fb_core::*",
    "fb_core::critical",
];

/// The handle types: the safe wrappers over wwr's handles, and the C ABI
/// they wrap.
const HANDLES: &[&str] = &["fb-core-gpu", "wwr-sys"];

/// The most reverse dependents a member outside [`GLOBAL`] may have, for a
/// workspace of `members` members: two thirds of the others, rounded down.
///
/// A fraction, so the bar grows with the tree rather than being outgrown by
/// it. Two thirds sits in the gap between the global crate and the rest:
/// the global crate, `fb-core`, is reached by nearly every member, and an
/// ordinary crate by about half of the others at most, which leaves the
/// highest ordinary crate headroom, while a crate everything above the core
/// leaves depends on (the C++ tree's `free_breakfast.core`, imported by 154
/// of 157 GPU test files) fails.
fn bar(members: usize) -> usize {
    members.saturating_sub(1) * 2 / 3
}

/// The bar's failures, each naming the crate and its direct reverse edges.
fn check_bar(g: &Graph) -> Vec<String> {
    let mut failures = Vec::new();
    for name in GLOBAL {
        if !g.members.contains_key(*name) {
            failures.push(format!("{name}: in GLOBAL but no member is named so"));
        }
    }
    let limit = bar(g.members.len());
    for name in g.members.keys() {
        if GLOBAL.contains(&name.as_str()) {
            continue;
        }
        let users = g.reverse_dependents(&g.deps, name);
        if users.len() > limit {
            let direct: Vec<String> = g
                .deps
                .iter()
                .filter(|(u, d)| g.members.contains_key(*u) && d.contains(name))
                .map(|(u, _)| format!("{u} -> {name}"))
                .collect();
            failures.push(format!(
                "{name}: {} of the {} other members depend on it, over the bar of {limit} \
                 (two thirds); a crate everything depends on is an umbrella by another name. \
                 Its direct edges: {}",
                users.len(),
                g.members.len() - 1,
                direct.join(", ")
            ));
        }
    }
    failures
}

/// The members that offer the logging macros, each with the first
/// [`LOG_MACROS`] path it re-exports.
fn logging_facades(crates: &[Sources]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for c in crates {
        let offered = c
            .files
            .iter()
            .flat_map(|(_, text)| reexports(text))
            .find(|path| LOG_MACROS.contains(&path.as_str()));
        if let Some(path) = offered {
            out.insert(c.name.clone(), path);
        }
    }
    out
}

/// The handle check's failures, each naming the chain of edges: for each
/// [`LOG_ONLY`] crate, and for each crate in `facades` (from
/// [`logging_facades`]).
fn check_log_only(g: &Graph, facades: &BTreeMap<String, String>) -> Vec<String> {
    let mut failures = Vec::new();
    for (name, path) in facades {
        for handle in HANDLES {
            if let Some(chain) = g.path(name, handle) {
                failures.push(format!(
                    "{name}: offers the logging macros (`pub use {path}`), so a crate that only \
                     logs may depend on it, but it depends on the handle crate {handle}: {}; \
                     drop the re-export and log through `log` and `fb-core` directly",
                    chain.join(" -> ")
                ));
            }
        }
    }
    for name in LOG_ONLY {
        if !g.members.contains_key(*name) {
            failures.push(format!("{name}: in LOG_ONLY but no member is named so"));
            continue;
        }
        for handle in HANDLES {
            if let Some(chain) = g.path(name, handle) {
                failures.push(format!(
                    "{name}: only logs, but depends on the handle crate {handle}: {}",
                    chain.join(" -> ")
                ));
            }
        }
    }
    failures
}

/// `use` trees flattened to paths, whitespace removed but around `as`:
/// `a::{self, b::*}` is `a::self` and `a::b::*`. A rename's alias is
/// dropped.
fn flatten(prefix: &str, tree: &str, out: &mut Vec<String>) {
    let tree = tree.trim().trim_start_matches("::");
    if let Some(open) = tree.find('{') {
        let head = &tree[..open];
        let close = tree.rfind('}').unwrap_or(tree.len());
        let inner = &tree[open + 1..close.max(open + 1)];
        let mut depth = 0;
        let mut start = 0;
        for (i, c) in inner.char_indices() {
            match c {
                '{' => depth += 1,
                '}' => depth -= 1,
                ',' if depth == 0 => {
                    flatten(&format!("{prefix}{head}"), &inner[start..i], out);
                    start = i + 1;
                }
                _ => {}
            }
        }
        flatten(&format!("{prefix}{head}"), &inner[start..], out);
    } else if !tree.is_empty() {
        let path = tree.split(" as ").next().unwrap_or(tree).trim();
        out.push(format!("{prefix}{path}").replace(' ', ""));
    }
}

/// The paths `source` re-exports with `pub use`, flattened ([`flatten`]);
/// comments and literals are skipped ([`code_only`]), and `pub(crate) use`
/// is no re-export.
fn reexports(source: &str) -> Vec<String> {
    let code = code_only(source);
    let words: Vec<&str> = code.split_whitespace().collect();
    let text = words.join(" ");
    let mut out = Vec::new();
    let mut rest = text.as_str();
    while let Some(at) = rest.find("pub use ") {
        let before = rest[..at].chars().last();
        let tail = &rest[at + "pub use ".len()..];
        let end = tail.find(';').unwrap_or(tail.len());
        if before.is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_') {
            flatten("", tail[..end].trim(), &mut out);
        }
        rest = &tail[end..];
    }
    out
}

/// `source` with comments, literals, attributes and `pub use` statements
/// removed, trimmed: empty when a crate root holds nothing else.
fn beyond_reexports(source: &str) -> String {
    let code = code_only(source);
    let b = code.as_bytes();
    let mut kept = String::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'#' {
            let open = code[i..].find('[').map(|o| i + o);
            if let Some(open) = open
                && code[i + 1..open].trim_matches('!').trim().is_empty()
            {
                let mut depth = 0;
                let mut j = open;
                while j < b.len() {
                    match b[j] {
                        b'[' => depth += 1,
                        b']' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                i = j + 1;
                continue;
            }
        }
        kept.push(b[i] as char);
        i += 1;
    }
    let words: Vec<&str> = kept.split_whitespace().collect();
    let mut text = words.join(" ");
    while let Some(at) = text.find("pub use ") {
        let end = text[at..].find(';').map_or(text.len(), |e| at + e + 1);
        text.replace_range(at..end, "");
    }
    text.trim().to_owned()
}

/// The umbrella check's failures. `libs` maps a workspace crate's library
/// name (`fb_core`) to its package name.
fn check_umbrella(crates: &[Sources], libs: &BTreeMap<String, String>) -> Vec<String> {
    let mut failures = Vec::new();
    for c in crates {
        let mut from: BTreeSet<&str> = BTreeSet::new();
        for (file, text) in &c.files {
            for path in reexports(text) {
                let root = path.split("::").next().unwrap_or(&path);
                let Some(target) = libs.get(root) else {
                    continue;
                };
                if target == &c.name {
                    continue;
                }
                from.insert(target.as_str());
                let rest = &path[root.len()..];
                if rest.is_empty() || rest == "::self" || rest == "::*" {
                    failures.push(format!(
                        "{}: {file} re-exports the whole of {target} (`pub use {path}`); \
                         depend on {target} where it is used instead",
                        c.name
                    ));
                }
            }
        }
        if from.len() >= 2 {
            failures.push(format!(
                "{}: re-exports items of {} workspace crates ({}), a prelude; \
                 each user depends on what it uses",
                c.name,
                from.len(),
                from.iter().copied().collect::<Vec<_>>().join(", ")
            ));
        }
        if let Some(lib) = &c.lib
            && !from.is_empty()
            && beyond_reexports(lib).is_empty()
        {
            failures.push(format!(
                "{}: src/lib.rs holds nothing but re-exports of {}; a crate of re-exports is \
                 an umbrella",
                c.name,
                from.iter().copied().collect::<Vec<_>>().join(", ")
            ));
        }
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn no_member_passes_the_reverse_dependents_bar() {
    let failures = check_bar(read_graph());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn a_crate_that_only_logs_reaches_no_handle_crate() {
    let g = read_graph();
    let facades = logging_facades(&read_sources(g));
    let failures = check_log_only(g, &facades);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn no_member_is_an_umbrella() {
    let g = read_graph();
    let libs: BTreeMap<String, String> = g
        .members
        .keys()
        .map(|n| (n.replace('-', "_"), n.clone()))
        .collect();
    let failures = check_umbrella(&read_sources(g), &libs);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Catches a flattening: a new crate that every other member depends on
/// passes the bar, while the global crate does not count against it.
#[test]
fn a_crate_everything_depends_on_fails_the_bar() {
    let mut edges: Vec<(String, Vec<&str>)> = vec![
        ("fb-core".into(), vec![]),
        ("fb-prelude".into(), vec!["fb-core"]),
    ];
    for i in 0..6 {
        edges.push((format!("fb-m{i}"), vec!["fb-prelude", "fb-core"]));
    }
    let edges: Vec<(&str, &[&str])> = edges
        .iter()
        .map(|(p, d)| (p.as_str(), d.as_slice()))
        .collect();
    let failures = check_bar(&Graph::fake(&edges, &[]));
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(
        failures[0].starts_with("fb-prelude: 6 of the 7"),
        "{}",
        failures[0]
    );
    assert!(
        failures[0].contains("fb-m0 -> fb-prelude"),
        "{}",
        failures[0]
    );
}

/// Catches the split collapsing: the logger reaching the handle types
/// through another crate is named with the whole chain.
#[test]
fn a_logger_reaching_the_handles_fails_with_the_chain() {
    let g = Graph::fake(
        &[
            ("fb-core", &["fb-mid"]),
            ("fb-mid", &["fb-core-gpu"]),
            ("fb-core-gpu", &["wwr-sys"]),
            ("wwr-sys", &[]),
        ],
        &["wwr-sys"],
    );
    let failures = check_log_only(&g, &BTreeMap::new());
    assert_eq!(failures.len(), 2, "{failures:?}");
    assert!(
        failures.contains(
            &"fb-core: only logs, but depends on the handle crate fb-core-gpu: \
          fb-core -> fb-mid -> fb-core-gpu"
                .to_owned()
        )
    );
}

/// Catches a logging facade over the handles: a crate that re-exports the
/// logging macros while depending on `fb-core-gpu`. A crate that depends
/// on it without offering them, or whose re-export is commented out, passes,
/// and so does one that offers them and reaches no handle crate.
#[test]
fn a_logging_facade_reaching_the_handles_fails() {
    let src = |name: &str, lib: &str| Sources {
        name: name.to_owned(),
        files: vec![("src/lib.rs".to_owned(), lib.to_owned())],
        lib: Some(lib.to_owned()),
    };
    let crates = [
        src(
            "fb-facade",
            "pub use ::log::{debug, error, info, trace, warn};\n\
             pub use fb_core::critical;\npub fn check() {}\n",
        ),
        src("fb-gpu", "pub fn check() {}\n"),
        src("fb-quiet", "// pub use log::info;\npub fn f() {}\n"),
        src("fb-logs", "pub use fb_core::critical;\n"),
    ];
    let facades = logging_facades(&crates);
    assert_eq!(
        facades.keys().map(String::as_str).collect::<Vec<_>>(),
        ["fb-facade", "fb-logs"]
    );
    assert_eq!(facades["fb-facade"], "log::debug");
    let g = Graph::fake(
        &[
            ("fb-core", &["log"]),
            ("fb-core-gpu", &["fb-core", "wwr-sys"]),
            ("wwr-sys", &[]),
            ("log", &[]),
            ("fb-facade", &["fb-core", "fb-core-gpu", "log"]),
            ("fb-gpu", &["fb-core-gpu"]),
            ("fb-quiet", &["fb-core-gpu"]),
            ("fb-logs", &["fb-core"]),
        ],
        &["wwr-sys", "log"],
    );
    let failures = check_log_only(&g, &facades);
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures[0].starts_with(
            "fb-facade: offers the logging macros (`pub use log::debug`), so a \
             crate that only logs may depend on it, but it depends on the handle crate \
             fb-core-gpu: fb-facade -> fb-core-gpu;"
        ),
        "{}",
        failures[0]
    );
    assert!(
        failures[1].contains("wwr-sys: fb-facade -> fb-core-gpu -> wwr-sys"),
        "{}",
        failures[1]
    );
}

/// Catches each umbrella shape, and leaves a crate that re-exports its own
/// modules and one foreign item alone.
#[test]
fn umbrellas_fail_and_ordinary_reexports_pass() {
    let libs: BTreeMap<String, String> = ["fb_a", "fb_b", "fb_c", "fb_d", "fb_e", "fb_f"]
        .iter()
        .map(|l| ((*l).to_owned(), l.replace('_', "-")))
        .collect();
    let src = |name: &str, lib: &str| Sources {
        name: name.to_owned(),
        files: vec![("src/lib.rs".to_owned(), lib.to_owned())],
        lib: Some(lib.to_owned()),
    };
    let crates = [
        src("fb-a", "pub use fb_b::*;\n"),
        src(
            "fb-b",
            "//! one item\n#![forbid(unsafe_code)]\npub use ::fb_c::Thing;\n",
        ),
        src("fb-c", "pub use {fb_d::X, fb_e::{self as e}};\nfn f() {}\n"),
        src(
            "fb-d",
            "mod m;\npub use m::{Y, Z};\npub use fb_e::critical;\n/* pub use fb_f::*; */\npub fn g() {}\n",
        ),
        src("fb-e", "pub(crate) use fb_f::*;\npub fn h() {}\n"),
    ];
    let failures = check_umbrella(&crates, &libs);
    let names: Vec<&str> = failures
        .iter()
        .map(|f| f.split(':').next().unwrap())
        .collect();
    assert_eq!(
        names,
        ["fb-a", "fb-a", "fb-b", "fb-c", "fb-c"],
        "{failures:#?}"
    );
}
