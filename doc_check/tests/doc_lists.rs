//! The docs' lists of what the tree holds are the tree's. Each list below
//! is prose a reader acts on, and each drifted once when the code moved
//! without it (#1525):
//!
//! - **The ABI versions**: `docs/gpu_layer.md`, "What the port changes",
//!   names each kernel library's `FB_<MODULE>_ABI_VERSION` with the value
//!   its committed bindings carry (the bindings are the header's, which
//!   `fb-device-check`'s `bindings.rs` holds).
//! - **The libraries' functions**: `docs/gpu_layer.md`, "Build", names each
//!   `libfb_<module>_kernels.so` and every function its bindings declare
//!   but the two ABI entries, a trailing `*` naming a prefix.
//! - **The slow cases**: `docs/testing.md`, "Slow cases", lists every
//!   function that calls `fast_tests()` and no other name, and only a
//!   function named `fast_tests` reads `FREE_BREAKFAST_FAST_TESTS`.
//! - **What links the library**: `docs/build.md`, "Build and test", sorts every
//!   member into two lists, by whether its graph reaches a package that
//!   declares `links` (`wwr-sys`, a kernel `-sys` crate) never or always; a
//!   member that links only through its default features fails, since the
//!   gate tests and lints one feature set.
//! - **What each module exports**: each area file of `docs/crates.md`
//!   (`docs/crates.md`, "What is here"), in its own "What is here", gives a
//!   row to a crate or a module of one (its first cell's first backticked
//!   path), and the row backticks every name the module exports
//!   (`fb_doc_check::items::exports`: its `pub` functions, types, traits,
//!   constants and statics, and its `pub use`s'), as an identifier of some
//!   span or a `*` family (`FB_LAUNCH_*`); the row of a module that is not
//!   found fails. Not held: that a method, field or key a row names still
//!   exists, since a row lists them in prose (`Stream` with `raw`, …) with
//!   no shape a scan can tell from an argument or a config key (#1969's
//!   stale `wait(event)`).
//! - **The rings of one**: `docs/gpu_layer.md`, "The runtime", names every
//!   place a ring of one may make the host wait: each function of the
//!   workspace's non-test code outside `fb-core-gpu`, the type's home,
//!   that names `Ring`, by a backticked path from its crate
//!   (`fb_mp2::…::PairPhase::run_share`; a free function's path ends at
//!   its name). Not held: that a listed path still holds a ring, since the
//!   list names the manager's rings beside them, nor a ring reached through
//!   a renamed import or a generic standing for it.
//!
//! Tier 3: it reads text and runs `cargo metadata`, and links nothing.

#![forbid(unsafe_code)]

use fb_doc_check::graph::package_graph;
use fb_doc_check::items::{self, Crates};
use fb_doc_check::{
    FnItem, closing, code_only, fn_items, is_ident, is_test_path, split_doc, test_modules,
    without_comments, words, workspace_root, workspace_sources,
};
use guppy::graph::DependencyDirection;
use guppy::graph::feature::StandardFeatures;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The document whose "Build and test" sorts the members by what they link.
const BUILD_DOC: &str = "docs/build.md";
/// The document whose area files' "What is here" has a row per crate or
/// module.
const CRATES_DOC: &str = "docs/crates.md";

/// The "What is here" of every area file of [`CRATES_DOC`], one after
/// another: the module rows.
fn crates_rows() -> String {
    split_doc("crates")
        .iter()
        .skip(1)
        .map(|(_, doc)| raw_section(doc, "What is here"))
        .collect()
}

/// The text of `## heading` in `doc`, up to the next `## `, with every run
/// of whitespace one space, so a phrase matches across a line break.
fn section(doc: &str, heading: &str) -> String {
    let start = doc
        .find(&format!("\n## {heading}\n"))
        .unwrap_or_else(|| panic!("no section \"{heading}\""));
    let body = &doc[start + 1..];
    let body = &body[3..];
    let end = body.find("\n## ").unwrap_or(body.len());
    body[..end].split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Every backticked span in `text`, in order.
fn backticked(text: &str) -> Vec<&str> {
    text.split('`').skip(1).step_by(2).collect()
}

/// Each kernel library: its module (`recipes`), and the functions and
/// constants its committed bindings declare, read from
/// `<module>/sys/src/bindings.rs`, or `<module>/gpu/src/bindings.rs` for a
/// module whose one crate is `gpu/` (`fb-recipes`, `fb-mp2`, `fb-core-gpu`).
struct Library {
    module: String,
    functions: Vec<String>,
    abi_version: Option<String>,
}

/// The kernel libraries, one per member directory holding a
/// `sys/src/bindings.rs` or a `gpu/src/bindings.rs` beside a `kernels/`.
fn libraries(root: &Path) -> Vec<Library> {
    let mut out = Vec::new();
    let mut dirs: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    dirs.sort();
    for dir in dirs {
        let Some(bindings) = ["sys", "gpu"]
            .map(|c| dir.join(c).join("src/bindings.rs"))
            .into_iter()
            .find(|b| b.is_file())
        else {
            continue;
        };
        if !dir.join("kernels").is_dir() {
            continue;
        }
        let module = dir.file_name().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(bindings).unwrap();
        let functions = text
            .split("pub fn ")
            .skip(1)
            .map(|rest| rest.split('(').next().unwrap().to_owned())
            .collect();
        let constant = format!("pub const FB_{}_ABI_VERSION: u32 = ", module.to_uppercase());
        let abi_version = text
            .split_once(&constant)
            .map(|(_, rest)| rest.split(';').next().unwrap().trim().to_owned());
        out.push(Library {
            module,
            functions,
            abi_version,
        });
    }
    out
}

/// What [`libraries`]' entries fail against the two sections of
/// `gpu_layer.md`: a version not stated as the bindings carry it, a library
/// or function "Build" does not name.
fn check_libraries(libs: &[Library], port: &str, build: &str) -> Vec<String> {
    let mut failures = Vec::new();
    let names: Vec<&str> = backticked(build);
    for lib in libs {
        let constant = format!("FB_{}_ABI_VERSION", lib.module.to_uppercase());
        match &lib.abi_version {
            None => failures.push(format!(
                "{}: the bindings define no `{constant}`",
                lib.module
            )),
            Some(v) => {
                let stated = format!("`{constant}` is {v}");
                if !port.contains(&stated) {
                    failures.push(format!(
                        "gpu_layer.md, \"What the port changes\": does not say {stated}, \
                         the value {}'s bindings carry",
                        lib.module
                    ));
                }
            }
        }
        let so = format!("libfb_{}_kernels.so", lib.module);
        if !names.contains(&so.as_str()) {
            failures.push(format!("gpu_layer.md, \"Build\": does not name `{so}`"));
        }
        let abi = [
            format!("fb_{}_abi_version", lib.module),
            format!("fb_{}_backend", lib.module),
        ];
        for f in lib.functions.iter().filter(|f| !abi.contains(f)) {
            let named = names.iter().any(|n| match n.strip_suffix('*') {
                Some(prefix) => f.starts_with(prefix),
                None => n == f,
            });
            if !named {
                failures.push(format!(
                    "gpu_layer.md, \"Build\": `{so}`'s `{f}` is in its bindings but not named"
                ));
            }
        }
    }
    failures
}

#[test]
fn gpu_layer_states_each_library_version_and_function() {
    let root = workspace_root();
    let doc = std::fs::read_to_string(root.join("docs/gpu_layer.md")).unwrap();
    let libs = libraries(&root);
    assert!(
        libs.iter().any(|l| l.module == "recipes") && libs.iter().any(|l| l.module == "integrals"),
        "the scan found the kernel libraries: {:?}",
        libs.iter().map(|l| &l.module).collect::<Vec<_>>()
    );
    let failures = check_libraries(
        &libs,
        &section(&doc, "What the port changes"),
        &section(&doc, "Build"),
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_stale_version_or_an_unnamed_function_fails() {
    let lib = Library {
        module: "integrals".to_owned(),
        functions: [
            "fb_mmd_records",
            "fb_ordered_pair_bound",
            "fb_packed_gather",
            "fb_integrals_backend",
        ]
        .map(str::to_owned)
        .to_vec(),
        abi_version: Some("5".to_owned()),
    };
    let build =
        "`libfb_integrals_kernels.so` (`fb_mmd_*`, `fb_ordered_pair_bound` and `fb_packed_gather`)";
    assert!(
        check_libraries(
            std::slice::from_ref(&lib),
            "`FB_INTEGRALS_ABI_VERSION` is 5",
            build
        )
        .is_empty()
    );
    let failures = check_libraries(
        std::slice::from_ref(&lib),
        "`FB_INTEGRALS_ABI_VERSION` is 4",
        "`libfb_integrals_kernels.so` (`fb_mmd_records`)",
    );
    assert_eq!(failures.len(), 3, "{failures:#?}");
    assert!(failures[0].contains("is 5"), "{}", failures[0]);
    assert!(
        failures[1].contains("fb_ordered_pair_bound"),
        "{}",
        failures[1]
    );
    assert!(failures[2].contains("fb_packed_gather"), "{}", failures[2]);
}

/// The name of the function enclosing byte `at` of the code `items` were
/// read from ([`fn_items`]): the last `fn` item before it.
fn enclosing_fn<'c>(items: &[FnItem<'c>], at: usize) -> Option<&'c str> {
    items.iter().rev().find(|f| f.at < at).map(|f| f.name)
}

/// The slow cases of `sources`: each function that calls `fast_tests()`,
/// as `path::name`; and each place outside a function named `fast_tests`
/// that reads the switch.
fn slow_cases(sources: &[(String, String)]) -> (BTreeSet<(String, String)>, Vec<String>) {
    let mut cases = BTreeSet::new();
    let mut stray = Vec::new();
    for (path, text) in sources {
        let code = code_only(text);
        let items = fn_items(&code);
        for (at, _) in code.match_indices("fast_tests()") {
            if at > 0 && is_ident(code.as_bytes()[at - 1]) || code[..at].ends_with("fn ") {
                continue;
            }
            if let Some(name) = enclosing_fn(&items, at) {
                cases.insert((path.clone(), name.to_owned()));
            }
        }
        let literal = without_comments(text);
        for (at, _) in literal.match_indices("\"FREE_BREAKFAST_FAST_TESTS\"") {
            if enclosing_fn(&items, at) != Some("fast_tests") {
                let line = text[..at].lines().count();
                stray.push(format!(
                    "{path}:{line}: reads FREE_BREAKFAST_FAST_TESTS outside `fast_tests`"
                ));
            }
        }
    }
    (cases, stray)
}

/// The slow cases "Slow cases" lists: in each item of its list, one a
/// file, every backticked name that is an identifier before the word
/// `representatives` (the file is not one, and the representatives after
/// it are not slow cases).
fn listed_slow_cases(slow: &str) -> BTreeSet<&str> {
    slow.split(" - `")
        .skip(1)
        .flat_map(|item| {
            let cases = item.split("representatives").next().unwrap_or(item);
            cases
                .split('`')
                .step_by(2)
                .filter(|name| !name.is_empty() && name.bytes().all(is_ident))
        })
        .collect()
}

/// Each way the slow cases of the tree and those `slow` lists disagree: a
/// case the section does not list, and a listed name no case carries.
fn check_slow_cases(cases: &BTreeSet<(String, String)>, slow: &str) -> Vec<String> {
    let listed = listed_slow_cases(slow);
    let found: BTreeSet<&str> = cases.iter().map(|(_, name)| name.as_str()).collect();
    let mut failures = Vec::new();
    for (path, name) in cases {
        if !listed.contains(name.as_str()) {
            failures.push(format!(
                "{path}: `{name}` calls `fast_tests()`, and testing.md, \"Slow cases\", does not list it"
            ));
        }
    }
    for name in listed.difference(&found) {
        failures.push(format!(
            "testing.md, \"Slow cases\", lists `{name}`, and no function calling `fast_tests()` has that name"
        ));
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn testing_names_every_slow_case() {
    let root = workspace_root();
    let doc = std::fs::read_to_string(root.join("docs/testing.md")).unwrap();
    let (cases, mut failures) = slow_cases(&workspace_sources());
    assert!(!cases.is_empty(), "the scan found no slow case");
    failures.extend(check_slow_cases(&cases, &section(&doc, "Slow cases")));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_slow_case_is_found_and_a_stray_read_fails() {
    let src = "fn fast_tests() -> bool {\n    std::env::var(\"FREE_BREAKFAST_FAST_TESTS\").is_ok()\n}\n\
               // fast_tests() in a comment\n\
               fn slow() {\n    if fast_tests() {\n        return;\n    }\n}\n\
               fn quick() {}\n\
               fn sneaky() {\n    let _ = std::env::var(\"FREE_BREAKFAST_FAST_TESTS\");\n}\n";
    let (cases, stray) = slow_cases(&[("t.rs".to_owned(), src.to_owned())]);
    assert_eq!(
        cases.into_iter().map(|(_, n)| n).collect::<Vec<_>>(),
        ["slow"]
    );
    assert_eq!(stray.len(), 1, "{stray:#?}");
    assert!(stray[0].starts_with("t.rs:12:"), "{}", stray[0]);
}

#[test]
fn an_unlisted_case_or_a_listed_name_with_no_case_fails() {
    let cases: BTreeSet<_> = [("t.rs".to_owned(), "slow".to_owned())].into();
    let listed = "every case is named here: - `t.rs`: `slow`; representatives `quick`.";
    assert!(check_slow_cases(&cases, listed).is_empty());
    let failures = check_slow_cases(
        &cases,
        "named here: - `t.rs`: `quick`; representatives `slow`. - `u.rs`: `gone`.",
    );
    assert_eq!(failures.len(), 3, "{failures:#?}");
    assert!(failures[0].contains("`slow` calls"), "{}", failures[0]);
    assert!(failures[1].contains("lists `gone`"), "{}", failures[1]);
    assert!(failures[2].contains("lists `quick`"), "{}", failures[2]);
}

/// How a member reaches a package that declares `links`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Links {
    /// Never: it builds and its tests pass with the library missing.
    Never,
    /// With its default features and without them alike.
    Always,
}

/// Each member's [`Links`], from the package graph: its own normal, build
/// and dev edges, and its dependencies' normal and build edges, resolved
/// with the features each edge enables. Panics on a member that links
/// only through its default features, which no member may: the gate tests
/// and lints one feature set, and its two lists would then disagree.
fn link_classes() -> BTreeMap<String, Links> {
    let graph = package_graph();
    let reaches = |id, features| {
        let query = graph
            .query_forward([id])
            .expect("a member's id")
            .to_feature_query(features);
        query
            .resolve_with_fn(|_, link| !link.dev_only() || link.from().package_id() == id)
            .to_package_set()
            .packages(DependencyDirection::Forward)
            // Path packages alone, as devtools/test.py's link_free_crates
            // reads them: a registry crate's `links` key names no native
            // library of this tree's (rayon-core's guards against two rayons).
            .any(|p| p.links().is_some() && p.source().is_path())
    };
    graph
        .workspace()
        .iter()
        .map(|p| {
            let always = reaches(p.id(), StandardFeatures::None);
            assert_eq!(
                reaches(p.id(), StandardFeatures::Default),
                always,
                "`{}` links a library only through its default features",
                p.name()
            );
            let class = if always { Links::Always } else { Links::Never };
            (p.name().to_owned(), class)
        })
        .collect()
}

/// The members `section` names in the sentence that ends at `marker`.
fn listed(section: &str, marker: &str, members: &BTreeMap<String, Links>) -> BTreeSet<String> {
    let end = section
        .find(marker)
        .unwrap_or_else(|| panic!("docs/build.md, \"Build and test\": no \"{marker}\""));
    let start = section[..end].rfind(". ").map_or(0, |i| i + 2);
    backticked(&section[start..end])
        .into_iter()
        .filter(|n| members.contains_key(*n))
        .map(str::to_owned)
        .collect()
}

/// What `docs/build.md`'s two lists fail against `members`: a member in no
/// list or in two, or in the wrong one.
fn check_link_lists(section: &str, members: &BTreeMap<String, Links>) -> Vec<String> {
    let lists = [
        (Links::Never, "do not link the library at all"),
        (Links::Always, "always link"),
    ];
    let mut failures = Vec::new();
    let mut seen: BTreeMap<String, Links> = BTreeMap::new();
    for (class, marker) in lists {
        for name in listed(section, marker, members) {
            if let Some(other) = seen.insert(name.clone(), class) {
                failures.push(format!("`{name}` is in two lists, {other:?} and {class:?}"));
            }
            if members[&name] != class {
                failures.push(format!(
                    "`{name}` is listed as {class:?} (\"{marker}\"), and the graph says {:?}",
                    members[&name]
                ));
            }
        }
    }
    for (name, class) in members {
        if !seen.contains_key(name) {
            failures.push(format!("`{name}` ({class:?}) is in none of the lists"));
        }
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn build_doc_sorts_every_member_by_what_it_links() {
    let root = workspace_root();
    let doc = std::fs::read_to_string(root.join(BUILD_DOC)).unwrap();
    let failures = check_link_lists(&section(&doc, "Build and test"), &link_classes());
    assert!(
        failures.is_empty(),
        "{BUILD_DOC}, \"Build and test\":\n{}",
        failures.join("\n")
    );
}

#[test]
fn a_member_missing_or_misfiled_fails() {
    let members: BTreeMap<String, Links> = [
        ("fb-a", Links::Never),
        ("fb-b", Links::Never),
        ("fb-c", Links::Always),
        ("fb-d", Links::Always),
    ]
    .map(|(n, c)| (n.to_owned(), c))
    .into_iter()
    .collect();
    let good = "x. `fb-a` do not link the library at all. Only `fb-c` and `fb-d` always link.";
    let failures = check_link_lists(good, &members);
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].contains("`fb-b` (Never) is in none"),
        "{}",
        failures[0]
    );
    let bad = "x. `fb-a` and `fb-c` do not link the library at all. Only `fb-c` always link.";
    let failures: Vec<String> = check_link_lists(bad, &members)
        .into_iter()
        .filter(|f| !f.contains("`fb-b`"))
        .collect();
    assert_eq!(failures.len(), 3, "{failures:#?}");
    assert!(
        failures[0].contains("`fb-c` is listed as Never"),
        "{}",
        failures[0]
    );
    assert!(
        failures[1].contains("`fb-c` is in two lists"),
        "{}",
        failures[1]
    );
    assert!(
        failures[2].contains("`fb-d` (Always) is in none"),
        "{}",
        failures[2]
    );
}

/// Each row of an area file of `docs/crates.md`, "What is here", whose first cell's first
/// backticked span is a module path (`fb_core_gpu::device`, `fb_steps`):
/// that path, the first cell and the row's text.
fn module_rows(section: &str) -> Vec<(&str, &str, &str)> {
    section
        .lines()
        .filter_map(|row| {
            let first = row.strip_prefix("| ")?.split(" | ").next()?;
            let path = *backticked(first).first()?;
            let is_path = path
                .split("::")
                .all(|s| !s.is_empty() && s.bytes().all(is_ident));
            is_path.then_some((path, first, row))
        })
        .collect()
}

/// What the rows of `section` fail against their modules' exports: a row
/// whose module is not found (a crate's library or a module under it; a
/// first cell naming a binary is passed over), or an exported name that no backticked span
/// of its row holds as an identifier (`Pending<'_, H>` holds `Pending`,
/// `memory(physical)` holds `memory`) or as a family, a `*` standing for
/// any run of identifier characters (`FB_LAUNCH_*`, `FB_*_MAX_MOMENTUM`).
fn check_module_rows(section: &str, crates: &Crates) -> Vec<String> {
    let mut failures = Vec::new();
    for (path, first, row) in module_rows(section) {
        let segs: Vec<&str> = path.split("::").collect();
        // A binary's row (`fb_tools_stamps`) has no library to export from.
        if !crates.contains_key(segs[0]) && first.contains("binary") {
            continue;
        }
        let Some(exported) = items::exports(&segs, crates) else {
            failures.push(format!("`{path}`: no such module in its crate's sources"));
            continue;
        };
        let named: BTreeSet<&str> = backticked(row)
            .into_iter()
            .flat_map(|span| {
                span.split(|c: char| c != '*' && (!c.is_ascii() || !is_ident(c as u8)))
            })
            .filter(|w| !w.is_empty())
            .collect();
        let missing: Vec<_> = exported
            .iter()
            .filter(|e| !named.iter().any(|w| matches_family(w, e)))
            .collect();
        if !missing.is_empty() {
            failures.push(format!(
                "`{path}`: exports {missing:?}, which its row does not name"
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
fn crates_doc_names_every_export_of_each_module_row() {
    let section = &crates_rows();
    let crates = items::crates();
    let rows = module_rows(section);
    assert!(
        rows.iter().any(|&(p, _, _)| p == "fb_core_gpu::device"),
        "{CRATES_DOC}, \"What is here\": no `fb_core_gpu::device` row among {:?}",
        rows.iter().map(|r| r.0).collect::<Vec<_>>()
    );
    let failures = check_module_rows(section, &crates);
    assert!(
        failures.is_empty(),
        "{CRATES_DOC}, \"What is here\":\n{}",
        failures.join("\n")
    );
}

/// The negative control: the device row as written passes; without
/// `ForkStream`, the export #1969 found missing, it fails naming it; and
/// with its module renamed in the first cell it fails as not found, so a
/// renamed crate cannot pass its row over.
#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-03): scans the tree's sources"
)]
fn a_row_missing_an_export_fails() {
    let section = &crates_rows();
    let crates = items::crates();
    let (_, _, row) = module_rows(section)
        .into_iter()
        .find(|&(p, _, _)| p == "fb_core_gpu::device")
        .unwrap();
    assert!(check_module_rows(row, &crates).is_empty());
    let dropped = row.replace("`ForkStream`", "a fork stream");
    let failures = check_module_rows(&dropped, &crates);
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert!(failures[0].contains("\"ForkStream\""), "{failures:?}");
    let renamed = row.replacen("`fb_core_gpu::device`", "`fb_core_device`", 1);
    let failures = check_module_rows(&renamed, &crates);
    assert!(failures[0].contains("no such module"), "{failures:?}");
}

/// `items`' reading of a crate's text, on a crate written here, whose
/// `pub use`s the tree's own do not all take: a nested group, a rename, a
/// `self` leaf, a `super` and a `crate` prefix, a glob, and a `pub static
/// mut`, all through inline modules. [`items::exports`] gives each name a
/// module brings in under the name it is brought in by, and nothing
/// `pub(crate)` or a child module; [`items::resolves`] follows the same
/// paths to the items.
#[test]
fn exports_follow_groups_renames_self_super_and_globs() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("items_synthetic");
    std::fs::create_dir_all(&dir).unwrap();
    let lib = dir.join("lib.rs");
    std::fs::write(
        &lib,
        "pub mod inner {\n\
         \x20   pub fn a() {}\n\
         \x20   pub(crate) fn private() {}\n\
         \x20   pub static mut COUNTER: u32 = 0;\n\
         \x20   pub mod nested {\n\
         \x20       pub fn b() {}\n\
         \x20       pub fn c() {}\n\
         \x20   }\n\
         }\n\
         pub mod outer {\n\
         \x20   pub use super::inner::{self as me, a, nested::{b, c as renamed}};\n\
         \x20   pub use crate::inner::*;\n\
         }\n",
    )
    .unwrap();
    let crates: Crates = [("synthetic".to_owned(), lib)].into_iter().collect();
    let exported = items::exports(&["synthetic", "outer"], &crates).unwrap();
    let want: BTreeSet<String> = ["COUNTER", "a", "b", "me", "renamed"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert_eq!(exported, want);
    for path in [
        &["synthetic", "outer", "renamed"][..],
        &["synthetic", "outer", "me", "nested", "b"],
        &["synthetic", "outer", "a"],
    ] {
        assert!(items::resolves(path, &crates), "{path:?}");
    }
    assert!(!items::resolves(&["synthetic", "outer", "c"], &crates));
    assert!(items::exports(&["synthetic", "absent"], &crates).is_none());
}

/// Whether the word `pattern`, each `*` in it any run of identifier
/// characters, is the whole of `name`.
fn matches_family(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((head, tail)) => name
            .strip_prefix(head)
            .is_some_and(|rest| (0..=rest.len()).any(|i| matches_family(tail, &rest[i..]))),
    }
}

/// The text of `## heading` in `doc`, up to the next `## `, its lines kept.
fn raw_section<'a>(doc: &'a str, heading: &str) -> &'a str {
    let start = doc
        .find(&format!("\n## {heading}\n"))
        .unwrap_or_else(|| panic!("no section \"{heading}\""));
    let body = &doc[start + 1..];
    &body[..body[3..].find("\n## ").map_or(body.len(), |e| e + 3)]
}

/// The document whose "The runtime" lists every function holding a ring of
/// one.
const GPU_LAYER_DOC: &str = "docs/gpu_layer.md";

/// The type of the `impl` block holding byte `at` of `code` ([`code_only`]),
/// its last path segment with its generics dropped (a trait `impl`'s
/// type, after its `for`); `None` when no `impl` holds it. An `impl` item
/// is one whose keyword opens its line, as rustfmt lays it out.
fn enclosing_impl(code: &str, at: usize) -> Option<String> {
    for (i, w) in words(code).into_iter().rev() {
        // An item's `impl` opens its line (after an `unsafe`); one in a
        // type, `impl Trait`, does not.
        let line = code[..i].rsplit('\n').next().unwrap_or("").trim();
        if i >= at || w != "impl" || !(line.is_empty() || line == "unsafe") {
            continue;
        }
        let brace = i + code[i..].find('{')?;
        if closing(code, brace + 1).is_none_or(|close| close < at) {
            continue;
        }
        let head = &code[i + 4..brace];
        let head = head.split(" where").next().unwrap_or(head);
        let head = head.rsplit(" for ").next().unwrap_or(head);
        let mut bare = String::new();
        let mut depth = 0usize;
        for c in head.chars() {
            match c {
                '<' => depth += 1,
                '>' if depth > 0 => depth -= 1,
                _ if depth == 0 => bare.push(c),
                _ => {}
            }
        }
        return bare.trim().rsplit("::").next().map(str::to_owned);
    }
    None
}

/// The crate name of the package holding `path`, from the root: the
/// nearest `Cargo.toml` above it with a `[package]`, its name with `-`
/// spelled `_`.
fn crate_of(root: &Path, path: &str) -> String {
    let mut dir = root.join(path);
    while dir.pop() {
        let Ok(text) = std::fs::read_to_string(dir.join("Cargo.toml")) else {
            continue;
        };
        let manifest: toml::Table = text.parse().unwrap();
        if let Some(name) = manifest
            .get("package")
            .and_then(|p| p.get("name"))
            .and_then(toml::Value::as_str)
        {
            return name.replace('-', "_");
        }
    }
    panic!("{path}: no package above it")
}

/// Each function of `sources`' non-test code outside `core/gpu/` that
/// names `Ring`: its file, and the path a list gives it, `crate::Type::name`
/// for a method and `crate::name` for a free function, `crate` from
/// `krate` of its file.
fn ring_holders(
    sources: &[(String, String)],
    krate: impl Fn(&str) -> String,
) -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    for (path, text) in sources {
        if path.starts_with("core/gpu/") || is_test_path(path) {
            continue;
        }
        let code = code_only(text);
        let tests = test_modules(&code);
        let items = fn_items(&code);
        for (at, w) in words(&code) {
            if w != "Ring" || tests.iter().any(|&(a, b)| (a..b).contains(&at)) {
                continue;
            }
            let Some(name) = enclosing_fn(&items, at) else {
                continue;
            };
            let named = match enclosing_impl(&code, at) {
                Some(ty) => format!("{}::{ty}::{name}", krate(path)),
                None => format!("{}::{name}", krate(path)),
            };
            out.insert((path.clone(), named));
        }
    }
    out
}

/// Each holder of `holders` that `runtime`, the text of "The runtime",
/// names by no backticked path from its crate ending at its type and name.
fn check_ring_list(holders: &BTreeSet<(String, String)>, runtime: &str) -> Vec<String> {
    let spans = backticked(runtime);
    let mut failures = Vec::new();
    for (path, named) in holders {
        let (krate, rest) = named.split_once("::").unwrap();
        let found = spans.iter().any(|span| {
            span.strip_prefix(krate)
                .and_then(|s| s.strip_prefix("::"))
                .is_some_and(|s| s == rest || s.ends_with(&format!("::{rest}")))
        });
        if !found {
            failures.push(format!(
                "{path}: `{named}` holds a ring of one, and gpu_layer.md, \"The runtime\", does not name it"
            ));
        }
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: over 60 s interpreted (2026-12-09): scans the tree's sources"
)]
fn every_ring_of_one_is_listed() {
    let root = workspace_root();
    let doc = std::fs::read_to_string(root.join(GPU_LAYER_DOC)).unwrap();
    let holders = ring_holders(&workspace_sources(), |p| crate_of(&root, p));
    assert!(!holders.is_empty(), "the scan found no ring of one");
    let failures = check_ring_list(&holders, &section(&doc, "The runtime"));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_ring_of_one_not_listed_is_found() {
    let src = "use fb_core_gpu::device::Ring;\n\
               struct Phase;\n\
               impl<'s> Phase {\n    pub fn run_share(&self) {\n        let _ = Ring::Home(0);\n    }\n\
               \x20   fn quiet(&self) {}\n}\n\
               fn download<'s>(r: Ring<'s, u8>, d: &mut impl Copy) {}\n\
               // Ring in a comment\n\
               #[cfg(test)]\nmod tests {\n    fn t() { let _ = super::Ring::Home(1); }\n}\n";
    let holders = ring_holders(&[("x/src/phase.rs".to_owned(), src.to_owned())], |_| {
        "fb_x".to_owned()
    });
    let names: Vec<_> = holders.iter().map(|(_, n)| n.as_str()).collect();
    // The `use` names it outside a function: no holder.
    assert_eq!(names, ["fb_x::Phase::run_share", "fb_x::download"]);
    let listed = "`fb_x::phase::Phase::run_share` and `fb_x::phase::download`";
    assert!(check_ring_list(&holders, listed).is_empty());
    let failures = check_ring_list(&holders, "`fb_x::Phase::run` and `fb_y::download`");
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures[0].contains("`fb_x::Phase::run_share`"),
        "{}",
        failures[0]
    );
}
