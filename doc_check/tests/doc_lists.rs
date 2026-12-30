//! The docs' lists of what the tree holds are the tree's. Each list below
//! is prose a reader acts on, and each drifted once when the code moved
//! without it:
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
//! - **The heavy cases**: `docs/testing.md`, "Heavy cases", lists every
//!   function that calls `heavy_tests()` and no other name, and only a
//!   function named `heavy_tests` reads `FREE_BREAKFAST_HEAVY_TESTS`.
//! - **What links the library**: `docs/build.md`, "Build and test", sorts every
//!   member into two lists, by whether its graph reaches a package that
//!   declares `links` (`wwr-sys`, a kernel `-sys` crate) never or always; a
//!   member that links only through its default features fails, since the
//!   gate tests and lints one feature set.
//! - **Every member has a row**: each workspace member is the first
//!   segment of the path in some row's first cell of an area file of
//!   `docs/crates.md` (`docs/crates.md`, "What is here"), but
//!   `fb-doc-check`, which that section names in its prose.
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

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use fb_doc_check::graph::package_graph;
use fb_doc_check::items::{self, Crates};
use fb_doc_check::{
    FnItem, closing, code_only, fn_items, is_ident, is_test_path, split_doc, test_modules,
    without_comments, words, workspace_root, workspace_sources,
};
use guppy::graph::DependencyDirection;
use guppy::graph::feature::StandardFeatures;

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
    assert_eq!(
        check_libraries(
            std::slice::from_ref(&lib),
            "`FB_INTEGRALS_ABI_VERSION` is 5",
            build
        ),
        [] as [String; 0]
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

/// The cases of `sources` behind the switch a function named `reader`
/// reads, `FREE_BREAKFAST_` and that name in capitals: each function that
/// calls `reader()`, as `path::name`; and each place outside a function
/// named `reader` that reads the switch.
fn cases_behind(
    sources: &[(String, String)],
    reader: &str,
) -> (BTreeSet<(String, String)>, Vec<String>) {
    let call = format!("{reader}()");
    let variable = format!("FREE_BREAKFAST_{}", reader.to_uppercase());
    let quoted = format!("\"{variable}\"");
    let mut cases = BTreeSet::new();
    let mut stray = Vec::new();
    for (path, text) in sources {
        let code = code_only(text);
        let items = fn_items(&code);
        for (at, _) in code.match_indices(&call) {
            if at > 0 && is_ident(code.as_bytes()[at - 1]) || code[..at].ends_with("fn ") {
                continue;
            }
            if let Some(name) = enclosing_fn(&items, at) {
                cases.insert((path.clone(), name.to_owned()));
            }
        }
        let literal = without_comments(text);
        for (at, _) in literal.match_indices(&quoted) {
            if enclosing_fn(&items, at) != Some(reader) {
                let line = text[..at].lines().count();
                stray.push(format!(
                    "{path}:{line}: reads {variable} outside `{reader}`"
                ));
            }
        }
    }
    (cases, stray)
}

/// The slow cases of `sources`: each function that calls `fast_tests()`,
/// as `path::name`; and each place outside a function named `fast_tests`
/// that reads the switch.
fn slow_cases(sources: &[(String, String)]) -> (BTreeSet<(String, String)>, Vec<String>) {
    cases_behind(sources, "fast_tests")
}

/// The heavy cases of `sources`, as [`slow_cases`]: each function that
/// calls `heavy_tests()`, and each stray read of its switch.
fn heavy_cases(sources: &[(String, String)]) -> (BTreeSet<(String, String)>, Vec<String>) {
    cases_behind(sources, "heavy_tests")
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

/// Each way `cases`, the functions of the tree that call `reader()`, and
/// those the list of testing.md's section `heading` (`list`) names
/// disagree: a case the section does not list, and a listed name no case
/// carries.
fn check_listed(
    cases: &BTreeSet<(String, String)>,
    list: &str,
    reader: &str,
    heading: &str,
) -> Vec<String> {
    let listed = listed_slow_cases(list);
    let found: BTreeSet<&str> = cases.iter().map(|(_, name)| name.as_str()).collect();
    let mut failures = Vec::new();
    for (path, name) in cases {
        if !listed.contains(name.as_str()) {
            failures.push(format!(
                "{path}: `{name}` calls `{reader}()`, and testing.md, \"{heading}\", does not list it"
            ));
        }
    }
    for name in listed.difference(&found) {
        failures.push(format!(
            "testing.md, \"{heading}\", lists `{name}`, and no function calling `{reader}()` has that name"
        ));
    }
    failures
}

/// Each way the slow cases of the tree and those `slow` lists disagree
/// ([`check_listed`]).
fn check_slow_cases(cases: &BTreeSet<(String, String)>, slow: &str) -> Vec<String> {
    check_listed(cases, slow, "fast_tests", "Slow cases")
}

/// Each way the heavy cases of the tree and those `heavy` lists disagree
/// ([`check_listed`]); its list is "Slow cases"' shape, a line a file,
/// with no representatives, and the section ends with it: a backticked
/// identifier after the last item would read as a case of its file.
fn check_heavy_cases(cases: &BTreeSet<(String, String)>, heavy: &str) -> Vec<String> {
    check_listed(cases, heavy, "heavy_tests", "Heavy cases")
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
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
    assert_eq!(check_slow_cases(&cases, listed), [] as [String; 0]);
    let failures = check_slow_cases(
        &cases,
        "named here: - `t.rs`: `quick`; representatives `slow`. - `u.rs`: `gone`.",
    );
    assert_eq!(failures.len(), 3, "{failures:#?}");
    assert!(failures[0].contains("`slow` calls"), "{}", failures[0]);
    assert!(failures[1].contains("lists `gone`"), "{}", failures[1]);
    assert!(failures[2].contains("lists `quick`"), "{}", failures[2]);
}

#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn testing_names_every_heavy_case() {
    let root = workspace_root();
    let doc = std::fs::read_to_string(root.join("docs/testing.md")).unwrap();
    let (cases, mut failures) = heavy_cases(&workspace_sources());
    assert!(!cases.is_empty(), "the scan found no heavy case");
    failures.extend(check_heavy_cases(&cases, &section(&doc, "Heavy cases")));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_heavy_case_is_found_and_a_stray_read_fails() {
    let src = "fn heavy_tests() -> bool {\n    std::env::var(\"FREE_BREAKFAST_HEAVY_TESTS\").is_ok()\n}\n\
               // heavy_tests() in a comment\n\
               fn heavy() {\n    if fast_tests() || !heavy_tests() {\n        return;\n    }\n}\n\
               fn slow() {\n    if fast_tests() {\n        return;\n    }\n}\n\
               fn sneaky() {\n    let _ = std::env::var(\"FREE_BREAKFAST_HEAVY_TESTS\");\n}\n";
    let sources = [("t.rs".to_owned(), src.to_owned())];
    let (cases, stray) = heavy_cases(&sources);
    assert_eq!(
        cases.into_iter().map(|(_, n)| n).collect::<Vec<_>>(),
        ["heavy"]
    );
    assert_eq!(stray.len(), 1, "{stray:#?}");
    assert!(stray[0].starts_with("t.rs:16:"), "{}", stray[0]);
    // A heavy case calls `fast_tests()` too, so it is a slow case as well.
    let (slow, _) = slow_cases(&sources);
    assert_eq!(
        slow.into_iter().map(|(_, n)| n).collect::<Vec<_>>(),
        ["heavy", "slow"]
    );
}

#[test]
fn an_unlisted_heavy_case_or_a_listed_name_with_no_heavy_case_fails() {
    let cases: BTreeSet<_> = [("t.rs".to_owned(), "heavy".to_owned())].into();
    let listed = "every heavy case is named here: - `t.rs`: `heavy`.";
    assert_eq!(check_heavy_cases(&cases, listed), [] as [String; 0]);
    let failures = check_heavy_cases(&cases, "named here: - `t.rs`: `slow`. - `u.rs`: `gone`.");
    assert_eq!(failures.len(), 3, "{failures:#?}");
    assert!(
        failures[0].contains("`heavy` calls `heavy_tests()`"),
        "{}",
        failures[0]
    );
    assert!(
        failures[1].contains("\"Heavy cases\", lists `gone`"),
        "{}",
        failures[1]
    );
    assert!(failures[2].contains("lists `slow`"), "{}", failures[2]);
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

/// The members [`CRATES_DOC`]'s "What is here" names in its prose and
/// gives no row: the checks of the tree's text, which port nothing.
const ROWLESS: [&str; 1] = ["fb-doc-check"];

/// The first segment of the path that opens each row's first cell in
/// `section` (`fb_core_gpu` of `fb_core_gpu::device`).
fn row_crates(section: &str) -> BTreeSet<&str> {
    section
        .lines()
        .filter_map(|row| {
            let first = row.strip_prefix("| ")?.split(" | ").next()?;
            let path = *backticked(first).first()?;
            let krate = path.split("::").next()?;
            (!krate.is_empty() && krate.bytes().all(is_ident)).then_some(krate)
        })
        .collect()
}

/// The members of `members` (package names) that no row of `section`
/// opens with, but [`ROWLESS`]'s.
fn rowless_members<'m>(section: &str, members: &[&'m str]) -> Vec<&'m str> {
    let rows = row_crates(section);
    members
        .iter()
        .copied()
        .filter(|m| !ROWLESS.contains(m) && !rows.contains(m.replace('-', "_").as_str()))
        .collect()
}

#[test]
fn every_member_has_a_row() {
    let names: Vec<&str> = package_graph()
        .workspace()
        .iter()
        .map(|p| p.name())
        .collect();
    let missing = rowless_members(&crates_rows(), &names);
    assert!(
        missing.is_empty(),
        "{CRATES_DOC}, \"What is here\": no area file has a row for {missing:?}"
    );
    let index = &split_doc("crates")[0].1;
    for name in ROWLESS {
        assert!(
            index.contains(&format!("`{name}`")),
            "{CRATES_DOC} does not name `{name}`"
        );
    }
}

/// The negative control: a member whose row is gone, or whose row names
/// another crate, fails; a module row holds its crate.
#[test]
fn a_member_with_no_row_fails() {
    let section = "| Crate or module | What |\n|---|---|\n\
                   | `fb_a::module` | a module |\n\
                   | `fb_b`, the `b` binary | a crate |\n";
    assert_eq!(
        rowless_members(section, &["fb-a", "fb-b", "fb-doc-check"]),
        [] as [&str; 0]
    );
    assert_eq!(rowless_members(section, &["fb-a", "fb-c"]), ["fb-c"]);
    let renamed = section.replace("`fb_b`", "`fb_bb`");
    assert_eq!(rowless_members(&renamed, &["fb-b"]), ["fb-b"]);
}

/// `items`' reading of a crate's text, on a crate written here, whose
/// `pub use`s the tree's own do not all take: a nested group, a rename, a
/// `self` leaf, a `super` and a `crate` prefix and a glob, all through
/// inline modules: [`items::resolves`] follows each
/// name a module brings in, under the name it is brought in by, to its
/// item.
#[test]
fn resolves_follows_groups_renames_self_super_and_globs() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("items_synthetic");
    std::fs::create_dir_all(&dir).unwrap();
    let lib = dir.join("lib.rs");
    std::fs::write(
        &lib,
        "pub mod inner {\n\
         \x20   pub fn a() {}\n\
         \x20   pub(crate) fn private() {}\n\
         \x20   pub fn d() {}\n\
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
    for path in [
        &["synthetic", "outer", "renamed"][..],
        &["synthetic", "outer", "me", "nested", "b"],
        &["synthetic", "outer", "a"],
        &["synthetic", "outer", "d"],
    ] {
        assert!(items::resolves(path, &crates), "{path:?}");
    }
    assert!(!items::resolves(&["synthetic", "outer", "c"], &crates));
    assert!(!items::resolves(&["synthetic", "absent", "a"], &crates));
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
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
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
    assert_eq!(check_ring_list(&holders, listed), [] as [String; 0]);
    let failures = check_ring_list(&holders, "`fb_x::Phase::run` and `fb_y::download`");
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures[0].contains("`fb_x::Phase::run_share`"),
        "{}",
        failures[0]
    );
}
