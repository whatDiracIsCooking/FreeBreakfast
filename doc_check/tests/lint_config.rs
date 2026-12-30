//! The clippy bans the rules lean on are configured, so a gate's clippy
//! `-D warnings` fails the code they name:
//!
//! - **Nothing large is allocated on the plain heap in a step's body**
//!   (`docs/memory.md`, "The budget"): `steps/clippy.toml`, which clippy
//!   reads for `fb-steps` in place of `clippy.toml`, bans `vec!` and
//!   the presized and growing `Vec` and `String` calls ([`HEAP_GROWERS`]),
//!   and holds every entry of `clippy.toml` besides, so the
//!   workspace's bans reach `fb-steps` too; `disallowed_macros` and
//!   `disallowed_methods` are denied workspace-wide, and `fb-steps` takes
//!   the workspace's lints. `integrals/gpu/clippy.toml` is held the
//!   same way for `fb-integrals`, whose ERI manager a step's body calls
//!   into, `scf/gpu/clippy.toml` for `fb-scf`, whose loop the `scf`
//!   step's body runs, `orbital_opt/gpu/clippy.toml` for
//!   `fb-orbital-opt`, whose GDM that loop drives, and
//!   `mp2/gpu/clippy.toml` for `fb-mp2`, whose pair phase a step's body
//!   runs, `ci/gpu/clippy.toml` for `fb-ci`, whose sigma it runs, and
//!   `cc/gpu/clippy.toml` for `fb-cc`, whose CCSD phases it runs
//!   ([`STEP_CRATES`]).
//! - **Device, pinned and budgeted heap memory are allocated only in
//!   `mem_budget`** (`docs/memory.md`, "The budget"), and **a task has no
//!   internal host sync** (`docs/programming_model.md`, "Granularity"):
//!   `clippy.toml` bans the raw `wwr-sys` allocators and the
//!   step layer's syncs ([`WORKSPACE_BANS`]), each allowed site an `allow` with
//!   its reason.
//! - **Every banned path names an item**, since clippy drops an entry
//!   whose path resolves to nothing without a word, so a crate renamed
//!   under a ban switches it off (`docs/programming_model.md`,
//!   "Capabilities are enforced by lints"): each path of every
//!   `clippy.toml`'s `disallowed-*` lists is found in its crate's sources,
//!   a workspace member's or a path dependency's ([`resolves`]), or is a
//!   std item `rustc` resolves ([`std_item`]).
//! - **The shape thresholds are stated, and one set of them**
//!   (`docs/style.md`, "A function's shape"): every `clippy.toml` sets the
//!   three of [`SHAPE_THRESHOLDS`], since a member's own is read in place of
//!   the root's and a key it left out would be clippy's default.
//! - **The format is stated, not rustfmt's by omission**: `rustfmt.toml`
//!   sets `max_width`, and `style_edition` to the workspace's edition.
//! - **A narrowing cast is checked** (`docs/style.md`, "Narrowing casts"):
//!   the workspace denies the three cast lints ([`CAST_LINTS`]), and
//!   outside test code nothing suppresses one over a whole crate or module
//!   but the crate roots not yet converted ([`UNCONVERTED_CASTS`]), a list
//!   that only shrinks.
//! - **A doc comment opens with one sentence that stands alone**
//!   (`docs/style.md`, "A doc comment's first paragraph"): clippy's
//!   `too_long_first_doc_paragraph` is denied workspace-wide, and the one
//!   suppression of it a member may carry is a crate-root `#![expect]`, in
//!   exactly the members of [`OPENINGS_NOT_CONVERTED`], a list that only
//!   shrinks; a generated `bindings` module's is the other
//!   ([`GENERATED_BINDINGS`]).
//! - **Non-test code does not unwrap, print, compare floats unsaid or
//!   panic where it returns a `Result`** (`docs/style.md`, "What non-test
//!   code never does"): the workspace denies [`NON_TEST_LINTS`], every
//!   `clippy.toml` sets the four keys of [`TEST_KEYS`] that leave test
//!   code its unwraps, prints and panics, and outside test code nothing
//!   suppresses one of the lints over a whole crate or module but the test
//!   support of [`TEST_SUPPORT`].
//!
//! Tier 3: it reads files and nothing else. That a banned call fails
//! clippy is clippy's; this holds the lists and the lint levels.

#![expect(
    clippy::unwrap_used,
    clippy::let_underscore_must_use,
    reason = "a test binary"
)]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fb_doc_check::items::{self, Crates, crates};
use fb_doc_check::{
    attributes, code_only, is_test_path, test_modules, words, workspace_members, workspace_root,
    workspace_sources,
};

/// The crates whose code runs inside a step's body, each with a
/// `clippy.toml` of its own: its directory and its package.
const STEP_CRATES: &[(&str, &str)] = &[
    ("steps", "fb-steps"),
    ("integrals/gpu", "fb-integrals"),
    ("scf/gpu", "fb-scf"),
    ("orbital_opt/gpu", "fb-orbital-opt"),
    ("mp2/gpu", "fb-mp2"),
    ("ci/gpu", "fb-ci"),
    ("cc/gpu", "fb-cc"),
    ("mcscf/gpu", "fb-mcscf"),
    ("mrpt/gpu", "fb-mrpt"),
];

/// What a step crate's `clippy.toml` bans beyond the workspace's: macros,
/// then methods.
const HEAP_GROWERS: (&[&str], &[&str]) = (
    &["std::vec"],
    &[
        "std::vec::Vec::with_capacity",
        "std::vec::Vec::reserve",
        "std::vec::Vec::reserve_exact",
        "std::vec::Vec::resize",
        "std::vec::Vec::extend_from_slice",
        "std::string::String::with_capacity",
    ],
);

/// What `clippy.toml` must ban, beside its older entries.
const WORKSPACE_BANS: &[&str] = &[
    "fb_core_gpu::device::Stream::sync",
    "fb_core_gpu::device::Pending::sync",
    "fb_core_gpu::device::Event::sync",
    "wwr_sys::wwr_malloc",
    "wwr_sys::wwr_malloc_async",
    "wwr_sys::wwr_malloc_from_pool_async",
    "wwr_sys::wwr_malloc_pitch",
    "wwr_sys::wwr_malloc_array",
    "wwr_sys::wwr_host_alloc",
    "wwr_sys::wwr_host_register",
];

fn toml_at(path: &str) -> toml::Table {
    let text = std::fs::read_to_string(workspace_root().join(path))
        .unwrap_or_else(|e| panic!("{path}: {e}"));
    text.parse().unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The `path` of every entry of `key` in `config`, each with a reason.
fn banned(config: &toml::Table, key: &str, file: &str) -> BTreeSet<String> {
    let Some(entries) = config.get(key).and_then(toml::Value::as_array) else {
        return BTreeSet::new();
    };
    entries
        .iter()
        .map(|entry| {
            let path = entry.get("path").and_then(toml::Value::as_str);
            let reason = entry.get("reason").and_then(toml::Value::as_str);
            match (path, reason) {
                (Some(path), Some(reason)) if !reason.is_empty() => path.to_owned(),
                _ => panic!("{file}: an entry of {key} without a path and a reason: {entry}"),
            }
        })
        .collect()
}

#[test]
fn the_steps_ban_the_plain_heap_and_keep_every_workspace_ban() {
    let workspace = toml_at("clippy.toml");
    for &(dir, package) in STEP_CRATES {
        let file = format!("{dir}/clippy.toml");
        let own = toml_at(&file);
        let methods = banned(&own, "disallowed-methods", &file);
        let missing: Vec<_> = banned(&workspace, "disallowed-methods", "clippy.toml")
            .into_iter()
            .chain(HEAP_GROWERS.1.iter().map(|&m| m.to_owned()))
            .filter(|m| !methods.contains(m))
            .collect();
        assert!(
            missing.is_empty(),
            "{file} does not ban {missing:?}: it replaces clippy.toml for {package}"
        );
        let macros = banned(&own, "disallowed-macros", &file);
        for &m in HEAP_GROWERS.0 {
            assert!(macros.contains(m), "{file} does not ban {m}!");
        }
        let lints = toml_at(&format!("{dir}/Cargo.toml"))
            .get("lints")
            .and_then(|l| l.get("workspace"))
            .and_then(toml::Value::as_bool);
        assert_eq!(lints, Some(true), "{package} takes the workspace's lints");
    }

    let manifest = toml_at("Cargo.toml");
    for lint in ["disallowed_macros", "disallowed_methods"] {
        let level = manifest
            .get("workspace")
            .and_then(|w| w.get("lints"))
            .and_then(|l| l.get("clippy"))
            .and_then(|c| c.get(lint))
            .and_then(toml::Value::as_str);
        assert_eq!(level, Some("deny"), "the workspace's clippy::{lint}");
    }
}

#[test]
fn the_workspace_bans_the_raw_allocators_and_the_v004_syncs() {
    let methods = banned(&toml_at("clippy.toml"), "disallowed-methods", "clippy.toml");
    let missing: Vec<_> = WORKSPACE_BANS
        .iter()
        .filter(|m| !methods.contains(**m))
        .collect();
    assert!(missing.is_empty(), "clippy.toml does not ban {missing:?}");
}

/// The keys of clippy's three shape lints, and the value each has in every
/// `clippy.toml`.
const SHAPE_THRESHOLDS: [(&str, i64); 3] = [
    ("too-many-lines-threshold", 100),
    ("too-many-arguments-threshold", 7),
    ("type-complexity-threshold", 250),
];

#[test]
fn every_clippy_toml_states_the_same_shape_thresholds() {
    let files = clippy_tomls();
    assert!(files.len() > STEP_CRATES.len(), "clippy.tomls: {files:?}");
    for file in files {
        let config = toml_at(&file);
        for (key, value) in SHAPE_THRESHOLDS {
            let stated = config.get(key).and_then(toml::Value::as_integer);
            assert_eq!(stated, Some(value), "{file}'s {key}");
        }
    }
    let manifest = toml_at("Cargo.toml");
    let level = &manifest["workspace"]["lints"]["clippy"]["too_many_lines"];
    assert_eq!(level.as_str(), Some("deny"), "clippy::too_many_lines");
}

#[test]
fn rustfmt_states_the_width_and_the_style_edition() {
    let rustfmt = toml_at("rustfmt.toml");
    let width = rustfmt.get("max_width").and_then(toml::Value::as_integer);
    assert_eq!(width, Some(100), "rustfmt.toml's max_width");
    let manifest = toml_at("Cargo.toml");
    let edition = manifest
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("edition"));
    assert!(edition.is_some(), "the workspace's edition");
    assert_eq!(
        rustfmt.get("style_edition"),
        edition,
        "rustfmt.toml's style_edition is the workspace's edition"
    );
}

/// The clippy lints that name a narrowing or sign-changing integer cast.
const CAST_LINTS: [&str; 3] = [
    "cast_possible_truncation",
    "cast_possible_wrap",
    "cast_sign_loss",
];

/// The crate roots whose casts are not yet converted, in path order, each
/// under one `#![expect]` of the [`CAST_LINTS`] that fire in it. It may
/// only shrink.
const UNCONVERTED_CASTS: &[&str] = &[];

/// Whether `source` suppresses one of `lints` over a whole crate or module
/// outside its test modules: by an inner attribute, or by one on a `mod`.
fn suppresses_widely(source: &str, lints: &[&str]) -> bool {
    let code = code_only(source);
    let tests = test_modules(&code);
    let attrs = attributes(&code);
    attrs.iter().enumerate().any(|(k, a)| {
        if !words(&code[a.start..a.end])
            .iter()
            .any(|(_, w)| lints.contains(w))
            || tests.iter().any(|&(s, e)| s <= a.start && a.start < e)
        {
            return false;
        }
        // The item it is on, past the attributes that follow it.
        let mut item = a.end;
        for next in &attrs[k + 1..] {
            if !code[item..next.start].trim().is_empty() {
                break;
            }
            item = next.end;
        }
        let head = code[item..].split(['{', ';', '=']).next().unwrap_or("");
        a.inner || words(head).iter().any(|(_, w)| *w == "mod")
    })
}

/// Each departure of `files` (a path from the root and its text) from
/// `listed`, the only files that may suppress a cast lint widely and that
/// must.
fn cast_failures(files: &[(String, String)], listed: &[&str]) -> Vec<String> {
    let wide: BTreeSet<&str> = files
        .iter()
        .filter(|(path, text)| !is_test_path(path) && suppresses_widely(text, &CAST_LINTS))
        .map(|(path, _)| path.as_str())
        .collect();
    let listed: BTreeSet<&str> = listed.iter().copied().collect();
    let unlisted = wide.difference(&listed).map(|p| {
        format!("{p} suppresses a cast lint over a crate or module: convert its casts instead")
    });
    let done = listed.difference(&wide).map(|p| {
        format!("{p} no longer suppresses the cast lints: drop it from UNCONVERTED_CASTS")
    });
    unlisted.chain(done).collect()
}

/// The workspace denies the cast lints, and only the listed crate roots
/// still suppress them.
#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn only_the_listed_crate_roots_suppress_the_cast_lints() {
    let manifest = toml_at("Cargo.toml");
    for lint in CAST_LINTS {
        let level = manifest["workspace"]["lints"]["clippy"].get(lint);
        let level = level.and_then(toml::Value::as_str);
        assert_eq!(level, Some("deny"), "the workspace's clippy::{lint}");
    }
    assert!(UNCONVERTED_CASTS.is_sorted(), "in path order");
    let failures = cast_failures(&workspace_sources(), UNCONVERTED_CASTS);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The negative control: an unlisted crate root's `#![expect]`, an
/// `#[expect]` on a module and a listed root without one each fail; one on
/// a statement, in a test module or in a test's file does not.
#[test]
fn an_unlisted_crate_roots_cast_expect_is_found() {
    let expect = r#"[expect(clippy::cast_sign_loss, reason = "r")]"#;
    let file = |path: &str, text: String| (path.to_owned(), text);
    let files = [
        file("a/src/lib.rs", format!("//! A.\n#!{expect}\nfn f() {{}}\n")),
        file("b/src/lib.rs", format!("#{expect}\npub(crate) mod m;\n")),
        file("c/src/lib.rs", "fn f() {}\n".to_owned()),
        file("d/src/lib.rs", format!("#!{expect}\n")),
        file(
            "e/src/lib.rs",
            format!(
                "fn f(n: i32) {{\n#{expect}\nlet n = n as usize;\n}}\n\
                 #[cfg(test)]\n#{expect}\nmod tests {{}}\n"
            ),
        ),
        file("e/src/tests.rs", format!("#!{expect}\n")),
        file("e/tests/device.rs", format!("#!{expect}\n")),
    ];
    let failures = cast_failures(&files, &["c/src/lib.rs", "d/src/lib.rs"]);
    let named: Vec<&str> = failures
        .iter()
        .filter_map(|f| f.split(' ').next())
        .collect();
    assert_eq!(
        named,
        ["a/src/lib.rs", "b/src/lib.rs", "c/src/lib.rs"],
        "{failures:#?}"
    );
}

/// The clippy lints that hold non-test code: no `unwrap`, no print, no
/// `dbg!`, no `Debug` in a format string, no float `==`, no panic in a
/// function that returns a `Result`, an `# Errors` section on a public
/// one, no must-use value dropped by `let _`, and no placeholder.
const NON_TEST_LINTS: [&str; 11] = [
    "unwrap_used",
    "print_stdout",
    "print_stderr",
    "dbg_macro",
    "use_debug",
    "float_cmp",
    "panic_in_result_fn",
    "missing_errors_doc",
    "let_underscore_must_use",
    "todo",
    "unimplemented",
];

/// The `clippy.toml` keys that leave a `#[test]` and a `#[cfg(test)]`
/// module their unwraps, prints, `dbg!`s and panics.
const TEST_KEYS: [&str; 4] = [
    "allow-unwrap-in-tests",
    "allow-print-in-tests",
    "allow-dbg-in-tests",
    "allow-panic-in-tests",
];

/// The files outside test code that suppress [`NON_TEST_LINTS`] over a
/// module, in path order: test support a feature gates into a test build.
const TEST_SUPPORT: &[&str] = &["mcscf/gpu/src/testing/mod.rs"];

/// The [`TEST_KEYS`] that `config` does not set to `true`.
fn test_keys_missing(config: &toml::Table) -> Vec<&'static str> {
    TEST_KEYS
        .into_iter()
        .filter(|key| config.get(*key).and_then(toml::Value::as_bool) != Some(true))
        .collect()
}

/// Each file of `files` (a path from the root and its text) outside test
/// code and `listed` that suppresses one of [`NON_TEST_LINTS`] over a
/// crate or module, and each of `listed` that does not.
fn non_test_failures(files: &[(String, String)], listed: &[&str]) -> Vec<String> {
    let wide: BTreeSet<&str> = files
        .iter()
        .filter(|(path, text)| !is_test_path(path) && suppresses_widely(text, &NON_TEST_LINTS))
        .map(|(path, _)| path.as_str())
        .collect();
    let listed: BTreeSet<&str> = listed.iter().copied().collect();
    let unlisted = wide.difference(&listed).map(|p| {
        format!("{p} suppresses a non-test lint over a crate or module: fix its sites instead")
    });
    let done = listed
        .difference(&wide)
        .map(|p| format!("{p} suppresses no non-test lint widely: drop it from TEST_SUPPORT"));
    unlisted.chain(done).collect()
}

/// The workspace denies the non-test lints, every `clippy.toml` sets the
/// four `-in-tests` keys, and only test code and the listed test support
/// suppress a lint widely.
#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn the_non_test_lints_are_denied_and_test_code_alone_is_left_out() {
    let manifest = toml_at("Cargo.toml");
    for lint in NON_TEST_LINTS {
        let level = manifest["workspace"]["lints"]["clippy"].get(lint);
        let level = level.and_then(toml::Value::as_str);
        assert_eq!(level, Some("deny"), "the workspace's clippy::{lint}");
    }
    let files = clippy_tomls();
    assert!(files.len() > STEP_CRATES.len(), "clippy.tomls: {files:?}");
    for file in files {
        let missing = test_keys_missing(&toml_at(&file));
        assert!(
            missing.is_empty(),
            "{file} does not set {missing:?} to true"
        );
    }
    assert!(TEST_SUPPORT.is_sorted(), "in path order");
    let failures = non_test_failures(&workspace_sources(), TEST_SUPPORT);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The negative control: a `clippy.toml` that lacks a key, or sets one to
/// `false`, is found, and so are an unlisted module's `#[expect]` and a
/// listed file without one; a test's file and a statement's are not.
#[test]
fn a_clippy_toml_without_a_test_key_and_an_unlisted_expect_are_found() {
    let all = "allow-unwrap-in-tests = true\nallow-print-in-tests = true\n\
               allow-dbg-in-tests = true\nallow-panic-in-tests = true\n";
    let parsed = |text: &str| {
        text.parse::<toml::Table>()
            .expect("the planted TOML parses")
    };
    let none = test_keys_missing(&parsed(all));
    assert!(none.is_empty(), "all four set: {none:?}");
    for key in TEST_KEYS {
        let without: String = all
            .lines()
            .filter(|l| !l.starts_with(key))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(test_keys_missing(&parsed(&without)), [key], "left out");
        let off = all.replace(&format!("{key} = true"), &format!("{key} = false"));
        assert_eq!(test_keys_missing(&parsed(&off)), [key], "set to false");
    }
    let expect = r#"[expect(clippy::unwrap_used, reason = "r")]"#;
    let file = |path: &str, text: String| (path.to_owned(), text);
    let files = [
        file("a/src/lib.rs", format!("//! A.\n#!{expect}\nfn f() {{}}\n")),
        file("b/src/lib.rs", format!("#{expect}\npub mod testing;\n")),
        file("c/src/testing.rs", "fn f() {}\n".to_owned()),
        file("d/src/testing.rs", format!("#!{expect}\n")),
        file("e/src/lib.rs", format!("#{expect}\nfn f() {{}}\n")),
        file("e/tests/host.rs", format!("#!{expect}\n")),
    ];
    let failures = non_test_failures(&files, &["c/src/testing.rs", "d/src/testing.rs"]);
    let named: Vec<&str> = failures
        .iter()
        .filter_map(|f| f.split(' ').next())
        .collect();
    assert_eq!(
        named,
        ["a/src/lib.rs", "b/src/lib.rs", "c/src/testing.rs"],
        "{failures:#?}"
    );
}

/// The lint that holds a doc comment's opening to one short paragraph.
const OPENING_LINT: &str = "clippy::too_long_first_doc_paragraph";

/// The members whose doc comments' openings are not converted yet, by
/// directory: each carries one crate-root `#![expect]` of [`OPENING_LINT`]
/// in its `src/lib.rs`, and no other member may. It only shrinks.
const OPENINGS_NOT_CONVERTED: &[&str] = &[];

/// The crate roots whose `mod bindings;` may carry an `#[expect]` of
/// [`OPENING_LINT`]: the module is generated, and its doc comments are the
/// kernel header's.
const GENERATED_BINDINGS: &[&str] = &["ci/gpu/src/lib.rs", "recipes/gpu/src/lib.rs"];

/// Each departure of `files` (a path from the root and its text) from the
/// rule: an attribute naming [`OPENING_LINT`] that is neither the crate-root
/// `#![expect]` of a member of `listed` nor a generated `bindings`
/// module's, and a member of `listed` without its crate-root `#![expect]`.
fn opening_departures(files: &[(String, String)], listed: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut found = BTreeSet::new();
    for (path, text) in files {
        let code = code_only(text);
        for attr in attributes(&code) {
            if !code[attr.start..attr.end].contains(OPENING_LINT) {
                continue;
            }
            let member = path.strip_suffix("/src/lib.rs");
            let item = code[attr.end..].split(';').next().unwrap_or("");
            if attr.inner && attr.name == "expect" && member.is_some_and(|m| listed.contains(&m)) {
                found.insert(member.unwrap_or(path).to_owned());
            } else if attr.inner || attr.name != "expect" {
                out.push(format!(
                    "{path}:{}: {OPENING_LINT} is suppressed outside the listed crate roots: \
                     rewrite the openings it hides",
                    attr.line
                ));
            } else if !(GENERATED_BINDINGS.contains(&path.as_str())
                && item.trim_end().ends_with("mod bindings"))
            {
                out.push(format!(
                    "{path}:{}: {OPENING_LINT} is expected on an item: rewrite its opening",
                    attr.line
                ));
            }
        }
    }
    for member in listed {
        if !found.contains(*member) {
            out.push(format!(
                "{member} is listed but its src/lib.rs carries no crate-root expect: drop it"
            ));
        }
    }
    out
}

#[test]
fn the_opening_lint_is_denied_and_expected_in_exactly_the_listed_members() {
    let manifest = toml_at("Cargo.toml");
    let level = &manifest["workspace"]["lints"]["clippy"]["too_long_first_doc_paragraph"];
    assert_eq!(level.as_str(), Some("deny"), "{OPENING_LINT}");
    assert!(OPENINGS_NOT_CONVERTED.is_sorted(), "the list's order");
    let members: Vec<_> = workspace_members();
    for listed in OPENINGS_NOT_CONVERTED {
        let dir = workspace_root().join(listed);
        assert!(members.contains(&dir), "{listed} is no workspace member");
    }
    let departures = opening_departures(&workspace_sources(), OPENINGS_NOT_CONVERTED).join("\n");
    assert!(departures.is_empty(), "{departures}");
}

/// The negative controls: an unlisted member's crate-root `expect`, an
/// `allow`, an item's `expect` and a listed member without one each fail,
/// and the two allowed forms pass.
#[test]
fn an_unlisted_members_crate_root_expect_fails() {
    let root = "//! A crate.\n#![expect(clippy::too_long_first_doc_paragraph, reason = \"x\")]\n";
    let file = |path: &str, text: &str| (path.to_owned(), text.to_owned());
    let listed = file("a/gpu/src/lib.rs", root);
    assert_eq!(
        opening_departures(std::slice::from_ref(&listed), &["a/gpu"]),
        [] as [String; 0]
    );

    let found = opening_departures(&[listed, file("b/src/lib.rs", root)], &["a/gpu"]);
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].starts_with("b/src/lib.rs:2: "), "{found:#?}");

    let found = opening_departures(&[file("a/gpu/src/other.rs", root)], &["a/gpu"]);
    assert_eq!(
        found.len(),
        2,
        "a module's inner expect, and none at the root: {found:#?}"
    );

    let allow = root.replace("expect", "allow");
    let found = opening_departures(&[file("a/gpu/src/lib.rs", &allow)], &["a/gpu"]);
    assert_eq!(found.len(), 2, "an allow is no expect: {found:#?}");

    let item = "#[expect(clippy::too_long_first_doc_paragraph, reason = \"x\")]\nfn f() {}\n";
    let found = opening_departures(&[file("b/src/lib.rs", item)], &[]);
    assert_eq!(found.len(), 1, "{found:#?}");
    assert!(found[0].contains("on an item"), "{found:#?}");

    let bindings = item.replace("fn f() {}", "mod bindings;");
    let generated = file(GENERATED_BINDINGS[0], &bindings);
    assert_eq!(
        opening_departures(std::slice::from_ref(&generated), &[]),
        [] as [String; 0]
    );
    let found = opening_departures(&[file("b/src/lib.rs", &bindings)], &[]);
    assert_eq!(
        found.len(),
        1,
        "bindings outside the generated list: {found:#?}"
    );
}

/// The `disallowed-*` lists whose entries are paths.
const PATH_LISTS: &[&str] = &[
    "disallowed-macros",
    "disallowed-methods",
    "disallowed-types",
];

/// Every `clippy.toml` (or `.clippy.toml`) of the workspace: its root's and
/// its members', as a path from the workspace root.
fn clippy_tomls() -> Vec<String> {
    let root = workspace_root();
    std::iter::once(root.clone())
        .chain(workspace_members())
        .flat_map(|dir| ["clippy.toml", ".clippy.toml"].map(|f| dir.join(f)))
        .filter(|f| f.is_file())
        .map(|f| f.strip_prefix(&root).unwrap().display().to_string())
        .collect()
}

/// Every path of `config`'s [`PATH_LISTS`] that [`resolves`] finds
/// nothing at, as `file: list path`.
fn unresolved(config: &toml::Table, file: &str, crates: &Crates) -> Vec<String> {
    PATH_LISTS
        .iter()
        .flat_map(|&key| banned(config, key, file).into_iter().map(move |p| (key, p)))
        .filter(|(_, path)| !resolves(path, crates))
        .map(|(key, path)| format!("{file}: {key} {path}"))
        .collect()
}

/// Clippy drops a `disallowed-*` entry whose path names nothing, silently:
/// a crate renamed under a ban switches it off with no warning.
#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn every_banned_path_names_an_item() {
    let crates = crates();
    let files = clippy_tomls();
    assert!(files.len() >= 3, "the clippy.toml files: {files:?}");
    let missing: Vec<_> = files
        .iter()
        .flat_map(|f| unresolved(&toml_at(f), f, &crates))
        .collect();
    assert!(
        missing.is_empty(),
        "paths naming nothing, which clippy ignores: {missing:#?}"
    );
}

/// The negative control: a `clippy.toml` naming what does not exist, a
/// renamed crate, module, type, method, function or std item, fails.
#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn a_banned_path_naming_nothing_is_found() {
    let fake: toml::Table = r#"
        disallowed-methods = [
          { path = "fb_core_device::Stream::sync", reason = "the crate's old name" },
          { path = "fb_core_gpu::devices::Stream::sync", reason = "no such module" },
          { path = "fb_core_gpu::device::Streams::sync", reason = "no such type" },
          { path = "fb_core_gpu::device::Stream::synchronize", reason = "no such method" },
          { path = "fb_core_gpu::device::sync", reason = "a method is not a function" },
          { path = "wwr_sys::wwr_stream_sync", reason = "no such binding" },
          { path = "std::thread::spawned", reason = "no such std item" },
          { path = "fb_core_gpu::device::Stream::sync", reason = "this one exists" },
        ]
        disallowed-types = [{ path = "fb_core_gpu::device::Steam", reason = "a typo" }]
    "#
    .parse()
    .unwrap();
    let missing = unresolved(&fake, "fake/clippy.toml", &crates());
    assert_eq!(missing.len(), 8, "{missing:#?}");
    assert!(
        missing
            .iter()
            .all(|m| !m.ends_with(" fb_core_gpu::device::Stream::sync"))
    );
}

/// The std items a `clippy.toml` may name. Each is written as a path the
/// compiler resolves, coerced to a function pointer or invoked for a macro,
/// so a std path is checked by `rustc` rather than by a list beside it; its
/// name is that path's text. A source walk of the sysroot's std would break
/// at a toolchain bump for reasons of std's own layout.
macro_rules! std_items {
    ($(fn $($f:ident)::+ : $t:ty;)* $(macro $($m:ident)::+ : $mt:ty;)*) => {{
        #[expect(
            clippy::disallowed_methods,
            clippy::type_complexity,
            reason = "named to be resolved, never called, each at its own signature"
        )]
        fn named() {
            $(let _: $t = $($f)::+;)*
            $(let _: $mt = $($m)::+![];)*
        }
        named();
        [$(stringify!($($f)::+),)* $(stringify!($($m)::+),)*]
            .map(|p: &str| p.replace(' ', ""))
    }};
}

/// Whether `path` names a std item of [`std_items!`].
fn std_item(path: &str) -> bool {
    std_items! {
        fn std::thread::spawn: fn(fn()) -> std::thread::JoinHandle<()>;
        fn std::thread::scope: fn(for<'s> fn(&'s std::thread::Scope<'s, 'static>));
        fn std::thread::Builder::spawn:
            fn(std::thread::Builder, fn()) -> std::io::Result<std::thread::JoinHandle<()>>;
        fn std::thread::Builder::spawn_scoped: fn(
            std::thread::Builder,
            &'static std::thread::Scope<'static, 'static>,
            fn(),
        ) -> std::io::Result<std::thread::ScopedJoinHandle<'static, ()>>;
        fn std::vec::Vec::with_capacity: fn(usize) -> Vec<u8>;
        fn std::vec::Vec::reserve: fn(&mut Vec<u8>, usize);
        fn std::vec::Vec::reserve_exact: fn(&mut Vec<u8>, usize);
        fn std::vec::Vec::resize: fn(&mut Vec<u8>, usize, u8);
        fn std::vec::Vec::extend_from_slice: fn(&mut Vec<u8>, &[u8]);
        fn std::string::String::with_capacity: fn(usize) -> String;
        macro std::vec: Vec<u8>;
    }
    .iter()
    .any(|p| p == path)
}

/// Whether `path` names an item: a std item of [`std_item`], or one of a
/// crate of `crates` that [`items::resolves`] finds in its sources.
fn resolves(path: &str, crates: &Crates) -> bool {
    let segs: Vec<&str> = path.split("::").collect();
    if matches!(segs[0], "std" | "core" | "alloc") {
        return std_item(path);
    }
    items::resolves(&segs, crates)
}
