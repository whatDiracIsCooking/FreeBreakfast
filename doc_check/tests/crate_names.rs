//! A member's name follows from its directory (`docs/crates.md`, "How a
//! crate is named"). It reads the package graph
//! ([`fb_doc_check::graph::read_graph`]) and fails when a member's name is
//! not the one [`expected`] gives its directory or its area's directory
//! spells a suffix, when a `-host` member
//! reaches a library, a `-sys` member declares no `links` or stands beside
//! a GPU crate that declares one, or an area's GPU crate reaches no
//! library, and when an entry of [`EXCEPTIONS`] names no member, the wrong
//! directory, or a member the rule already fits ([`check_names`]).
//!
//! Tier 3: it runs `cargo metadata`, and links nothing.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use fb_doc_check::graph::{Graph, read_graph};

/// The prefix of every member's name.
const PREFIX: &str = "fb-";

/// Why `fb-core` and `fb-core-gpu` keep their names.
const CORE: &str = "core is host-primary: the logger, the error value and the primitives every \
                    member reads are the area's main crate, so the unsuffixed name is the \
                    link-free one and the GPU crate carries the suffix";

/// The members the rule does not name, each with its directory and the
/// reason it is left as it is. [`check_names`] fails an entry for no
/// member, one whose directory is not the member's, and one the rule fits.
const EXCEPTIONS: &[(&str, &str, &str)] = &[
    ("fb-core", "core/host", CORE),
    ("fb-core-gpu", "core/gpu", CORE),
    (
        "fb-kernel-abi",
        "core/kernel_abi",
        "a third crate of core, neither its host crate nor its GPU one: it lies under `core/` \
         because `core/` is self-contained, and is named for what it holds",
    ),
    (
        "fb-tools-stamps",
        "tools/stamps",
        "the one crate under `tools/`, the Python tooling tree, which is no area: it is named \
         by its path, the generators' binaries over `fb-stamps`",
    ),
];

/// A member's form, by the last component of a two-component directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// `<area>`, a flat directory: the area's one crate, unsuffixed.
    Flat,
    /// `<area>/gpu`: the area's GPU crate, unsuffixed.
    Gpu,
    /// `<area>/host`: the area's link-free crate, `-host`.
    Host,
    /// `<area>/sys`: the area's FFI crate, `-sys`.
    Sys,
}

/// The name the rule gives the member in `dir`, a directory relative to
/// the workspace root, with its [`Form`]; `None` for a directory the rule
/// has no form for. An area's `_` is the name's `-`.
fn expected(dir: &str) -> Option<(String, Form)> {
    let (area, form) = match dir.split('/').collect::<Vec<_>>()[..] {
        [area] => (area, Form::Flat),
        [area, "gpu"] => (area, Form::Gpu),
        [area, "host"] => (area, Form::Host),
        [area, "sys"] => (area, Form::Sys),
        _ => return None,
    };
    let suffix = match form {
        Form::Flat | Form::Gpu => "",
        Form::Host => "-host",
        Form::Sys => "-sys",
    };
    Some((format!("{PREFIX}{}{suffix}", area.replace('_', "-")), form))
}

/// Whether `name` declares `links` or reaches a package that does.
fn links(g: &Graph, name: &str) -> bool {
    g.linking.iter().any(|l| g.path(name, l).is_some())
}

/// The rule's failures over `g`, each naming its crate.
fn check_names(g: &Graph, exceptions: &[(&str, &str, &str)]) -> Vec<String> {
    let mut failures = Vec::new();
    for (name, dir, _) in exceptions {
        match g.members.get(*name) {
            None => failures.push(format!("{name}: excepted, and no member")),
            Some((at, _)) if at != dir => failures.push(format!(
                "{name}: excepted at {dir}/, and the member is in {at}/"
            )),
            Some(_) if expected(dir).is_some_and(|(n, _)| n == *name) => failures.push(format!(
                "{name}: excepted, and the rule already names the member in {dir}/ so"
            )),
            Some(_) => {}
        }
    }
    for (name, (dir, declares)) in &g.members {
        if !name.starts_with(PREFIX) {
            failures.push(format!("{name} ({dir}/): a member's name begins {PREFIX}"));
        }
        if exceptions.iter().any(|(n, _, _)| n == name) {
            continue;
        }
        let Some((want, form)) = expected(dir) else {
            failures.push(format!(
                "{name} ({dir}/): a member's directory is <area>, <area>/gpu, <area>/host or \
                 <area>/sys"
            ));
            continue;
        };
        let area = dir.split('/').next().unwrap_or(dir);
        if ["_gpu", "_host", "_sys"].iter().any(|s| area.ends_with(s)) {
            failures.push(format!(
                "{name} ({dir}/): an area's directory ends in no _gpu, _host or _sys: the form \
                 is a directory under it"
            ));
            continue;
        }
        if *name != want {
            failures.push(format!(
                "{name} ({dir}/): the member in {dir}/ is named {want}"
            ));
            continue;
        }
        match form {
            Form::Flat => {}
            Form::Gpu if !links(g, name) => failures.push(format!(
                "{name} ({dir}/): an area's GPU crate reaches a library, and this one reaches \
                 none; a link-free crate is {name}-host in <area>/host"
            )),
            Form::Host if links(g, name) => failures.push(format!(
                "{name} ({dir}/): a -host crate is link-free, and this one reaches a library"
            )),
            Form::Sys if !declares => failures.push(format!(
                "{name} ({dir}/): a -sys crate declares `links`, and this one does not"
            )),
            Form::Sys => {
                let gpu = name.trim_end_matches("-sys");
                if g.members.get(gpu).is_some_and(|(_, declares)| *declares) {
                    failures.push(format!(
                        "{name} ({dir}/): a -sys crate holds its area's FFI, and {gpu} declares \
                         `links` too"
                    ));
                }
            }
            Form::Gpu | Form::Host => {}
        }
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn every_member_is_named_for_its_directory() {
    let failures = check_names(read_graph(), EXCEPTIONS);
    assert!(
        failures.is_empty(),
        "a member's name follows from its directory (docs/crates.md, \"How a crate is \
         named\"): rename the crate or move it, or except it by name in EXCEPTIONS with its \
         reason\n{}",
        failures.join("\n")
    );
}

/// A fake tree the rule holds of: an area with all three forms, an area
/// with a lone `gpu/` leaf whose crate declares `links` itself, a flat
/// link-free area whose directory has an `_`, a flat one that links, and
/// the core pair, excepted; `wwr-sys` and `log` are no members.
fn named_graph() -> Graph {
    let mut g = Graph::fake(
        &[
            ("log", &[]),
            ("wwr-sys", &[]),
            ("fb-core", &["log"]),
            ("fb-core-gpu", &["fb-core", "wwr-sys"]),
            ("fb-two-words", &["fb-core"]),
            ("fb-ints-host", &["fb-two-words"]),
            ("fb-ints-sys", &["fb-core-gpu"]),
            ("fb-ints", &["fb-ints-sys", "fb-two-words"]),
            ("fb-lone", &["fb-core-gpu"]),
            ("fb-top", &["fb-ints", "fb-ints-host", "fb-lone"]),
        ],
        &["log", "wwr-sys"],
    );
    for (name, dir) in [
        ("fb-core", "core/host"),
        ("fb-core-gpu", "core/gpu"),
        ("fb-two-words", "two_words"),
        ("fb-ints-host", "ints/host"),
        ("fb-ints-sys", "ints/sys"),
        ("fb-ints", "ints/gpu"),
        ("fb-lone", "lone/gpu"),
        ("fb-top", "top"),
    ] {
        g.members.get_mut(name).unwrap().0 = dir.to_owned();
    }
    g.members.get_mut("fb-lone").unwrap().1 = true;
    g.linking.insert("fb-lone".to_owned());
    g
}

/// [`named_graph`]'s exceptions: the core pair.
const FAKE_EXCEPTIONS: &[(&str, &str, &str)] = &[
    ("fb-core", "core/host", CORE),
    ("fb-core-gpu", "core/gpu", CORE),
];

/// [`named_graph`] with the member `name` moved to `dir`.
fn moved(name: &str, dir: &str) -> Graph {
    let mut g = named_graph();
    g.members.get_mut(name).unwrap().0 = dir.to_owned();
    g
}

/// [`named_graph`] with the package `from` renamed `to`, its directory and
/// every edge kept.
fn renamed(from: &str, to: &str) -> Graph {
    let mut g = named_graph();
    let entry = g.members.remove(from).unwrap();
    g.members.insert(to.to_owned(), entry);
    if g.linking.remove(from) {
        g.linking.insert(to.to_owned());
    }
    for edges in [&mut g.deps, &mut g.normal] {
        let own = edges.remove(from).unwrap();
        edges.insert(to.to_owned(), own);
        for deps in edges.values_mut() {
            if deps.remove(from) {
                deps.insert(to.to_owned());
            }
        }
    }
    g
}

/// The rule holds of [`named_graph`] under [`FAKE_EXCEPTIONS`].
#[test]
fn a_tree_named_by_the_rule_passes() {
    let failures = check_names(&named_graph(), FAKE_EXCEPTIONS);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The rule's negative, a name against its directory: an unsuffixed name
/// on a `host/` directory, a `-host` name on a `gpu/` one, a suffix spelled
/// in a flat directory, a name without the prefix and a directory with no form
/// each fail, naming the crate.
#[test]
fn a_name_that_does_not_follow_its_directory_fails() {
    for (g, want) in [
        (
            renamed("fb-ints-host", "fb-other"),
            "fb-other (ints/host/): the member in ints/host/ is named fb-ints-host",
        ),
        (
            moved("fb-two-words", "two_words/host"),
            "fb-two-words (two_words/host/): the member in two_words/host/ is named \
             fb-two-words-host",
        ),
        (
            moved("fb-ints-host", "other/gpu"),
            "fb-ints-host (other/gpu/): the member in other/gpu/ is named fb-other",
        ),
        (
            moved("fb-ints-sys", "ints_sys"),
            "fb-ints-sys (ints_sys/): an area's directory ends in no _gpu, _host or _sys: the \
             form is a directory under it",
        ),
        (
            moved("fb-lone", "lone/kernels"),
            "fb-lone (lone/kernels/): a member's directory is <area>, <area>/gpu, <area>/host \
             or <area>/sys",
        ),
    ] {
        let failures = check_names(&g, FAKE_EXCEPTIONS);
        assert_eq!(failures, [want]);
    }
    let g = renamed("fb-top", "top");
    assert_eq!(
        check_names(&g, FAKE_EXCEPTIONS),
        [
            "top (top/): a member's name begins fb-",
            "top (top/): the member in top/ is named fb-top"
        ]
    );
}

/// The rule's negative, a name against its footprint: a `-host` crate that
/// reaches a library, a GPU crate that reaches none, a `-sys` crate with
/// no `links` and one beside a GPU crate that declares `links` each fail.
#[test]
fn a_suffix_that_does_not_match_the_footprint_fails() {
    let mut g = named_graph();
    for edges in [&mut g.deps, &mut g.normal] {
        let deps = edges.get_mut("fb-ints-host").unwrap();
        deps.insert("fb-core-gpu".to_owned());
    }
    assert_eq!(
        check_names(&g, FAKE_EXCEPTIONS),
        ["fb-ints-host (ints/host/): a -host crate is link-free, and this one reaches a library"]
    );

    let g = moved("fb-two-words", "two_words/gpu");
    assert_eq!(
        check_names(&g, FAKE_EXCEPTIONS),
        [
            "fb-two-words (two_words/gpu/): an area's GPU crate reaches a library, and this one \
             reaches none; a link-free crate is fb-two-words-host in <area>/host"
        ]
    );

    let mut g = named_graph();
    g.members.get_mut("fb-ints-sys").unwrap().1 = false;
    assert_eq!(
        check_names(&g, FAKE_EXCEPTIONS),
        ["fb-ints-sys (ints/sys/): a -sys crate declares `links`, and this one does not"]
    );

    let mut g = named_graph();
    g.members.get_mut("fb-ints").unwrap().1 = true;
    assert_eq!(
        check_names(&g, FAKE_EXCEPTIONS),
        [
            "fb-ints-sys (ints/sys/): a -sys crate holds its area's FFI, and fb-ints declares \
             `links` too"
        ]
    );
}

/// An exception is one member at one directory: without the core pair's
/// entries both members fail, and an entry for no member, for the wrong
/// directory, or for a member the rule already names each fail.
#[test]
fn an_exception_is_needed_and_exact() {
    assert_eq!(
        check_names(&named_graph(), &[]),
        [
            "fb-core (core/host/): the member in core/host/ is named fb-core-host",
            "fb-core-gpu (core/gpu/): the member in core/gpu/ is named fb-core"
        ]
    );
    for (entry, want) in [
        (("fb-gone", "gone", ""), "fb-gone: excepted, and no member"),
        (
            ("fb-lone", "lone", ""),
            "fb-lone: excepted at lone/, and the member is in lone/gpu/",
        ),
        (
            ("fb-lone", "lone/gpu", ""),
            "fb-lone: excepted, and the rule already names the member in lone/gpu/ so",
        ),
    ] {
        let exceptions = [FAKE_EXCEPTIONS[0], FAKE_EXCEPTIONS[1], entry];
        assert_eq!(check_names(&named_graph(), &exceptions), [want]);
    }
}
