//! A crate boundary needs a reason (`docs/testing.md`, "Selection: the
//! workspace graph is the selection graph"; `docs/design.md`, "What it
//! depends on, and what depends on it"). It reads the package graph
//! ([`fb_doc_check::graph::read_graph`]), the `unsafe` list of
//! `docs/programming_model.md` and the path rules of `devtools/test.py`,
//! and fails when a member has no entry in [`REASONS`], an entry names no
//! member, or an entry's claim ([`Reason`]) is not borne out by the graph,
//! the `unsafe` list or the path rules, and when two members of one
//! directory family are alike in link footprint, `unsafe` status and
//! dependents ([`check_reasons`]).
//!
//! The graph's other checks are files of their own: `umbrella.rs` (the
//! reverse-dependents bar, umbrellas, and what a crate that only logs
//! reaches), `path_rules.rs`, `unused_dependencies.rs` and
//! `thread_pools.rs`.
//!
//! Tier 3: it reads text and runs `cargo metadata`, and links nothing.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fb_doc_check::graph::{Graph, parse_rules, read_graph, read_sources};
use fb_doc_check::{holds_unsafe, unsafe_list, workspace_root};

/// Why a member is a crate of its own rather than a module of a neighbour
/// (`docs/testing.md`, "Selection: the workspace graph is the selection
/// graph"), as [`REASONS`] gives it; [`check_reasons`] holds each claim
/// against the graph or the sources. A neighbour is a member with a direct
/// edge to or from it, of any kind.
#[derive(Clone, Copy, Debug)]
enum Reason {
    /// Its link footprint: it declares `links`, or reaches a package that
    /// does ([`Graph::linking`]), and a neighbour's footprint differs.
    Links,
    /// Its `unsafe` status: it, or a top-level module of it, is on the list
    /// of `docs/programming_model.md` ("Capabilities are enforced by
    /// lints"), its sources hold `unsafe`, and a neighbour is not listed.
    Unsafe,
    /// Its dependents, over every edge as the gate selects: they differ
    /// from those of each neighbour with its link footprint, the pair left
    /// out of both sets. The sentence says how.
    Dependents(&'static str),
    /// [`Reason::Dependents`] over normal and build edges alone, neighbours
    /// included, for a pair the gate selects together whose builds differ:
    /// one side's dependents take the other as a test fixture only.
    NormalDependents(&'static str),
    /// It has no dependents and depends on no member, and a path rule of
    /// `devtools/test.py` gives it files that lie in no crate: a test-only
    /// member selected by paths of its own. Allowed for no other member.
    Paths(&'static str),
}

/// Every member's [`Reason`]. A member with no entry, an entry for no
/// member and a claim the graph or the sources do not bear out all fail.
const REASONS: &[(&str, Reason)] = &[
    (
        "fb-core",
        Reason::Dependents(
            "the logger and the error value, which every member but the two test crates \
             reaches, where each link-free neighbour has its own domain's few readers",
        ),
    ),
    ("fb-core-gpu", Reason::Links),
    (
        "fb-basis",
        Reason::NormalDependents(
            "the molecule and the shells; its normal dependents, the integrals and the \
             atomic SCF, need them without the compiled-in sets of `fb-io`, which they \
             take only as a test fixture",
        ),
    ),
    (
        "fb-io",
        Reason::NormalDependents(
            "the file formats and the compiled-in BSE sets and SAD stamps, which only the \
             two binaries build in; every other reader of a basis or a `.npy` takes them as \
             a test fixture",
        ),
    ),
    (
        "fb-kernel-abi",
        Reason::Dependents(
            "the launch statuses, read by the crates over a kernel library alone, not by \
             `fb-core`'s many readers",
        ),
    ),
    ("fb-recipes", Reason::Links),
    ("fb-mp2", Reason::Links),
    ("fb-ci", Reason::Links),
    ("fb-cc", Reason::Links),
    ("fb-mcscf", Reason::Links),
    ("fb-mrpt", Reason::Links),
    ("fb-integrals-sys", Reason::Links),
    ("fb-localization-sys", Reason::Links),
    (
        "fb-stamps",
        Reason::Dependents(
            "every per-element thing derived from an orbital basis, the atomic SCF and \
             the acCD aux shells, read by the stamp generator and the binary, not by the \
             integrals or the formats that read a basis",
        ),
    ),
    (
        "fb-tools-stamps",
        Reason::Dependents(
            "the stamp and acCD set generators, binaries nothing depends on, over crates the run reads \
             too",
        ),
    ),
    (
        "fb-integrals-host",
        Reason::Dependents(
            "the host integrals and their rayon pool, which the binary reads and the GPU \
             integrals' tests check against, over the basis crate that many read",
        ),
    ),
    ("fb-integrals", Reason::Links),
    // Beside `fb-localization-sys`, as `fb-integrals` is beside its sys
    // crate: the two differ in `unsafe` status (the sys crate's FFI is
    // listed, this crate forbids it), which the directory-family check
    // holds; its claim here is its footprint against its link-free
    // neighbour, `fb-basis`.
    ("fb-localization", Reason::Links),
    ("fb-orbital-opt", Reason::Links),
    ("fb-scf", Reason::Links),
    ("fb-steps", Reason::Links),
    (
        "fb-device-check",
        Reason::Paths("the bindings' checks, selected by `devtools/rust-bindings.py`"),
    ),
    (
        "fb-doc-check",
        Reason::Paths("the checks of the text, selected by `docs/` and the READMEs"),
    ),
];

/// A member's link footprint: whether it declares `links`, and the
/// packages declaring it that it reaches through any edge.
fn footprint(g: &Graph, name: &str) -> (bool, BTreeSet<String>) {
    let reached = g
        .linking
        .iter()
        .filter(|l| *l != name && g.path(name, l).is_some())
        .cloned()
        .collect();
    (g.linking.contains(name), reached)
}

/// The members with a direct edge of `edges` to or from `name`.
fn neighbours(
    g: &Graph,
    edges: &BTreeMap<String, BTreeSet<String>>,
    name: &str,
) -> BTreeSet<String> {
    g.members
        .keys()
        .filter(|m| {
            *m != name
                && (edges.get(name).is_some_and(|d| d.contains(*m))
                    || edges.get(*m).is_some_and(|d| d.contains(name)))
        })
        .cloned()
        .collect()
}

/// Whether `a` and `b` have the same reverse dependents over `edges`, each
/// set without the other.
fn same_dependents(
    g: &Graph,
    edges: &BTreeMap<String, BTreeSet<String>>,
    a: &str,
    b: &str,
) -> bool {
    let mut ua = g.reverse_dependents(edges, a);
    let mut ub = g.reverse_dependents(edges, b);
    ua.remove(b);
    ub.remove(a);
    ua == ub
}

/// The boundary check's failures. `listed` holds the members the `unsafe`
/// list names, whole or by a module; `holding` the members whose sources
/// hold `unsafe`; `paths` the members a path rule of `devtools/test.py`
/// gives files to. Besides each claim of `reasons`, two members of one
/// directory family (the first component of a directory with more than
/// one, as `core/host` and `core/gpu`) fail when their link footprints,
/// `unsafe` statuses and dependents over every edge and over normal edges
/// all agree, whatever their entries claim.
#[expect(
    clippy::too_many_lines,
    reason = "one arm per reason a member may claim, then the pairs, into one list of failures"
)]
fn check_reasons(
    g: &Graph,
    reasons: &[(&str, Reason)],
    listed: &BTreeSet<String>,
    holding: &BTreeSet<String>,
    paths: &BTreeSet<String>,
) -> Vec<String> {
    let mut failures = Vec::new();
    let mut seen = BTreeSet::new();
    for (name, reason) in reasons {
        if !seen.insert(*name) {
            failures.push(format!("{name}: two entries in REASONS"));
        }
        if !g.members.contains_key(*name) {
            failures.push(format!("{name}: in REASONS but no member is named so"));
            continue;
        }
        let near = neighbours(g, &g.deps, name);
        let own = footprint(g, name);
        let mut dependents = |edges: &BTreeMap<String, BTreeSet<String>>, what: &str, why: &str| {
            if why.trim().is_empty() {
                failures.push(format!(
                    "{name}: claims {what}, with no sentence saying how"
                ));
            }
            let near = neighbours(g, edges, name);
            for n in near.iter().filter(|n| footprint(g, n) == own) {
                if same_dependents(g, edges, name, n) {
                    failures.push(format!(
                        "{name}: claims {what}, but its dependents and {n}'s are the same, \
                         each without the other, and so is the link footprint: the boundary \
                         buys no selection, so one is a module of the other"
                    ));
                }
            }
        };
        match reason {
            Reason::Links => {
                if !own.0 && own.1.is_empty() {
                    failures.push(format!(
                        "{name}: claims Links, but declares no `links` and reaches no \
                         package that does"
                    ));
                } else if near.iter().all(|n| footprint(g, n) == own) {
                    failures.push(format!(
                        "{name}: claims Links, but every neighbour has its link footprint"
                    ));
                }
            }
            Reason::Unsafe => {
                if !listed.contains(*name) {
                    failures.push(format!(
                        "{name}: claims Unsafe, but is not on the list of \
                         docs/programming_model.md"
                    ));
                } else if !holding.contains(*name) {
                    failures.push(format!(
                        "{name}: claims Unsafe, but its sources hold no `unsafe`"
                    ));
                } else if near.iter().all(|n| listed.contains(n)) {
                    failures.push(format!(
                        "{name}: claims Unsafe, but every neighbour is on the list too"
                    ));
                }
            }
            Reason::Dependents(why) => dependents(&g.deps, "Dependents", why),
            Reason::NormalDependents(why) => {
                dependents(&g.normal, "NormalDependents", why);
            }
            Reason::Paths(why) => {
                let users = g.reverse_dependents(&g.deps, name);
                if !users.is_empty() {
                    failures.push(format!(
                        "{name}: claims Paths, allowed only a member nothing depends on, \
                         but {} depend on it",
                        users.into_iter().collect::<Vec<_>>().join(", ")
                    ));
                }
                let uses: Vec<&str> = near
                    .iter()
                    .filter(|n| g.deps.get(*name).is_some_and(|d| d.contains(*n)))
                    .map(String::as_str)
                    .collect();
                if !uses.is_empty() {
                    failures.push(format!(
                        "{name}: claims Paths, allowed only a test-only member that depends on \
                         no member, but it depends on {}",
                        uses.join(", ")
                    ));
                }
                if !paths.contains(*name) {
                    failures.push(format!(
                        "{name}: claims Paths, but no path rule of devtools/test.py gives \
                         it files"
                    ));
                }
                if why.trim().is_empty() {
                    failures.push(format!("{name}: claims Paths, with no sentence saying how"));
                }
            }
        }
    }
    for name in g.members.keys() {
        if !seen.contains(name.as_str()) {
            failures.push(format!(
                "{name}: no entry in REASONS; give the reason its crate boundary exists, or \
                 make it a module of a neighbour"
            ));
        }
    }
    let family = |name: &str| {
        let dir = &g.members[name].0;
        dir.split_once('/').map(|(f, _)| f.to_owned())
    };
    let names: Vec<&String> = g.members.keys().collect();
    for (i, a) in names.iter().enumerate() {
        for b in &names[i + 1..] {
            if family(a).is_some()
                && family(a) == family(b)
                && footprint(g, a) == footprint(g, b)
                && listed.contains(*a) == listed.contains(*b)
                && same_dependents(g, &g.deps, a, b)
                && same_dependents(g, &g.normal, a, b)
            {
                failures.push(format!(
                    "{a} and {b}: one directory family, with the same link footprint, \
                     `unsafe` status and dependents: one is a module of the other"
                ));
            }
        }
    }
    failures
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn every_member_states_the_reason_for_its_boundary() {
    let root = workspace_root();
    let g = read_graph();
    let doc = std::fs::read_to_string(root.join("docs/programming_model.md"))
        .expect("docs/programming_model.md");
    let listed: BTreeSet<String> = unsafe_list(&doc)
        .iter()
        .map(|e| e.split("::").next().unwrap_or(e).to_owned())
        .collect();
    let holding = read_sources(g)
        .into_iter()
        .filter(|c| c.files.iter().any(|(_, text)| holds_unsafe(text)))
        .map(|c| c.name)
        .collect();
    let test_py =
        std::fs::read_to_string(root.join("devtools/testpy/selection.py")).expect("selection.py");
    let paths = parse_rules(&test_py)
        .iter()
        .filter_map(|r| r.target.as_deref())
        .filter_map(|dir| {
            g.members
                .iter()
                .find(|(_, (d, _))| format!("{d}/") == dir)
                .map(|(n, _)| n.clone())
        })
        .collect();
    let failures = check_reasons(g, REASONS, &listed, &holding, &paths);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A fake tree for the boundary cases, every entry of [`GOOD`] true of it:
/// `fb-core` under everything, a linking `fb-a-sys` over `wwr-sys`, two
/// members of the `io` family, and `fb-check`, which nothing depends on.
fn boundary_graph() -> Graph {
    let mut g = Graph::fake(
        &[
            ("fb-core", &[]),
            ("wwr-sys", &[]),
            ("fb-a-sys", &["fb-core", "wwr-sys"]),
            ("fb-gpu", &["fb-a-sys", "fb-core"]),
            ("fb-x", &["fb-core"]),
            ("fb-y", &["fb-x", "fb-io-b", "fb-core"]),
            ("fb-z", &["fb-x", "fb-io-b", "fb-core"]),
            ("fb-io-a", &["fb-core"]),
            ("fb-io-b", &["fb-core"]),
            ("fb-run", &["fb-gpu", "fb-y", "fb-z", "fb-io-a"]),
            ("fb-check", &[]),
        ],
        &["wwr-sys"],
    );
    for (name, dir) in [("fb-io-a", "io/a"), ("fb-io-b", "io/b")] {
        g.members.get_mut(name).unwrap().0 = dir.to_owned();
    }
    g
}

/// The entries [`boundary_graph`] passes with.
const GOOD: &[(&str, Reason)] = &[
    ("fb-core", Reason::Unsafe),
    ("fb-a-sys", Reason::Links),
    ("fb-gpu", Reason::Links),
    ("fb-x", Reason::Dependents("read by fb-y and fb-z")),
    ("fb-y", Reason::Dependents("read by the binary")),
    ("fb-z", Reason::Dependents("read by the binary")),
    ("fb-io-a", Reason::Dependents("read by the binary")),
    ("fb-io-b", Reason::Dependents("read by fb-y and fb-z")),
    ("fb-run", Reason::Links),
    ("fb-check", Reason::Paths("selected by its docs")),
];

/// The failures of `reasons` over [`boundary_graph`] edited by `edit`, with
/// `fb-core` on the `unsafe` list and holding it, and a path rule giving
/// files to `fb-check`.
fn boundary_failures(reasons: &[(&str, Reason)], edit: &dyn Fn(&mut Graph)) -> Vec<String> {
    let mut g = boundary_graph();
    edit(&mut g);
    let set = |names: &[&str]| names.iter().map(|n| (*n).to_owned()).collect();
    check_reasons(
        &g,
        reasons,
        &set(&["fb-core"]),
        &set(&["fb-core"]),
        &set(&["fb-check"]),
    )
}

/// [`GOOD`] with each of `changes`' members' entries replaced, or dropped
/// for `None`.
fn with(changes: &[(&str, Option<Reason>)]) -> Vec<(&'static str, Reason)> {
    GOOD.iter()
        .filter_map(|&(n, r)| match changes.iter().find(|(c, _)| *c == n) {
            Some((_, change)) => change.map(|c| (n, c)),
            None => Some((n, r)),
        })
        .collect()
}

/// Moves an edge of `from`, in both [`Graph::deps`] and [`Graph::normal`],
/// from `old` to `new`.
fn move_edge(g: &mut Graph, from: &str, old: &str, new: &str) {
    for edges in [&mut g.deps, &mut g.normal] {
        let e = edges.get_mut(from).unwrap();
        e.remove(old);
        e.insert(new.to_owned());
    }
}

/// Catches the first two shapes: a member with no entry, and an entry
/// naming no member. The fake tree's own entries pass.
#[test]
fn a_member_without_an_entry_or_an_entry_without_a_member_fails() {
    let good = boundary_failures(GOOD, &|_| {});
    assert!(good.is_empty(), "{good:#?}");
    let mut reasons = with(&[("fb-x", None)]);
    reasons.push(("fb-gone", Reason::Links));
    let failures = boundary_failures(&reasons, &|_| {});
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures[0].starts_with("fb-gone: in REASONS but no member"),
        "{failures:#?}"
    );
    assert!(
        failures[1].starts_with("fb-x: no entry in REASONS"),
        "{failures:#?}"
    );
}

/// Catches the third shape, each claim the graph or the sources do not
/// bear out: `Links` for a member that reaches no `links` package,
/// `Unsafe` for one off the list, `Dependents` against a neighbour with
/// the same dependents (the shape that made the atom crate a module of the
/// molecule crate, and the molecule crate one of `fb-basis`: every
/// dependent of `fb-x` is `fb-y` or one of `fb-y`'s),
/// and `Paths` for a member something depends on, one that depends on a
/// member, or one no path rule names.
#[test]
#[cfg_attr(miri, ignore = "miri: over 60 s interpreted: scans the tree's sources")]
fn a_claim_the_graph_or_the_sources_do_not_bear_out_fails() {
    let chain = |g: &mut Graph| move_edge(g, "fb-z", "fb-x", "fb-y");
    /// A member, the claim it makes, the edit to the fake tree, and the
    /// start of the failure wanted.
    type Case<'a> = (&'a str, Reason, &'a dyn Fn(&mut Graph), &'a str);
    let cases: [Case; 6] = [
        (
            "fb-io-a",
            Reason::Links,
            &|_| {},
            "fb-io-a: claims Links, but declares no `links`",
        ),
        (
            "fb-x",
            Reason::Unsafe,
            &|_| {},
            "fb-x: claims Unsafe, but is not on the list",
        ),
        (
            "fb-x",
            Reason::Dependents("read by fb-y"),
            &chain,
            "fb-x: claims Dependents, but its dependents and fb-y's are the same",
        ),
        (
            "fb-x",
            Reason::Paths("x"),
            &|_| {},
            "fb-x: claims Paths, allowed only a member nothing depends on, but fb-run, fb-y, \
             fb-z depend on it",
        ),
        (
            "fb-run",
            Reason::Paths("x"),
            &|_| {},
            "fb-run: claims Paths, allowed only a test-only member that depends on no \
             member, but it depends on fb-gpu, fb-io-a, fb-y, fb-z",
        ),
        (
            "fb-run",
            Reason::Paths("x"),
            &|_| {},
            "fb-run: claims Paths, but no path rule",
        ),
    ];
    for (name, reason, edit, want) in cases {
        let failures = boundary_failures(&with(&[(name, Some(reason))]), edit);
        assert!(
            failures.iter().any(|f| f.starts_with(want)),
            "{name}: wanted `{want}` in {failures:#?}"
        );
    }
}

/// Catches the fourth shape: two members of one directory family whose
/// link footprints, `unsafe` statuses and dependents all agree fail
/// whatever they claim, and pass outside one family.
#[test]
fn two_family_members_alike_in_every_respect_fail() {
    let alike = |g: &mut Graph| {
        move_edge(g, "fb-y", "fb-io-b", "fb-core");
        move_edge(g, "fb-z", "fb-io-b", "fb-core");
        g.deps
            .get_mut("fb-run")
            .unwrap()
            .insert("fb-io-b".to_owned());
        g.normal = g.deps.clone();
    };
    let failures = boundary_failures(GOOD, &alike);
    assert_eq!(failures.len(), 1, "{failures:#?}");
    assert!(
        failures[0].starts_with("fb-io-a and fb-io-b: one directory family"),
        "{failures:#?}"
    );
    let apart = |g: &mut Graph| {
        alike(g);
        g.members.get_mut("fb-io-b").unwrap().0 = "io_b".to_owned();
    };
    let failures = boundary_failures(GOOD, &apart);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A `NormalDependents` claim reads normal and build edges alone: when
/// `fb-x`'s other dependents take `fb-io-a` only as a test fixture, the
/// pair fails `Dependents`, which the gate's selection measures, and
/// passes `NormalDependents`.
#[test]
fn normal_dependents_read_the_normal_edges() {
    let fixture = |g: &mut Graph| {
        for edges in [&mut g.deps, &mut g.normal] {
            edges.get_mut("fb-io-a").unwrap().insert("fb-x".to_owned());
        }
        for user in ["fb-y", "fb-z"] {
            g.deps.get_mut(user).unwrap().insert("fb-io-a".to_owned());
        }
    };
    let failures = boundary_failures(GOOD, &fixture);
    assert_eq!(failures.len(), 2, "{failures:#?}");
    assert!(
        failures[0].starts_with("fb-x: claims Dependents, but its dependents and fb-io-a's"),
        "{failures:#?}"
    );
    let normal = with(&[
        (
            "fb-x",
            Some(Reason::NormalDependents("read by fb-y and fb-z")),
        ),
        (
            "fb-io-a",
            Some(Reason::NormalDependents("a fixture of fb-y and fb-z")),
        ),
    ]);
    let failures = boundary_failures(&normal, &fixture);
    assert!(failures.is_empty(), "{failures:#?}");
}
