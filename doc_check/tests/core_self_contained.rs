//! `core/` is self-contained (`docs/design.md`, "What it depends on, and
//! what depends on it"). It reads the package graph
//! ([`fb_doc_check::graph::read_graph`]) and fails when a workspace member
//! whose manifest lies under `core/` has an edge of any kind (normal, build
//! or dev) to a workspace member whose manifest lies outside it
//! ([`outside_edges`]).
//!
//! A package that is no workspace member is not the rule's subject: the
//! crates.io crates, rustflow, and `wwr-sys`, the GPU API layer under
//! `deps/WarpWraps`, which the graph counts no member.
//!
//! Tier 3: it runs `cargo metadata`, and links nothing.

#![expect(clippy::unwrap_used, reason = "a test binary")]
#![forbid(unsafe_code)]

use fb_doc_check::graph::{Graph, read_graph};

/// The directory the rule holds self-contained, relative to the workspace
/// root.
const CORE: &str = "core";

/// Whether `dir`, a member's directory relative to the workspace root, is
/// [`CORE`] or lies under it.
fn under_core(dir: &str) -> bool {
    dir.strip_prefix(CORE)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// The rule's failures over `g`: each direct edge from a member under
/// [`CORE`] to a member outside it, as its two names with their
/// directories and the edge's kind, a dev edge being one of
/// [`Graph::deps`] that [`Graph::normal`] lacks.
fn outside_edges(g: &Graph) -> Vec<String> {
    let mut edges = Vec::new();
    for (from, (dir, _)) in g.members.iter().filter(|(_, (dir, _))| under_core(dir)) {
        for to in g.deps.get(from).into_iter().flatten() {
            let Some((to_dir, _)) = g.members.get(to) else {
                continue;
            };
            if under_core(to_dir) {
                continue;
            }
            let kind = if g.normal.get(from).is_some_and(|n| n.contains(to)) {
                "normal or build"
            } else {
                "dev"
            };
            edges.push(format!(
                "{from} ({dir}/) -> {to} ({to_dir}/): a {kind} dependency"
            ));
        }
    }
    edges
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn nothing_under_core_depends_on_a_member_outside_it() {
    let edges = outside_edges(read_graph());
    assert!(
        edges.is_empty(),
        "core/ is self-contained (docs/design.md, \"What it depends on, and what depends on \
         it\"): move the dependency under core/, or the code that needs it out of core/\n{}",
        edges.join("\n")
    );
}

/// A fake tree the rule holds of: `fb-core` and `fb-core-gpu` under
/// `core/`, the second over the first, over a member of `core/` three
/// directories deep and over `wwr-sys` and `log`, which are no members;
/// `fb-x`, outside, over both; and `fb-corelike` in `core_like/`, a
/// directory that only begins as `core` does.
fn core_graph() -> Graph {
    let mut g = Graph::fake(
        &[
            ("log", &[]),
            ("wwr-sys", &[]),
            ("fb-core", &["log"]),
            ("fb-core-abi", &[]),
            ("fb-core-gpu", &["fb-core", "fb-core-abi", "wwr-sys", "log"]),
            ("fb-corelike", &[]),
            ("fb-x", &["fb-core", "fb-core-gpu", "fb-corelike"]),
        ],
        &["log", "wwr-sys"],
    );
    for (name, dir) in [
        ("fb-core", "core/host"),
        ("fb-core-abi", "core/kernel_abi/sys"),
        ("fb-core-gpu", "core/gpu"),
        ("fb-corelike", "core_like"),
    ] {
        g.members.get_mut(name).unwrap().0 = dir.to_owned();
    }
    g
}

/// The rule holds of [`core_graph`]: edges inside `core/`, edges to
/// packages that are no members, and edges into `core/` from outside are
/// none of them failures.
#[test]
fn a_tree_whose_core_reaches_only_itself_and_non_members_passes() {
    let edges = outside_edges(&core_graph());
    assert!(edges.is_empty(), "{edges:#?}");
}

/// The rule's negative: a member under `core/` given a normal edge to a
/// member outside it returns that edge and no other, and a directory that
/// only begins as `core` does is outside.
#[test]
fn an_edge_from_core_to_a_member_outside_it_is_returned() {
    let mut g = core_graph();
    for edges in [&mut g.deps, &mut g.normal] {
        edges
            .get_mut("fb-core-gpu")
            .unwrap()
            .insert("fb-x".to_owned());
    }
    assert_eq!(
        outside_edges(&g),
        ["fb-core-gpu (core/gpu/) -> fb-x (fb-x/): a normal or build dependency"]
    );
    let mut g = core_graph();
    for edges in [&mut g.deps, &mut g.normal] {
        edges
            .get_mut("fb-core-abi")
            .unwrap()
            .insert("fb-corelike".to_owned());
    }
    assert_eq!(
        outside_edges(&g),
        [
            "fb-core-abi (core/kernel_abi/sys/) -> fb-corelike (core_like/): a normal or build \
             dependency"
        ]
    );
}

/// A dev edge counts: one [`Graph::deps`] holds and [`Graph::normal`] does
/// not is returned, named a dev dependency.
#[test]
fn a_dev_edge_from_core_to_a_member_outside_it_is_returned() {
    let mut g = core_graph();
    g.deps.get_mut("fb-core").unwrap().insert("fb-x".to_owned());
    assert_eq!(
        outside_edges(&g),
        ["fb-core (core/host/) -> fb-x (fb-x/): a dev dependency"]
    );
}
