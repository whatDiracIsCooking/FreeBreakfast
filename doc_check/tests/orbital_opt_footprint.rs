//! `fb-orbital-opt` never depends on `fb-integrals` (`docs/design.md`,
//! "What it depends on, and what depends on it"): its boundary with
//! `fb-scf` is its link footprint, `fb-scf` reaching the integral kernel
//! library and it not, so an edge to `fb-integrals`, or to
//! `fb-integrals-sys` under it, would leave the crate no reason to be one.
//! It reads the package graph ([`fb_doc_check::graph::read_graph`]) and
//! fails on any chain of edges, of any kind (normal, build or dev), from
//! [`SUBJECT`] to a crate of [`FORBIDDEN`] ([`forbidden_chains`]). And it
//! never depends on `fb-ci` (`docs/casscf.md`, "The two crates"): a second
//! caller of `Trah`, the CASSCF, hands it its operator, so the CI's crate
//! is forbidden it the same way.
//!
//! Tier 3: it runs `cargo metadata`, and links nothing.

#![forbid(unsafe_code)]

use fb_doc_check::graph::{Graph, read_graph};

/// The member the rule holds.
const SUBJECT: &str = "fb-orbital-opt";

/// The crates [`SUBJECT`] reaches by no chain of edges: the integrals on
/// the GPUs, the binding crate of their kernel library, and the
/// determinant CI.
const FORBIDDEN: &[&str] = &["fb-integrals", "fb-integrals-sys", "fb-ci"];

/// The rule's failures over `g`: for each crate of [`FORBIDDEN`] that
/// [`SUBJECT`] reaches, the chain that reaches it, `SUBJECT` first, a
/// dev edge counted as [`Graph::deps`] counts it. A graph without
/// `SUBJECT` fails too, so a renamed crate cannot pass the rule over.
fn forbidden_chains(g: &Graph) -> Vec<String> {
    if !g.members.contains_key(SUBJECT) {
        return vec![format!("{SUBJECT}: no member is named so")];
    }
    FORBIDDEN
        .iter()
        .filter_map(|to| g.path(SUBJECT, to))
        .map(|chain| chain.join(" -> "))
        .collect()
}

#[test]
#[cfg_attr(
    miri,
    ignore = "miri: runs cargo as a child, a process Miri cannot spawn"
)]
fn the_orbital_optimiser_never_depends_on_the_integrals() {
    let chains = forbidden_chains(read_graph());
    assert!(
        chains.is_empty(),
        "{SUBJECT} never depends on fb-integrals or fb-ci (docs/design.md, \"What it depends \
         on, and what depends on it\"; docs/casscf.md, \"The two crates\"): its boundary is its \
         link footprint; hand it what the integrals or the CI give instead\n{}",
        chains.join("\n")
    );
}

/// A fake tree the rule holds of: the optimiser over the core and the
/// recipes, the SCF over it and the integrals, the integrals over their
/// `-sys` crate.
fn tree() -> Graph {
    Graph::fake(
        &[
            ("wwr-sys", &[]),
            ("fb-core", &[]),
            ("fb-core-gpu", &["fb-core", "wwr-sys"]),
            ("fb-recipes-sys", &["fb-core-gpu"]),
            ("fb-integrals-sys", &["wwr-sys"]),
            ("fb-integrals", &["fb-core-gpu", "fb-integrals-sys"]),
            ("fb-orbital-opt", &["fb-core-gpu", "fb-recipes-sys"]),
            ("fb-ci", &["fb-core-gpu"]),
            ("fb-scf", &["fb-orbital-opt", "fb-integrals"]),
        ],
        &["wwr-sys"],
    )
}

/// The rule holds of [`tree`]: an edge into the optimiser from a crate
/// that reaches the integrals is none of its failures.
#[test]
fn a_tree_whose_optimiser_reaches_no_integrals_passes() {
    let chains = forbidden_chains(&tree());
    assert!(chains.is_empty(), "{chains:#?}");
}

/// The rule's negatives on a planted graph: a direct normal edge to
/// `fb-integrals`, a dev edge to it, a chain to `fb-integrals-sys`
/// through another member, and a dev edge to `fb-ci` each return their
/// chain; a graph without the subject fails naming it.
#[test]
fn an_edge_from_the_optimiser_to_the_integrals_is_returned() {
    let mut g = tree();
    for edges in [&mut g.deps, &mut g.normal] {
        edges
            .get_mut(SUBJECT)
            .unwrap()
            .insert("fb-integrals".to_owned());
    }
    assert_eq!(
        forbidden_chains(&g),
        [
            "fb-orbital-opt -> fb-integrals",
            "fb-orbital-opt -> fb-integrals -> fb-integrals-sys"
        ]
    );
    let mut g = tree();
    g.deps
        .get_mut(SUBJECT)
        .unwrap()
        .insert("fb-integrals".to_owned());
    assert_eq!(
        forbidden_chains(&g)[0],
        "fb-orbital-opt -> fb-integrals",
        "a dev edge counts"
    );
    let mut g = tree();
    g.deps
        .get_mut("fb-recipes-sys")
        .unwrap()
        .insert("fb-integrals-sys".to_owned());
    assert_eq!(
        forbidden_chains(&g),
        ["fb-orbital-opt -> fb-recipes-sys -> fb-integrals-sys"]
    );
    let mut g = tree();
    g.deps.get_mut(SUBJECT).unwrap().insert("fb-ci".to_owned());
    assert_eq!(forbidden_chains(&g), ["fb-orbital-opt -> fb-ci"]);
    let mut g = tree();
    g.members.remove(SUBJECT);
    assert_eq!(
        forbidden_chains(&g),
        ["fb-orbital-opt: no member is named so"]
    );
}
