//! `fb-ci` takes plain arrays (`docs/casscf.md`, "The two crates"): it
//! never sees a basis, a molecule or an SCF, so no chain of edges of any
//! kind (normal, build or dev) from it reaches `fb-integrals`, `fb-basis`
//! or `fb-io`. It reads the package graph
//! ([`fb_doc_check::graph::read_graph`]) and fails on any such chain from
//! [`SUBJECT`] to a crate of [`FORBIDDEN`] ([`forbidden_chains`]).
//!
//! Tier 3: it runs `cargo metadata`, and links nothing.

#![forbid(unsafe_code)]

use fb_doc_check::graph::{Graph, read_graph};

/// The member the rule holds.
const SUBJECT: &str = "fb-ci";

/// The crates [`SUBJECT`] reaches by no chain of edges: the integrals on
/// the GPUs, the basis, and the files a run reads.
const FORBIDDEN: &[&str] = &["fb-integrals", "fb-basis", "fb-io"];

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
fn the_ci_never_depends_on_the_integrals_the_basis_or_the_files() {
    let chains = forbidden_chains(read_graph());
    assert!(
        chains.is_empty(),
        "{SUBJECT} takes plain arrays (docs/casscf.md, \"The two crates\"): hand it the \
         integrals as arrays instead\n{}",
        chains.join("\n")
    );
}

/// A fake tree the rule holds of: the CI over the core, the integrals
/// over the basis and the files, and the CASSCF over both.
fn tree() -> Graph {
    Graph::fake(
        &[
            ("wwr-sys", &[]),
            ("fb-core", &[]),
            ("fb-core-gpu", &["fb-core", "wwr-sys"]),
            ("fb-basis", &["fb-core"]),
            ("fb-io", &["fb-basis"]),
            ("fb-integrals", &["fb-core-gpu", "fb-basis"]),
            ("fb-ci", &["fb-core-gpu"]),
            ("fb-mcscf", &["fb-ci", "fb-integrals"]),
            ("fb-mrpt", &["fb-mcscf"]),
        ],
        &["wwr-sys"],
    )
}

/// The rule holds of [`tree`]: an edge into the CI from a crate that
/// reaches the integrals is none of its failures.
#[test]
fn a_tree_whose_ci_reaches_no_integrals_passes() {
    let chains = forbidden_chains(&tree());
    assert!(chains.is_empty(), "{chains:#?}");
}

/// The rule's negatives on a planted graph: a direct normal edge to
/// `fb-integrals`, a dev edge to `fb-io`, and a chain to `fb-basis`
/// through another member each return their chain; a graph without the
/// subject fails naming it.
#[test]
fn an_edge_from_the_ci_to_the_integrals_is_returned() {
    let mut g = tree();
    for edges in [&mut g.deps, &mut g.normal] {
        edges
            .get_mut(SUBJECT)
            .unwrap()
            .insert("fb-integrals".to_owned());
    }
    assert_eq!(
        forbidden_chains(&g),
        ["fb-ci -> fb-integrals", "fb-ci -> fb-integrals -> fb-basis"]
    );
    let mut g = tree();
    g.deps.get_mut(SUBJECT).unwrap().insert("fb-io".to_owned());
    assert_eq!(
        forbidden_chains(&g),
        ["fb-ci -> fb-io -> fb-basis", "fb-ci -> fb-io"],
        "a dev edge counts"
    );
    let mut g = tree();
    g.deps
        .get_mut("fb-core-gpu")
        .unwrap()
        .insert("fb-basis".to_owned());
    assert_eq!(forbidden_chains(&g), ["fb-ci -> fb-core-gpu -> fb-basis"]);
    let mut g = tree();
    g.members.remove(SUBJECT);
    assert_eq!(forbidden_chains(&g), ["fb-ci: no member is named so"]);
}
