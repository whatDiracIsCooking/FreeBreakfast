//! `fb_mcscf::nevpt2::hessian::degenerate_pairs`, PC's degenerate pairs
//! gathered from the tangents' records (`docs/nevpt2_hessian.md`, "A
//! degenerate inactive pair"): host arithmetic, no device. The pairs' terms
//! themselves are the chain's, checked against the carried references by
//! `fb-steps`' `nevpt2_hessian_device.rs`.

#![allow(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use fb_core::error_handling::ErrorKind;
use fb_mcscf::nevpt2::hessian::{CLUSTER, degenerate_pairs};
use fb_mcscf::nevpt2::hessian_tangents::Degenerate;

/// The record of pair (p, q) along `coordinate`.
fn at(coordinate: usize, p: usize, q: usize) -> Degenerate {
    Degenerate {
        coordinate,
        p,
        q,
        gap: 1e-13,
        f: 0.05,
        split: -0.01,
    }
}

/// A t2 triple, Td methane's virtual (13, 14, 15): its three pairs
/// recorded along every coordinate are taken once each, in the order first
/// recorded, a cluster of three within [`CLUSTER`].
#[test]
fn a_triples_pairs_are_taken_once_each() {
    let mut records = Vec::new();
    for x in 0..15 {
        records.extend([at(x, 14, 13), at(x, 15, 13), at(x, 15, 14)]);
    }
    let pairs = degenerate_pairs(&records).unwrap();
    assert_eq!(pairs, [[14, 13], [15, 13], [15, 14]]);
    assert!(
        degenerate_pairs(&[]).unwrap().is_empty(),
        "no record, no pair"
    );
}

/// Two disjoint e pairs (C3v ammonia's (10, 9) and (12, 11)) are two
/// clusters of two; seven orbitals chained by six pairs are one cluster
/// past [`CLUSTER`], `Unsupported` naming every orbital, while six are
/// taken.
#[test]
fn a_cluster_past_six_orbitals_is_refused_naming_them() {
    let pairs = degenerate_pairs(&[at(0, 10, 9), at(0, 12, 11)]).unwrap();
    assert_eq!(pairs, [[10, 9], [12, 11]]);
    let chain = |n: usize| (1..n).map(|p| at(0, 20 + p, 19 + p)).collect::<Vec<_>>();
    assert_eq!(
        degenerate_pairs(&chain(CLUSTER)).unwrap().len(),
        CLUSTER - 1
    );
    let e = degenerate_pairs(&chain(CLUSTER + 1)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Unsupported);
    assert!(e.to_string().contains("20, 21, 22, 23, 24, 25, 26"), "{e}");
}
