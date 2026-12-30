//! `fb_mrpt::nevpt2::hessian_tangents::taken_pairs`, the pairs PC's rule
//! takes under its reach, and `fb_mrpt::nevpt2::hessian::degenerate_pairs`
//! and `clusters`, PC's degenerate pairs gathered from the tangents'
//! records (`docs/nevpt2_hessian.md`, "A degenerate inactive pair"): host
//! arithmetic, no device. The pairs' terms
//! themselves are the chain's, checked against the carried references by
//! `fb-steps`' `nevpt2_hessian_device.rs`.

#![expect(clippy::disallowed_macros, reason = "a test's own small host arrays")]

use fb_core::error_handling::ErrorKind;
use fb_mrpt::nevpt2::hessian::{clusters, degenerate_pairs};
use fb_mrpt::nevpt2::hessian_tangents::{CLUSTER, Degenerate, REACH, taken_pairs};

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

/// `ch4_split_631g`'s virtual block as `cpp-final`'s README measures it:
/// the triple (13, 14, 15) 2.8e-6, 7.3e-5 and 7.5e-5 Eh apart and the pair
/// (10, 9) 9.2e-6, the rest far apart. The triple is taken whole, its
/// pairs all under the reach, and the pair beside it, the closest first;
/// the clusters are the two.
#[test]
fn a_near_degenerate_triple_is_taken_whole() {
    let mut eps = vec![0.1, 0.3, 0.6, 0.9, 1.2];
    eps.extend([1.5, 1.5 + 9.2e-6, 1.8, 2.1]);
    eps.extend([2.4, 2.4 + 7.3e-5, 2.4 + 7.3e-5 + 2.8e-6]);
    let taken = taken_pairs(&eps);
    let first = 4; // the block's first orbital, so 9 is the block's 5
    let shift = |[p, q]: [usize; 2]| [p + first, q + first];
    let got: Vec<[usize; 2]> = taken.into_iter().map(shift).collect();
    assert_eq!(got, [[15, 14], [10, 9], [14, 13], [15, 13]]);
    assert_eq!(clusters(&got), [vec![13, 14, 15], vec![9, 10]]);
}

/// The reach is a strict bound: a pair 1.000001e-4 Eh apart is divided,
/// one 0.999999e-4 taken; and a cluster's ends past the reach are taken
/// with it.
#[test]
fn the_reach_is_the_bound_and_a_clusters_ends_are_taken() {
    assert_eq!(
        taken_pairs(&[0.0, REACH * (1.0 + 1e-6)]),
        [] as [[usize; 2]; 0]
    );
    assert_eq!(taken_pairs(&[0.0, REACH * (1.0 - 1e-6)]), [[1, 0]]);
    let step = 0.75 * REACH;
    let taken = taken_pairs(&[0.0, step, 2.0 * step]);
    assert_eq!(taken.len(), 3, "the ends, 1.5e-4 apart, with the cluster");
    assert_eq!(taken[2], [2, 0], "the farthest last");
}

/// Past [`CLUSTER`] orbitals a chain falls back to disjoint pairs under
/// the reach, the closest first, each orbital in one; within it every
/// pair is taken, m (m − 1) / 2.
#[test]
fn past_six_orbitals_a_cluster_falls_back_to_disjoint_pairs() {
    let at = |gaps: &[f64]| {
        let mut eps = vec![0.0];
        for g in gaps {
            eps.push(eps[eps.len() - 1] + g);
        }
        eps
    };
    let six = at(&[1e-5; CLUSTER - 1]);
    assert_eq!(taken_pairs(&six).len(), CLUSTER * (CLUSTER - 1) / 2);
    // Seven, the closest step (4, 3) first, then the closest free ones:
    // (5, 4) and (3, 2) share a taken orbital, (2, 1) and (6, 5) do not.
    let seven = at(&[5.1e-5, 4.3e-5, 3.7e-5, 1.1e-5, 2.9e-5, 6.7e-5]);
    assert_eq!(taken_pairs(&seven), [[4, 3], [2, 1], [6, 5]]);
}
