//! `sparse_map`'s operations against dense boolean matrices (#5523): each
//! property draws [`CASES`] seeded random maps (each index set 0 to 9
//! members, each map's density drawn too, so empty rows, empty sets and
//! full maps are among them), runs the operation and compares it with the
//! same operation on the dense matrix, entry by entry. Exact, no
//! tolerance; every result is also checked canonical, each list strictly
//! increasing (sorted and duplicate-free) and below its column count.
//!
//! The draws are a loop over a fixed-seed `XorShiftRng`; a failure names
//! the property's case, which the same seed reproduces.

// Entry-by-entry comparisons read as index loops over both matrices.
#![allow(clippy::needless_range_loop)]

use fb_dlpno_mp2::sparse_map::SparseMap;
use rand::{RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;

/// A dense boolean matrix, `d[f][k]`.
type Dense = Vec<Vec<bool>>;

/// The seed every property draws from.
const SEED: u64 = 5523;

/// The cases each property draws.
const CASES: usize = 512;

/// The largest index-set size drawn.
const MAX: usize = 9;

/// Run `property` on [`CASES`] draws from the fixed seed, each with its case
/// number.
fn each_case(mut property: impl FnMut(&mut XorShiftRng, usize)) {
    let mut rng = XorShiftRng::seed_from_u64(SEED);
    for case in 0..CASES {
        property(&mut rng, case);
    }
}

/// An index-set size in `0..=MAX`.
fn size(rng: &mut XorShiftRng) -> usize {
    rng.random_range(0..=MAX)
}

/// A dense boolean `n_rows × n_cols` matrix at a density drawn in [0, 1).
fn dense(rng: &mut XorShiftRng, n_rows: usize, n_cols: usize) -> Dense {
    let p: f64 = rng.random_range(0.0..1.0);
    (0..n_rows)
        .map(|_| {
            (0..n_cols)
                .map(|_| rng.random_range(0.0..1.0) < p)
                .collect()
        })
        .collect()
}

/// The map of a dense matrix, through explicit lists.
fn sparse(d: &Dense, n_cols: usize) -> SparseMap {
    let lists: Vec<Vec<usize>> = d
        .iter()
        .map(|row| (0..n_cols).filter(|&k| row[k]).collect())
        .collect();
    SparseMap::from_lists(n_cols, &lists)
}

/// The dense matrix of a map, after checking it canonical.
fn to_dense(m: &SparseMap, case: usize) -> Dense {
    assert_eq!(m.offsets().len(), m.n_rows() + 1, "case {case}");
    assert_eq!(m.offsets()[0], 0, "case {case}");
    assert_eq!(m.offsets()[m.n_rows()], m.nnz(), "case {case}");
    let mut d = vec![vec![false; m.n_cols()]; m.n_rows()];
    for (f, row) in d.iter_mut().enumerate() {
        let list = m.row(f);
        assert!(
            list.windows(2).all(|w| w[0] < w[1]),
            "case {case}: row {f} {list:?} is not strictly increasing"
        );
        for &k in list {
            assert!(k < m.n_cols(), "case {case}: row {f} index {k}");
            row[k] = true;
        }
    }
    d
}

#[test]
fn from_dense_is_the_threshold() {
    each_case(|rng, case| {
        let (r, c) = (size(rng), size(rng));
        let x: Vec<f64> = (0..r * c).map(|_| rng.random_range(-1.0..1.0)).collect();
        let t = if case % 4 == 0 {
            0.0
        } else {
            rng.random_range(0.0..1.0)
        };
        let m = SparseMap::from_dense(&x, c, r, t);
        assert_eq!((m.n_rows(), m.n_cols()), (r, c), "case {case}");
        let d = to_dense(&m, case);
        for f in 0..r {
            for k in 0..c {
                assert_eq!(d[f][k], x[k + f * c].abs() > t, "case {case}: ({f}, {k})");
            }
        }
    });
}

#[test]
fn from_lists_sorts_and_drops_duplicates() {
    each_case(|rng, case| {
        let c = rng.random_range(1..=MAX);
        let lists: Vec<Vec<usize>> = (0..size(rng))
            .map(|_| {
                let len = rng.random_range(0..2 * MAX);
                (0..len).map(|_| rng.random_range(0..c)).collect()
            })
            .collect();
        let m = SparseMap::from_lists(c, &lists);
        assert_eq!(m.n_rows(), lists.len(), "case {case}");
        let d = to_dense(&m, case);
        for (f, list) in lists.iter().enumerate() {
            for k in 0..c {
                assert_eq!(d[f][k], list.contains(&k), "case {case}: ({f}, {k})");
            }
        }
    });
}

#[test]
fn inverse_is_the_transpose_and_an_involution() {
    each_case(|rng, case| {
        let (r, c) = (size(rng), size(rng));
        let d = dense(rng, r, c);
        let m = sparse(&d, c);
        let inverse = m.inverse();
        assert_eq!((inverse.n_rows(), inverse.n_cols()), (c, r), "case {case}");
        let t = to_dense(&inverse, case);
        for f in 0..r {
            for k in 0..c {
                assert_eq!(t[k][f], d[f][k], "case {case}: ({f}, {k})");
            }
        }
        assert_eq!(inverse.inverse(), m, "case {case}");
    });
}

#[test]
fn union_and_intersection_are_or_and_and() {
    each_case(|rng, case| {
        let (r, c) = (size(rng), size(rng));
        let (a, b) = (dense(rng, r, c), dense(rng, r, c));
        let (ma, mb) = (sparse(&a, c), sparse(&b, c));
        let union = to_dense(&ma.union(&mb), case);
        let intersection = to_dense(&ma.intersection(&mb), case);
        for f in 0..r {
            for k in 0..c {
                assert_eq!(union[f][k], a[f][k] || b[f][k], "case {case}: ({f}, {k})");
                assert_eq!(
                    intersection[f][k],
                    a[f][k] && b[f][k],
                    "case {case}: ({f}, {k})"
                );
            }
        }
    });
}

#[test]
fn chain_is_the_boolean_product() {
    each_case(|rng, case| {
        let (nf, ng, nh) = (size(rng), size(rng), size(rng));
        let (a, b) = (dense(rng, nf, ng), dense(rng, ng, nh));
        let chained = sparse(&a, ng).chain(&sparse(&b, nh));
        assert_eq!(
            (chained.n_rows(), chained.n_cols()),
            (nf, nh),
            "case {case}"
        );
        let d = to_dense(&chained, case);
        for f in 0..nf {
            for h in 0..nh {
                let product = (0..ng).any(|g| a[f][g] && b[g][h]);
                assert_eq!(d[f][h], product, "case {case}: ({f}, {h})");
            }
        }
    });
}

#[test]
fn contraction_then_expansion_is_the_group_closure() {
    each_case(|rng, case| {
        let (r, c) = (size(rng), rng.random_range(1..=MAX));
        // Each column's group among 1..=c groups; a group may have no members.
        let n_groups = rng.random_range(1..=c);
        let group_of: Vec<usize> = (0..c).map(|_| rng.random_range(0..n_groups)).collect();
        let d = dense(rng, r, c);
        let m = sparse(&d, c);
        let contracted = m.contract(&group_of, n_groups);
        assert_eq!(
            (contracted.n_rows(), contracted.n_cols()),
            (r, n_groups),
            "case {case}"
        );
        let g = to_dense(&contracted, case);
        for f in 0..r {
            for group in 0..n_groups {
                let any = (0..c).any(|k| group_of[k] == group && d[f][k]);
                assert_eq!(g[f][group], any, "case {case}: ({f}, group {group})");
            }
        }
        let expanded = contracted.expand(&group_of);
        assert_eq!(
            (expanded.n_rows(), expanded.n_cols()),
            (r, c),
            "case {case}"
        );
        let e = to_dense(&expanded, case);
        for f in 0..r {
            // A superset of the map, closed under the groups: a member in
            // brings every member of its group, and nothing else is in, so
            // it is the smallest such.
            for k in 0..c {
                let closure = (0..c).any(|q| group_of[q] == group_of[k] && d[f][q]);
                assert_eq!(e[f][k], closure, "case {case}: ({f}, {k})");
                assert!(!d[f][k] || e[f][k], "case {case}: ({f}, {k}) lost");
            }
        }
        // The closure is a fixed point.
        assert_eq!(
            expanded.contract(&group_of, n_groups).expand(&group_of),
            expanded,
            "case {case}"
        );
    });
}

#[test]
fn row_union_is_the_or_of_the_rows() {
    each_case(|rng, case| {
        let (r, c) = (rng.random_range(1..=MAX), size(rng));
        let d = dense(rng, r, c);
        let rows: Vec<usize> = (0..rng.random_range(0..2 * MAX))
            .map(|_| rng.random_range(0..r))
            .collect();
        let union = sparse(&d, c).row_union(&rows);
        let expected: Vec<usize> = (0..c).filter(|&k| rows.iter().any(|&f| d[f][k])).collect();
        assert_eq!(union, expected, "case {case}: rows {rows:?}");
    });
}

#[test]
fn shapes_survive_empty_sets() {
    // No rows, and rows over no columns, once each besides the draws.
    let none = SparseMap::from_dense(&[], 4, 0, 0.0);
    assert_eq!((none.n_rows(), none.n_cols(), none.nnz()), (0, 4, 0));
    assert_eq!((none.inverse().n_rows(), none.inverse().n_cols()), (4, 0));
    let empty = SparseMap::from_dense(&[], 0, 3, 0.0);
    assert_eq!((empty.n_rows(), empty.n_cols()), (3, 0));
    assert!((0..3).all(|f| empty.row(f).is_empty()));
}
