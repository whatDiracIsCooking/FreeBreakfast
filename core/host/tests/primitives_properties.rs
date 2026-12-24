//! Property tests of `fb_core::primitives`, on the tree's runner
//! (`docs/testing.md`, "Fuzzing"): a fixed seed over the gate's case
//! count, or `PROPTEST_RNG_SEED` and `PROPTEST_CASES` where the caller
//! sets them, as the weekly does for its large count. A failure names
//! both and the command that runs the property alone.

use fb_core::primitives::{
    checked_triangle_len, lower_index, pack_lower, split_rows, strict_index, triangle_len,
    unpack_lower,
};
use proptest::prelude::*;

#[path = "common/property.rs"]
mod property;

use property::check;

/// Catches a task handed rows other than its own: each task's slice is
/// exactly its rows' entries of the packed triangle, in order, and what is
/// past the last bound is in no slice.
#[test]
fn split_rows_hands_each_task_its_own_rows() {
    check(
        "split_rows_hands_each_task_its_own_rows",
        (proptest::collection::vec(0usize..6, 0..6), 0usize..3),
        |(cuts, past)| {
            let mut bounds = Vec::new();
            let mut start = 0;
            for rows in cuts {
                bounds.push(start..start + rows);
                start += rows;
            }
            let mut triangle: Vec<usize> = (0..lower_index(start + past, 0)).collect();
            let split = split_rows(&mut triangle, bounds.clone().into_iter());
            prop_assert_eq!(split.len(), bounds.len());
            for (rows, bound) in split.iter().zip(&bounds) {
                let want: Vec<usize> =
                    (lower_index(bound.start, 0)..lower_index(bound.end, 0)).collect();
                prop_assert_eq!(&rows[..], &want[..]);
            }
            Ok(())
        },
    );
}

/// Catches a row moved over one not yet moved, in either direction: a
/// symmetric matrix with a tail past `n²`, packed in place, is its lower
/// triangle at [`lower_index`], and unpacked again is the matrix, the tail
/// untouched by both.
#[test]
fn unpack_lower_inverts_pack_lower() {
    check(
        "unpack_lower_inverts_pack_lower",
        (0usize..12, 0usize..4, any::<u64>()),
        |(n, tail, seed)| {
            let entry = |p: usize, q: usize| {
                let (hi, lo) = (p.max(q), p.min(q));
                seed.wrapping_mul(hi as u64 * 64 + lo as u64 + 1)
            };
            let a: Vec<u64> = (0..n * n)
                .map(|e| entry(e / n.max(1), e % n.max(1)))
                .chain((0..tail).map(|t| t as u64))
                .collect();
            let mut b = a.clone();
            pack_lower(n, &mut b);
            for p in 0..n {
                for q in 0..=p {
                    prop_assert_eq!(b[lower_index(p, q)], entry(p, q), "({}, {})", p, q);
                }
            }
            prop_assert_eq!(&b[n * n..], &a[n * n..]);
            unpack_lower(n, &mut b);
            prop_assert_eq!(b, a);
            Ok(())
        },
    );
}

/// Catches a strict pair numbered twice or skipped: over every `r < s`
/// of `n`, in `r` then `s` order, the index counts `0..n (n - 1) / 2`.
#[test]
fn strict_index_numbers_the_pairs_in_order() {
    check("strict_index_numbers_the_pairs_in_order", 0usize..40, |n| {
        let got: Vec<usize> = (0..n)
            .flat_map(|r| (r + 1..n).map(move |s| strict_index(n, r, s)))
            .collect();
        let want: Vec<usize> = (0..n * n.saturating_sub(1) / 2).collect();
        prop_assert_eq!(got, want);
        Ok(())
    });
}

/// Catches a length off the index it counts: the triangle of side `n`
/// ends where row `n` would start, and the checked length is it wherever
/// `n (n + 1)` fits and `None` past.
#[test]
fn triangle_len_is_where_row_n_starts() {
    check(
        "triangle_len_is_where_row_n_starts",
        prop_oneof![0usize..1 << 20, any::<usize>()],
        |n| {
            let wide = n as u128 * (n as u128 + 1);
            if wide <= usize::MAX as u128 {
                prop_assert_eq!(triangle_len(n), lower_index(n, 0));
                prop_assert_eq!(checked_triangle_len(n), Some(triangle_len(n)));
                prop_assert_eq!(triangle_len(n) as u128, wide / 2);
            } else {
                prop_assert_eq!(checked_triangle_len(n), None);
            }
            Ok(())
        },
    );
}
