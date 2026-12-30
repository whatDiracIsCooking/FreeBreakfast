//! Property tests of `fb_core::primitives` and `fb_core::dense`, on the
//! tree's runner
//! (`docs/testing.md`, "Fuzzing"): a fixed seed over the gate's case
//! count, or `PROPTEST_RNG_SEED` and `PROPTEST_CASES` where the caller
//! sets them, as the weekly does for its large count. A failure names
//! both and the command that runs the property alone.

#![expect(clippy::print_stderr, clippy::float_cmp, reason = "a test binary")]
#![expect(clippy::cast_possible_truncation, reason = "test sizes are literals")]

use fb_core::dense::{matmul, solve};
use fb_core::primitives::{
    checked_triangle_len, chunk_ranges, lower_index, max_abs, pack_lower, permuted, split_rows,
    strict_index, sum_rule, symmetrize, triangle_len, unpack_lower,
};
use fb_core::testing::{Seeded, max_abs_diff};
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

/// Catches a sign kept or an element skipped: the largest magnitude is
/// one element's, at least every other's, and the same for the negated
/// slice; none is 0.
#[test]
fn max_abs_is_the_largest_magnitude() {
    check(
        "max_abs_is_the_largest_magnitude",
        proptest::collection::vec(-1e6f64..1e6, 0..20),
        |v| {
            let got = max_abs(&v);
            let negated: Vec<f64> = v.iter().map(|x| -x).collect();
            prop_assert_eq!(max_abs(&negated), got);
            prop_assert!(v.iter().all(|x| x.abs() <= got));
            prop_assert!(v.is_empty() && got == 0.0 || v.iter().any(|x| x.abs() == got));
            Ok(())
        },
    );
}

/// Catches a pair left unsymmetrized, a mean taken unevenly or an
/// asymmetry measured after the fact: once symmetrized the matrix is its
/// transpose, the first call returns the largest `|h − hᵀ|` before, and a
/// second call returns zero and moves nothing.
#[test]
fn symmetrize_is_idempotent() {
    check(
        "symmetrize_is_idempotent",
        (0usize..8).prop_flat_map(|x| (Just(x), proptest::collection::vec(-1e3f64..1e3, x * x))),
        |(x, h)| {
            let want = (0..x * x).fold(0.0_f64, |m, e| {
                let (r, c) = (e / x, e % x);
                m.max((h[r * x + c] - h[c * x + r]).abs())
            });
            let mut once = h;
            prop_assert_eq!(symmetrize(&mut once, x), want);
            for r in 0..x {
                for c in 0..x {
                    prop_assert_eq!(once[r * x + c], once[c * x + r], "({}, {})", r, c);
                }
            }
            let mut twice = once.clone();
            prop_assert_eq!(symmetrize(&mut twice, x), 0.0);
            prop_assert_eq!(twice, once);
            Ok(())
        },
    );
}

/// Catches a sum over the wrong index or a column skipped: rows whose
/// atoms cancel, per axis and trailing index, have a residual of zero at
/// any trailing extent, and one element moved moves it by that much.
#[test]
fn sum_rule_sums_each_axis_over_the_atoms() {
    check(
        "sum_rule_sums_each_axis_over_the_atoms",
        (1usize..5, 1usize..10, any::<u64>(), 1i32..100),
        |(atoms, columns, seed, step)| {
            let x = 3 * atoms;
            let entry = |r: usize, y: usize| {
                let v = (seed.wrapping_mul(r as u64 * 31 + y as u64 + 1) >> 54) as f64;
                // The last atom's rows cancel the others', exactly in integers.
                if r < x - 3 {
                    v
                } else {
                    -(r % 3..x - 3)
                        .step_by(3)
                        .map(|s| (seed.wrapping_mul(s as u64 * 31 + y as u64 + 1) >> 54) as f64)
                        .sum::<f64>()
                }
            };
            let mut a: Vec<f64> = (0..x * columns)
                .map(|e| entry(e / columns, e % columns))
                .collect();
            prop_assert_eq!(sum_rule(&a, x), 0.0);
            let at = (seed as usize) % a.len();
            a[at] += f64::from(step);
            prop_assert_eq!(sum_rule(&a, x), f64::from(step));
            Ok(())
        },
    );
}

/// Catches a stride taken from the out extents or an axis read the wrong
/// way round: an array permuted by an axis order, then by its inverse, is
/// itself, and the first permutation puts each element where
/// `numpy.transpose` does.
#[test]
fn permuted_by_the_inverse_order_is_the_identity() {
    check(
        "permuted_by_the_inverse_order_is_the_identity",
        proptest::collection::vec(1usize..4, 0..5).prop_flat_map(|dims| {
            let order: Vec<usize> = (0..dims.len()).collect();
            (Just(dims), Just(order).prop_shuffle())
        }),
        |(dims, axes)| {
            let rank = dims.len();
            let len: usize = dims.iter().product();
            let data: Vec<usize> = (0..len).collect();
            let out = permuted(&data, &dims, &axes);
            let out_dims: Vec<usize> = axes.iter().map(|&a| dims[a]).collect();
            let row_major = |index: &[usize], extents: &[usize]| {
                (0..rank).fold(0, |at, k| at * extents[k] + index[k])
            };
            for (at, &got) in out.iter().enumerate() {
                let mut index = vec![0; rank];
                let mut rest = at;
                for k in (0..rank).rev() {
                    index[k] = rest % out_dims[k];
                    rest /= out_dims[k];
                }
                let mut from = vec![0; rank];
                for k in 0..rank {
                    from[axes[k]] = index[k];
                }
                prop_assert_eq!(got, row_major(&from, &dims), "out {:?}", index);
            }
            let mut inverse = vec![0; rank];
            for (k, &a) in axes.iter().enumerate() {
                inverse[a] = k;
            }
            prop_assert_eq!(permuted(&out, &out_dims, &inverse), data);
            Ok(())
        },
    );
}

/// Catches a range overlapped, a gap or a tail lost: the ranges of a width
/// tile the range, in order, each but the last exactly the width and the
/// last no wider and never empty.
#[test]
fn chunk_ranges_tile_the_range() {
    check(
        "chunk_ranges_tile_the_range",
        (0usize..50, 0usize..50, 1usize..12),
        |(start, len, width)| {
            let ranges: Vec<_> = chunk_ranges(start..start + len, width).collect();
            let mut next = start;
            for (k, r) in ranges.iter().enumerate() {
                prop_assert_eq!(r.start, next);
                prop_assert!(r.start < r.end && r.end - r.start <= width, "{:?}", r);
                if k + 1 < ranges.len() {
                    prop_assert_eq!(r.end - r.start, width);
                }
                next = r.end;
            }
            prop_assert_eq!(next, start + len);
            Ok(())
        },
    );
}

/// `A B` by the triple loop, each element summed over k in order, and
/// the same of `|A| |B|`, the scale of its rounding.
fn triple_loop(a: &[f64], b: &[f64], (m, k, n): (usize, usize, usize)) -> (Vec<f64>, Vec<f64>) {
    let mut c = vec![0.0; m * n];
    let mut scale = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            for p in 0..k {
                c[i + m * j] += a[i + m * p] * b[p + k * j];
                scale[i + m * j] += (a[i + m * p] * b[p + k * j]).abs();
            }
        }
    }
    (c, scale)
}

/// Catches an operand read transposed, a stride or an extent crossed:
/// the product of seeded `m × k` and `k × n` draws is the triple loop's
/// within twice `k ε` of `|A| |B|`'s largest element, the bound on each
/// one's rounding (Higham, *Accuracy and Stability of Numerical
/// Algorithms*, 2nd ed., §3.5).
#[test]
fn matmul_is_the_triple_loop() {
    check(
        "matmul_is_the_triple_loop",
        (0usize..9, 0usize..9, 0usize..9, any::<u64>()),
        |(m, k, n, seed)| {
            let mut draws = Seeded::splitmix64(seed);
            let (a, b) = (draws.uniform(m * k), draws.uniform(k * n));
            let (want, scale) = triple_loop(&a, &b, (m, k, n));
            let bar = 2.0 * k as f64 * f64::EPSILON * scale.iter().fold(0.0_f64, |l, v| l.max(*v));
            let got = matmul(&a, &b, m, k, n);
            prop_assert_eq!(got.len(), m * n);
            prop_assert!(
                max_abs_diff(&got, &want) <= bar,
                "{:?} against {:?}",
                got,
                want
            );
            Ok(())
        },
    );
}

/// Catches a pivot row swapped in A but not in B, a multiplier applied
/// to the wrong row or a back substitution out of order: the solution of
/// a seeded `n × n` A and `n × rhs` B leaves a residual `A X − B` within
/// GEPP's backward-error bound, `γ₃ₙ |L| |U| |X|` (Higham, Theorem 9.4),
/// with `|L| ≤ 1` and `|U|` at most the growth factor's worst case
/// `2ⁿ⁻¹` of A's largest magnitude.
#[test]
fn solve_leaves_a_residual_within_the_backward_error() {
    check(
        "solve_leaves_a_residual_within_the_backward_error",
        (1usize..9, 0usize..4, any::<u64>()),
        |(n, rhs, seed)| {
            let mut draws = Seeded::splitmix64(seed);
            let (a, b) = (draws.uniform(n * n), draws.uniform(n * rhs));
            let Some(x) = solve(&a, &b, n, rhs) else {
                return Err(TestCaseError::fail("a seeded draw refused as singular"));
            };
            let (ax, _) = triple_loop(&a, &x, (n, n, rhs));
            let largest = |v: &[f64]| v.iter().fold(0.0_f64, |l, e| l.max(e.abs()));
            let gamma = 3.0 * n as f64 * f64::EPSILON / (1.0 - 3.0 * n as f64 * f64::EPSILON);
            let growth = f64::from(1_u32 << (n - 1));
            let bar = gamma * (n * n) as f64 * growth * largest(&a) * largest(&x);
            prop_assert!(
                max_abs_diff(&ax, &b) <= bar,
                "n {}, residual past {:e}",
                n,
                bar
            );
            Ok(())
        },
    );
}
