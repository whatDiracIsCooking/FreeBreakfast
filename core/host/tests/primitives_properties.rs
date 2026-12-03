//! Property tests of `fb_core::primitives`, on the tree's runner
//! (`docs/testing.md`, "Fuzzing"): a fixed seed over the gate's case
//! count, or `PROPTEST_RNG_SEED` and `PROPTEST_CASES` where the caller
//! sets them, as the weekly does for its large count. A failure names
//! both and the command that runs the property alone.

use fb_core::primitives::{lower_index, split_rows};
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
