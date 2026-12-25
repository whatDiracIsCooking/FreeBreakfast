//! `transpose_squares`, square matrices of short vectors transposed in
//! place on the device: every element moved to the host's place for it,
//! at one square of one-double blocks, at several squares whose last
//! block ends inside a thread block, and past the grid's cap; an empty
//! extent enqueues nothing.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use common::{device, filled, read};
use fb_core_gpu::device::Stream;
use fb_core_gpu::testing;
use fb_integrals_sys::transpose_squares;

#[test]
#[ignore = "tier 4: needs a GPU"]
fn every_block_lands_where_the_hosts_transpose_puts_it() {
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    // One square of single doubles; three of 37 × 37 blocks of 5, whose
    // 20,535 elements end inside a thread block; and three of 734 × 734
    // blocks of 7, whose 11.3 million pass the 65535 blocks of 128 threads
    // a wave32 grid is capped at.
    for (n_mat, n, nb) in [(1, 3, 1), (3, 37, 5), (3, 734, 7)] {
        let len = n_mat * n * n * nb;
        // Every element distinct, so a block read twice or not moved shows.
        let host: Vec<f64> = (0..len).map(|e| e as f64 + 0.25).collect();
        let mut x = device(&budget, &stream, &host);
        transpose_squares(&stream, (n_mat, n, nb), &mut x).unwrap();
        let got = read(&budget, &stream, &x);
        let at = |k: usize, r: usize, c: usize, p: usize| ((k * n + r) * n + c) * nb + p;
        let moved = (0..n_mat).all(|k| {
            (0..n).all(|r| {
                (0..n).all(|c| (0..nb).all(|p| got[at(k, r, c, p)] == host[at(k, c, r, p)]))
            })
        });
        assert!(
            moved,
            "{n_mat} squares of {n} × {n} blocks of {nb}: not the transpose"
        );
    }
    // An empty extent: nothing enqueued, the slice untouched.
    let mut empty = filled::<f64>(&budget, &stream, 0);
    transpose_squares(&stream, (2, 0, 5), &mut empty).unwrap();
}
