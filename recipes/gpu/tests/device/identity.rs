//! `fb_recipes::identity` on GPU 0 (tier 4), against the host's identity
//! bit for bit: each element is one of two constants, so there is no
//! rounding to bound.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use common::{device, gpu0, host, ledger};
use fb_recipes::identity;

/// One block of the launch: four warps of the widest warp, 64 lanes.
const BLOCK: usize = 4 * 64;

/// The launch's grid-axis cap, `kMaxBlocks`, past which it strides.
const MAX_BLOCKS: usize = 65_535;

/// `identity` over a buffer of NaNs writes every element, 1 on the
/// diagonal and 0 off it: at an order of 1, at one whose square ends
/// partway through a block, and at one whose square passes the grid's cap
/// times a block, which strides the rest; an order of 0 enqueues nothing.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn identity_writes_every_element_of_the_hosts_identity() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let gpu = gpu0();
    let held = gpu.lock().unwrap();
    // The smallest order whose square passes the grid's cap times a block.
    let strided = (MAX_BLOCKS * BLOCK).isqrt() + 1;
    for n in [1, 19, strided] {
        let mut into = device(&budget, held.stream(), &vec![f64::NAN; n * n]);
        identity(&held, n, &mut into).unwrap();
        let got = host(&budget, held.stream(), &into, n * n);
        for (k, &g) in got.iter().enumerate() {
            let want: f64 = if k % (n + 1) == 0 { 1.0 } else { 0.0 };
            assert_eq!(
                g.to_bits(),
                want.to_bits(),
                "order {n}, element ({}, {}): {g:e}",
                k % n,
                k / n
            );
        }
    }
    let mut empty = device(&budget, held.stream(), &[0.0f64; 0]);
    identity(&held, 0, &mut empty).unwrap();
}
