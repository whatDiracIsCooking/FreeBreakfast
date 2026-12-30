//! `pack_lower`, a square packed into a lower triangle on the device, each
//! pair's two elements summed: bitwise the host's at orders 0 and 1, one
//! ending inside a block and one past the grid's cap, every element
//! written over a sentinel; the launcher's refusals raw, needing no
//! device; and the safe call's length contracts, refused before anything
//! is enqueued. Its unpack's cases are `fb-core-gpu`'s, beside the kernel.

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::ptr::{NonNull, null, null_mut};

use common::{SENTINEL, device, filled, read, refusal};
use fb_core::primitives::triangle_len;
use fb_core_gpu::device::Stream;
use fb_core_gpu::testing;
use fb_integrals_sys::{FB_LAUNCH_INVALID_ARGUMENT, FB_LAUNCH_SUCCESS, fb_pack_lower, pack_lower};

use crate::common;

/// A square of order `n` with every element distinct and no symmetry,
/// `(i, j)` at `i + n j`: each pair's two elements differ, so a pack that
/// read one of them twice shows.
fn unsymmetric(n: usize) -> Vec<f64> {
    (0..n * n).map(|k| (k as f64).mul_add(0.5, 0.125)).collect()
}

/// The triangle the square packs to, on the host: `(p, q)`, `q < p`, its
/// `(p, q) + (q, p)`, and `(p, p)` its `(p, p)`.
fn packed_sum(n: usize, full: &[f64]) -> Vec<f64> {
    let mut packed = Vec::with_capacity(triangle_len(n));
    for p in 0..n {
        for q in 0..=p {
            packed.push(if p == q {
                full[p + n * p]
            } else {
                full[p + n * q] + full[q + n * p]
            });
        }
    }
    packed
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_pack_is_the_hosts_bit_for_bit() {
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    // 0 and 1 the edges; 37, whose 703 packed elements end inside a block;
    // 2900, whose 4,206,450 pass the 65535 blocks of 128 threads a wave32
    // grid is capped at, and a triangle's row index is the root of a
    // 64-bit k.
    for n in [0, 1, 37, 2900] {
        let host = unsymmetric(n);
        let mut packed = filled::<f64>(&budget, &stream, triangle_len(n));
        if n == 0 {
            let full = filled::<f64>(&budget, &stream, 0);
            pack_lower(&stream, n, &full, &mut packed).unwrap();
            continue;
        }
        let full = device(&budget, &stream, &host);
        pack_lower(&stream, n, &full, &mut packed).unwrap();
        let got = read(&budget, &stream, &packed);
        let want = packed_sum(n, &host);
        assert!(
            got.iter()
                .zip(&want)
                .all(|(g, w)| g.to_bits() == w.to_bits()),
            "order {n}: the device's triangle is not the host's"
        );
    }
}

/// A negative order or a null array is refused with no device touched; an
/// order 0 is a success whatever the pointers.
#[test]
fn the_pack_launcher_refuses_a_negative_order_or_a_null_array() {
    let dangling = NonNull::<f64>::dangling().as_ptr();
    // SAFETY: every call below is refused, or is n 0, before it reads or
    // writes a device pointer or touches the stream.
    let call = |n: i32, full: *const f64, packed: *mut f64| unsafe {
        fb_pack_lower(null_mut(), n, full, packed)
    };
    assert_eq!(call(0, null(), null_mut()), FB_LAUNCH_SUCCESS);
    assert_eq!(call(-1, dangling, dangling), FB_LAUNCH_INVALID_ARGUMENT);
    assert_eq!(call(2, null(), dangling), FB_LAUNCH_INVALID_ARGUMENT);
    assert_eq!(call(2, dangling, null_mut()), FB_LAUNCH_INVALID_ARGUMENT);
}

/// A square or a triangle one element short is refused by the pack,
/// naming the kernel, and the triangle still holds its fill.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_short_slice_is_refused_by_the_pack_before_anything_is_enqueued() {
    let ledger = testing::ledger(&[0]).unwrap();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let n = 5;
    let full = device(&budget, &stream, &unsymmetric(n));
    let short_full = device(&budget, &stream, &unsymmetric(n)[1..]);
    let mut packed = filled::<f64>(&budget, &stream, triangle_len(n));
    let mut short_packed = filled::<f64>(&budget, &stream, triangle_len(n) - 1);
    stream.sync().unwrap();
    let messages = [
        refusal(|| drop(pack_lower(&stream, n, &short_full, &mut packed))),
        refusal(|| drop(pack_lower(&stream, n, &full, &mut short_packed))),
    ];
    for m in &messages {
        assert!(
            m.contains("fb_pack_lower"),
            "a refusal that does not name the kernel: {m}"
        );
    }
    let fill = f64::from_ne_bytes([SENTINEL; 8]).to_bits();
    for (what, d) in [("packed", &packed), ("short_packed", &short_packed)] {
        assert!(
            read(&budget, &stream, d)
                .iter()
                .all(|x| x.to_bits() == fill),
            "{what} was written"
        );
    }
}
