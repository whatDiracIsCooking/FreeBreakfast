//! `unpack_lower`, a packed lower triangle written out as the full
//! symmetric matrix on the device, and `pack_lower`, a square packed into
//! one, each pair's two elements summed: each bitwise the host's at orders
//! 0 and 1, one ending inside a block and one past the grid's cap, every
//! element written over a sentinel; the launchers' refusals raw, needing
//! no device; and the safe calls' length contracts, refused before
//! anything is enqueued.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use crate::common;

use std::ptr::{NonNull, null, null_mut};

use common::{SENTINEL, device, filled, ledger, read, refusal};
use fb_core_gpu::device::Stream;
use fb_integrals_sys::{
    FB_LAUNCH_INVALID_ARGUMENT, FB_LAUNCH_SUCCESS, fb_pack_lower, fb_unpack_lower, pack_lower,
    unpack_lower,
};

/// The triangle of order `n` with every element distinct, `(p, q)` at
/// `p (p + 1) / 2 + q`.
fn triangle(n: usize) -> Vec<f64> {
    (0..n * (n + 1) / 2).map(|k| k as f64 + 0.25).collect()
}

/// The full matrix the triangle stands for, on the host.
fn square(n: usize, packed: &[f64]) -> Vec<f64> {
    let mut full = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let (hi, lo) = (i.max(j), i.min(j));
            full[i + n * j] = packed[hi * (hi + 1) / 2 + lo];
        }
    }
    full
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_unpack_is_the_hosts_bit_for_bit() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    // 0 and 1 the edges; 37, whose 1369 elements end inside a block; 2900,
    // whose 8,410,000 pass the 65535 blocks of 128 threads a wave32 grid is
    // capped at, so its tail is the grid's second stride.
    for n in [0, 1, 37, 2900] {
        let host = triangle(n);
        let mut full = filled::<f64>(&budget, &stream, n * n);
        if n == 0 {
            // A zero-length device buffer: nothing to upload or to read.
            let packed = filled::<f64>(&budget, &stream, 0);
            unpack_lower(&stream, n, &packed, &mut full).unwrap();
            continue;
        }
        let packed = device(&budget, &stream, &host);
        unpack_lower(&stream, n, &packed, &mut full).unwrap();
        let got = read(&budget, &stream, &full);
        let want = square(n, &host);
        assert!(
            got.iter()
                .zip(&want)
                .all(|(g, w)| g.to_bits() == w.to_bits()),
            "order {n}: the device's square is not the host's"
        );
    }
}

/// A square of order `n` with every element distinct and no symmetry,
/// `(i, j)` at `i + n j`: each pair's two elements differ, so a pack that
/// read one of them twice shows.
fn unsymmetric(n: usize) -> Vec<f64> {
    (0..n * n).map(|k| (k as f64).mul_add(0.5, 0.125)).collect()
}

/// The triangle the square packs to, on the host: `(p, q)`, `q < p`, its
/// `(p, q) + (q, p)`, and `(p, p)` its `(p, p)`.
fn packed_sum(n: usize, full: &[f64]) -> Vec<f64> {
    let mut packed = Vec::with_capacity(n * (n + 1) / 2);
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    // As the unpack's: 2900's 4,206,450 packed elements pass the grid's
    // cap, and a triangle's row index is the root of a 64-bit k.
    for n in [0, 1, 37, 2900] {
        let host = unsymmetric(n);
        let mut packed = filled::<f64>(&budget, &stream, n * (n + 1) / 2);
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

/// The pack's launcher refuses as the unpack's does, with no device
/// touched.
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
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let n = 5;
    let full = device(&budget, &stream, &unsymmetric(n));
    let short_full = device(&budget, &stream, &unsymmetric(n)[1..]);
    let mut packed = filled::<f64>(&budget, &stream, n * (n + 1) / 2);
    let mut short_packed = filled::<f64>(&budget, &stream, n * (n + 1) / 2 - 1);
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

/// A negative order or a null array is refused with no device touched; an
/// order 0 is a success whatever the pointers.
#[test]
fn the_launcher_refuses_a_negative_order_or_a_null_array() {
    let dangling = NonNull::<f64>::dangling().as_ptr();
    // SAFETY: every call below is refused, or is n 0, before it reads or
    // writes a device pointer or touches the stream.
    let call = |n: i32, packed: *const f64, full: *mut f64| unsafe {
        fb_unpack_lower(null_mut(), n, packed, full)
    };
    assert_eq!(call(0, null(), null_mut()), FB_LAUNCH_SUCCESS);
    assert_eq!(call(-1, dangling, dangling), FB_LAUNCH_INVALID_ARGUMENT);
    assert_eq!(call(2, null(), dangling), FB_LAUNCH_INVALID_ARGUMENT);
    assert_eq!(call(2, dangling, null_mut()), FB_LAUNCH_INVALID_ARGUMENT);
}

/// A triangle or a square one element short is refused, naming the kernel,
/// and the square still holds its fill.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_short_slice_is_refused_before_anything_is_enqueued() {
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let n = 5;
    let packed = device(&budget, &stream, &triangle(n));
    let short_packed = device(&budget, &stream, &triangle(n)[1..]);
    let mut full = filled::<f64>(&budget, &stream, n * n);
    let mut short_full = filled::<f64>(&budget, &stream, n * n - 1);
    stream.sync().unwrap();
    let messages = [
        refusal(|| drop(unpack_lower(&stream, n, &short_packed, &mut full))),
        refusal(|| drop(unpack_lower(&stream, n, &packed, &mut short_full))),
    ];
    for m in &messages {
        assert!(
            m.contains("fb_unpack_lower"),
            "a refusal that does not name the kernel: {m}"
        );
    }
    let fill = f64::from_ne_bytes([SENTINEL; 8]).to_bits();
    for (what, d) in [("full", &full), ("short_full", &short_full)] {
        assert!(
            read(&budget, &stream, d)
                .iter()
                .all(|x| x.to_bits() == fill),
            "{what} was written"
        );
    }
}
