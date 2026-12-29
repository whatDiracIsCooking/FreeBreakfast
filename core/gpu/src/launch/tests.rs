//! [`unpack_lower`], a packed lower triangle written out as the full
//! symmetric matrix on the device: bitwise the host's at orders 0 and 1,
//! one ending inside a block and one past the grid's cap, every element
//! written over a sentinel; [`unpack_lower_batch`], a batch of them into a
//! strided block of a larger tensor, bitwise the host's with the rest of
//! the tensor untouched; its launcher's refusals raw, needing no device;
//! and the safe calls' length contracts, refused before anything is
//! enqueued.

#![expect(
    clippy::disallowed_methods,
    reason = "a test reads its result back on the host: the harness waits, not a task"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{NonNull, null, null_mut};

use super::*;

use crate::bindings::{FB_LAUNCH_INVALID_ARGUMENT, FB_LAUNCH_SUCCESS};
use crate::budget::{Backing, Budget, Caps, DeviceBuf, Ledger, Plain};

/// The byte a writable buffer is filled with, to see whether anything
/// wrote it.
const SENTINEL: u8 = 0xA5;

/// A real ledger on device 0, for the buffers.
fn ledger() -> Ledger {
    let caps = Caps::read(&[0], &[None], None, Backing::Real).unwrap();
    Ledger::new(caps, Backing::Real, vec![0], false)
}

/// `data` uploaded into a device buffer.
fn device<T: Plain>(budget: &Budget<'_>, stream: &Stream, data: &[T]) -> DeviceBuf<T> {
    let mut host = budget.pinned::<T>(0, data.len());
    host.copy_from_slice(data);
    let mut d = budget.device::<T>(0, data.len());
    drop(stream.upload(&mut d, host).unwrap().sync().unwrap());
    d
}

/// A device buffer of `len` elements, every byte [`SENTINEL`].
fn filled<T: Plain>(budget: &Budget<'_>, stream: &Stream, len: usize) -> DeviceBuf<T> {
    let mut d = budget.device::<T>(0, len);
    stream.fill(&mut d, SENTINEL).unwrap();
    d
}

/// `d` downloaded.
fn read<T: Plain>(budget: &Budget<'_>, stream: &Stream, d: &DeviceBuf<T>) -> Vec<T> {
    let host = budget.pinned::<T>(0, d.len());
    stream.download(host, d).unwrap().sync().unwrap().to_vec()
}

/// The panic message of `f`, which must panic.
fn refusal(f: impl FnOnce()) -> String {
    let payload = catch_unwind(AssertUnwindSafe(f)).expect_err("the call is refused");
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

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
    crate::check_library().unwrap();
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

/// `m` triangles of order `d` into the `m × d × d` block at `(0, at, at)`
/// of an `m × n × n` tensor, row-major, on the host: the tensor's other
/// elements keep `fill`.
fn block(m: usize, d: usize, n: usize, at: usize, packed: &[f64], fill: f64) -> Vec<f64> {
    let tri = d * (d + 1) / 2;
    let mut out = vec![fill; m * n * n];
    for r in 0..m {
        for p in 0..d {
            for q in 0..d {
                let (hi, lo) = (p.max(q), p.min(q));
                out[r * n * n + (at + p) * n + at + q] = packed[r * tri + hi * (hi + 1) / 2 + lo];
            }
        }
    }
    out
}

#[test]
#[ignore = "tier 4: needs a GPU"]
fn the_batched_unpack_is_the_hosts_bit_for_bit() {
    crate::check_library().unwrap();
    let ledger = ledger();
    let budget = ledger.budget("test");
    let stream = Stream::new(0);
    let fill = f64::from_ne_bytes([SENTINEL; 8]);
    // (m, d, n, at): rows, the triangle's order, the tensor's and the
    // block's place in it. A whole block, one inside a larger tensor, one
    // row of order 1, and 40 rows of order 300 into 410, whose 3,600,000
    // elements pass the grid's cap.
    for (m, d, n, at) in [
        (5, 7, 7, 0),
        (5, 7, 12, 3),
        (1, 1, 4, 2),
        (40, 300, 410, 110),
    ] {
        let host: Vec<f64> = (0..m * d * (d + 1) / 2).map(|k| k as f64 + 0.25).collect();
        let packed = device(&budget, &stream, &host);
        let mut out = filled::<f64>(&budget, &stream, m * n * n);
        unpack_lower_batch(
            &stream,
            &packed,
            &mut out,
            (m, d),
            [n * n, n, 1],
            at * n + at,
        )
        .unwrap();
        let got = read(&budget, &stream, &out);
        let want = block(m, d, n, at, &host, fill);
        assert!(
            got.iter()
                .zip(&want)
                .all(|(g, w)| g.to_bits() == w.to_bits()),
            "m {m}, d {d} in {n} at {at}: the device's block is not the host's"
        );
    }
}

/// A negative extent or stride, an `m d²` past `i64`, or a null array is
/// refused with no device touched; an empty block is a success whatever the
/// pointers.
#[test]
fn the_launcher_refuses_a_negative_extent_or_a_null_array() {
    let dangling = NonNull::<f64>::dangling().as_ptr();
    // SAFETY: every call below is refused, or is an empty block, before it
    // reads or writes a device pointer or touches the stream.
    let call = |m: i64, d: i32, packed: *const f64, s: [i64; 3], out: *mut f64| unsafe {
        fb_unpack_lower(null_mut(), m, d, packed, s[0], s[1], s[2], out)
    };
    let tight = [4, 2, 1];
    assert_eq!(call(0, 2, null(), tight, null_mut()), FB_LAUNCH_SUCCESS);
    assert_eq!(call(1, 0, null(), tight, null_mut()), FB_LAUNCH_SUCCESS);
    assert_eq!(
        call(-1, 2, dangling, tight, dangling),
        FB_LAUNCH_INVALID_ARGUMENT
    );
    assert_eq!(
        call(1, -1, dangling, tight, dangling),
        FB_LAUNCH_INVALID_ARGUMENT
    );
    for s in [[-1, 2, 1], [4, -1, 1], [4, 2, -1]] {
        assert_eq!(
            call(1, 2, dangling, s, dangling),
            FB_LAUNCH_INVALID_ARGUMENT
        );
    }
    assert_eq!(
        call(i64::MAX, 2, dangling, tight, dangling),
        FB_LAUNCH_INVALID_ARGUMENT
    );
    assert_eq!(
        call(1, 2, null(), tight, dangling),
        FB_LAUNCH_INVALID_ARGUMENT
    );
    assert_eq!(
        call(1, 2, dangling, tight, null_mut()),
        FB_LAUNCH_INVALID_ARGUMENT
    );
}

/// A triangle or a square one element short, or a block one element past
/// its slice, is refused, naming the kernel, and the square still holds its
/// fill.
#[test]
#[ignore = "tier 4: needs a GPU"]
fn a_short_slice_is_refused_before_anything_is_enqueued() {
    crate::check_library().unwrap();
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
        refusal(|| {
            drop(unpack_lower_batch(
                &stream,
                &packed,
                &mut full,
                (1, n),
                [n * n, n, 1],
                1,
            ));
        }),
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
