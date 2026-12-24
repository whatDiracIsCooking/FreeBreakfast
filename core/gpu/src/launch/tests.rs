//! [`unpack_lower`], a packed lower triangle written out as the full
//! symmetric matrix on the device: bitwise the host's at orders 0 and 1,
//! one ending inside a block and one past the grid's cap, every element
//! written over a sentinel; its launcher's refusals raw, needing no
//! device; and the safe call's length contracts, refused before anything
//! is enqueued.

#![allow(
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
